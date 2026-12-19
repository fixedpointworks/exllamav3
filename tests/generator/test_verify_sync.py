"""
The generator's wait for a pass's sampled tokens: while the GPU still runs the queued pass, the CPU MoE workers' hot
polling moves from the main model to the MTP head and the promote-on-miss decide runs; then only the compute stream
is waited on (the decide's transfers queue on the promotion stream). Exercised on a stand-in generator.
"""

from types import SimpleNamespace

import pytest
import torch

import exllamav3.generator.generator as gen_mod
from exllamav3.generator.generator import Generator
from exllamav3.generator.job import Job
from exllamav3.generator.sampler import ComboSampler


def _record(monkeypatch):
    calls = []
    monkeypatch.setattr(gen_mod, "set_moe_cpu_hot", lambda config, text, draft: calls.append(("hot", text, draft)))
    monkeypatch.setattr(gen_mod, "promote_tick", lambda ip: calls.append("tick"))
    return calls


@pytest.mark.parametrize("mtp", [True, False])
def test_verify_sync_ticks_before_the_wait(monkeypatch, device, mtp):
    calls = _record(monkeypatch)
    stand_in = Generator.__new__(Generator)
    stand_in.model = SimpleNamespace(config = SimpleNamespace(infer_params = None))
    stand_in.mtp_draft = mtp
    Generator._sync_verify_pass(stand_in, device)
    if mtp:
        assert calls == [("hot", False, False), "tick", ("hot", False, True)]
    else:
        assert calls == ["tick"]


def test_draft_batch_only_draws_seeds_for_reachable_positions(device):
    g = Generator.__new__(Generator)
    g.staging_buffers = {}
    g.padded_vocab_size = 32
    g.tokenizer = SimpleNamespace(actual_vocab_size = 30)
    jobs = [Job(torch.tensor([[1]]), sampler = ComboSampler(top_k = k), seed = k) for k in (5, 6)]
    for job in jobs:
        job._nan_checked = True
        job.generator = g
    logits = torch.zeros(2, 3, 32, device = device)
    masks = {id(jobs[0]): torch.tensor([[4], [8]], dtype = torch.int32)}
    pinned = torch.empty(2, 3, dtype = torch.long, pin_memory = True)
    initial = [job.rng.getstate() for job in jobs]
    assert g._sample_draft_batch(jobs, logits, masks, pinned) is None
    assert [job.rng.getstate() for job in jobs] == initial

    jobs[1].sampler = ComboSampler(top_k = 5)
    staged = g._sample_draft_batch(jobs, logits, masks, pinned)
    torch.cuda.synchronize(device)
    assert pinned[0, :2].tolist() == [2, 3]
    for r, job in enumerate(jobs):
        samples, state = staged[id(job)]
        assert state == initial[r]
        assert len(samples) == (2 if r == 0 else 3)
        after = job.rng.getstate()
        job.rng.setstate(state)
        for i, (sample, _) in enumerate(samples):
            if r == 0:
                job.device_logit_mask = masks[id(job)][i:i + 1].to(device)
            expected = job.receive_logits(logits[r:r + 1, i:i + 1])[0]
            assert sample[0].item() == expected.item()
        assert job.rng.getstate() == after


class _Reached(Exception):
    pass


def _speculative_generator(job):
    """A stand-in generator whose iterate_gen runs up to the verify pass's readback (a draft window of 2)"""
    g = Generator.__new__(Generator)
    g.active_jobs = [job]
    g.model = SimpleNamespace(caps = (), forward = lambda input_ids, params: torch.zeros(1, 3, 8))
    g.draft_model = g.cache = None
    g.target_recurrent = False
    g.prev_ids = 0
    g.draft_sample_pinned = torch.empty((32, 8), dtype = torch.long)
    g.stage_arenas = {}
    g._upload_arena = lambda arena, rows, width, with_positions, params: None
    g._staging = lambda name, rows, width = None, dtype = torch.int32: torch.empty(rows, width, dtype = dtype)
    def reached(device):
        raise _Reached
    g._sync_verify_pass = reached
    return g


def _serial_job(**overrides):
    seq = SimpleNamespace(kv_position = 4, block_index_tensor = torch.zeros(1, dtype = torch.int32),
                          sequence_ids = [0] * 9)
    job = SimpleNamespace(
        sequences = [seq], embeddings = [], new_tokens = 5, min_new_tokens = 0, filters = [], filter_futures = [],
        logit_masks = [], checkpoint = None, forced_ids = None, time_first_token = 0.0,
        sampler = SimpleNamespace(reqs_past_ids = False),
        is_prefill_done = lambda: True, get_max_seq_len = lambda: 10,
        prepare_logit_mask = lambda: None, prepare_sampling_past_ids = lambda: None,
        get_input_ids_list = lambda draft_tokens, idx, add_to_cache: [torch.zeros(1, 3, dtype = torch.long)],
    )
    for k, v in overrides.items():
        setattr(job, k, v)
    return job


def test_mtp_lengths_survive_deferred_uploads(device):
    """A backlogged stream can read every pinned source after the last draft step."""
    pending = []

    def forward(ids, params):
        pending.append(params["cache_seqlens"])
        return ids

    g = Generator.__new__(Generator)
    g.staging_buffers = {}
    g.draft_calibrator = g.draft_cache = None
    g.draft_model = SimpleNamespace(caps = {}, forward = forward, sample_from_state = lambda x, p: x)
    head = SimpleNamespace(device = torch.device("cpu"), prepare_for_device = lambda x, p: x)
    g.model = SimpleNamespace(modules = [head], logit_layer_idx = 0)
    g.draft_input_ids_pinned = torch.zeros((2, 1), dtype = torch.long, pin_memory = True)
    g.draft_ids_pinned = torch.empty((2, 8), dtype = torch.long, pin_memory = True)
    g.active_jobs = []
    for pos in (255, 511):
        seq = SimpleNamespace(kv_position = pos, block_index_tensor = torch.zeros((1, 3), dtype = torch.int32))
        g.active_jobs.append(_serial_job(sequences = [seq], mtp_last_hidden = torch.zeros(1, 1, 1),
                                         mtp_last_aux = [], get_input_ids_list = lambda: [torch.zeros(1, 1)]))

    g.iterate_draftmodel_mtp_gen([], 8)
    uploaded = torch.stack([t.to(device, non_blocking = True) for t in pending])
    assert torch.equal(uploaded.cpu(), torch.tensor([255, 511]) + torch.arange(8)[:, None])


def test_image_alias_table_tracks_the_window_without_resetting_mrope():
    from exllamav3.tokenizer.mm_embedding import FIRST_MM_EMBEDDING_INDEX

    ids = torch.tensor([[FIRST_MM_EMBEDDING_INDEX, 3, 5]])
    job = _serial_job(embeddings = [object()], alt_rope_offset = -2,
                      get_input_ids_list = lambda *args, **kwargs: [ids])
    g = _speculative_generator(job)
    g.model.caps = ("mrope",)
    observed = []

    def observe(input_ids, params):
        observed.append((params["indexed_embeddings"], params["positions"].item()))
        raise _Reached

    g.model.forward = observe
    for token in (FIRST_MM_EMBEDDING_INDEX, 42, FIRST_MM_EMBEDDING_INDEX + 1):
        ids[0, 0] = token
        with pytest.raises(_Reached):
            g.iterate_gen([], ids[:, 1:])
    assert observed == [(job.embeddings, 2), ([], 2), (job.embeddings, 2)]


# Jobs the batched readback skips (each position is sampled after the previous one is accepted): the verify pass
# still gets its tick and hot handoff ahead of the serial walk
@pytest.mark.parametrize("overrides", [
    dict(checkpoint = object()),
    dict(sampler = SimpleNamespace(reqs_past_ids = True)),
    dict(min_new_tokens = 10),
], ids = ["banned_strings", "past_ids", "min_new_tokens"])
def test_serial_readback_still_syncs_the_verify_pass(overrides):
    g = _speculative_generator(_serial_job(**overrides))
    with pytest.raises(_Reached):
        g.iterate_gen([], torch.zeros(1, 2, dtype = torch.long))


class _PrefilledJob:
    sequences = [None]
    def is_prefill_done(self): return True
    def prefill(self, results, chunk_size = None): pass


def _mtp_generator(monkeypatch, calls, verify):
    """A stand-in MTP generator for one iterate(): `verify` stands in for iterate_gen"""
    g = Generator.__new__(Generator)
    g.pipeline = g.draft_cache = g.recurrent_cache = g.visualizer = g.sparse_head = g.disk_page_cache = None
    g.cache = SimpleNamespace(initialized = True)
    g.pagetable = SimpleNamespace(num_unreferenced_pages = lambda: 0)
    g.pending_jobs, g.active_jobs = [], [_PrefilledJob()]
    g.max_batch_size, g.max_chunk_size, g.shared_chunk_size = 16, 2048, 2048
    g.prefill_cooldown = g.prefill_cooldown_left = g.prefill_rotation = 0
    g.draft_model, g.mtp_draft, g.dflash_draft = object(), True, False
    g.draft_recurrent = True
    g.num_draft_tokens, g.draft_max_rows, g.hybrid_draft_tokens, g.disk_cache_write_interval = 3, 0, 0, 0
    g.model = SimpleNamespace(config = SimpleNamespace())
    g.iterate_draftmodel_mtp_gen = lambda results, window: None
    g.iterate_gen = lambda results, draft_tokens = None: verify(g)
    monkeypatch.setattr(gen_mod, "set_moe_cpu_hot", lambda config, text, draft: calls.append((text, draft)))
    return g


def _verify(g, finishes):
    gen_mod.set_moe_cpu_hot(None, text = False, draft = True)       # the verify sync's handoff
    if finishes:
        g.active_jobs.clear()


def test_idle_generator_releases_hot_workers(monkeypatch):
    """The last verify sync leaves the MTP head's worker hot for a draft that never comes when the job ends there"""
    calls = []
    _mtp_generator(monkeypatch, calls, lambda g: _verify(g, finishes = True)).iterate()
    assert calls[-1] == (False, False)


def test_busy_generator_keeps_the_handoff(monkeypatch):
    calls = []
    _mtp_generator(monkeypatch, calls, lambda g: _verify(g, finishes = False)).iterate()
    assert calls[-1] == (False, True)


def test_verify_sync_skips_hot_drop_without_draft_cpu_host(monkeypatch, device):
    calls = _record(monkeypatch)
    cfg = SimpleNamespace(infer_params = None, moe_cpu_hosts = {"text": object()})
    g = Generator.__new__(Generator)
    g.model = SimpleNamespace(config = cfg)
    g.mtp_draft = True
    g._verify_ready = torch.cuda.Event(blocking = True)
    g._sync_verify_pass(device)
    assert g._verify_ready.query()
    assert calls == ["tick"]

    calls.clear()
    cfg.moe_cpu_hosts["mtp"] = object()
    g._sync_verify_pass(device)
    assert calls == [("hot", False, False), "tick", ("hot", False, True)]
