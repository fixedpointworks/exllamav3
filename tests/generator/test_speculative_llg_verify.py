"""
Speculative LLGuidanceFilter pre-masking and batched Pass-1 verification in Generator.iterate_gen.

Exercises LLGuidanceFilter.speculative_logit_masks() directly and runs Generator.iterate_gen()
against both batched (_NO_BATCH_READBACK=False) and serial (_NO_BATCH_READBACK=True) paths on a
synthetic model + real HF/LLGuidance tokenizer so every edge case is verified bit-for-bit without
needing full model weights.
"""

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import json

import pytest
import torch
from tokenizers import Tokenizer as HFTokenizer, decoders
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel

import exllamav3.generator.generator as gen_mod
from exllamav3.generator.filter.filter import Filter
from exllamav3.generator.filter.llguidance import LLGuidanceFilter, llguidance_available
from exllamav3.generator.generator import Generator
from exllamav3.generator.job import Job
from exllamav3.generator.sampler import AdaptivePSampler, ArgmaxSampler, CategoricalSampler
from exllamav3.util.tensor import SeqTensor

pytestmark = pytest.mark.skipif(not llguidance_available, reason = "llguidance not installed")


class _MiniTokenizer:
    """Minimal Tokenizer duck-type backed by a real HF WordLevel tokenizer for LLGuidanceFilter."""

    def __init__(self):
        pieces = [
            "<eos>", "<bos>",
            "{", "}", "\"", ":", ",", " ",
            "a", "b", "c", "1", "2", "3", "t", "r", "u", "e", "x",
        ]
        # Pad to 32 tokens so padded_vocab_size == 32 (one int32 bitmask word)
        while len(pieces) < 32:
            pieces.append(f"<pad{len(pieces)}>")
        vocab = {p: i for i, p in enumerate(pieces)}
        hf = HFTokenizer(BPE(vocab = vocab, merges = []))
        hf.pre_tokenizer = ByteLevel(add_prefix_space = False)
        hf.decoder = decoders.ByteLevel()
        self.tokenizer = hf
        self.eos_token_id = 0
        self.bos_token_id = 1
        self.actual_vocab_size = len(pieces)
        self.config = SimpleNamespace(eos_token_id_list = [0])
        self._pieces = pieces
        self._vocab = vocab

    def id(self, piece: str) -> int:
        return self._vocab[piece]

    def encode_pieces(self, text: str) -> list[int]:
        return [self._vocab[ch] for ch in text]

    def get_id_to_piece_list(self, special: bool = False):
        return self._pieces

    def decode(self, ids, decode_special_tokens: bool = False):
        flat = ids.view(-1).tolist()
        return ["".join(self._pieces[i] for i in flat)]

    def get_tokens_with_prefix_id(self, prefix_token):
        return [prefix_token[0].item()]


SCHEMA = {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"], "additionalProperties": False}


def _make_filter(
    tok: _MiniTokenizer,
    eos_after_completed: bool = True,
    trigger_token: int | None = None,
) -> LLGuidanceFilter:
    return LLGuidanceFilter(
        tok,
        trigger_token = trigger_token,
        json_schema = SCHEMA,
        eos_after_completed = eos_after_completed,
    )


def test_speculative_logit_masks_parity_and_rollback():
    tok = _MiniTokenizer()
    f = _make_filter(tok, eos_after_completed = True)

    # Full valid draft prefix '{"a":1}' -> stops cleanly on completion after '}'
    valid_seq = tok.encode_pieces('{"a":1}')
    before = f.get_next_logit_mask().clone()
    spec = f.speculative_logit_masks(valid_seq)

    # Matcher must be restored to its exact pre-call state
    after = f.get_next_logit_mask().clone()
    assert torch.equal(before, after)
    assert not f.is_completed()

    # Row-by-row parity with serial get_next_logit_mask() + accept_token()
    ref_f = _make_filter(tok, eos_after_completed = True)
    expected = []
    for idx, t in enumerate(valid_seq):
        expected.append(ref_f.get_next_logit_mask().clone())
        ref_f.accept_token(t)
        if ref_f.is_completed():
            break
    assert spec.shape[0] == len(expected)
    for row, exp in enumerate(expected):
        assert torch.equal(spec[row:row + 1], exp[0:1])

    # Illegal draft token mid-sequence stops before consuming the illegal token
    bad_seq = tok.encode_pieces('{"x":1}')
    spec_bad = f.speculative_logit_masks(bad_seq)
    assert spec_bad.shape[0] == 3  # '{', '"', then stops before illegal 'x'
    assert torch.equal(f.get_next_logit_mask(), before)

    # Out-of-range draft token stops cleanly without error
    oob_seq = [tok.id("{"), 99999, tok.id("a")]
    spec_oob = f.speculative_logit_masks(oob_seq)
    assert spec_oob.shape[0] == 2
    assert torch.equal(f.get_next_logit_mask(), before)


def _run_iterate_gen_pair(
    monkeypatch,
    device,
    tok: _MiniTokenizer,
    draft_list: list[int],
    preferred_tokens: list[int],
    *,
    eos_after_completed: bool = True,
    sampler_factory = None,
    min_new_tokens: int = 0,
    banned_strings: list[str] | None = None,
    seed: int = 1234,
    pre_feed: list[int] | None = None,
    trigger_token: int | None = None,
    filter_factory = None,
    initial_new_tokens: int | None = None,
):
    """Run one iterate_gen() verification window under batched and serial modes and return both outcomes."""
    W = 1 + len(draft_list)
    vocab = 32
    # Deterministic logits favoring preferred_tokens[i] at position i (with smaller runner-up scores
    # so masked-out preferred tokens cleanly fall back to legal tokens and stochastic samplers stay rich).
    base_logits = torch.zeros((1, W, vocab), dtype = torch.float16, device = device)
    for i in range(W):
        for v in range(vocab):
            base_logits[0, i, v] = -2.0 + 0.01 * v
        base_logits[0, i, preferred_tokens[i]] = 10.0

    def run_once(no_batch_readback: bool):
        old = gen_mod._NO_BATCH_READBACK
        gen_mod._NO_BATCH_READBACK = no_batch_readback
        pool = ThreadPoolExecutor(max_workers = 2)
        try:
            g = Generator.__new__(Generator)
            g.tokenizer = tok
            g.padded_vocab_size = vocab
            g.filter_pool = pool
            g.model = SimpleNamespace(
                caps = (),
                output_device = device,
                config = SimpleNamespace(infer_params = None),
                forward = lambda input_ids, params: base_logits.clone(),
                prefetch_tokens = lambda toks: None,
            )
            g.draft_model = g.cache = g.sparse_head = g.draft_calibrator = g.recurrent_cache = None
            g.pending_jobs = []
            g.rolling_checkpoint = False
            g.on_queue_drained = lambda: None
            g._draft_conf_round = None
            g.target_recurrent = False
            g.draft_recurrent = False
            g.dflash_draft = False
            g.mtp_draft = False
            g.ngram_match_min = 0
            g.hybrid_draft_tokens = 0
            g.prev_ids = 0
            g.record_draft_stats = False
            g.sample_pinned = None
            g.draft_sample_pinned = None
            g._stage_arena = lambda rows, width, with_positions: (None, (None, None, None))
            g._upload_arena = lambda arena, rows, width, with_positions, params: None
            g._staging = lambda name, rows, width = None, dtype = torch.int32: torch.empty(rows, width, dtype = dtype)
            sync_done = [False]
            def _tracked_sync(dev):
                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)
                sync_done[0] = True
            g._sync_verify_pass = _tracked_sync
            monkeypatch.setattr(gen_mod.ext, "generator_stage_decode", lambda *args: None)

            flt = (
                filter_factory(tok)
                if filter_factory is not None
                else _make_filter(tok, eos_after_completed = eos_after_completed, trigger_token = trigger_token)
            )
            for t in (pre_feed or []):
                flt.feed(t)
            get_mask_calls = [0]
            orig_get_mask = flt.get_next_logit_mask
            def counted_get_mask():
                get_mask_calls[0] += 1
                return orig_get_mask()
            flt.get_next_logit_mask = counted_get_mask
            spec_mask_calls = [0]
            if hasattr(flt, "speculative_logit_masks"):
                orig_spec_mask = flt.speculative_logit_masks
                def counted_spec_mask(draft_ids):
                    spec_mask_calls[0] += 1
                    return orig_spec_mask(draft_ids)
                flt.speculative_logit_masks = counted_spec_mask

            sampler = sampler_factory() if sampler_factory is not None else ArgmaxSampler()
            prompt = torch.tensor([[tok.bos_token_id]], dtype = torch.long)
            job = Job(
                input_ids = prompt,
                max_new_tokens = 32,
                min_new_tokens = min_new_tokens,
                sampler = sampler,
                seed = seed,
                filters = [flt],
                banned_strings = banned_strings,
                stop_conditions = [tok.eos_token_id],
            )
            job.generator = g
            job.logits_device = device
            job.serial_number = 1
            job.max_rq_tokens = 1000
            job.rq_margin = 0
            job.held_tokens = SeqTensor((1, 0), dtype = torch.long, seq_dim = -1)
            job.deallocate_pages = lambda: None
            job.time_enqueue = 0.0
            job.time_first_prefill = 0.0
            job.time_first_token = 0.0
            if initial_new_tokens is not None:
                job.new_tokens = initial_new_tokens
                if initial_new_tokens < 0:
                    job.prefix_token = torch.tensor([tok.id("a")], dtype = torch.long)
            flt.attach(job)

            # Minimal allocated page for cache rewind/advance inside iterate_gen
            page = SimpleNamespace(
                ref_count = 1,
                kv_position = 1,
                can_revert = False,
                sequence = torch.zeros((1, 256), dtype = torch.long),
                phash = b"",
                prev_hash = b"",
            )
            seq = job.sequences[0]
            seq.allocated_pages = [page]
            seq.block_index_tensor = torch.zeros((1,), dtype = torch.int32)
            seq.kv_position = 0  # prompt len == 1 => kv_position == len - 1 => is_prefill_done() True

            pass2_receive_logits = [0]
            orig_receive_logits = job.receive_logits
            def _tracked_receive_logits(*args, **kwargs):
                if sync_done[0]:
                    pass2_receive_logits[0] += 1
                return orig_receive_logits(*args, **kwargs)
            job.receive_logits = _tracked_receive_logits

            g.active_jobs = [job]
            results = []
            draft_t = torch.tensor([draft_list], dtype = torch.long)
            g.iterate_gen(results, draft_t)

            emitted = seq.sequence_ids.torch()[0].tolist()
            return {
                "ids": emitted,
                "accepted": job.accepted_draft_tokens,
                "rejected": job.rejected_draft_tokens,
                "finished": job.is_finished,
                "rng_next": job.rng.randint(0, (1 << 32) - 1),
                "filter_active": flt.is_active,
                "filter_completed": flt.is_completed(),
                "get_mask_calls": get_mask_calls[0],
                "spec_mask_calls": spec_mask_calls[0],
                "pass2_receive_logits": pass2_receive_logits[0],
                "results_eos": [r.get("eos_reason") for r in results if r.get("eos")],
                "sampler": sampler,
            }
        finally:
            gen_mod._NO_BATCH_READBACK = old
            pool.shutdown(wait = True)

    batched = run_once(False)
    serial = run_once(True)
    return batched, serial


def test_speculative_llg_full_accept_skips_serial_masks(monkeypatch, device):
    tok = _MiniTokenizer()
    # Position i=0..3 predicts '{', '"', 'a', '"'; draft[0..2] predicts '{', '"', 'a' -> all 3 drafts accepted
    draft = tok.encode_pieces('{"a')
    pref = tok.encode_pieces('{"a"')
    batched, serial = _run_iterate_gen_pair(monkeypatch, device, tok, draft, pref)

    assert batched["ids"] == serial["ids"]
    assert batched["accepted"] == serial["accepted"] == 3
    assert batched["rejected"] == serial["rejected"] == 0
    assert batched["rng_next"] == serial["rng_next"]
    assert batched["get_mask_calls"] == 0  # all 4 masks came from speculative_logit_masks
    assert serial["get_mask_calls"] == 4


def test_speculative_llg_mid_window_mismatch_preserves_rng(monkeypatch, device):
    tok = _MiniTokenizer()
    # Pre-feed '{"a":'; draft matches pos 0 ('1'), mismatches pos 1 ('}' vs target '2')
    pre = tok.encode_pieces('{"a":')
    draft = tok.encode_pieces('1}2')
    pref = tok.encode_pieces('1222')
    batched, serial = _run_iterate_gen_pair(
        monkeypatch, device, tok, draft, pref,
        pre_feed = pre,
        sampler_factory = lambda: CategoricalSampler(temperature = 0.8),
        seed = 42,
    )

    assert batched["ids"] == serial["ids"]
    assert batched["accepted"] == serial["accepted"]
    assert batched["rejected"] == serial["rejected"]
    assert batched["rng_next"] == serial["rng_next"]
    assert batched["get_mask_calls"] == 0


def test_speculative_llg_illegal_draft_stops_cleanly(monkeypatch, device):
    tok = _MiniTokenizer()
    # Draft matches pos 0 ('{'), then proposes illegal 'x' at pos 1; target prefers legal '"' at pos 1
    draft = tok.encode_pieces('{x"')
    pref = tok.encode_pieces('{"a"')
    batched, serial = _run_iterate_gen_pair(monkeypatch, device, tok, draft, pref)

    assert batched["ids"] == serial["ids"]
    assert batched["accepted"] == serial["accepted"] == 1
    assert batched["rejected"] == serial["rejected"] == 2
    assert batched["rng_next"] == serial["rng_next"]


@pytest.mark.parametrize("eos_after_completed", [True, False])
def test_speculative_llg_completion_mid_window(monkeypatch, device, eos_after_completed):
    tok = _MiniTokenizer()
    # Pre-feed '{"a":'; draft completes with '1', '}', then extra 'x'.
    # When eos_after_completed=False, the filter deactivates after '}' and remaining positions sample
    # unconstrained ('x', 'x') — both paths must agree bit-for-bit.
    pre = tok.encode_pieces('{"a":')
    draft = tok.encode_pieces('1}x')
    pref = tok.encode_pieces('1}xx')
    batched, serial = _run_iterate_gen_pair(
        monkeypatch, device, tok, draft, pref,
        pre_feed = pre,
        eos_after_completed = eos_after_completed,
    )

    assert batched["ids"] == serial["ids"]
    assert batched["accepted"] == serial["accepted"]
    assert batched["rejected"] == serial["rejected"]
    assert batched["finished"] == serial["finished"] == eos_after_completed
    assert batched["filter_active"] == serial["filter_active"] is False
    assert batched["results_eos"] == serial["results_eos"]
    assert batched["rng_next"] == serial["rng_next"]
    if not eos_after_completed:
        # Positions 2 and 3 sampled unconstrained 'x' after grammar deactivated at pos 1 ('}')
        assert batched["accepted"] == 3
        assert batched["ids"][-2:] == tok.encode_pieces("xx")


def test_speculative_llg_ineligible_fallbacks_match_serial(monkeypatch, device):
    tok = _MiniTokenizer()
    draft = tok.encode_pieces('{"a')
    pref = tok.encode_pieces('{"a"')

    for extra in ({"min_new_tokens": 2}, {"banned_strings": ["zzz"]}):
        batched, serial = _run_iterate_gen_pair(monkeypatch, device, tok, draft, pref, **extra)
        assert batched["ids"] == serial["ids"]
        assert batched["accepted"] == serial["accepted"] == 3
        assert batched["get_mask_calls"] == serial["get_mask_calls"] == 4


def test_speculative_llg_excludes_stateful_adaptive_p(monkeypatch, device):
    tok = _MiniTokenizer()
    # AdaptivePSampler mutates weighted_sum/total_weight on every forward() call, so it must NOT
    # be pre-sampled across unverified draft positions (must match serial EMA state on mismatch).
    pre = tok.encode_pieces('{"a":')
    draft = tok.encode_pieces('1}2')
    pref = tok.encode_pieces('2222')
    batched, serial = _run_iterate_gen_pair(
        monkeypatch, device, tok, draft, pref,
        pre_feed = pre,
        sampler_factory = lambda: AdaptivePSampler(target = 0.5, decay = 0.9),
        seed = 7,
    )

    assert batched["ids"] == serial["ids"]
    assert batched["accepted"] == serial["accepted"]
    assert batched["get_mask_calls"] == serial["get_mask_calls"]
    b_step = batched["sampler"].steps[-1]
    s_step = serial["sampler"].steps[-1]
    assert torch.allclose(torch.as_tensor(b_step.weighted_sum), torch.as_tensor(s_step.weighted_sum))
    assert b_step.total_weight == pytest.approx(s_step.total_weight)

    # Custom SS_Base subclass and CustomSampler subclasses overriding forward() must default to stateful
    from exllamav3.generator.sampler.custom import SS_Base, CustomSampler
    class _CustomStatefulStep(SS_Base):
        def run(self, state): pass
    assert CustomSampler([_CustomStatefulStep()]).is_stateful is True
    class _StatefulArgmax(ArgmaxSampler):
        def forward(self, *args, **kwargs):
            return super().forward(*args, **kwargs)
    assert _StatefulArgmax().is_stateful is True
    assert ArgmaxSampler().is_stateful is False


def test_speculative_llg_drains_worker_on_forward_and_sync_filter_errors(monkeypatch, device):
    import threading
    tok = _MiniTokenizer()

    # 1. Error during model.forward() while worker actively advances a legal draft prefix '{"a'
    flt = _make_filter(tok, eos_after_completed = True)
    before = flt.get_next_logit_mask().clone()
    worker_done = threading.Event()
    orig_spec = flt.speculative_logit_masks
    def tracked_spec(draft_ids):
        try:
            res = orig_spec(draft_ids)
            assert res.shape[0] == 4  # actually advanced across '{"a'
            return res
        finally:
            worker_done.set()
    flt.speculative_logit_masks = tracked_spec

    pool = ThreadPoolExecutor(max_workers = 2)
    try:
        g = Generator.__new__(Generator)
        g.tokenizer = tok
        g.padded_vocab_size = 32
        g.filter_pool = pool
        def boom(input_ids, params):
            raise RuntimeError("forward boom")
        g.model = SimpleNamespace(
            caps = (),
            output_device = device,
            config = SimpleNamespace(infer_params = None),
            forward = boom,
        )
        g.draft_model = g.cache = None
        g.target_recurrent = False
        g.prev_ids = 0
        g._stage_arena = lambda rows, width, with_positions: (None, (None, None, None))
        g._upload_arena = lambda arena, rows, width, with_positions, params: None
        g._staging = lambda name, rows, width = None, dtype = torch.int32: torch.empty(rows, width, dtype = dtype)
        monkeypatch.setattr(gen_mod.ext, "generator_stage_decode", lambda *args: None)

        job = Job(
            input_ids = torch.tensor([[tok.bos_token_id]], dtype = torch.long),
            max_new_tokens = 8,
            sampler = ArgmaxSampler(),
            filters = [flt],
        )
        job.generator = g
        job.logits_device = device
        job.time_first_token = 0.0
        flt.attach(job)
        page = SimpleNamespace(ref_count = 1, kv_position = 1, can_revert = False,
                               sequence = torch.zeros((1, 256), dtype = torch.long))
        job.sequences[0].allocated_pages = [page]
        job.sequences[0].block_index_tensor = torch.zeros((1,), dtype = torch.int32)
        job.sequences[0].kv_position = 0
        g.active_jobs = [job]

        with pytest.raises(RuntimeError, match = "forward boom"):
            g.iterate_gen([], torch.tensor([tok.encode_pieces('{"a')], dtype = torch.long))

        assert worker_done.is_set()
        assert torch.equal(flt.get_next_logit_mask(), before)

        # 2. Error in job B's synchronous filter after model.forward() must still drain job A's worker
        class _BoomSyncFilter(Filter):
            def __init__(self, tokenizer):
                super().__init__(tokenizer, None, None, False)
            def reset(self): pass
            def accept_token(self, token): pass
            def is_completed(self): return False
            def use_background_worker(self): return False
            def get_next_logit_mask(self):
                raise RuntimeError("sync filter boom")

        worker_done.clear()
        g.model.forward = lambda input_ids, params: torch.zeros((2, 4, 32), dtype = torch.float16, device = device)
        job_b = Job(
            input_ids = torch.tensor([[tok.bos_token_id]], dtype = torch.long),
            max_new_tokens = 8,
            sampler = ArgmaxSampler(),
            filters = [_BoomSyncFilter(tok)],
        )
        job_b.generator = g
        job_b.logits_device = device
        job_b.time_first_token = 0.0
        job_b.filters[0].attach(job_b)
        page_b = SimpleNamespace(ref_count = 1, kv_position = 1, can_revert = False,
                                 sequence = torch.zeros((1, 256), dtype = torch.long))
        job_b.sequences[0].allocated_pages = [page_b]
        job_b.sequences[0].block_index_tensor = torch.zeros((1,), dtype = torch.int32)
        job_b.sequences[0].kv_position = 0
        g.active_jobs = [job, job_b]

        draft2 = torch.tensor([tok.encode_pieces('{"a'), tok.encode_pieces('{"a')], dtype = torch.long)
        with pytest.raises(RuntimeError, match = "sync filter boom"):
            g.iterate_gen([], draft2)

        assert worker_done.is_set()
        assert job.filter_futures == [] and job.logit_masks == []
        assert job_b.filter_futures == [] and job_b.logit_masks == []
        assert torch.equal(flt.get_next_logit_mask(), before)
    finally:
        pool.shutdown(wait = True)


def test_speculative_llg_active_with_trigger_token(monkeypatch, device):
    """Once a triggered LLGuidanceFilter (e.g. post-</think>) is active, speculative pre-masking runs."""
    tok = _MiniTokenizer()
    trig = tok.id("x")

    # 1. Active triggered filter: full draft accept uses speculative_logit_masks and skips serial masks
    draft = tok.encode_pieces('{"a')
    pref = tok.encode_pieces('{"a"')
    batched, serial = _run_iterate_gen_pair(
        monkeypatch, device, tok, draft, pref,
        trigger_token = trig,
        pre_feed = [trig],
    )
    for k in ("ids", "accepted", "rejected", "finished", "rng_next", "filter_active", "filter_completed", "results_eos"):
        assert batched[k] == serial[k]
    assert batched["spec_mask_calls"] == 1
    assert batched["get_mask_calls"] == 0
    assert batched["pass2_receive_logits"] == 0

    # 2. Grammar completes (eos_after_completed=False) and a later draft token re-triggers in the same window
    draft2 = tok.encode_pieces("}x{")
    pref2 = tok.encode_pieces("}x{\"")
    batched2, serial2 = _run_iterate_gen_pair(
        monkeypatch, device, tok, draft2, pref2,
        eos_after_completed = False,
        trigger_token = trig,
        pre_feed = [trig] + tok.encode_pieces('{"a":1'),
    )
    for k in ("ids", "accepted", "rejected", "finished", "rng_next", "filter_active", "filter_completed", "results_eos"):
        assert batched2[k] == serial2[k]
    assert batched2["spec_mask_calls"] == 1
    assert batched2["filter_active"] is True


def test_dormant_triggered_filter_batch_staging(monkeypatch, device):
    """Dormant triggered filters batch-stage while no draft token equals trigger_token, and stop at trigger_token."""
    tok = _MiniTokenizer()
    trig = tok.id("x")

    # 1. Draft has no trigger_token -> all W positions staged in Pass 1 (0 Pass-2 receive_logits calls)
    draft = tok.encode_pieces("abc")
    pref = tok.encode_pieces("abc1")
    batched, serial = _run_iterate_gen_pair(
        monkeypatch, device, tok, draft, pref,
        trigger_token = trig,
        sampler_factory = lambda: CategoricalSampler(temperature = 0.8),
        seed = 77,
    )
    for k in ("ids", "accepted", "rejected", "finished", "rng_next", "filter_active", "filter_completed", "results_eos"):
        assert batched[k] == serial[k]
    assert batched["pass2_receive_logits"] == 0
    assert batched["filter_active"] is False

    # 2. Draft has no trigger_token, but target unexpectedly emits trigger_token at pos 0 -> rejects cleanly
    batched_u, serial_u = _run_iterate_gen_pair(
        monkeypatch, device, tok, tok.encode_pieces("abc"), tok.encode_pieces("xbc1"),
        trigger_token = trig,
    )
    for k in ("ids", "accepted", "rejected", "finished", "rng_next", "filter_active", "filter_completed", "results_eos"):
        assert batched_u[k] == serial_u[k]
    assert batched_u["filter_active"] is True
    assert batched_u["pass2_receive_logits"] == 0

    # 3. Draft contains trigger_token at draft[1], and post-trigger logits prefer illegal 'b':
    #    Pass 1 must stop at stage_n=2 (pos 0..1), and Pass 2 must sample pos 2..3 serially under constraint.
    draft_t = tok.encode_pieces("ax{")
    pref_t = tok.encode_pieces("axbb")
    batched_t, serial_t = _run_iterate_gen_pair(
        monkeypatch, device, tok, draft_t, pref_t,
        trigger_token = trig,
    )
    for k in ("ids", "accepted", "rejected", "finished", "rng_next", "filter_active", "filter_completed", "results_eos"):
        assert batched_t[k] == serial_t[k]
    assert batched_t["filter_active"] is True
    assert batched_t["get_mask_calls"] == 2
    assert batched_t["pass2_receive_logits"] == 2
    assert batched_t["ids"][-2:] == tok.encode_pieces('{"')


def test_custom_llg_subclasses_and_negative_min_new_tokens_fall_back(monkeypatch, device):
    """Subclasses overriding feed() or get_next_logit_mask(), and token-healing negative new_tokens, stay serial."""
    tok = _MiniTokenizer()
    trig = tok.id("x")

    class _CustomFeedLLG(LLGuidanceFilter):
        def feed(self, token: int) -> bool:
            return super().feed(token)

    # Active subclass with overridden feed() skips speculative_logit_masks
    batched_a, serial_a = _run_iterate_gen_pair(
        monkeypatch, device, tok, tok.encode_pieces('{"a'), tok.encode_pieces('{"a"'),
        pre_feed = [trig],
        filter_factory = lambda t: _CustomFeedLLG(t, trigger_token = trig, json_schema = SCHEMA, eos_after_completed = True),
    )
    for k in ("ids", "accepted", "rejected", "finished", "rng_next", "filter_active", "filter_completed", "results_eos"):
        assert batched_a[k] == serial_a[k]
    assert batched_a["spec_mask_calls"] == 0

    # Active subclass overriding get_next_logit_mask() to ban a grammar-legal token ('1') must not be bypassed
    ban_id = tok.id("1")
    class _ExtraMaskLLG(LLGuidanceFilter):
        def get_next_logit_mask(self):
            bm = super().get_next_logit_mask().clone()
            bm[0, ban_id >> 5] &= ~(1 << (ban_id & 31))
            return bm

    batched_m, serial_m = _run_iterate_gen_pair(
        monkeypatch, device, tok, tok.encode_pieces("1}"), tok.encode_pieces("1}a"),
        trigger_token = trig,
        pre_feed = [trig] + tok.encode_pieces('{"a":'),
        filter_factory = lambda t: _ExtraMaskLLG(t, trigger_token = trig, json_schema = SCHEMA, eos_after_completed = True),
    )
    for k in ("ids", "accepted", "rejected", "finished", "rng_next", "filter_active", "filter_completed", "results_eos"):
        assert batched_m[k] == serial_m[k]
    assert batched_m["spec_mask_calls"] == 0
    assert ban_id not in batched_m["ids"]

    # Dormant subclass with overridden feed() stages only pos 0
    batched_d, serial_d = _run_iterate_gen_pair(
        monkeypatch, device, tok, tok.encode_pieces("abc"), tok.encode_pieces("abc1"),
        filter_factory = lambda t: _CustomFeedLLG(t, trigger_token = trig, json_schema = SCHEMA, eos_after_completed = True),
    )
    for k in ("ids", "accepted", "rejected", "finished", "rng_next", "filter_active", "filter_completed", "results_eos"):
        assert batched_d[k] == serial_d[k]
    assert batched_d["pass2_receive_logits"] == 3

    # Token healing: new_tokens == min_new_tokens == -1 must not batch-stage any position
    batched_h, serial_h = _run_iterate_gen_pair(
        monkeypatch, device, tok, tok.encode_pieces("abc"), tok.encode_pieces("abc1"),
        trigger_token = trig,
        min_new_tokens = -1,
        initial_new_tokens = -1,
    )
    for k in ("ids", "accepted", "rejected", "finished", "rng_next", "filter_active", "filter_completed", "results_eos"):
        assert batched_h[k] == serial_h[k]
    assert batched_h["pass2_receive_logits"] == 4


def test_llg_forced_prefix_and_completion_isolate_matcher_state():
    """forced_nonterminal_prefix probes a fresh base matcher (ignoring stale state on a reused filter
    and honoring consume_prefix); forced_completion never mutates the live matcher unless it finishes."""
    tok = _MiniTokenizer()
    rx = r'\{"a":[01]\}'
    flt = LLGuidanceFilter(tok, regex = rx, eos_after_completed = True)
    flt.is_active = True
    fresh_prefix = flt.forced_nonterminal_prefix(16)
    assert fresh_prefix == tok.encode_pieces('{"a":')

    # Advance partially as if a prior job hit max_new_tokens mid-JSON, then reuse filter without reset()
    for t in tok.encode_pieces('{"a":1'):
        flt.accept_token(t)
    assert flt.forced_nonterminal_prefix(16) == fresh_prefix
    # Live matcher is still at '{"a":1', so forced_completion finishes with '}'
    assert flt.forced_completion(16) == tok.encode_pieces("}")
    assert flt.is_completed()

    # Incomplete forced_completion probe must leave live matcher untouched
    flt.reset()
    flt.is_active = True
    before_mask = flt.get_next_logit_mask().clone()
    assert flt.forced_completion(16) == []
    assert not flt.is_completed()
    assert torch.equal(flt.get_next_logit_mask(), before_mask)

    # consume_prefix is respected when probing fresh prefix
    flt_pref = LLGuidanceFilter(tok, regex = rx, prefix_str = '{"', consume_prefix = True)
    assert flt_pref.forced_nonterminal_prefix(16) == tok.encode_pieces('a":')
