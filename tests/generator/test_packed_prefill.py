"""
Variable-length packed prefill scheduling, recurrent state advancement, and mixed mRoPE/MTP packing.

Runs on CPU without a GPU or full model.
"""

from types import SimpleNamespace
import pytest
import torch

from exllamav3.cache.recurrent_util import advance_recurrent_states
from exllamav3.constants import PAGE_SIZE
from exllamav3.generator.generator import Generator

pytestmark = pytest.mark.nogpu


class StubSeqIds:
    def __init__(self, tokens: list[int]):
        self._t = torch.tensor([tokens], dtype = torch.long)

    def __len__(self):
        return self._t.shape[1]

    def torch_slice(self, start: int, end: int):
        return self._t[:, start:end]


class StubRecurrentState:
    def __init__(self, slot: int, position: int = 0):
        self.slot = slot
        self.position = position
        self.last_history = 99
        self.spec_row = 1
        self.spec_shape = (1, 1, 1)
        self.post_advances = 0

    def post_advance(self):
        self.post_advances += 1


def make_plan_job(
    start: int,
    end: int,
    pages: list[int],
    *,
    rec_last: bool = False,
    mrope: bool = False,
    recurrent: bool = True,
    carry_hidden: torch.Tensor | None = None,
):
    alloc_pages = [SimpleNamespace(page_index = p) for p in pages]
    seq = SimpleNamespace(
        sequence_ids = StubSeqIds(list(range(100, 100 + end + 2))),
        allocated_pages = alloc_pages,
        block_index_tensor = torch.tensor([pages], dtype = torch.int32),
        kv_position = start,
        mtp_carry_hidden = carry_hidden,
    )
    rs = SimpleNamespace(target = StubRecurrentState(slot = pages[0], position = start), draft = None) if recurrent else None
    alt_rope = (
        torch.arange(end + 2, dtype = torch.float32)[:, None] * torch.tensor([[0.1, 0.2, 0.3, 0.4]])
    ).unsqueeze(0) if mrope else None
    finished = []
    job = SimpleNamespace(
        sequences = [seq],
        recurrent_state = rs,
        alt_rope_freqs = alt_rope,
        embeddings = [],
        time_first_prefill = None,
        mtp_last_hidden = None,
        mtp_last_aux = None,
        plan_prefill_chunk = lambda chunk_size: (start, end, rec_last),
        finish_prefill_chunk = lambda s, e, rl, results: finished.append((s, e, rl)),
        is_prefill_done = lambda: False,
        prefill = lambda results, chunk_size = None: finished.append(("solo", start, end)),
    )
    job._finished = finished
    return job


def test_advance_recurrent_states_packed_advances_each_state_by_own_segment_length():
    states = [StubRecurrentState(0, position = 256), StubRecurrentState(1, position = 0), StubRecurrentState(2, position = 512)]
    packed = (0, 180, 180 + 620, 180 + 620 + 75)
    ids = torch.zeros((1, packed[-1]), dtype = torch.long)
    advance_recurrent_states(ids, {"recurrent_states": states, "packed_prefill": packed}, model = None)

    assert [s.position for s in states] == [256 + 180, 620, 512 + 75]
    assert all(s.last_history == 0 and s.spec_row is None and s.post_advances == 1 for s in states)


def test_packed_prefill_batches_heterogeneous_lengths_and_respects_page_disjointness():
    g = Generator.__new__(Generator)
    g.max_batch_size = 8
    g._packed_prefill_ok = True
    g._can_mix_mrope = True
    g.active_jobs = []

    # Job A (300 tok, pages 0,1), Job B (500 tok, shares page 1 -> must be skipped!),
    # Job C (450 tok, pages 2,3, mRoPE), Job D (200 tok, page 4).
    ja = make_plan_job(0, 300, [0, 1], mrope = False)
    jb = make_plan_job(0, 500, [1, 5], mrope = False)
    jc = make_plan_job(0, 450, [2, 3], mrope = True)
    jd = make_plan_job(0, 200, [4], mrope = False)
    g.active_jobs = [ja, jb, jc, jd]

    packed_calls = []
    rect_calls = []
    g._run_packed_prefill_batch = lambda items, results: packed_calls.append([(j, s, e) for j, s, e, _ in items])
    g._run_prefill_batch = lambda items, results: rect_calls.append([(j, s, e) for j, s, e, _ in items])

    g._iterate_prefill_batches([ja, jb, jc, jd], [], chunk_size = None, budget = 1024, one_batch = True)

    assert rect_calls == []
    assert len(packed_calls) == 1
    # A (300) + C (450) + D (200) = 950 <= 1024; B skipped due to overlapping physical page 1.
    assert packed_calls[0] == [(ja, 0, 300), (jc, 0, 450), (jd, 0, 200)]


def test_equal_length_same_mrope_uses_rectangular_batch_even_when_packed_enabled():
    g = Generator.__new__(Generator)
    g.max_batch_size = 8
    g._packed_prefill_ok = True
    g._can_mix_mrope = True

    ja = make_plan_job(0, 512, [0, 1], mrope = False)
    jb = make_plan_job(0, 512, [2, 3], mrope = False)
    g.active_jobs = [ja, jb]

    packed_calls = []
    rect_calls = []
    g._run_packed_prefill_batch = lambda items, results: packed_calls.append(items)
    g._run_prefill_batch = lambda items, results: rect_calls.append([(j, s, e) for j, s, e, _ in items])

    g._iterate_prefill_batches([ja, jb], [], chunk_size = None, budget = 2048, one_batch = True)

    assert packed_calls == []
    assert rect_calls == [[(ja, 0, 512), (jb, 0, 512)]]


def test_run_packed_prefill_batch_builds_mixed_mrope_freqs_and_per_segment_mtp_shift():
    inv_freq_1d = torch.tensor([0.1, 0.2, 0.3, 0.4], dtype = torch.float32)
    ja = make_plan_job(2, 5, [0], mrope = True, carry_hidden = torch.full((1, 1, 2), 9.0))
    jb = make_plan_job(1, 3, [1], mrope = False, carry_hidden = None)

    recorded = {}

    class StubModel:
        g_rope = SimpleNamespace(inv_freq = inv_freq_1d)
        loaded_tp = False

        def forward(self, input_ids, params):
            recorded["target_ids"] = input_ids.clone()
            recorded["target_params"] = dict(params)
            # Distinctive per-token hidden values: token index + 1
            total = input_ids.shape[1]
            h = torch.arange(1, total + 1, dtype = torch.float32).view(1, total, 1).expand(1, total, 2).clone()
            params["export_states"] = [h]

    class StubDraft:
        caps = {}
        draft_verifier_params = {"export_state_norm_keys": {"mixer"}}

        def prefill(self, input_ids, params):
            recorded["draft_ids"] = input_ids.clone()
            recorded["draft_params"] = dict(params)

    g = Generator.__new__(Generator)
    g.model = StubModel()
    g.draft_model = StubDraft()
    g.cache = "kv_cache"
    g.draft_cache = "draft_kv_cache"
    g.mtp_draft = True
    g.prev_ids = 0
    g._packed_prefill_ok = True
    g._can_mix_mrope = True

    g._run_packed_prefill_batch([(ja, 2, 5, False), (jb, 1, 3, True)], [])

    tp = recorded["target_params"]
    assert tp["packed_prefill"] == (0, 3, 5)
    assert tp["position_ids"].tolist() == [[0, 1, 2, 3, 4]]
    assert tp["inv_freq"].shape == (1, 5, 4)
    # Segment A (2..5) came from alt_rope_freqs; segment B (1..3) computed from g_rope.inv_freq.
    assert torch.allclose(tp["inv_freq"][0, 3:5], torch.tensor([[1.0], [2.0]]) * inv_freq_1d[None, :])

    # MTP draft receives exact per-segment carry shift (never leaking segment A's tail into segment B!).
    dp = recorded["draft_params"]
    assert dp["packed_prefill"] == (0, 3, 5)
    assert dp["position_ids"].tolist() == [[2, 3, 4, 1, 2]]
    # Segment A hidden was [1,2,3] with carry 9 -> shifted [9,1,2]; segment B was [4,5] with carry 0 -> shifted [0,4].
    assert dp["target_hidden"][0, :, 0].tolist() == [9.0, 1.0, 2.0, 0.0, 4.0]
    assert ja.mtp_last_hidden[0, 0, 0].item() == 3.0
    assert jb.mtp_last_hidden[0, 0, 0].item() == 5.0
    assert ja._finished == [(2, 5, False)]
    assert jb._finished == [(1, 3, True)]


def test_packed_prefill_disables_write_page_revert_before_draft_failure():
    p_prefix = SimpleNamespace(page_index = 0, can_revert = True)
    p_write = SimpleNamespace(page_index = 1, can_revert = True)
    p_other = SimpleNamespace(page_index = 2, can_revert = True)

    ja = make_plan_job(PAGE_SIZE, PAGE_SIZE + 64, [0, 1], mrope = False)
    ja.sequences[0].allocated_pages = [p_prefix, p_write]
    jb = make_plan_job(0, 64, [2], mrope = False)
    jb.sequences[0].allocated_pages = [p_other]

    class StubModel:
        loaded_tp = False

        def forward(self, input_ids, params):
            params["export_states"] = [torch.zeros((1, input_ids.shape[1], 2), dtype = torch.float32)]

    class FailingDraft:
        caps = {}
        draft_verifier_params = {"export_state_norm_keys": {"mixer"}}

        def prefill(self, input_ids, params):
            raise RuntimeError("draft prefill boom")

    g = Generator.__new__(Generator)
    g.model = StubModel()
    g.draft_model = FailingDraft()
    g.cache = "kv"
    g.draft_cache = "dkv"
    g.mtp_draft = True
    g.prev_ids = 0
    g._packed_prefill_ok = True
    g._can_mix_mrope = False

    with pytest.raises(RuntimeError, match = "draft prefill boom"):
        g._run_packed_prefill_batch([(ja, PAGE_SIZE, PAGE_SIZE + 64, False), (jb, 0, 64, False)], [])

    # Read-only prefix page keeps can_revert=True; overwritten pages must have can_revert=False.
    assert p_prefix.can_revert is True
    assert p_write.can_revert is False
    assert p_other.can_revert is False


def test_admission_rejects_mismatched_layer_rope_and_sink_proj():
    from exllamav3.modules import Attention

    attn_ok = Attention.__new__(Attention)
    attn_ok.modules = []
    attn_ok.k_conv = attn_ok.v_conv = attn_ok.rel_bias = attn_ok.sink_proj = None
    attn_ok.rope = SimpleNamespace(inv_freq = torch.tensor([1.0, 0.5]))

    attn_diff = Attention.__new__(Attention)
    attn_diff.modules = []
    attn_diff.k_conv = attn_diff.v_conv = attn_diff.rel_bias = attn_diff.sink_proj = None
    attn_diff.rope = SimpleNamespace(inv_freq = torch.tensor([1.0, 0.25]))

    attn_sink = Attention.__new__(Attention)
    attn_sink.modules = []
    attn_sink.k_conv = attn_sink.v_conv = attn_sink.rel_bias = None
    attn_sink.sink_proj = object()
    attn_sink.rope = SimpleNamespace(inv_freq = torch.tensor([1.0, 0.5]))

    g = Generator.__new__(Generator)
    g.draft_model = None
    g.model = SimpleNamespace(
        loaded_tp = False,
        g_rope = SimpleNamespace(inv_freq = torch.tensor([1.0, 0.5])),
        modules = [attn_ok, attn_diff],
    )
    g._packed_prefill_ok = g._check_packed_prefill_support()
    assert g._packed_prefill_ok is True
    # Layer 1 uses a different inv_freq than g_rope -> mixed mRoPE must be rejected.
    assert g._check_mix_mrope_support() is False

    g.model.modules = [attn_ok, attn_sink]
    assert g._check_packed_prefill_support() is False

    class Gemma4Dummy:
        loaded_tp = False
        modules = [attn_ok]

    g.model = Gemma4Dummy()
    assert g._check_packed_prefill_support() is False


def test_admission_recursively_inspects_parallel_decoder_blocks():
    from exllamav3.modules import Attention, ParallelDecoderBlock

    def _make_attn(inv, *, sink_proj = None):
        a = Attention.__new__(Attention)
        a.modules = []
        a.k_conv = a.v_conv = a.rel_bias = None
        a.sink_proj = sink_proj
        a.rope = SimpleNamespace(inv_freq = torch.tensor(inv))
        return a

    def _make_pdb(attn):
        blk = ParallelDecoderBlock.__new__(ParallelDecoderBlock)
        blk.attn = attn
        blk.modules = [attn]
        return blk

    class IterableModel:
        loaded_tp = False
        g_rope = SimpleNamespace(inv_freq = torch.tensor([1.0, 0.5]))

        def __init__(self, blocks):
            self.modules = blocks

        def __iter__(self):
            for m in self.modules:
                yield from m

    g = Generator.__new__(Generator)
    g.draft_model = None

    g.model = IterableModel([_make_pdb(_make_attn([1.0, 0.5])), _make_pdb(_make_attn([1.0, 0.25]))])
    g._packed_prefill_ok = g._check_packed_prefill_support()
    assert g._packed_prefill_ok is True
    assert g._check_mix_mrope_support() is False

    g.model = IterableModel([_make_pdb(_make_attn([1.0, 0.5])), _make_pdb(_make_attn([1.0, 0.5], sink_proj = object()))])
    assert g._check_packed_prefill_support() is False


def test_embedding_deepstack_layer_mismatch_and_pass2_overlap_rejected():
    emb_ds2 = SimpleNamespace(first_index = 1000, mm_length = 10, deepstack_embeddings = [1, 2])
    emb_ds3 = SimpleNamespace(first_index = 2000, mm_length = 10, deepstack_embeddings = [1, 2, 3])
    emb_overlap_a = SimpleNamespace(first_index = 1000, mm_length = 10, deepstack_embeddings = None)
    emb_overlap_b = SimpleNamespace(first_index = 1005, mm_length = 10, deepstack_embeddings = None)

    # Case 1: DeepStack layer-count mismatch (2 vs 3) must not pack together.
    g = Generator.__new__(Generator)
    g.max_batch_size = 8
    g._packed_prefill_ok = True
    g._can_mix_mrope = True

    ja = make_plan_job(0, 300, [0, 1], mrope = True)
    jb = make_plan_job(0, 400, [2, 3], mrope = True)
    ja.embeddings = [emb_ds2]
    jb.embeddings = [emb_ds3]
    g.active_jobs = [ja, jb]

    packed_calls, rect_calls = [], []
    g._run_packed_prefill_batch = lambda items, results: packed_calls.append(items)
    g._run_prefill_batch = lambda items, results: rect_calls.append(items)

    g._iterate_prefill_batches([ja, jb], [], chunk_size = None, budget = 1024, one_batch = True)
    assert packed_calls == []
    assert rect_calls == []
    assert ja._finished == [("solo", 0, 300)]

    # Case 2: Pass 2 (equal-length jobs > budget // 2) must reject overlapping embedding ID ranges.
    jc = make_plan_job(0, PAGE_SIZE * 3, [0, 1, 2], mrope = False)
    jd = make_plan_job(0, PAGE_SIZE * 3, [3, 4, 5], mrope = False)
    jc.embeddings = [emb_overlap_a]
    jd.embeddings = [emb_overlap_b]
    g.active_jobs = [jc, jd]

    g._iterate_prefill_batches([jc, jd], [], chunk_size = None, budget = PAGE_SIZE * 4, one_batch = True)
    assert packed_calls == []
    assert rect_calls == []
    assert jc._finished == [("solo", 0, PAGE_SIZE * 3)]

    # Case 3: Lead job itself contains two distinct overlapping embeddings (A, B) while candidate shares A.
    je = make_plan_job(0, 300, [0, 1], mrope = False)
    jf = make_plan_job(0, 400, [2, 3], mrope = False)
    je.embeddings = [emb_overlap_a, emb_overlap_b]
    jf.embeddings = [emb_overlap_a]
    g.active_jobs = [je, jf]

    g._iterate_prefill_batches([je, jf], [], chunk_size = None, budget = 1024, one_batch = True)
    assert packed_calls == []
    assert rect_calls == []
    assert je._finished == [("solo", 0, 300)]


def test_mtp_refill_preserves_compact_rows_across_rewind_and_mixed_acceptance():
    calls = []
    g = Generator.__new__(Generator)
    jobs = [SimpleNamespace(mtp_last_hidden = None, mtp_last_aux = None) for _ in range(6)]
    g.active_jobs = jobs
    g.draft_cache = object()
    g.draft_model = SimpleNamespace(prefill = lambda ids, params: calls.append((ids, params)))
    ids = torch.arange(24).view(6, 4)
    blocks = torch.arange(12, dtype = torch.int32).view(6, 2)
    starts = torch.tensor([254, 6, 50, 90, 40, 12], dtype = torch.int32)
    hidden = torch.arange(72).view(6, 4, 3)

    # One pending job, a two-row job, a rewind, and a job with no accepted draft.
    groups = g._mtp_accepted_rows([0, 1, 1, 3, 4, 5, 6], [4, 2, 4, 1, 4], {id(jobs[3])}, [ids, hidden])
    g._mtp_refill(groups, ids, blocks, starts, hidden)
    assert sorted(tokens.shape[1] for tokens, _ in calls) == [1, 3]
    for tokens, params in calls:
        length = tokens.shape[1]
        rows = {3: [0, 5], 1: [1, 2]}[length]
        assert torch.equal(tokens, ids[rows, 1:length + 1])
        assert torch.equal(params["target_hidden"], hidden[rows, :length])
        assert torch.equal(params["block_table"], blocks[rows])
        assert torch.equal(params["cache_seqlens"], starts[rows] + 1)
    assert jobs[1].mtp_last_hidden is jobs[3].mtp_last_hidden is None
    assert torch.equal(jobs[2].mtp_last_hidden, hidden[1:3, 1:2])
    assert torch.equal(jobs[4].mtp_last_hidden, hidden[4:5, :1])
    assert torch.equal(jobs[5].mtp_last_aux[0], ids[5:6, 3:4])


def test_text_prefix_branches_isolate_pages_states_and_cache_salts():
    from exllamav3.generator.qwen4_prefix import reuse_prefix
    from exllamav3.modules.gated_delta_net import GDNLayerState
    from exllamav3.modules.ple import PLELayerState

    module = SimpleNamespace(fdim_qkv = 4, conv_kernel_size = 4, num_v_heads = 1, k_head_dim = 2,
                             v_head_dim = 2, conv_state_len = 4, hc_mult = 1, hidden_size = 2,
                             ple_embedding = SimpleNamespace(context_len = 3, eos_token_id = 0))
    gdn = GDNLayerState(module, 4, 2, 0)
    ple = PLELayerState(module, 4, 2, 0)
    gdn.alloc("cpu")
    ple.alloc("cpu")
    kv = torch.zeros(4, PAGE_SIZE)
    pooled = torch.zeros(4, PAGE_SIZE // 4)
    draft = torch.zeros_like(kv)
    cache = SimpleNamespace(get_all_tensors = lambda: [kv, pooled], pages_rewritten = lambda page: None,
                            get_all_recurrent_layers = lambda: {0: gdn, 1: ple})
    draft_cache = SimpleNamespace(get_all_tensors = lambda: [draft], pages_rewritten = lambda page: None)
    g = SimpleNamespace(cache = cache, draft_cache = draft_cache, pagetable = SimpleNamespace(qwen4_prefix = None),
                        model = SimpleNamespace(config = SimpleNamespace(indexer_compress_ratio = 4)))

    def branch(page):
        job = make_plan_job(0, 220, [page])
        seq = job.sequences[0]
        seq.allocated_pages[0].ref_count = 1
        seq.salt_hash = b"a"
        seq.sequence_ids._t[0, 175] = page
        job.cached_tokens = 0
        state = job.recurrent_state.target
        state.slot = 3 - page
        state.base_row = lambda: 2 * state.slot + 1
        job.finish_prefill_chunk = lambda s, e, rl, results: setattr(seq, "kv_position", e)
        return job, 0, 220, False

    def forward(items, results):
        (job, start, end, _), = items
        assert (start, end) == (0, 172)
        job.finish_prefill_chunk(start, end, False, results)
        job.sequences[0].mtp_carry_hidden = torch.ones(1, 1, 2)
        kv[0, :end] = 1
        pooled[0, :end // 4] = 2
        draft[0, :end] = 3
        gdn.recurrent_state[7] = 4
        gdn.conv_state[3, :, :4] = 5
        ple.conv_state[3, :, :4] = 6
        ple.id_state[3, :3] = 7

    g._run_prefill_batch = forward
    branches = [branch(i) for i in range(4)]
    assert [s for _, s, _, _ in reuse_prefix(g, branches, [])] == [172] * 4
    assert [j.cached_tokens for j, *_ in branches] == [0, 172, 172, 172]
    for j, *_ in branches:
        j.sequences[0].mtp_carry_hidden.zero_()
    for t in [kv, pooled, draft, gdn.recurrent_state, gdn.conv_state, ple.conv_state, ple.id_state]:
        t.zero_()

    next_batch = [branch(i) for i in range(4)]
    next_batch[0][0].sequences[0].salt_hash = b"b"
    next_batch[1][0].sequences[0].sequence_ids._t[0, 171] += 1
    next_batch[2][0].sequences[0].allocated_pages[0].ref_count = 2
    assert [s for _, s, _, _ in reuse_prefix(g, next_batch, [])] == [0, 0, 0, 172]
    hit = next_batch[3][0]
    assert hit.recurrent_state.target.position == 172 and hit.sequences[0].mtp_carry_hidden.eq(1).all()
    assert kv.sum() == 172 and pooled.sum() == 86 and draft.sum() == 516
    assert gdn.recurrent_state[1].eq(4).all() and gdn.recurrent_state[0].eq(0).all()
    assert gdn.conv_state[0, :, :4].eq(5).all() and ple.conv_state[0, :, :4].eq(6).all()
    assert ple.id_state[0].tolist() == [7, 7, 7, 0, 0]


def test_visual_prefix_shares_only_matching_pages_and_preserves_private_mtp_state():
    from exllamav3.modules.ple import PLELayerState

    module = SimpleNamespace(conv_state_len = 4, hc_mult = 1, hidden_size = 2,
                             ple_embedding = SimpleNamespace(context_len = 3, eos_token_id = 0))
    ple = PLELayerState(module, 8, 2, 0)
    ple.alloc("cpu")
    g = Generator.__new__(Generator)
    g._batch_mtp = True
    g.draft_recurrent = False
    g.cache = SimpleNamespace(get_all_recurrent_layers = lambda: {0: ple})
    image = object()
    shared = SimpleNamespace(page_index = 0)

    def make_branch(slot):
        job = make_plan_job(0, 2 * PAGE_SIZE + 10, [0, slot + 1, slot + 10], mrope = True)
        job.embeddings = [image]
        job.cached_pages = 0
        job.recurrent_state.target.slot = slot
        seq = job.sequences[0]
        seq.allocated_pages[0] = shared
        seq.mm_first_page = 0
        seq.salt_hash = b"a"
        seq.max_cached_pages = 2
        seq.sequence_ids._t[0, PAGE_SIZE] = slot
        return job

    jobs = [make_branch(i) for i in range(7)]
    jobs[2].sequences[0].salt_hash = b"b"
    jobs[3].alt_rope_freqs[0, 10, 0] += 1
    jobs[4].embeddings = [object()]
    jobs[5].sequences[0].sequence_ids._t[0, 20] += 1
    jobs[6].sequences[0].allocated_pages[0] = SimpleNamespace(page_index = 11)
    calls = []

    def forward(items, results):
        (lead, start, end, checkpoint), = items
        calls.append((lead is jobs[0], start, end, checkpoint))
        lead.sequences[0].mtp_carry_hidden = torch.ones(1, 1, 2)
        lead.time_first_prefill = 1
        ple.id_state[0, :3] = 7
        ple.conv_state[0, :, :ple.win] = 5

    g._run_prefill_batch = forward
    g._iterate_prefill_batches(jobs, [], chunk_size = None, budget = 1024, one_batch = True)
    assert calls == [(True, 0, PAGE_SIZE, True)]
    assert [j.cached_pages for j in jobs] == [0, 1, 0, 0, 0, 0, 0]
    assert jobs[1]._finished == [(0, PAGE_SIZE, False)]
    assert jobs[1].recurrent_state.target.position == PAGE_SIZE
    jobs[0].sequences[0].mtp_carry_hidden.zero_()
    ple.id_state[0].zero_()
    assert jobs[1].sequences[0].mtp_carry_hidden.eq(1).all()
    assert ple.id_state[1, :3].eq(7).all() and ple.conv_state[1, :, :ple.win].eq(5).all()


@pytest.mark.parametrize("text_first", [True, False])
def test_visual_peers_stay_together_and_yield_between_chunks(text_first):
    from exllamav3.generator.job import Job

    g = Generator.__new__(Generator)
    g.max_batch_size = 4
    g.max_chunk_size = 2 * PAGE_SIZE
    g._batch_mtp = g._packed_prefill_ok = g._can_mix_mrope = True
    g.draft_recurrent = False
    g.cache = SimpleNamespace(get_all_recurrent_layers = lambda: {})
    g.pagetable = SimpleNamespace(qwen4_prefix = None)
    g.recurrent_cache = None
    image = SimpleNamespace(first_index = 10000, mm_length = 3 * PAGE_SIZE)
    pages = [SimpleNamespace(page_index = i) for i in range(3)]

    def visual(tail_page):
        job = make_plan_job(0, 3 * PAGE_SIZE + 10, [0, 1, 2, tail_page], mrope = True)
        job.generator = g
        job.embeddings = [image]
        job.cached_pages = 0
        job._reuse_text_prefix = lambda seq: None
        job.plan_prefill_chunk = Job.plan_prefill_chunk.__get__(job)
        seq = job.sequences[0]
        seq.allocated_pages[:3] = pages
        seq.mm_first_page = 0
        seq.max_cached_pages = 3
        seq.salt_hash = None
        seq.prefill_complete = False

        def finish(start, end, checkpoint, results):
            seq.kv_position = job.recurrent_state.position = end
            seq.mtp_carry_hidden = torch.ones(1)

        job.recurrent_state.position = 0
        job.finish_prefill_chunk = finish
        return job

    a, b = visual(3), visual(4)
    text = make_plan_job(0, 100, [5])
    calls = []

    def forward(items, results):
        calls.append([(start, end) for _, start, end, _ in items])
        for job, start, end, checkpoint in items:
            job.finish_prefill_chunk(start, end, checkpoint, results)

    g._run_prefill_batch = g._run_packed_prefill_batch = forward
    g.active_jobs = [a, b]
    g._iterate_prefill_batches(g.active_jobs, [], None, g.max_chunk_size, False)
    assert calls == [[(0, 2 * PAGE_SIZE)]]
    assert a.sequences[0].kv_position == b.sequences[0].kv_position == 2 * PAGE_SIZE

    g.active_jobs = [text, a, b] if text_first else [a, b, text]
    g._iterate_prefill_batches(g.active_jobs, [], None, g.max_chunk_size, False)
    assert calls[1] == [(2 * PAGE_SIZE, 3 * PAGE_SIZE)]
    assert b.cached_pages == 3
    assert all(j.sequences[0].kv_position == len(j.sequences[0].sequence_ids) - 1 for j in (a, b))
    assert bool(text._finished)
