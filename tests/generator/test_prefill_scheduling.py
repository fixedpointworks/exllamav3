"""
Prompt ingestion alongside generating jobs (Generator shared_chunk_size and prefill_cooldown), and the
recurrent checkpoint rule that lets chunk sizes vary.

No GPU or model is required: Generator is instantiated via __new__ with stub jobs and stubbed model-facing
steps, so only the scheduling in iterate() is exercised; Job.is_checkpoint_boundary() runs on a stub job.
"""

from types import SimpleNamespace
import pytest
from exllamav3.constants import PAGE_SIZE
from exllamav3.generator.generator import Generator
from exllamav3.generator.job import Job
from unittest.mock import Mock, patch

pytestmark = pytest.mark.nogpu


class StubJob:
    """Active job that is either generating (prefill done) or still ingesting its prompt"""

    def __init__(self, name, generating):
        self.name = name
        self.generating = generating
        self.short_output = False
        self.chunks = []   # chunk_size argument of each prefill() call

    def is_prefill_done(self):
        return self.generating

    def prefill(self, results, chunk_size = None):
        self.chunks.append(chunk_size)


def make_generator(jobs, shared_chunk_size = 2048, prefill_cooldown = 0):
    counts = SimpleNamespace(gen = 0)
    g = Generator.__new__(Generator)
    g.model = SimpleNamespace(config = None)
    g.cache = SimpleNamespace(initialized = True, owner_serial = None)
    g.draft_cache = None
    g.pending_jobs = []
    g.active_jobs = list(jobs)
    g.recurrent_cache = None
    g.pipeline = None
    g.draft_model = None
    g.dflash_draft = False
    g.mtp_draft = False
    g.sparse_head = None
    g._decode_hot = False
    g.ngram_match_min = 0
    g.hybrid_draft_tokens = 0
    g.visualizer = None
    g.disk_page_cache = None
    g.model = SimpleNamespace(config = SimpleNamespace())
    g.sparse_head = None
    g._decode_hot = False
    g.max_chunk_size = 2048
    g.shared_chunk_size = shared_chunk_size
    g.prefill_cooldown = prefill_cooldown
    g.prefill_cooldown_left = 0
    g.prefill_rotation = 0
    g.iterate_start_jobs = lambda results: None
    def generate(results, draft_tokens = None):
        counts.gen += 1
    g.iterate_gen = generate
    return g, counts


def run(g, iterations):
    for _ in range(iterations):
        g.iterate()


def test_defaults_prefill_every_job_every_iteration():
    a, b, c = StubJob("a", True), StubJob("b", False), StubJob("c", False)
    g, counts = make_generator([a, b, c])
    run(g, 3)
    assert counts.gen == 3
    assert a.chunks == [None] * 3 and b.chunks == [None] * 3 and c.chunks == [None] * 3


def test_shared_chunk_serves_one_prompt_per_iteration_in_turns():
    a, b, c = StubJob("a", True), StubJob("b", False), StubJob("c", False)
    g, counts = make_generator([a, b, c], shared_chunk_size = 512)
    run(g, 4)
    assert counts.gen == 4
    assert b.chunks == [512, 512] and c.chunks == [512, 512]
    assert a.chunks == [512] * 4   # a generating job keeps its bookkeeping call


class BatchStubJob(StubJob):
    """Single-sequence stub supporting equal-length prefill batching."""

    def __init__(self, name, generating, length, mrope = False):
        super().__init__(name, generating)
        self.sequences = [SimpleNamespace(sequence_ids = range(length + 1), kv_position = length if generating else 0)]
        self.alt_rope_freqs = object() if mrope else None
        self.recurrent_state = None
        self.time_first_prefill = None
        self.length = length

    def plan_prefill_chunk(self, chunk_size = None):
        if self.generating:
            return None
        start = self.sequences[0].kv_position
        rem = self.length - start
        step = rem if chunk_size is None else min(rem, chunk_size)
        return (start, start + step, False)

    def prefill(self, results, chunk_size = None):
        if self.generating:
            return
        super().prefill(results, chunk_size)
        step = self.length - self.sequences[0].kv_position
        if chunk_size is not None:
            step = min(step, chunk_size)
        self.sequences[0].kv_position += step
        if self.sequences[0].kv_position >= self.length:
            self.generating = True


def test_equal_length_prefill_batches_and_interleaves_with_generating_jobs():
    ready = BatchStubJob("ready", True, 600)
    a = BatchStubJob("a", False, 600)
    b = BatchStubJob("b", False, 600)
    c = BatchStubJob("c", False, 1400)
    g, counts = make_generator([ready, a, b, c], shared_chunk_size = 2048, prefill_cooldown = 0)
    g.max_batch_size = 16
    g.model = SimpleNamespace(caps = {}, config = SimpleNamespace())
    batches = []
    def fake_run_batch(items, results):
        batches.append([j.name for j, _, _, _ in items])
        for j, _, _, _ in items:
            j.generating = True
    g._run_prefill_batch = fake_run_batch

    # While a job is generating, run one prefill batch per iteration (a+b coalesced; c waits for next step).
    run(g, 1)
    assert batches == [["a", "b"]]
    assert c.chunks == []
    assert counts.gen == 1

    run(g, 1)
    assert c.chunks == [None]
    assert counts.gen == 2


def test_equal_length_prefill_respects_shared_chunk_and_cooldown():
    ready = BatchStubJob("ready", True, 600)
    a = BatchStubJob("a", False, 512)
    b = BatchStubJob("b", False, 512)
    g, _ = make_generator([ready, a, b], shared_chunk_size = 512, prefill_cooldown = 2)
    g.max_batch_size = 16
    g.model = SimpleNamespace(caps = {}, config = SimpleNamespace())
    batches = []
    g._run_prefill_batch = lambda items, results: batches.append(items)

    # Budget is 512, so two 512-token jobs cannot batch together; only rotated lead runs, then cooldown skips 2 steps.
    run(g, 3)
    assert batches == []
    assert a.chunks == [512] and b.chunks == []
    run(g, 1)
    assert b.chunks == [512]


def test_equal_length_prefill_never_batches_overlapping_physical_kv_pages():
    a = BatchStubJob("a", False, 512)
    b = BatchStubJob("b", False, 512)
    c = BatchStubJob("c", False, 512)
    a.sequences[0].allocated_pages = [SimpleNamespace(page_index = 10), SimpleNamespace(page_index = 11)]
    b.sequences[0].allocated_pages = [SimpleNamespace(page_index = 10), SimpleNamespace(page_index = 12)]
    c.sequences[0].allocated_pages = [SimpleNamespace(page_index = 20), SimpleNamespace(page_index = 21)]

    g, _ = make_generator([a, b, c], shared_chunk_size = 2048, prefill_cooldown = 0)
    g.max_batch_size = 16
    g.model = SimpleNamespace(caps = {}, config = SimpleNamespace())
    batches = []
    def fake_run_batch(items, results):
        batches.append([j.name for j, _, _, _ in items])
        for j, _, _, _ in items:
            j.generating = True
    g._run_prefill_batch = fake_run_batch

    run(g, 1)
    # a and c have disjoint pages so they batch together; b shares page 10 with a and runs separately afterwards.
    assert batches == [["a", "c"]]
    assert b.chunks == [None]


def test_large_equal_length_prefills_chunk_batch_within_budget():
    # Four 2171-tok jobs under budget=4096: cannot batch full prompts (2 * 2171 > 4096),
    # so Pass 2 batches two jobs at 2048 tokens (4096 total) instead of serializing all four.
    jobs = [BatchStubJob(f"j{i}", False, 2171) for i in range(4)]
    g, _ = make_generator(jobs, shared_chunk_size = 4096, prefill_cooldown = 0)
    g.max_chunk_size = 4096
    g.max_batch_size = 16
    g.model = SimpleNamespace(caps = {}, config = SimpleNamespace())
    batches = []
    def fake_run_batch(items, results):
        batches.append([(j.name, s, e, rl) for j, s, e, rl in items])
        for j, s, e, _ in items:
            j.sequences[0].kv_position = e
            if e >= j.length:
                j.generating = True
    g._run_prefill_batch = fake_run_batch

    run(g, 1)
    assert batches == [
        [("j0", 0, 2048, False), ("j1", 0, 2048, False)],
        [("j2", 0, 2048, False), ("j3", 0, 2048, False)],
    ]
    # Next iteration finishes all four 123-token equal-length tails in one Pass 1 batch.
    run(g, 1)
    assert batches[-1] == [
        ("j0", 2048, 2171, False),
        ("j1", 2048, 2171, False),
        ("j2", 2048, 2171, False),
        ("j3", 2048, 2171, False),
    ]


def test_mixed_length_single_chunk_prefills_are_not_split_while_multichunk_jobs_batch():
    # Single-chunk mixed-length jobs (838, 729, 612) under budget=4096 must NOT be prefix-split
    # because splitting creates distinct unaligned tails and increases total forward passes.
    a = BatchStubJob("a", False, 838)
    b = BatchStubJob("b", False, 729)
    c = BatchStubJob("c", False, 612)
    g, _ = make_generator([a, b, c], shared_chunk_size = 4096, prefill_cooldown = 0)
    g.max_chunk_size = 4096
    g.max_batch_size = 16
    g.model = SimpleNamespace(caps = {}, config = SimpleNamespace())
    batches = []
    g._run_prefill_batch = lambda items, results: batches.append(items)

    run(g, 1)
    assert batches == []
    assert a.chunks == [None] and b.chunks == [None] and c.chunks == [None]

    # Multi-chunk mixed-length jobs (planned end < total prompt length) already need multiple passes,
    # so Pass 2 batches their page-aligned prefixes when total tokens exceed lead alone.
    class ChunkedStubJob(BatchStubJob):
        def __init__(self, name, length, planned_end):
            super().__init__(name, False, length)
            self.planned_end = planned_end

        def plan_prefill_chunk(self, chunk_size = None):
            if self.generating:
                return None
            start = self.sequences[0].kv_position
            end = min(self.planned_end, self.length)
            if chunk_size is not None:
                end = min(end, start + chunk_size)
            return (start, end, False)

    m1 = ChunkedStubJob("m1", 1800, 1024)
    m2 = ChunkedStubJob("m2", 1500, 768)
    m3 = ChunkedStubJob("m3", 1300, 768)
    g2, _ = make_generator([m1, m2, m3], shared_chunk_size = 1536, prefill_cooldown = 0)
    g2.max_chunk_size = 1536
    g2.max_batch_size = 16
    g2.model = SimpleNamespace(caps = {}, config = SimpleNamespace())
    batches2 = []
    def fake_run_batch(items, results):
        batches2.append([(j.name, s, e, rl) for j, s, e, rl in items])
        for j, s, e, _ in items:
            j.sequences[0].kv_position = e
            if e >= j.length:
                j.generating = True
    g2._run_prefill_batch = fake_run_batch

    run(g2, 1)
    assert batches2 == [[("m1", 0, 768, False), ("m2", 0, 768, False)]]
    assert m3.chunks == [None]


def test_chunk_batch_respects_page_overlap_and_recurrent_flag():
    # Equal-length jobs larger than budget // 2 chunk-batch at page-aligned prefixes, skipping
    # overlapping physical pages and clearing rl when truncated before planned end.
    class RecStubJob(BatchStubJob):
        def plan_prefill_chunk(self, chunk_size = None):
            plan = super().plan_prefill_chunk(chunk_size)
            if plan is None:
                return None
            return (plan[0], plan[1], True)

    a = RecStubJob("a", False, 768)
    b = RecStubJob("b", False, 768)
    c = RecStubJob("c", False, 768)
    a.sequences[0].allocated_pages = [SimpleNamespace(page_index = i) for i in (1, 2, 3)]
    b.sequences[0].allocated_pages = [SimpleNamespace(page_index = i) for i in (1, 5, 6)]  # shares page 1 with a
    c.sequences[0].allocated_pages = [SimpleNamespace(page_index = i) for i in (10, 11, 12)]
    g, _ = make_generator([a, b, c], shared_chunk_size = 1024, prefill_cooldown = 0)
    g.max_chunk_size = 1024
    g.max_batch_size = 16
    g.model = SimpleNamespace(caps = {}, config = SimpleNamespace())
    batches = []
    def fake_run_batch(items, results):
        batches.append([(j.name, s, e, rl) for j, s, e, rl in items])
        for j, s, e, _ in items:
            j.sequences[0].kv_position = e
            if e >= j.length:
                j.generating = True
    g._run_prefill_batch = fake_run_batch

    run(g, 1)
    # a and c (768 each) cannot fit full prompt in budget=1024; b shares page 1 with a so a & c
    # batch at 512 tokens (1024 > 768) with rl cleared on truncation.
    assert batches == [[("a", 0, 512, False), ("c", 0, 512, False)]]
    assert b.chunks == [None]

    # Next iteration finishes the equal 256-token tails in Pass 1 preserving rl=True.
    a.sequences[0].allocated_pages = [SimpleNamespace(page_index = i) for i in (1, 2, 3)]
    c.sequences[0].allocated_pages = [SimpleNamespace(page_index = i) for i in (10, 11, 12)]
    b.generating = True
    run(g, 1)
    assert batches[-1] == [("a", 512, 768, True), ("c", 512, 768, True)]


def test_serial_atomic_mm_prefill_clears_can_revert_on_extended_pages():
    import torch

    class FakeSeqIds:
        def __init__(self, n):
            self.data = torch.arange(n, dtype = torch.long).unsqueeze(0)
        def __len__(self):
            return self.data.shape[-1]
        def torch_slice(self, a, b):
            return self.data[:, a:b]

    pages = [
        SimpleNamespace(
            kv_position = 0,
            prev_hash = None,
            phash = f"h{i}",
            sequence = torch.zeros((1, PAGE_SIZE), dtype = torch.long),
            can_revert = True,
        )
        for i in range(2)
    ]
    mask = [False] * (PAGE_SIZE - 8) + [True] * 32 + [False] * (PAGE_SIZE - 24)
    seq = SimpleNamespace(
        kv_position = 0,
        prefill_complete = False,
        sequence_ids = FakeSeqIds(2 * PAGE_SIZE + 1),
        allocated_pages = pages,
        page_hashes = ["h0", "h1"],
        salt_hash = None,
        multimodal_mask = mask,
        block_index_tensor = torch.tensor([[0, 1]], dtype = torch.int),
    )
    job = Job.__new__(Job)
    job.sequences = [seq]
    job.serial_number = 1
    job.identifier = None
    job.recurrent_state = None
    job.embeddings = [SimpleNamespace()]
    job.alt_rope_freqs = None
    job.pagetable = SimpleNamespace(all_pages = [])
    job.cached_pages = 0
    job.cached_tokens = 0
    job.time_enqueue = 0.0
    job.time_enqueued = 0.0
    job.time_first_prefill = None
    job.generator = SimpleNamespace(
        max_chunk_size = PAGE_SIZE,
        recurrent_cache = None,
        cache = object(),
        draft_cache = None,
        draft_model = None,
        mtp_draft = False,
        prev_ids = False,
        pipeline = None,
        model = SimpleNamespace(
            caps = {"atomic_mm_prefill": True},
            prefill = lambda input_ids, params: None,
        ),
    )

    results = []
    job.prefill(results, chunk_size = PAGE_SIZE)

    assert pages[0].kv_position == PAGE_SIZE
    assert pages[0].can_revert is False
    assert pages[1].kv_position == 0
    assert pages[1].can_revert is False
    assert pages[1].prev_hash == "h0"


def test_finish_prefill_chunk_preserves_following_page_on_page_boundary():
    import torch

    class FakeSeqIds:
        def __init__(self, n):
            self.data = torch.arange(n, dtype = torch.long).unsqueeze(0)
        def __len__(self):
            return self.data.shape[-1]
        def torch_slice(self, a, b):
            return self.data[:, a:b]

    pages = [
        SimpleNamespace(
            kv_position = 0,
            prev_hash = None,
            phash = f"h{i}",
            sequence = torch.zeros((1, PAGE_SIZE), dtype = torch.long),
            can_revert = True,
        )
        for i in range(3)
    ]
    # Simulate another job in the same batch having already filled shared page 2.
    pages[2].kv_position = PAGE_SIZE
    seq = SimpleNamespace(
        kv_position = 0,
        prefill_complete = False,
        sequence_ids = FakeSeqIds(3 * PAGE_SIZE + 1),
        allocated_pages = pages,
        page_hashes = ["h0", "h1", "h2"],
    )
    job = Job.__new__(Job)
    job.sequences = [seq]
    job.serial_number = 1
    job.identifier = None
    job.generator = SimpleNamespace(recurrent_cache = None)

    results = []
    job.finish_prefill_chunk(0, 2 * PAGE_SIZE, False, results)

    assert pages[0].kv_position == PAGE_SIZE
    assert pages[1].kv_position == PAGE_SIZE
    assert pages[2].kv_position == PAGE_SIZE
    assert pages[2].prev_hash == "h1"
    assert seq.kv_position == 2 * PAGE_SIZE
    assert seq.prefill_complete is False


def test_plan_prefill_chunk_stamps_time_first_prefill_when_fully_cached():
    seq = SimpleNamespace(
        prefill_complete = False,
        kv_position = 0,
        sequence_ids = range(PAGE_SIZE + 1),
        allocated_pages = [SimpleNamespace(kv_position = PAGE_SIZE, can_revert = True)],
    )
    job = Job.__new__(Job)
    job.sequences = [seq]
    job.recurrent_state = None
    job.generator = SimpleNamespace(max_chunk_size = 2048, recurrent_cache = None)
    job.cached_pages = 0
    job.time_first_prefill = None
    job.embeddings = []
    job.alt_rope_freqs = None

    assert job.plan_prefill_chunk(None) is None
    assert seq.prefill_complete is True
    assert job.time_first_prefill is not None


def test_plan_prefill_chunk_multimodal_recurrent_prefix_checkpointing():
    def make_mm_job(seqlen, kv_pos, mm_first_page, kv_prefix_pages, caps = None):
        n_pages = (seqlen + PAGE_SIZE - 1) // PAGE_SIZE
        pages = [
            SimpleNamespace(kv_position = PAGE_SIZE if i < kv_prefix_pages else 0, can_revert = True)
            for i in range(n_pages)
        ]
        seq = SimpleNamespace(
            prefill_complete = False,
            kv_position = kv_pos,
            sequence_ids = range(seqlen + 1),
            allocated_pages = pages,
            mm_first_page = mm_first_page,
            max_cached_pages = None,
            kv_prefix_pages = kv_prefix_pages,
        )
        job = Job.__new__(Job)
        job.sequences = [seq]
        job.recurrent_state = SimpleNamespace(position = kv_pos)
        job.generator = SimpleNamespace(
            max_chunk_size = 4096,
            recurrent_cache = object(),
            model = SimpleNamespace(caps = caps or {}),
        )
        job.cached_pages = kv_pos // PAGE_SIZE
        job.time_first_prefill = None
        job.embeddings = [SimpleNamespace()]
        job.alt_rope_freqs = None
        return job

    # Short prefix (< 1 page) and no KV reuse: never splits.
    assert make_mm_job(1200, 0, mm_first_page = 0, kv_prefix_pages = 0).plan_prefill_chunk(None) == (0, 1200, False)

    # Shared text prefix >= 1 page before first image: splits once at mm_first_page when cold,
    # then runs in one pass when resumed from the cached checkpoint.
    assert make_mm_job(1357, 0, mm_first_page = 1, kv_prefix_pages = 0).plan_prefill_chunk(None) == (0, PAGE_SIZE, True)
    assert make_mm_job(1357, PAGE_SIZE, mm_first_page = 1, kv_prefix_pages = 1).plan_prefill_chunk(None) == (PAGE_SIZE, 1357, False)

    # Proven KV prefix reuse across a shared reference image (3 full pages in VRAM, checkpoint only at page 1):
    # promotes the deeper prefix to a recurrent checkpoint on causal models, but stays at mm_first_page on atomic/exact MM models.
    assert make_mm_job(1394, PAGE_SIZE, mm_first_page = 1, kv_prefix_pages = 3).plan_prefill_chunk(None) == (PAGE_SIZE, 3 * PAGE_SIZE, True)
    assert make_mm_job(1394, PAGE_SIZE, mm_first_page = 1, kv_prefix_pages = 3, caps = {"atomic_mm_prefill": True}).plan_prefill_chunk(None) == (PAGE_SIZE, 1394, False)
    assert make_mm_job(1394, PAGE_SIZE, mm_first_page = 1, kv_prefix_pages = 3, caps = {"mm_exact_chunks": True}).plan_prefill_chunk(None) == (PAGE_SIZE, 1394, False)


def test_waiting_job_reuses_only_a_complete_matching_text_checkpoint():
    end = 2 * PAGE_SIZE
    seq = SimpleNamespace(
        kv_position = 0, prefill_complete = False, sequence_ids = range(end + 17),
        mm_first_page = 2, max_cached_pages = 2, kv_prefix_pages = 0,
        page_hashes = [b"a", b"b"],
        allocated_pages = [
            SimpleNamespace(kv_position = 0, phash = b"a"),
            SimpleNamespace(kv_position = PAGE_SIZE, phash = b"b"),
            SimpleNamespace(kv_position = 0),
        ],
    )
    job = Job.__new__(Job)
    job.sequences = [seq]
    job.embeddings = [object()]
    job.alt_rope_freqs = None
    job.cached_pages = 0
    initial = job.recurrent_state = Mock(position = 0)
    job.generator = Mock(max_chunk_size = 4096, model = SimpleNamespace(caps = {}))
    lookup = job.generator.recurrent_cache.get_stashed
    lookup.return_value = {"position": end}

    # A later page alone cannot prove that the entire prefix is resident.
    assert job.plan_prefill_chunk(None) == (0, end, True)
    lookup.assert_not_called()
    seq.allocated_pages[0].kv_position = PAGE_SIZE
    seq.allocated_pages[0].phash = b"other"
    assert job.plan_prefill_chunk(None) == (0, end, True)
    lookup.assert_not_called()
    seq.allocated_pages[0].phash = b"a"
    lookup.return_value = {"position": PAGE_SIZE}
    assert job.plan_prefill_chunk(None) == (0, end, True)
    lookup.return_value = None
    assert job.plan_prefill_chunk(None) == (0, end, True)
    initial.free.assert_not_called()

    stash = {"position": end}
    lookup.return_value = stash
    job.generator.recurrent_state_from_stashed.return_value = SimpleNamespace(position = end)
    assert job.plan_prefill_chunk(None) == (end, end + 16, False)
    lookup.assert_called_with(b"b")
    initial.free.assert_called_once()
    job.generator.recurrent_state_from_stashed.assert_called_once_with(stash, end)
    assert seq.kv_position == job.last_recurrent_checkpoint_pos == end
    assert job.cached_pages == 2


def test_plan_prefill_chunk_text_proven_recurrent_checkpointing(monkeypatch):
    import exllamav3.generator.job as job_mod

    def make_text_job(seqlen, kv_pos, kv_prefix_pages):
        n_pages = (seqlen + PAGE_SIZE - 1) // PAGE_SIZE
        pages = [
            SimpleNamespace(kv_position = PAGE_SIZE if i < kv_prefix_pages else 0, can_revert = True)
            for i in range(n_pages)
        ]
        seq = SimpleNamespace(
            prefill_complete = False,
            kv_position = kv_pos,
            sequence_ids = range(seqlen + 1),
            allocated_pages = pages,
            kv_prefix_pages = kv_prefix_pages,
        )
        job = Job.__new__(Job)
        job.sequences = [seq]
        job.recurrent_state = SimpleNamespace(position = kv_pos)
        job.generator = SimpleNamespace(max_chunk_size = 4096, recurrent_cache = object())
        job.cached_pages = kv_pos // PAGE_SIZE
        job.time_first_prefill = None
        job.embeddings = []
        job.alt_rope_freqs = None
        return job

    # Default (proven_cp=False): text prompts split at the last full page for multi-turn chat.
    monkeypatch.setattr(job_mod, "_RECURRENT_PROVEN_CP", False)
    assert make_text_job(650, 0, kv_prefix_pages = 0).plan_prefill_chunk(None) == (0, 2 * PAGE_SIZE, True)

    # Proven-CP enabled: uncached text prompt runs in one pass without splitting its unique tail.
    monkeypatch.setattr(job_mod, "_RECURRENT_PROVEN_CP", True)
    assert make_text_job(650, 0, kv_prefix_pages = 0).plan_prefill_chunk(None) == (0, 650, False)
    # Second request matching 1 KV page promotes that proven prefix to a recurrent checkpoint.
    assert make_text_job(650, 0, kv_prefix_pages = 1).plan_prefill_chunk(None) == (0, PAGE_SIZE, True)
    # Subsequent requests resuming at that checkpoint run the remaining tail in one pass.
    assert make_text_job(650, PAGE_SIZE, kv_prefix_pages = 1).plan_prefill_chunk(None) == (PAGE_SIZE, 650, False)
    # Exact page-aligned prompt still checkpoints for free (zero extra pass).
    assert make_text_job(2 * PAGE_SIZE, 0, kv_prefix_pages = 0).plan_prefill_chunk(None) == (0, 2 * PAGE_SIZE, True)
    # Clamped if kv_prefix_pages exceeds full pages in seqlen.
    assert make_text_job(2 * PAGE_SIZE - 1, 0, kv_prefix_pages = 2).plan_prefill_chunk(None) == (0, PAGE_SIZE, True)


def test_checkpoint_tail_continuation_respects_shared_chunk_budget():
    class SplitStubJob(BatchStubJob):
        def plan_prefill_chunk(self, chunk_size = None):
            if self.generating:
                return None
            if self.sequences[0].kv_position == 0:
                return (0, PAGE_SIZE, True)
            return (PAGE_SIZE, self.length, False)

        def prefill(self, results, chunk_size = None):
            if self.generating:
                return
            self.chunks.append(chunk_size)
            if self.sequences[0].kv_position == 0:
                self.sequences[0].kv_position = PAGE_SIZE
            else:
                self.sequences[0].kv_position = self.length
                self.generating = True

    # Within shared_chunk_size=512: 256 + 128 = 384 <= 512 -> finishes tail in the same iteration.
    gen_job = BatchStubJob("g", True, 512)
    fit = SplitStubJob("fit", False, 384)
    g1, _ = make_generator([gen_job, fit], shared_chunk_size = 512, prefill_cooldown = 0)
    g1.max_batch_size = 16
    g1.model = SimpleNamespace(caps = {}, config = SimpleNamespace())
    run(g1, 1)
    assert fit.generating is True and fit.chunks == [512, 512]

    # Exceeding shared_chunk_size=512: 256 + 300 = 556 > 512 -> defers tail to next iteration.
    gen_job2 = BatchStubJob("g2", True, 512)
    over = SplitStubJob("over", False, 556)
    g2, _ = make_generator([gen_job2, over], shared_chunk_size = 512, prefill_cooldown = 0)
    g2.max_batch_size = 16
    g2.model = SimpleNamespace(caps = {}, config = SimpleNamespace())
    run(g2, 1)
    assert over.generating is False and over.sequences[0].kv_position == PAGE_SIZE and over.chunks == [512]


def test_cooldown_spaces_prefill_passes_between_generation_steps():
    a, b = StubJob("a", True), StubJob("b", False)
    g, counts = make_generator([a, b], prefill_cooldown = 2)
    run(g, 7)
    # One pass, then two generation-only iterations, repeated
    assert counts.gen == 7
    assert b.chunks == [None, None, None] and a.chunks == [None] * 7


def test_no_generating_job_means_full_chunks_for_everyone():
    b, c = StubJob("b", False), StubJob("c", False)
    g, counts = make_generator([b, c], shared_chunk_size = 512, prefill_cooldown = 3)
    run(g, 2)
    assert b.chunks == [None, None] and c.chunks == [None, None]


def test_contention_ending_restores_full_chunks_and_clears_cooldown():
    a, b = StubJob("a", True), StubJob("b", False)
    g, counts = make_generator([a, b], shared_chunk_size = 512, prefill_cooldown = 3)
    run(g, 1)
    assert b.chunks == [512]
    g.active_jobs.remove(a)   # the generating job finishes during the cooldown
    run(g, 2)
    assert b.chunks == [512, None, None]
    g.active_jobs.append(StubJob("d", True))
    run(g, 1)
    assert b.chunks == [512, None, None, 512]   # a fresh contention starts with a pass, not a wait


def test_prefill_failure_is_still_contained():
    class Failing(StubJob):
        def prefill(self, results, chunk_size = None):
            raise RuntimeError("boom")
    a, b = StubJob("a", True), Failing("b", False)
    g, counts = make_generator([a, b], shared_chunk_size = 256)
    reaped = []
    g.reap_failed_job = lambda job, e, results: reaped.append((job, str(e)))
    run(g, 1)
    assert reaped == [(b, "boom")] and counts.gen == 1


def make_real_generator(**kwargs):
    model = SimpleNamespace(config = SimpleNamespace(vocab_size = 256), caps = {})
    cache = SimpleNamespace(num_slots = 4, max_history = 0, reset_states = Mock())
    with patch("exllamav3.generator.generator.PageTable", return_value = SimpleNamespace(max_pages = 16)), \
         patch("exllamav3.generator.generator.ThreadPoolExecutor"):
        return Generator(model, cache, tokenizer = None, **kwargs)


@pytest.mark.parametrize("max_chunk_size, expected", [(2048, 1024), (768, 512), (256, 256), (1000, 512)])
def test_default_shared_chunk_is_half_the_chunk_rounded_up_to_a_page(max_chunk_size, expected):
    g = make_real_generator(max_chunk_size = max_chunk_size)
    assert g.shared_chunk_size == expected and g.prefill_cooldown == 4


def test_explicit_shared_chunk_and_cooldown_are_kept_and_validated():
    g = make_real_generator(max_chunk_size = 2048, shared_chunk_size = 2048, prefill_cooldown = 0)
    assert g.shared_chunk_size == 2048 and g.prefill_cooldown == 0
    for bad in (0, 100, 4096):
        with pytest.raises(AssertionError, match = "shared_chunk_size"):
            make_real_generator(max_chunk_size = 2048, shared_chunk_size = bad)
    with pytest.raises(AssertionError, match = "prefill_cooldown"):
        make_real_generator(prefill_cooldown = -1)


def make_job(kv_position, prompt_len, last_checkpoint = None, cached_pages = 0, max_chunk_size = 2048,
             interval = 2048, interval_pp = 32768):
    return SimpleNamespace(
        sequences = [SimpleNamespace(kv_position = kv_position, sequence_ids = [0] * (prompt_len + 1))],
        generator = SimpleNamespace(
            max_chunk_size = max_chunk_size,
            recurrent_checkpoint_interval = interval,
            recurrent_checkpoint_interval_pp = interval_pp,
        ),
        last_recurrent_checkpoint_pos = last_checkpoint,
        cached_pages = cached_pages,
    )


def test_checkpoint_rule_triggers_once_the_interval_is_exceeded_from_the_last_checkpoint():
    prompt = 100000
    # Chunk ends that do not fall on the interval grid still qualify once the interval has elapsed
    assert not Job.is_checkpoint_boundary(make_job(768 * 42, prompt))         # 32256 < 32768
    assert Job.is_checkpoint_boundary(make_job(768 * 43, prompt))             # 33024
    assert not Job.is_checkpoint_boundary(make_job(768 * 43 + 768, prompt, last_checkpoint = 768 * 43))
    assert Job.is_checkpoint_boundary(make_job(768 * 86, prompt, last_checkpoint = 768 * 43))
    # Exact grid positions behave as before
    assert Job.is_checkpoint_boundary(make_job(32768, prompt))
    assert Job.is_checkpoint_boundary(make_job(65536, prompt, last_checkpoint = 32768))
    assert not Job.is_checkpoint_boundary(make_job(65536 - 2048, prompt, last_checkpoint = 32768))


def test_checkpoint_rule_measures_from_the_cached_prefix_and_needs_a_page_boundary():
    prompt = 100000
    assert not Job.is_checkpoint_boundary(make_job(32768, prompt, cached_pages = 4))
    assert Job.is_checkpoint_boundary(make_job(32768 + 4 * PAGE_SIZE, prompt, cached_pages = 4))
    assert not Job.is_checkpoint_boundary(make_job(32768 + 1, prompt))
    assert not Job.is_checkpoint_boundary(make_job(40000, prompt))


def test_checkpoint_rule_uses_the_generation_interval_near_the_end_of_the_prompt_and_override():
    prompt = 10000
    # Within two chunks of the prompt end the finer generation interval applies
    assert Job.is_checkpoint_boundary(make_job(8192, prompt, last_checkpoint = 6144))
    assert not Job.is_checkpoint_boundary(make_job(7936, prompt, last_checkpoint = 6144))
    # Early in the prompt the prompt-ingestion interval applies
    assert not Job.is_checkpoint_boundary(make_job(4096, 100000, last_checkpoint = 2048))
    # An explicit interval is a plain grid test
    assert Job.is_checkpoint_boundary(make_job(4096, prompt, last_checkpoint = 3840), override_interval = PAGE_SIZE)


def test_short_prefill_leads_alternate_with_oldest_under_continuous_arrivals():
    ready = BatchStubJob("ready", True, 600)
    oldest = BatchStubJob("oldest", False, 4096)
    g, _ = make_generator([ready, oldest], shared_chunk_size = 512, prefill_cooldown = 1)
    g.max_batch_size = 16
    g.model = SimpleNamespace(caps = {}, config = SimpleNamespace())

    for i in range(3):
        short = BatchStubJob(f"short{i}", False, 512)
        short.short_output = True
        g.active_jobs.append(short)
        run(g, 2)
        assert short.generating
        assert len(oldest.chunks) == i
        run(g, 2)
        assert len(oldest.chunks) == i + 1
