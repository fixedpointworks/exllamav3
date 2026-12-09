"""
CPU halves of the n-gram embedding fast path (exllamav3_ext/ngram.cu):

ngram_hash_cpu(ids, seq_len, multipliers, offsets, sizes, heads_per_ngram, eos, uids, inverse, heads) -> U
  For the last seq_len positions of each (bsz, ctx + seq_len) int64 history row, the eos-segmented n-gram hash of
  every head (wrapping int64 multiply / xor, Python-sign remainder by the head's vocab size, plus its offset), then
  a global dedup: uids[:U] are the sorted unique row ids, inverse[i] maps output slot i = (b, s, h) to its uid,
  heads[:U] the head whose [offset, offset + size) range holds each uid. References: NGramEmbedding.compute_ngram_ids
  + torch.unique (the torch path the HF parity test pins down) and an independent brute-force Python loop. Rejects
  non-int64 / non-contiguous ids, inconsistent head counts, seq_len > history and undersized output buffers.

ngram_gather_cpu(fd, base_offset, row_bytes, uids, uid_base, out) (Linux, pread pool)
  Row i of out receives the row_bytes bytes at base_offset + (uids[i] - uid_base) * row_bytes of the file, byte-exact,
  for single rows, contiguous runs, scattered rows (past the 64-task grouping) and mixtures; rows of out past U are
  untouched; U = 0 is a no-op; concurrent callers do not interfere. A row past the end of the file raises (short
  read), as do out shapes that do not match row_bytes.
"""
import os
import threading

import numpy as np
import pytest
import torch

from exllamav3.ext import exllamav3_ext as ext
from exllamav3.modules.ngram_embedding import NGramEmbedding, _find_nth_prime_after
from exllamav3.modules.quant.exl3_lib.ngram_codec import ROW_DIM

pytestmark = pytest.mark.nogpu

EOS = 248044


def hash_params(ngram_size, hpn, seed, small = False):
    g = torch.Generator().manual_seed(seed)
    H = (ngram_size - 1) * hpn
    mult = torch.randint(-2 ** 62, 2 ** 62, (ngram_size,), generator = g, dtype = torch.int64) * 2 + 1
    base = 50 if small else 100000
    sizes = torch.tensor([_find_nth_prime_after(base + 37 * h, 1) for h in range(H)], dtype = torch.int64)
    offsets = torch.cat([torch.zeros(1, dtype = torch.int64), torch.cumsum(sizes, 0)[:-1]])
    return mult, offsets, sizes


def module_ref(ids, seq_len, ngram_size, hpn, mult, offsets, sizes):
    H = (ngram_size - 1) * hpn
    m = NGramEmbedding(config = None, key = "ngram", ngram_size = ngram_size, heads_per_ngram = hpn,
                       ple_embed_dim = H * ROW_DIM, eos_token_id = EOS)
    m.layer_multipliers, m.head_offsets, m.head_vocab_sizes = mult, offsets, sizes
    flat = m.compute_ngram_ids(ids, seq_len).reshape(-1)
    uids, inverse = torch.unique(flat, return_inverse = True)
    heads = torch.searchsorted(offsets, uids, right = True) - 1
    return flat, uids, inverse, heads


def brute_ref(ids, seq_len, ngram_size, hpn, mult, offsets, sizes):
    """Direct transcription of the definition: per position, per n-gram order, per head"""
    M = 2 ** 64
    def s64(x):
        x %= M
        return x - M if x >= 2 ** 63 else x
    bsz, T = ids.shape
    ctx = T - seq_len
    out = []
    for b in range(bsz):
        row = ids[b].tolist()
        for p in range(ctx, T):
            seg = max([q + 1 for q in range(p) if row[q] == EOS], default = 0)
            src = [row[p - s] if (p - s >= seg and p - s >= 0) else EOS for s in range(ngram_size)]
            for order in range(2, ngram_size + 1):
                mixed = 0
                for s in range(order):
                    mixed ^= s64(src[s] * int(mult[s])) % M
                mixed = s64(mixed)
                for h in range((order - 2) * hpn, (order - 1) * hpn):
                    out.append(mixed % int(sizes[h]) + int(offsets[h]))
    return torch.tensor(out, dtype = torch.int64)


def run_hash(ids, seq_len, mult, offsets, sizes, hpn, extra = 0):
    n = ids.shape[0] * seq_len * offsets.numel()
    uids = torch.full((n + extra,), -3, dtype = torch.int64)
    inverse = torch.full((n + extra,), -3, dtype = torch.int64)
    heads = torch.full((n + extra,), -3, dtype = torch.int32)
    U = ext.ngram_hash_cpu(ids, seq_len, mult, offsets, sizes, hpn, EOS, uids, inverse, heads)
    return U, uids, inverse, heads, n


def make_ids(bsz, T, seed, vocab = 248320, eos_positions = ()):
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, vocab, (bsz, T), generator = g, dtype = torch.int64)
    for b, p in eos_positions:
        ids[b, p] = EOS
    return ids


# (bsz, seq_len, ngram_size, hpn, eos positions)
HASH_CASES = [
    (1, 1, 3, 8, []),                                  # decode: one position, ctx = ngram_size - 1
    (1, 1, 3, 8, [(0, 1)]),                            # eos right before the position
    (1, 1, 3, 8, [(0, 2)]),                            # the position itself is eos
    (2, 64, 3, 8, [(0, 0), (0, 10), (0, 11), (1, 65)]),  # eos at the start, consecutive, last
    (3, 200, 4, 2, [(1, 50), (2, 3)]),
    (1, 37, 2, 1, [(0, 20)]),
    (2, 1024, 3, 8, [(0, 300), (1, 1)]),
]


@pytest.mark.parametrize("bsz,seq_len,ngram_size,hpn,eos", HASH_CASES,
                         ids = [f"b{c[0]}-s{c[1]}-n{c[2]}-h{c[3]}-eos{len(c[4])}" for c in HASH_CASES])
def test_ngram_hash(bsz, seq_len, ngram_size, hpn, eos):
    mult, offsets, sizes = hash_params(ngram_size, hpn, 1)
    ids = make_ids(bsz, ngram_size - 1 + seq_len, 2, eos_positions = eos)
    U, uids, inverse, heads, n = run_hash(ids, seq_len, mult, offsets, sizes, hpn, extra = 5)
    flat, r_uids, r_inv, r_heads = module_ref(ids, seq_len, ngram_size, hpn, mult, offsets, sizes)
    assert U == r_uids.numel()
    assert torch.equal(uids[:U], r_uids)
    assert torch.equal(inverse[:n], r_inv)
    assert torch.equal(heads[:U].long(), r_heads)
    assert torch.equal(uids[:U][inverse[:n]], flat)
    # Slots past n of inverse are not written
    assert (inverse[n:] == -3).all()
    if bsz * seq_len <= 200:
        assert torch.equal(flat, brute_ref(ids, seq_len, ngram_size, hpn, mult, offsets, sizes))


def test_ngram_hash_many_duplicates():
    """Tiny vocab and tiny head sizes: heavy dedup, every head's range hit"""
    mult, offsets, sizes = hash_params(3, 4, 3, small = True)
    ids = make_ids(4, 2 + 500, 4, vocab = 5, eos_positions = [(0, 7), (2, 100)])
    ids[ids == 4] = EOS
    U, uids, inverse, heads, n = run_hash(ids, 500, mult, offsets, sizes, 4)
    flat, r_uids, r_inv, r_heads = module_ref(ids, 500, 3, 4, mult, offsets, sizes)
    assert U == r_uids.numel() < n
    assert torch.equal(uids[:U], r_uids) and torch.equal(inverse[:n], r_inv)
    assert torch.equal(heads[:U].long(), r_heads)
    assert torch.equal(flat[: 500 * 8], brute_ref(ids[:1], 500, 3, 4, mult, offsets, sizes))


def test_ngram_hash_longer_history():
    """History longer than ngram_size - 1 + seq_len: only the last seq_len positions are emitted, but eos before
    them still segments"""
    mult, offsets, sizes = hash_params(3, 8, 5)
    ids = make_ids(2, 40, 6, eos_positions = [(0, 30), (1, 2)])
    U, uids, inverse, heads, n = run_hash(ids, 8, mult, offsets, sizes, 8)
    flat, r_uids, r_inv, _ = module_ref(ids, 8, 3, 8, mult, offsets, sizes)
    assert torch.equal(uids[:U], r_uids) and torch.equal(inverse[:n], r_inv)
    assert torch.equal(flat, brute_ref(ids, 8, 3, 8, mult, offsets, sizes))


def test_ngram_hash_empty():
    mult, offsets, sizes = hash_params(3, 8, 7)
    ids = make_ids(1, 2, 8)
    e64 = torch.empty((0,), dtype = torch.int64)
    assert ext.ngram_hash_cpu(ids, 0, mult, offsets, sizes, 8, EOS, e64, e64, torch.empty((0,), dtype = torch.int32)) == 0


def test_ngram_hash_rejects():
    mult, offsets, sizes = hash_params(3, 8, 9)
    ids = make_ids(1, 10, 10)
    n = 8 * 16
    b64 = torch.zeros((n,), dtype = torch.int64)
    b32 = torch.zeros((n,), dtype = torch.int32)
    with pytest.raises(RuntimeError, match = "contiguous int64"):
        ext.ngram_hash_cpu(ids.int(), 8, mult, offsets, sizes, 8, EOS, b64, b64.clone(), b32)
    with pytest.raises(RuntimeError, match = "contiguous int64"):
        ext.ngram_hash_cpu(make_ids(10, 2, 1).t(), 8, mult, offsets, sizes, 8, EOS, b64, b64.clone(), b32)
    with pytest.raises(RuntimeError, match = "dims"):
        ext.ngram_hash_cpu(ids, 8, mult, offsets, sizes, 4, EOS, b64, b64.clone(), b32)
    with pytest.raises(RuntimeError, match = "dims"):
        ext.ngram_hash_cpu(ids, 11, mult, offsets, sizes, 8, EOS, b64, b64.clone(), b32)
    with pytest.raises(RuntimeError, match = "too small"):
        ext.ngram_hash_cpu(ids, 8, mult, offsets, sizes, 8, EOS, b64[:-1], b64.clone(), b32)
    with pytest.raises(RuntimeError, match = "too small"):
        ext.ngram_hash_cpu(ids, 8, mult, offsets, sizes, 8, EOS, b64, b64.clone(), b32[:-1])
    with pytest.raises(RuntimeError, match = r"ids must be \(bsz, ctx \+ seq\)"):
        ext.ngram_hash_cpu(ids.view(-1), 8, mult, offsets, sizes, 8, EOS, b64, b64.clone(), b32)
    # The hash parameters and outputs are read / written through raw host pointers
    msg = "multipliers, offsets, sizes, uids and inverse must be contiguous int64 CPU"
    for i, bad in enumerate((mult.int(), offsets.int(), sizes.int(), b64.int(), b64.int())):
        args = [mult, offsets, sizes, b64, b64.clone()]
        args[i] = bad
        with pytest.raises(RuntimeError, match = msg):
            ext.ngram_hash_cpu(ids, 8, *args[:3], 8, EOS, *args[3:], b32)
    with pytest.raises(RuntimeError, match = msg):
        ext.ngram_hash_cpu(ids, 8, torch.stack((mult, mult), 1)[:, 0], offsets, sizes, 8, EOS, b64, b64.clone(), b32)
    with pytest.raises(RuntimeError, match = "heads must be contiguous int32 CPU"):
        ext.ngram_hash_cpu(ids, 8, mult, offsets, sizes, 8, EOS, b64, b64.clone(), b64.clone())


# --------------------------------------------------------------------------------------------------------------
# ngram_gather_cpu

ROWS = 5000


@pytest.fixture(scope = "module")
def table_file(tmp_path_factory):
    """(path, fd, base_offset, row_bytes, data) of a file with a header gap and ROWS random rows"""
    path = tmp_path_factory.mktemp("ngram") / "table.bin"
    row_bytes = 2 * ROW_DIM
    base = 4096 + 24
    rng = np.random.default_rng(0)
    data = rng.integers(0, 256, (ROWS, row_bytes), dtype = np.uint8)
    with open(path, "wb") as f:
        f.write(rng.integers(0, 256, base, dtype = np.uint8).tobytes())
        f.write(data.tobytes())
    fd = os.open(path, os.O_RDONLY)
    yield path, fd, base, row_bytes, data
    os.close(fd)


def gather(table_file, uids, uid_base = 0, extra_rows = 0, dtype = torch.int16):
    _, fd, base, row_bytes, _ = table_file
    u = torch.tensor(uids, dtype = torch.int64)
    out = torch.full((len(uids) + extra_rows, row_bytes // torch.empty((), dtype = dtype).element_size()),
                     -1, dtype = dtype)
    ext.ngram_gather_cpu(fd, base, row_bytes, u, uid_base, out)
    return out


def expect_rows(table_file, uids, uid_base = 0):
    data = table_file[4]
    return torch.from_numpy(np.ascontiguousarray(data[np.array(uids, dtype = np.int64) - uid_base]))


def rows_equal(out, expect):
    return torch.equal(out.contiguous().view(torch.uint8).view(expect.shape), expect)


def scattered(n, seed, runs = False):
    g = np.random.default_rng(seed)
    if runs:
        starts = np.sort(g.choice(ROWS - 20, n, replace = False))
        ids = np.unique(np.concatenate([np.arange(s, s + g.integers(1, 8)) for s in starts]))
    else:
        ids = np.sort(g.choice(ROWS, n, replace = False))
    return ids.tolist()


@pytest.mark.platform("linux")
@pytest.mark.parametrize("case", ["one", "first_last", "run", "scattered_16", "scattered_300", "runs_200", "all"])
def test_ngram_gather(table_file, case):
    uids = {
        "one": [1234],
        "first_last": [0, ROWS - 1],
        "run": list(range(100, 400)),
        "scattered_16": scattered(16, 1),
        "scattered_300": scattered(300, 2),      # > 64 runs: run groups per task
        "runs_200": scattered(200, 3, runs = True),
        "all": list(range(ROWS)),
    }[case]
    out = gather(table_file, uids, extra_rows = 3)
    assert rows_equal(out[: len(uids)], expect_rows(table_file, uids))
    assert (out[len(uids):] == -1).all(), "rows past U written"


@pytest.mark.platform("linux")
def test_ngram_gather_uid_base_and_dtype(table_file):
    uids = [b + 1000 for b in scattered(40, 4)]
    out = gather(table_file, uids, uid_base = 1000, dtype = torch.uint8)
    assert rows_equal(out, expect_rows(table_file, uids, uid_base = 1000))


@pytest.mark.platform("linux")
def test_ngram_gather_empty(table_file):
    out = gather(table_file, [], extra_rows = 2)
    assert (out == -1).all()


@pytest.mark.platform("linux")
def test_ngram_gather_concurrent(table_file):
    sets = [scattered(100 + 10 * i, 10 + i, runs = i % 2 == 1) for i in range(8)]
    results = [None] * len(sets)

    def work(i):
        for _ in range(5):
            results[i] = gather(table_file, sets[i])

    threads = [threading.Thread(target = work, args = (i,)) for i in range(len(sets))]
    for t in threads: t.start()
    for t in threads: t.join()
    for s, r in zip(sets, results):
        assert rows_equal(r, expect_rows(table_file, s))


@pytest.mark.platform("linux")
def test_ngram_gather_rejects(table_file):
    _, fd, base, row_bytes, _ = table_file
    u = torch.tensor([ROWS], dtype = torch.int64)                       # one past the last row
    out = torch.zeros((1, row_bytes // 2), dtype = torch.int16)
    with pytest.raises(RuntimeError, match = "short read"):
        ext.ngram_gather_cpu(fd, base, row_bytes, u, 0, out)
    u = torch.tensor([5, ROWS + 10, ROWS + 50], dtype = torch.int64)   # pool path
    out = torch.zeros((3, row_bytes // 2), dtype = torch.int16)
    with pytest.raises(RuntimeError, match = "short read"):
        ext.ngram_gather_cpu(fd, base, row_bytes, u, 0, out)
    u = torch.tensor([1, 2], dtype = torch.int64)
    with pytest.raises(RuntimeError, match = "out shape"):
        ext.ngram_gather_cpu(fd, base, row_bytes, u, 0, torch.zeros((2, row_bytes), dtype = torch.int16))
    with pytest.raises(RuntimeError, match = "out shape"):
        ext.ngram_gather_cpu(fd, base, row_bytes, u, 0, torch.zeros((1, row_bytes // 2), dtype = torch.int16))
    with pytest.raises(RuntimeError, match = "contiguous int64"):
        ext.ngram_gather_cpu(fd, base, row_bytes, u.int(), 0, torch.zeros((2, row_bytes // 2), dtype = torch.int16))


def test_ngram_hash_empty_axes():
    # No positions (bsz 0) or no heads (ngram_size 1, or no multipliers at all): no ids, U = 0, nothing written
    mult, offsets, sizes = hash_params(3, 8, 7)
    e64 = torch.full((4,), -3, dtype = torch.int64)
    e32 = torch.full((4,), -3, dtype = torch.int32)
    assert ext.ngram_hash_cpu(torch.empty(0, 5, dtype = torch.int64), 3, mult, offsets, sizes, 8, EOS,
                              e64, e64.clone(), e32) == 0
    ids = make_ids(1, 4, 8)
    none = torch.empty(0, dtype = torch.int64)
    for m in (mult[:1], none):
        assert ext.ngram_hash_cpu(ids, 4, m, none, none, 0 if m.numel() == 0 else 8, EOS, e64, e64.clone(), e32) == 0
    assert (e64 == -3).all() and (e32 == -3).all()
    # A head with an empty hash table has no row to map to (and would be a host division by zero)
    sizes0 = sizes.clone()
    sizes0[3] = 0
    n = 4 * 16
    b64, b32 = torch.zeros((n,), dtype = torch.int64), torch.zeros((n,), dtype = torch.int32)
    with pytest.raises(RuntimeError, match = "empty hash table for head 3"):
        ext.ngram_hash_cpu(ids, 4, mult, offsets, sizes0, 8, EOS, b64, b64.clone(), b32)
    with pytest.raises(RuntimeError, match = "one entry per head"):
        ext.ngram_hash_cpu(ids, 4, mult, offsets, sizes[:-1], 8, EOS, b64, b64.clone(), b32)
    with pytest.raises(RuntimeError, match = "dims"):
        ext.ngram_hash_cpu(ids, -1, mult, offsets, sizes, 8, EOS, b64, b64.clone(), b32)


@pytest.mark.platform("linux")
def test_ngram_gather_empty_rows(table_file):
    # Zero-byte rows: nothing to read, no-op
    _, fd, base, _, _ = table_file
    ext.ngram_gather_cpu(fd, base, 0, torch.tensor([1, 2], dtype = torch.int64), 0, torch.empty((2, 0), dtype = torch.int16))


@pytest.mark.platform("linux")
@pytest.mark.parametrize("case", ["one", "scattered_16", "scattered_300", "runs_200"])
def test_ngram_gather_async(table_file, case):
    _, fd, base, row_bytes, _ = table_file
    uids = {
        "one": [1234],
        "scattered_16": scattered(16, 21),
        "scattered_300": scattered(300, 22),
        "runs_200": scattered(200, 23, runs = True),
    }[case]
    u = torch.tensor(uids, dtype = torch.int64)
    out = torch.full((len(uids) + 2, row_bytes // 2), -1, dtype = torch.int16)
    h = ext.ngram_gather_start_cpu(fd, base, row_bytes, u, 0, ROWS, out)
    ext.ngram_gather_wait_cpu(h)
    assert rows_equal(out[: len(uids)], expect_rows(table_file, uids))
    assert (out[len(uids):] == -1).all()


@pytest.mark.platform("linux")
def test_ngram_gather_async_bounds(table_file):
    _, fd, base, row_bytes, _ = table_file
    out = torch.zeros((2, row_bytes // 2), dtype = torch.int16)
    with pytest.raises(IndexError, match = "out of range"):
        ext.ngram_gather_start_cpu(fd, base, row_bytes, torch.tensor([0, ROWS], dtype = torch.int64), 0, ROWS, out)
    with pytest.raises(IndexError, match = "out of range"):
        ext.ngram_gather_start_cpu(fd, base, row_bytes, torch.tensor([-1, 0], dtype = torch.int64), 0, ROWS, out)
    ext.ngram_gather_wait_cpu(0)


@pytest.mark.platform("linux")
def test_ngram_gather_multi_and_hot_cache(table_file):
    _, fd, base, row_bytes, _ = table_file
    # Split the test table into 5 shards (last shard short) to exercise multi-shard routing + coalescing + cache
    rps = 1200
    n_shards = (ROWS + rps - 1) // rps
    fds = torch.full((n_shards,), fd, dtype = torch.int64)
    offs = torch.tensor([base + s * rps * row_bytes for s in range(n_shards)], dtype = torch.int64)
    srows = torch.tensor([min(rps, ROWS - s * rps) for s in range(n_shards)], dtype = torch.int64)

    cache_id = 987654321
    ext.ngram_cache_invalidate_cpu(cache_id)
    try:
        # 1. Scattered + contiguous runs spanning shard boundaries (populates cache)
        uids = sorted(set(scattered(256, 31) + [rps - 2, rps - 1, rps, rps + 1, ROWS - 2, ROWS - 1]))
        u = torch.tensor(uids, dtype = torch.int64)
        out = torch.full((len(uids) + 2, row_bytes // 2), -1, dtype = torch.int16)
        h = ext.ngram_gather_multi_start_cpu(fds, offs, srows, rps, row_bytes, u, out, cache_id)
        ext.ngram_gather_wait_cpu(h)
        exp = expect_rows(table_file, uids)
        assert rows_equal(out[: len(uids)], exp)
        assert (out[len(uids):] == -1).all()

        # 2. Second lookup of the exact same uids must hit the hot-row cache inline (handle == 0) and stay byte-exact
        out2 = torch.full_like(out, -2)
        h2 = ext.ngram_gather_multi_start_cpu(fds, offs, srows, rps, row_bytes, u, out2, cache_id)
        assert h2 == 0
        assert rows_equal(out2[: len(uids)], exp)

        # 3. Large gather (>512 runs) mixing cached hits and uncached misses across shards
        big_uids = sorted(set(scattered(900, 32) + uids[:64]))
        bu = torch.tensor(big_uids, dtype = torch.int64)
        bout = torch.full((len(big_uids), row_bytes // 2), -3, dtype = torch.int16)
        hb = ext.ngram_gather_multi_start_cpu(fds, offs, srows, rps, row_bytes, bu, bout, cache_id)
        ext.ngram_gather_wait_cpu(hb)
        assert rows_equal(bout, expect_rows(table_file, big_uids))

        # 4. Out-of-range uids rejected cleanly before reading
        bad_out = torch.zeros((2, row_bytes // 2), dtype = torch.int16)
        with pytest.raises(IndexError, match = "out of range"):
            ext.ngram_gather_multi_start_cpu(fds, offs, srows, rps, row_bytes,
                                             torch.tensor([0, ROWS], dtype = torch.int64), bad_out, cache_id)
        with pytest.raises(IndexError, match = "out of range"):
            ext.ngram_gather_multi_start_cpu(fds, offs, srows, rps, row_bytes,
                                             torch.tensor([-1, 0], dtype = torch.int64), bad_out, cache_id)
        # 5. Non-2D output tensor (e.g. empty trailing dim) rejected cleanly
        bad_3d = torch.empty((2, row_bytes // 2, 0), dtype = torch.int16)
        with pytest.raises(RuntimeError, match = "out shape"):
            ext.ngram_gather_multi_start_cpu(fds, offs, srows, rps, row_bytes,
                                             torch.tensor([0, 1], dtype = torch.int64), bad_3d, cache_id)

        # 6. Async gather keeps out tensor alive even if caller drops its reference before wait
        async_uids = torch.tensor(scattered(600, 39), dtype = torch.int64)
        tmp_out = torch.empty((len(async_uids), row_bytes // 2), dtype = torch.int16)
        ha = ext.ngram_gather_multi_start_cpu(fds, offs, srows, rps, row_bytes, async_uids, tmp_out, 0)
        del tmp_out
        ext.ngram_gather_wait_cpu(ha)
    finally:
        ext.ngram_cache_invalidate_cpu(cache_id)


@pytest.mark.platform("linux")
def test_row_table_reopens_closed_fd(tmp_path, table_file, monkeypatch):
    # Closing a shard's DiskTensorHandle (as stc.close() does after model load) sets h.fd = None;
    # RowTable._ensure_shard_meta() must detect the closed handle, reopen it, rotate _cache_id
    # (so replaced files never serve stale cached rows), and RowTable.close() must close all fds.
    from exllamav3.loader.safetensors import DiskTensorHandle
    from exllamav3.modules.row_table import RowTable, _PinSet

    # Keep this nogpu test runnable on CPU-only machines (avoid CUDA pin_memory=True in _PinSet.grow)
    def _cpu_grow(self, n: int, row_words: int, row_dtype: torch.dtype):
        if self.uids is None or self.uids.numel() < n or self.packed.shape[1] != row_words \
                or self.packed.dtype != row_dtype:
            self.packed = torch.empty((n, row_words), dtype = row_dtype)
            self.inverse = torch.empty(n, dtype = torch.int64)
            self.heads = torch.empty(n, dtype = torch.int32)
            self.uids = torch.empty(n, dtype = torch.int64)
    monkeypatch.setattr(_PinSet, "grow", _cpu_grow)

    src_path, _, base, row_bytes, _ = table_file
    width = row_bytes // 2
    rps = 2000
    # Work on a private copy so we can atomically replace the file while closed
    p = tmp_path / "table_copy.bin"
    raw = bytearray(src_path.read_bytes())
    p.write_bytes(raw)
    stores = [
        DiskTensorHandle("s0", str(p), base, [rps, width], torch.bfloat16),
        DiskTensorHandle("s1", str(p), base + rps * row_bytes, [ROWS - rps, width], torch.bfloat16),
    ]
    tbl = RowTable("t", ["s0", "s1"])
    tbl.stores = stores
    tbl.on_disk = True
    tbl.rows_per_shard = rps
    tbl.num_rows = ROWS
    tbl.row_words = width
    tbl.row_dtype = torch.bfloat16
    tbl._cache_id = 123456789
    try:
        uids = torch.tensor([3, rps - 1, rps, rps + 5], dtype = torch.int64)
        exp1 = expect_rows(table_file, uids.tolist())

        # Prime cached shard metadata and hot-row cache, then close shard handles as stc.close() does
        out1 = torch.empty((len(uids), width), dtype = torch.bfloat16)
        for h in tbl._gather_rows_async(uids, out1):
            ext.ngram_gather_wait_cpu(h)
        assert rows_equal(out1.view(torch.int16), exp1)
        old_cid = tbl._cache_id

        for s in stores:
            s.close()
            assert s.fd is None

        # Atomically replace the file on disk with inverted bytes while closed; NO manual invalidate!
        p_new = tmp_path / "table_copy_new.bin"
        raw2 = bytearray(raw)
        for u in uids.tolist():
            off = base + u * row_bytes
            for k in range(row_bytes):
                raw2[off + k] ^= 0xFF
        p_new.write_bytes(raw2)
        p_new.replace(p)

        # Reopen handles BEFORE gather (exact prefetch() order where OS commonly reuses the same fd int!)
        for s in stores:
            s._ensure_open()

        # Next gather must detect the _open_gen change, rotate _cache_id, and read the new bytes
        out2 = torch.empty((len(uids), width), dtype = torch.bfloat16)
        for h in tbl._gather_rows_async(uids, out2):
            ext.ngram_gather_wait_cpu(h)
        assert all(s.fd is not None for s in stores)
        assert tbl._cache_id != old_cid
        exp2 = torch.bitwise_not(exp1)
        assert rows_equal(out2.view(torch.int16), exp2)

        # Prefetch completed before close+replace must be retired (not returned stale) on lookup/prefetch
        def _resolve(ids_in, pin):
            return ids_in, True
        tbl.prefetch(uids, len(uids), _resolve)
        tbl._pending[0]["future"].result()
        for s in stores:
            s.close()
        p_orig = tmp_path / "table_copy_orig.bin"
        p_orig.write_bytes(raw)
        p_orig.replace(p)
        for s in stores:
            s._ensure_open()
        looked = tbl.lookup(uids, len(uids), _resolve, lambda rows, pin, U: rows, torch.device("cpu"))
        assert rows_equal(looked.view(torch.int16), exp1)
    finally:
        tbl.close()
        assert all(s.fd is None for s in stores)
