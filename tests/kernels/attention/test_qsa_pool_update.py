"""
_qsa_pool_update_kernel (the pooled block keys of a QSA indexer plane) against a torch reference: fp32 mean of each
block's raw keys rounded to fp16, RMS norm with the (1 + weight) scale, partial NEOX rope at the block start. Covers
the indexer widths in use: a rotary span filling the key, a pass-through part whose width is a power of two
(Qwen3.8-Flash-Next: 128 with 64 rotated) and one whose width is not (the Qwen4 config defaults: 256 with 64 rotated).
Appends run from an empty row and on top of a partly filled block, over a permuted block table; pools the append does
not touch must keep their contents.
"""
import pytest
import torch

from exllamav3.constants import PAGE_SIZE
from exllamav3.modules.attention_fn.qsa_triton import _qsa_pool_update_kernel
from testlib.parity import rfn

EPS = 1e-6


def _reference(raw, w, inv_freq, P, R, rope_shift = 0, freq_table = None):
    """raw (tokens, D) fp16 -> pooled keys (tokens // P, D) fp16 of the complete blocks"""
    D = raw.shape[1]
    nb = raw.shape[0] // P
    m = raw[: nb * P].view(nb, P, D).float().mean(dim = 1).half().float()
    y = (m * torch.rsqrt(m.pow(2).mean(dim = -1, keepdim = True) + EPS) * (w.float() + 1.0)).half()
    half = R // 2
    if freq_table is not None:
        fr = freq_table[torch.arange(nb, device = raw.device) * P].float()
    else:
        fr = inv_freq.float()[None, :] * (torch.arange(nb, device = raw.device) * P + rope_shift).float()[:, None]
    cos, sin = fr.cos().half(), fr.sin().half()
    lo, hi = y[:, :half], y[:, half:R]
    out = y.clone()
    out[:, :half] = lo * cos - hi * sin
    out[:, half:R] = hi * cos + lo * sin
    return out


@pytest.mark.parametrize("D,R", [(64, 64), (128, 64), (256, 64), (96, 32)])
@pytest.mark.parametrize("P", [4, 8])
def test_qsa_pool_update(device, D, R, P):
    torch.manual_seed(D + R + P)
    pages, bsz = 6, 2
    prior = [0, PAGE_SIZE + 2 * P + 1]          # empty row; a row ending inside a block of its second page
    append = PAGE_SIZE + 5 * P + 2
    w = (torch.randn((D,), device = device) * 0.1).half()
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, R, 2, device = device).float() / R))
    bt = torch.stack([torch.randperm(pages, device = device) for _ in range(bsz)]).int()
    bt[1] += pages
    raw_plane = torch.zeros((2 * pages * PAGE_SIZE, D), dtype = torch.half, device = device)
    pool_plane = torch.full((2 * pages * PAGE_SIZE // P, D), 7.0, dtype = torch.half, device = device)

    history = []
    for b in range(bsz):
        total = prior[b] + append
        h = torch.randn((total, D), device = device).half()
        history.append(h)
        t = torch.arange(total, device = device)
        raw_plane[bt[b].long()[t // PAGE_SIZE] * PAGE_SIZE + t % PAGE_SIZE] = h
    seqlens = torch.tensor(prior, dtype = torch.int32, device = device)

    with torch.cuda.device(device):
        _qsa_pool_update_kernel[(bsz, append // P + 1)](
            raw_plane, pool_plane, w, inv_freq, bt, seqlens, pages, append,
            seqlens, 0, 0,
            page_size = PAGE_SIZE, P = P, D = D, ROPE_R = R, attn_factor = 1.0, eps = EPS, MAXPOOLS = 1,
            INV_FREQ_TABLE = 0,
        )

    ppp = PAGE_SIZE // P
    for b in range(bsz):
        ref = _reference(history[b], w, inv_freq, P, R)
        first, nb = prior[b] // P, ref.shape[0]
        pools = torch.arange(first, nb, device = device)
        got = pool_plane[bt[b].long()[pools // ppp] * ppp + pools % ppp]
        assert rfn(got, ref[first:]) < 5e-3, f"row {b}: pooled keys rfn {rfn(got, ref[first:]):.3e}"
        if R < D:
            assert rfn(got[:, R:], ref[first:, R:]) < 1e-3, "pass-through part"
        # Blocks before the append and whole pages past its end are not this launch's to write
        before = torch.arange(0, first, device = device)
        assert bool((pool_plane[bt[b].long()[before // ppp] * ppp + before % ppp] == 7.0).all())
        last_page = (prior[b] + append - 1) // PAGE_SIZE
        for page in range(last_page + 1, pages):
            assert bool((pool_plane[int(bt[b, page]) * ppp:(int(bt[b, page]) + 1) * ppp] == 7.0).all())


@pytest.mark.parametrize("D,R", [(128, 64), (256, 64)])
def test_qsa_pool_update_mrope_table_and_decode_offset(device, D, R):
    """MRoPE prefill table (3D batched + packed bias) and multimodal decode offset (positions != cache_seqlens)."""
    torch.manual_seed(100 + D + R)
    P, pages, bsz = 4, 6, 2
    prior = [0, PAGE_SIZE + 2 * P + 1]
    append = PAGE_SIZE + 5 * P + 2
    w = (torch.randn((D,), device = device) * 0.1).half()
    inv_freq = 1.0 / (10000000.0 ** (torch.arange(0, R, 2, device = device).float() / R))
    bt = torch.stack([torch.randperm(pages, device = device) for _ in range(bsz)]).int()
    bt[1] += pages
    raw_plane = torch.zeros((2 * pages * PAGE_SIZE, D), dtype = torch.half, device = device)
    history = []
    for b in range(bsz):
        total = prior[b] + append
        h = torch.randn((total, D), device = device).half()
        history.append(h)
        t = torch.arange(total, device = device)
        raw_plane[bt[b].long()[t // PAGE_SIZE] * PAGE_SIZE + t % PAGE_SIZE] = h
    seqlens = torch.tensor(prior, dtype = torch.int32, device = device)
    ppp = PAGE_SIZE // P

    # 1. Batched 3D MRoPE frequency table (prefill)
    max_total = max(prior[b] + append for b in range(bsz))
    freq_table = torch.randn((bsz, max_total, R // 2), dtype = torch.float32, device = device) * 0.5
    pool_plane = torch.full((2 * pages * PAGE_SIZE // P, D), 7.0, dtype = torch.half, device = device)
    with torch.cuda.device(device):
        _qsa_pool_update_kernel[(bsz, append // P + 1)](
            raw_plane, pool_plane, w, freq_table, bt, seqlens, pages, append,
            seqlens, max_total * (R // 2), 0,
            page_size = PAGE_SIZE, P = P, D = D, ROPE_R = R, attn_factor = 1.0, eps = EPS, MAXPOOLS = 1,
            INV_FREQ_TABLE = 1,
        )
    for b in range(bsz):
        ref = _reference(history[b], w, inv_freq, P, R, freq_table = freq_table[b])
        first, nb = prior[b] // P, ref.shape[0]
        pools = torch.arange(first, nb, device = device)
        got = pool_plane[bt[b].long()[pools // ppp] * ppp + pools % ppp]
        assert rfn(got, ref[first:]) < 5e-3, f"mrope table row {b}: rfn {rfn(got, ref[first:]):.3e}"

    # 2. Packed prefill bias (single row starting at page-aligned offset, freqs packed at s0)
    s0 = 37
    p_start = PAGE_SIZE
    p_len = 96
    packed_tbl = torch.randn((1, s0 + p_len + 16, R // 2), dtype = torch.float32, device = device) * 0.5
    pool_plane_p = torch.full((2 * pages * PAGE_SIZE // P, D), 7.0, dtype = torch.half, device = device)
    cs_p = torch.tensor([p_start], dtype = torch.int32, device = device)
    with torch.cuda.device(device):
        _qsa_pool_update_kernel[(1, p_len // P + 1)](
            raw_plane, pool_plane_p, w, packed_tbl, bt[1:2], cs_p, pages, p_len,
            cs_p, 0, s0 - p_start,
            page_size = PAGE_SIZE, P = P, D = D, ROPE_R = R, attn_factor = 1.0, eps = EPS, MAXPOOLS = 1,
            INV_FREQ_TABLE = 1,
        )
    full_tbl = torch.zeros((p_start + p_len, R // 2), dtype = torch.float32, device = device)
    full_tbl[p_start:p_start + p_len] = packed_tbl[0, s0:s0 + p_len]
    ref_p = _reference(history[1][:p_start + p_len], w, inv_freq, P, R, freq_table = full_tbl)
    first_p, nb_p = p_start // P, ref_p.shape[0]
    pools_p = torch.arange(first_p, nb_p, device = device)
    got_p = pool_plane_p[bt[1].long()[pools_p // ppp] * ppp + pools_p % ppp]
    assert rfn(got_p, ref_p[first_p:]) < 5e-3, f"mrope packed bias: rfn {rfn(got_p, ref_p[first_p:]):.3e}"

    # 3. Multimodal decode with heterogeneous alt_rope_offset (row 0 unshifted, row 1 shifted by -212)
    shifts = [0, -212]
    positions = torch.tensor([prior[b] + shifts[b] for b in range(bsz)], dtype = torch.int32, device = device)
    pool_plane_d = torch.full((2 * pages * PAGE_SIZE // P, D), 7.0, dtype = torch.half, device = device)
    with torch.cuda.device(device):
        _qsa_pool_update_kernel[(bsz, append // P + 1)](
            raw_plane, pool_plane_d, w, inv_freq, bt, seqlens, pages, append,
            positions, 0, 0,
            page_size = PAGE_SIZE, P = P, D = D, ROPE_R = R, attn_factor = 1.0, eps = EPS, MAXPOOLS = 1,
            INV_FREQ_TABLE = 0,
        )
    for b in range(bsz):
        ref_d = _reference(history[b], w, inv_freq, P, R, rope_shift = shifts[b])
        first, nb = prior[b] // P, ref_d.shape[0]
        pools = torch.arange(first, nb, device = device)
        got_d = pool_plane_d[bt[b].long()[pools // ppp] * ppp + pools % ppp]
        assert rfn(got_d, ref_d[first:]) < 5e-3, f"mrope decode offset row {b}: rfn {rfn(got_d, ref_d[first:]):.3e}"
