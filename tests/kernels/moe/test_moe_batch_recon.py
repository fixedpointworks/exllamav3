"""
Batched expert reconstruct kernels (modules/moe_batch_recon.py): reconstruct_had_batch must equal
reconstruct_had_slice per matrix, reconstruct_batch must equal reconstruct per matrix, had_r_128_batch must equal
had_r_128 per block, hgemm_batched must equal hgemm_recon per matrix to fp16 rounding, plan_groups must follow its
padding rule, and the grouped expert MLP (BatchReconLayer, loop and slot-gather output modes) must match the
per-expert reconstruct path within fp16 rounding.
"""
import pytest
import torch

from exllamav3.ext import exllamav3_ext as ext
from exllamav3.modules.moe_batch_recon import BatchReconLayer, plan_groups
from testlib.exl3 import rand_scale, rand_trellis
from testlib.moe import ptr_table, routing_layout


@pytest.mark.parametrize("K", [2, 3, 4, 6, 8])
@pytest.mark.parametrize("cb", [(False, True), (False, False), (True, False)])
def test_reconstruct_had_batch(device, K, cb):
    gen = torch.Generator().manual_seed(K * 10 + int(cb[0]) * 2 + int(cb[1]))
    k, n, B = 256, 384, 5
    mats = [(rand_trellis(k, n, K, gen, device), rand_scale(k, gen, device), rand_scale(n, gen, device))
            for _ in range(B)]
    ref = torch.empty((B, k, n), dtype = torch.half, device = device)
    for b, (t, suh, svh) in enumerate(mats):
        ext.reconstruct_had_slice(ref[b], t, suh, svh, K, cb[0], cb[1], 0)
    out = torch.empty((B, k, n), dtype = torch.half, device = device)
    ptrs = [ptr_table([m[i] for m in mats], device) for i in range(3)]
    ext.reconstruct_had_batch(out, ptrs[0], ptrs[1], ptrs[2], K, cb[0], cb[1])
    torch.cuda.synchronize()
    assert torch.equal(out, ref)


def test_hgemm_batched(device):
    gen = torch.Generator().manual_seed(1)
    B, m, k, n = 4, 37, 256, 384
    a = torch.randn((B, m, k), generator = gen).half().to(device)
    w = torch.randn((B, k, n), generator = gen).half().to(device) * 0.05
    c = torch.empty((B, m, n), dtype = torch.half, device = device)
    ext.hgemm_batched(a, w, c)
    for b in range(B):
        r = torch.empty((m, n), dtype = torch.half, device = device)
        ext.hgemm_recon(a[b], w[b], r)
        # cuBLAS may pick different algorithms for the batched and single calls, so compare to fp16 rounding
        # rather than bit-exactly
        assert ((c[b].float() - r.float()).abs().max() <= 2e-3 * r.float().abs().max()).item(), \
            f"batch {b} differs from hgemm_recon"


@pytest.mark.nogpu
def test_plan_groups_ragged():
    """Nothing is padded, so groups fill to the batch cap whatever their experts' sizes, largest first"""
    counts = {0: 5000, 1: 40, 2: 300, 3: 290, 4: 20, 5: 7, 6: 900}
    groups = plan_groups(list(counts), lambda e: counts[e], batch_max = 3, ragged = True)
    assert groups == [[0, 6, 2], [3, 1, 4], [5]]


def test_plan_groups():
    counts = {0: 600, 1: 590, 2: 300, 3: 2000, 4: 100, 5: 95, 6: 90}
    groups = plan_groups(list(counts), lambda e: counts[e], batch_max = 3)
    # default PAD_MAX 1.1: 2000 alone; 600+590 (1200 <= 1.1 * 1190) but not 300 (1800 > 1639);
    # 300 alone (600 > 440 with 100); 100+95+90 (300 <= 313)
    assert groups == [[3], [0, 1], [2], [4, 5, 6]]
    # every expert appears exactly once, groups keep the descending order
    flat = [e for g in groups for e in g]
    assert sorted(flat) == sorted(counts)
    assert all(counts[g[0]] >= counts[g[-1]] for g in groups)


@pytest.mark.parametrize("dtype", [torch.half, torch.float])
def test_had_r_128_batch(device, dtype):
    gen = torch.Generator().manual_seed(3)
    E, B, m, d = 7, 4, 6, 256
    table = (torch.rand((E, d), generator = gen) * 2 + 0.1).half().to(device)
    ids = torch.tensor([5, 0, 6, 2], dtype = torch.long, device = device)
    x = torch.randn((B * m, d), generator = gen).to(dtype).to(device)
    for pre in (True, False):
        out = torch.empty_like(x)
        ext.had_r_128_batch(x, out, table if pre else None, None if pre else table, ids, m, 1.0)
        ref = torch.empty_like(x)
        for b in range(B):
            sc = table[ids[b]]
            ext.had_r_128(x[b * m : (b + 1) * m], ref[b * m : (b + 1) * m], sc if pre else None, None if pre else sc, 1.0)
        torch.cuda.synchronize()
        assert torch.equal(out, ref), f"pre={pre} dtype={dtype}"


@pytest.mark.parametrize("K", [2, 4, 8])
def test_reconstruct_batch(device, K):
    gen = torch.Generator().manual_seed(K)
    k, n, B = 256, 384, 5
    mats = [rand_trellis(k, n, K, gen, device) for _ in range(B)]
    ref = torch.empty((B, k, n), dtype = torch.half, device = device)
    for b, t in enumerate(mats):
        ext.reconstruct(ref[b], t, K, False, True)
    out = torch.empty((B, k, n), dtype = torch.half, device = device)
    ext.reconstruct_batch(out, ptr_table(mats, device), K, False, True)
    torch.cuda.synchronize()
    assert torch.equal(out, ref)


@pytest.mark.parametrize("interm_fp32", [False, True])
@pytest.mark.parametrize("static", [True, False])
@pytest.mark.parametrize("folded, ragged", [(False, False), (True, False), (True, True)])
@pytest.mark.parametrize("act", ["silu", "relu2", "swiglu_softcap"])
def test_batch_recon_layer_matches_per_expert(device, act, folded, ragged, static, interm_fp32):
    """ragged: the group's rows back to back, each expert with its own row count (ext.hgemm_ragged), instead of
    every expert padded to the group's largest"""
    if ragged and not getattr(ext, "HAS_HGEMM_F16ACC", False):
        pytest.skip("no ragged product in this build")
    gated = act != "relu2"
    # Softcap limits: unfolded, well inside the activations' range, so a clamp or swapped limits fail. Folded
    # weights carry their own rounding, which the tolerance below takes relative to the largest output: with
    # every activation saturated there is no large output to hide it behind, so those runs use limits the
    # activations mostly stay under (Inkling2's)
    limit, limit2 = ((4.0, 25.0) if folded else (0.25, 0.6)) if act == "swiglu_softcap" else (0.0, None)
    gen = torch.Generator().manual_seed(7)
    k, n, K = 256, 384, 4
    E, rows = 6, 200
    trell = {p: [rand_trellis(k if p != "d" else n, n if p != "d" else k, K, gen, device) for _ in range(E)]
             for p in (("g", "u", "d") if gated else ("u", "d"))}
    suh = {p: [rand_scale(k if p != "d" else n, gen, device) for _ in range(E)] for p in trell}
    svh = {p: [rand_scale(n if p != "d" else k, gen, device) for _ in range(E)] for p in trell}
    y = torch.randn((rows, k), generator = gen).half().to(device)
    # Real routing layout: each token picks TOPK distinct experts with a skewed preference, the assignments are
    # sorted by expert (testlib.moe.routing_layout), tok / w are the sorted token ids and weights, and counts /
    # starts come from the histogram
    TOPK = 2
    pref = torch.tensor([0.35, 0.3, 0.15, 0.1, 0.06, 0.04])
    sel = torch.stack([torch.multinomial(pref, TOPK, replacement = False, generator = gen) for _ in range(rows)])
    lay = routing_layout(sel, torch.rand((rows, TOPK), generator = gen).half(), E)
    tok = lay.token_sorted.to(device)
    w = lay.weight_sorted.to(device)
    counts = lay.expert_count[:E].tolist()
    starts = lay.expert_start[:E].tolist()
    flat_expert = lay.flat_e.to(device)
    inv_order = lay.inv.to(device)
    expert_start = lay.expert_start.to(device)

    # The batched tier pads every expert of a group to the group's largest row count and
    # hgemm_batched picks the fp16-accumulator kernel or cuBLAS from that padded shape; the
    # per-expert reference pads the same way so hgemm_recon makes the same choice per expert
    # (the grouping is deterministic, computed here exactly as the loop below does)
    groups = plan_groups(list(range(E)), lambda e: counts[e], batch_max = 4, ragged = ragged)
    cmax_of = {e: max(counts[g] for g in grp) for grp in groups for e in grp}

    def lin(p, e, x, out_dtype = torch.half):
        # The per-expert reconstruct path (BC_BlockSparseMLP::run_single_expert_dq):
        # had(x * suh) @ W_hat -> had -> * svh, fp32 output for the down projection
        W = torch.empty((trell[p][e].shape[0] * 16, trell[p][e].shape[1] * 16), dtype = torch.half, device = device)
        ext.reconstruct(W, trell[p][e], K, False, True)
        xh = torch.empty_like(x)
        ext.had_r_128(x, xh, suh[p][e], None, 1.0)
        rows = cmax_of[e]
        xp = torch.zeros((rows, xh.shape[1]), dtype = torch.half, device = device); xp[:xh.shape[0]] = xh
        yp = torch.empty((rows, W.shape[1]), dtype = out_dtype, device = device)
        ext.hgemm_recon(xp, W, yp)
        yy = yp[:xh.shape[0]].contiguous()
        ext.had_r_128(yy, yy, None, svh[p][e], 1.0)
        return yy

    # fp32 intermediates (gemma4): gate / up outputs in fp32, the activation kernel writes fp16
    idt = torch.float if interm_fp32 else torch.half
    ref = torch.zeros((rows, k), dtype = torch.float, device = device)
    for e in range(E):
        idx = tok[starts[e] : starts[e] + counts[e]]
        x = y.index_select(0, idx)
        u = lin("u", e, x, idt)
        a = torch.empty((u.shape[0], u.shape[1]), dtype = torch.half, device = device) if interm_fp32 else u
        if gated:
            g = lin("g", e, x, idt)
            if act == "swiglu_softcap":
                ext.softcap_swiglu_mul(g, u, a, limit, limit2)
            else:
                ext.silu_mul(g, u, a, 0.0)
        else:
            ext.relu_mul(u, u, a, 0.0)
        d = lin("d", e, a, torch.float)
        ref.index_add_(0, idx, d * w[starts[e] : starts[e] + counts[e]].float().unsqueeze(1))

    scales = {p: (suh[p], svh[p]) for p in trell}
    layer = BatchReconLayer((k, n, K) if gated else None, (k, n, K), (n, k, K),
                            (False, True), (False, True), (False, True),
                            act, limit, device, scales, folded = folded, interm_fp32 = interm_fp32,
                            act_limit2 = limit2, ragged = ragged, int8 = False)
    assert layer.ragged == ragged
    y_ext = torch.cat([y, torch.zeros((1, k), dtype = torch.half, device = device)])
    out_ext = torch.zeros((rows + 1, k), dtype = torch.float, device = device)
    tok_ext = torch.cat([tok, torch.full((1,), rows, dtype = tok.dtype, device = device)])
    w_ext = torch.cat([w, torch.zeros((1,), dtype = torch.half, device = device)])
    if static:
        layer.set_static_pointers(*[ptr_table(trell[p], device) if p in trell else None for p in ("g", "u", "d")])
    outs = {}
    for slot_mode in (False, True):
        out_ext.zero_()
        if slot_mode:
            # Slot layout as BlockSparseMLP builds it: each group's experts at the offsets the layer gives
            # (cmax rows each, or their own count when ragged), groups back to back; kind 2 = unweighted, the
            # gather applies the routing weight
            n_slots = sum(layer.layout([counts[e] for e in grp])[1] for grp in groups)
            scratch = torch.full((n_slots, k), float("nan"), dtype = torch.float, device = device)
            base = torch.zeros(E, dtype = torch.long); kind = torch.zeros(E, dtype = torch.long)
            slot = 0
            for grp in groups:
                offs, rows_g = layer.layout([counts[e] for e in grp])
                for b, e in enumerate(grp):
                    base[e] = slot + offs[b]; kind[e] = 2
                slot += rows_g
            base, kind = base.to(device), kind.to(device)
        slot = 0
        for grp in groups:
            ptrs = None if static else tuple(
                [trell[p][e].data_ptr() for e in grp] if p in trell else None for p in ("g", "u", "d"))
            out_slab = None
            if slot_mode:
                rows_g = layer.layout([counts[e] for e in grp])[1]; out_slab = scratch[slot : slot + rows_g]; slot += rows_g
            layer.run_group(y_ext, out_ext, tok_ext, w_ext, grp, [starts[e] for e in grp], [counts[e] for e in grp],
                            ptrs = ptrs, out_slab = out_slab)
        if slot_mode:
            ext.exl3_moe_gather(out_ext[:rows], scratch, flat_expert, inv_order, expert_start, base, kind, w)
        torch.cuda.synchronize()
        outs[slot_mode] = out_ext[:rows].clone()
    # Slot mode sums each token's contributions in k order, the loop in expert order: same fp32
    # terms, different order, so equal to fp32 rounding but not bit-exact
    d = (outs[True] - outs[False]).abs().max().item()
    assert d <= 1e-5 * ref.abs().max().item(), f"slot mode vs loop: {d}"
    err = (outs[True] - ref).abs().max().item()
    scale = ref.abs().max().item()
    # Unfolded: same arithmetic as the reference up to GEMM algorithm choice (cuBLAS batched vs single can differ
    # in accumulation order on some devices); folded weights round to fp16 after the Hadamard. Mutations (swapped
    # scale tables, scrambled ids) fail these by orders of magnitude
    tol = (4e-3 if folded else 5e-4) * scale + 1e-3
    assert err <= tol, f"max abs err {err} vs scale {scale} (folded {folded})"


def _device_still_works(device):
    # A launch error left pending by the call would surface in the next unrelated launch
    y = torch.ones(4, device = device) * 2
    torch.cuda.synchronize(device)
    assert y.sum().item() == 8


@pytest.mark.parametrize("fn", ["reconstruct_batch", "reconstruct_had_batch"])
@pytest.mark.parametrize("B, k, n", [(0, 128, 256), (2, 0, 256), (2, 128, 0)])
@torch.inference_mode()
def test_empty_reconstruct_batched(device, fn, B, k, n):
    """No matrices, rows or columns: a no-op; shape checks still apply"""
    out = torch.empty((B, k, n), dtype = torch.half, device = device)
    mats = [torch.zeros((k // 16, n // 16, 64), dtype = torch.int16, device = device) for _ in range(B)]
    ptrs = ptr_table(mats, device) if B else torch.empty(0, dtype = torch.long, device = device)

    def call(o):
        if fn == "reconstruct_batch":
            ext.reconstruct_batch(o, ptrs, 4, False, True)
        else:
            ext.reconstruct_had_batch(o, ptrs, ptrs, ptrs, 4, False, True)

    call(out)
    with pytest.raises(RuntimeError, match = "divisible by 128"):
        call(torch.empty((B, k, 100), dtype = torch.half, device = device))
    with pytest.raises(RuntimeError, match = "incorrect datatype"):
        call(out.float())
    _device_still_works(device)


@pytest.mark.parametrize("dtype", [torch.half, torch.float])
@pytest.mark.parametrize("rows, cols", [(0, 256), (6, 0), (0, 0)])
@torch.inference_mode()
def test_empty_had_r_128(device, dtype, rows, cols):
    """Elementwise over 128-blocks: zero rows or blocks is a no-op; dtype and divisibility still checked"""
    x = torch.empty((rows, cols), dtype = dtype, device = device)
    out = torch.empty_like(x)
    sc = torch.ones(cols, dtype = torch.half, device = device)
    ext.had_r_128(x, out, None, None, 1.0)
    ext.had_r_128(x, out, sc, None, 1.0)
    with pytest.raises(RuntimeError, match = "incorrect datatype"):
        ext.had_r_128(x, out.bfloat16(), None, None, 1.0)
    with pytest.raises(RuntimeError, match = "divisible by 128"):
        ext.had_r_128(torch.empty((rows, 100), dtype = dtype, device = device),
                      torch.empty((rows, 100), dtype = dtype, device = device), None, None, 1.0)
    table = torch.ones((3, cols), dtype = torch.half, device = device)
    ids = torch.zeros(4, dtype = torch.long, device = device)
    m = 3 if rows else 1
    xb = torch.empty((rows // m * m, cols), dtype = dtype, device = device)
    ext.had_r_128_batch(xb, torch.empty_like(xb), table, None, ids, m, 1.0)
    with pytest.raises(RuntimeError, match = "incorrect datatype"):
        ext.had_r_128_batch(xb, torch.empty_like(xb).bfloat16(), table, None, ids, m, 1.0)
    _device_still_works(device)


@pytest.mark.parametrize("dtype", [torch.half, torch.float])
@pytest.mark.parametrize("m, k, n", [(0, 64, 128), (5, 64, 0), (5, 0, 128), (0, 0, 0)])
@torch.inference_mode()
def test_empty_hgemm(device, dtype, m, k, n):
    """hgemm / hgemm_recon / hgemm_batched: no rows or columns is a no-op, an empty reduction (k = 0) writes zeros
    (also into a strided output, leaving its padding alone)"""
    a = torch.randn((m, k), device = device).half()
    b = torch.randn((k, n), device = device).half()
    for fn in (ext.hgemm, ext.hgemm_recon):
        store = torch.full((max(m, 1), n + 8), 3.0, dtype = dtype, device = device)
        c = store[:m, :n]
        fn(a, b, c)
        torch.cuda.synchronize(device)
        assert (c == (0.0 if k == 0 else 3.0)).all()
        assert (store[:, n:] == 3.0).all()
        _device_still_works(device)
    a3 = a.unsqueeze(0).repeat(2, 1, 1)
    b3 = b.unsqueeze(0).repeat(2, 1, 1)
    c3 = torch.full((2, m, n), 3.0, dtype = dtype, device = device)
    ext.hgemm_batched(a3, b3, c3)
    torch.cuda.synchronize(device)
    assert (c3 == (0.0 if k == 0 else 3.0)).all()
    ext.hgemm_batched(a3[:0], b3[:0], c3[:0])
    with pytest.raises(RuntimeError, match = "incorrect datatype"):
        ext.hgemm(a.float(), b, c3[0])
    with pytest.raises(RuntimeError, match = "incompatible shapes"):
        ext.hgemm_batched(a3, b3[:1], c3)
    _device_still_works(device)


@pytest.mark.parametrize("dim", [256, 260])   # vectorized (dim % 8 == 0) and scalar fallback
@torch.inference_mode()
def test_exl3_moe_rows_padded(device, dim):
    gen = torch.Generator().manual_seed(dim)
    tokens = 64
    x = torch.randn((tokens, dim), generator = gen).half().to(device)
    starts = torch.tensor([0, 5, 19, 20], dtype = torch.long, device = device)
    counts = torch.tensor([5, 14, 1, 9], dtype = torch.long, device = device)
    total = int(counts.sum().item())
    tok_sorted = torch.randint(0, tokens, (total,), generator = gen, dtype = torch.long).to(device)
    cmax = int(counts.max().item())
    B = len(counts)
    out = torch.full((B, cmax, dim), 7.0, dtype = torch.half, device = device)
    ext.exl3_moe_rows(x, tok_sorted, starts, counts, out.view(B * cmax, dim), cmax)
    for b in range(B):
        s, c = int(starts[b]), int(counts[b])
        assert torch.equal(out[b, :c], x.index_select(0, tok_sorted[s : s + c]))
        if c < cmax:
            assert (out[b, c:] == 0).all()
    _device_still_works(device)


@pytest.mark.parametrize("K", [2, 3, 4, 8])
@pytest.mark.parametrize("cb", [(False, True), (True, False)])
@torch.inference_mode()
def test_reconstruct_int8_batch(device, K, cb):
    gen = torch.Generator().manual_seed(K * 17 + int(cb[0]))
    k, n, B = 256, 384, 5
    mats = [rand_trellis(k, n, K, gen, device) for _ in range(B)]
    ref = torch.empty((B, n, k), dtype = torch.int8, device = device)
    ws_ref = None
    for b, t in enumerate(mats):
        ws_ref = ext.reconstruct_int8_slice(ref[b], t, K, cb[0], cb[1], 0)
    out = torch.empty((B, n, k), dtype = torch.int8, device = device)
    ws_out = ext.reconstruct_int8_batch(out, ptr_table(mats, device), K, cb[0], cb[1])
    torch.cuda.synchronize(device)
    assert ws_out == ws_ref
    assert torch.equal(out, ref)


@pytest.mark.parametrize("out_dtype", [torch.half, torch.float])
@torch.inference_mode()
def test_igemm_had_ragged_matches_single(device, out_dtype):
    if not getattr(ext, "HAS_IGEMM_RAGGED", False):
        pytest.skip("igemm_had_ragged not in this build")
    gen = torch.Generator().manual_seed(42 + int(out_dtype == torch.float))
    counts = [1, 17, 64, 65, 131]
    B, R, K, N = len(counts), sum(counts), 256, 384
    a = torch.randint(-127, 128, (R, K), generator = gen, dtype = torch.int8).to(device)
    b = torch.randint(-127, 128, (B, N, K), generator = gen, dtype = torch.int8).to(device)
    rs = (torch.rand((R,), generator = gen) * 0.2 + 0.01).float().to(device)
    svhs = [rand_scale(N, gen, device) for _ in range(B)]
    svh_ptrs = ptr_table(svhs, device)
    w_scale = 0.03125

    ref = torch.empty((R, N), dtype = out_dtype, device = device)
    r0 = 0
    for e, c in enumerate(counts):
        ext.igemm_had_dequant(a[r0 : r0 + c], b[e], ref[r0 : r0 + c], rs[r0 : r0 + c], svhs[e], w_scale)
        r0 += c

    got = torch.empty((R, N), dtype = out_dtype, device = device)
    ext.igemm_had_ragged(a, b, got, rs, svh_ptrs, w_scale, counts)
    torch.cuda.synchronize(device)
    assert torch.equal(got, ref)


@pytest.mark.parametrize("cb", [(False, True), (True, False)])
@pytest.mark.parametrize("scratch_dtype", [torch.float, torch.half])
@torch.inference_mode()
def test_batch_recon_int8_ragged_matches_per_expert(device, cb, scratch_dtype):
    if not getattr(ext, "HAS_IGEMM_RAGGED", False):
        pytest.skip("igemm_had_ragged not in this build")
    gen = torch.Generator().manual_seed(91 + int(cb[0]) * 7 + int(scratch_dtype == torch.half))
    k, n, K = 256, 384, 3
    E, rows = 6, 320
    trell = {p: [rand_trellis(k if p != "d" else n, n if p != "d" else k, K, gen, device) for _ in range(E)]
             for p in ("g", "u", "d")}
    suh = {p: [rand_scale(k if p != "d" else n, gen, device) for _ in range(E)] for p in trell}
    svh = {p: [rand_scale(n if p != "d" else k, gen, device) for _ in range(E)] for p in trell}
    y = torch.randn((rows, k), generator = gen).half().to(device) * 0.5

    TOPK = 2
    pref = torch.tensor([0.35, 0.25, 0.18, 0.12, 0.06, 0.04])
    sel = torch.stack([torch.multinomial(pref, TOPK, replacement = False, generator = gen) for _ in range(rows)])
    lay = routing_layout(sel, torch.rand((rows, TOPK), generator = gen).half(), E)
    tok = lay.token_sorted.to(device)
    w = lay.weight_sorted.to(device)
    counts = lay.expert_count[:E].tolist()
    starts = lay.expert_start[:E].tolist()
    flat_expert = lay.flat_e.to(device)
    inv_order = lay.inv.to(device)
    expert_start = lay.expert_start.to(device)

    def lin_ref(p, e, x, out_dtype = torch.half):
        W = torch.empty((trell[p][e].shape[0] * 16, trell[p][e].shape[1] * 16), dtype = torch.half, device = device)
        ext.reconstruct(W, trell[p][e], K, cb[0], cb[1])
        xh = torch.empty_like(x)
        ext.had_r_128(x, xh, suh[p][e], None, 1.0)
        yy = torch.empty((x.shape[0], W.shape[1]), dtype = out_dtype, device = device)
        ext.hgemm_recon(xh, W, yy)
        ext.had_r_128(yy, yy, None, svh[p][e], 1.0)
        return yy

    ref = torch.zeros((rows, k), dtype = torch.float, device = device)
    for e in range(E):
        if counts[e] == 0:
            continue
        idx = tok[starts[e] : starts[e] + counts[e]]
        x = y.index_select(0, idx)
        u = lin_ref("u", e, x, torch.half)
        g = lin_ref("g", e, x, torch.half)
        ext.silu_mul(g, u, u, 0.0)
        d = lin_ref("d", e, u, torch.float)
        ref.index_add_(0, idx, d * w[starts[e] : starts[e] + counts[e]].float().unsqueeze(1))

    scales = {p: (suh[p], svh[p]) for p in trell}
    layer = BatchReconLayer((k, n, K), (k, n, K), (n, k, K), cb, cb, cb,
                            "silu", 0.0, device, scales, ragged = True, int8 = True)
    assert layer.int8_ragged
    layer.set_static_pointers(*[ptr_table(trell[p], device) for p in ("g", "u", "d")])
    groups = layer.plan([e for e in range(E) if counts[e] > 0], lambda e: counts[e])

    n_slots = sum(layer.layout([counts[e] for e in grp])[1] for grp in groups)
    scratch = torch.empty((n_slots, k), dtype = scratch_dtype, device = device)
    base = torch.zeros(E, dtype = torch.long)
    kind = torch.zeros(E, dtype = torch.long)
    slot = 0
    for grp in groups:
        offs, rows_g = layer.layout([counts[e] for e in grp])
        for b, e in enumerate(grp):
            base[e] = slot + offs[b]
            kind[e] = 2
        slot += rows_g
    base, kind = base.to(device), kind.to(device)

    out = torch.zeros((rows, k), dtype = torch.float, device = device)
    out_ext = torch.zeros((rows + 1, k), dtype = torch.float, device = device)
    slot = 0
    for grp in groups:
        rows_g = layer.layout([counts[e] for e in grp])[1]
        layer.run_group(y, out_ext, tok, w, grp, [starts[e] for e in grp], [counts[e] for e in grp],
                        out_slab = scratch[slot : slot + rows_g])
        slot += rows_g
    ext.exl3_moe_gather(out, scratch, flat_expert, inv_order, expert_start, base, kind, w)
    torch.cuda.synchronize(device)

    cos = torch.nn.functional.cosine_similarity(out.flatten(), ref.flatten(), dim = 0).item()
    assert cos > 0.998, f"INT8 ragged MoE cosine similarity too low: {cos}"
    rel = (out - ref).norm().item() / (ref.norm().item() + 1e-6)
    assert rel < 0.05, f"INT8 ragged MoE relative L2 error too high: {rel}"

    if layer.int8_fused_online:
        from exllamav3.modules import moe_batch_recon as mbr_mod
        prev = mbr_mod.RECON_FUSED_I8
        mbr_mod.RECON_FUSED_I8 = False
        try:
            legacy_layer = BatchReconLayer((k, n, K), (k, n, K), (n, k, K), cb, cb, cb,
                                           "silu", 0.0, device, scales, ragged = True, int8 = True)
            assert legacy_layer.int8_ragged and not legacy_layer.int8_fused_online
            legacy_layer.set_static_pointers(*[ptr_table(trell[p], device) for p in ("g", "u", "d")])
            leg_groups = legacy_layer.plan([e for e in range(E) if counts[e] > 0], lambda e: counts[e])
            leg_slots = sum(legacy_layer.layout([counts[e] for e in grp])[1] for grp in leg_groups)
            leg_scratch = torch.empty((leg_slots, k), dtype = scratch_dtype, device = device)
            leg_base = torch.zeros(E, dtype = torch.long)
            leg_kind = torch.zeros(E, dtype = torch.long)
            slot = 0
            for grp in leg_groups:
                offs, rows_g = legacy_layer.layout([counts[e] for e in grp])
                for b, e in enumerate(grp):
                    leg_base[e] = slot + offs[b]
                    leg_kind[e] = 2
                slot += rows_g
            out_legacy = torch.zeros((rows, k), dtype = torch.float, device = device)
            slot = 0
            for grp in leg_groups:
                rows_g = legacy_layer.layout([counts[e] for e in grp])[1]
                legacy_layer.run_group(y, out_ext, tok, w, grp, [starts[e] for e in grp], [counts[e] for e in grp],
                                       out_slab = leg_scratch[slot : slot + rows_g])
                slot += rows_g
            ext.exl3_moe_gather(out_legacy, leg_scratch, flat_expert, inv_order, expert_start,
                                leg_base.to(device), leg_kind.to(device), w)
            torch.cuda.synchronize(device)
        finally:
            mbr_mod.RECON_FUSED_I8 = prev
        assert torch.equal(out, out_legacy), "online-decoded INT8 ragged MoE must match legacy path bit-for-bit"


@torch.inference_mode()
def test_int8_ragged_edge_cases(device):
    if not getattr(ext, "HAS_IGEMM_RAGGED", False):
        pytest.skip("igemm_had_ragged not in this build")
    # Large Hadamard sum (~72408 > fp16 max 65504) must quantize cleanly to +127 without fp16 overflow
    cols = 128
    x = torch.full((1, cols), 6400.0, dtype = torch.half, device = device)
    suh = torch.ones((cols,), dtype = torch.half, device = device)
    tok = torch.zeros((1,), dtype = torch.long, device = device)
    seg_start = torch.zeros((1,), dtype = torch.long, device = device)
    seg_offsets = torch.tensor([0, 1], dtype = torch.long, device = device)
    suh_ptrs = ptr_table([suh], device)
    xq = torch.empty((1, cols), dtype = torch.int8, device = device)
    rs = torch.empty((1,), dtype = torch.float, device = device)
    ext.had_r_128_quant_int8_moe_rows(x, tok, seg_start, seg_offsets, suh_ptrs, xq, rs, None, None, None, 1.0)
    torch.cuda.synchronize(device)
    assert int(xq[0, 0].item()) == 127
    assert torch.isfinite(rs).all()

    # Misaligned output row stride must be rejected cleanly before kernel launch
    a = torch.zeros((2, 128), dtype = torch.int8, device = device)
    b = torch.zeros((1, 128, 128), dtype = torch.int8, device = device)
    y_bad = torch.empty((2, 129), dtype = torch.float, device = device)[:, :128]
    rs2 = torch.ones((2,), dtype = torch.float, device = device)
    with pytest.raises(RuntimeError, match = "aligned"):
        ext.igemm_had_ragged(a, b, y_bad, rs2, suh_ptrs, 1.0, [2])
    _device_still_works(device)


@pytest.mark.cc(8, 0)
@pytest.mark.parametrize("bm_tile", [32, 64])
@pytest.mark.parametrize("rate_cb", [(3, True, False), (4, False, True), (2.5, False, True), (5, True, False)])
@pytest.mark.parametrize("out_dtype", [torch.half, torch.float])
@pytest.mark.parametrize("k", [64, 128, 192, 256])
@torch.inference_mode()
def test_exl3_igemm_had_ragged_bit_exact(device, bm_tile, rate_cb, out_dtype, k):
    if not getattr(ext, "HAS_EXL3_IGEMM_RAGGED", False):
        pytest.skip("exl3_igemm_had_ragged not in this build")
    K_rate, mcg, mul1 = rate_cb
    n = 256
    counts = [1, 17, 32, 33, 64, 65, 128, 137]
    B = len(counts)
    R = sum(counts)
    g = torch.Generator(device = device).manual_seed(42 + bm_tile + k)

    packed_w = int(round(16 * K_rate))
    trellises = [
        torch.randint(-32768, 32768, (k // 16, n // 16, packed_w), dtype = torch.int16, device = device, generator = g)
        for _ in range(B)
    ]
    svhs = [
        (torch.randint(0, 2, (n,), device = device, generator = g) * 2 - 1).to(torch.half)
        for _ in range(B)
    ]
    t_ptrs = ptr_table(trellises, device)
    svh_ptrs = ptr_table(svhs, device)

    a = torch.randint(-127, 128, (R, k), dtype = torch.int8, device = device, generator = g)
    rs = torch.rand((R,), dtype = torch.float, device = device, generator = g) * 0.5 + 0.05

    # Reference: reconstruct_int8_batch + igemm_had_ragged (note reconstruct_int8_batch requires k % 128 == 0,
    # so for odd-64 K (k=64, 192) pad K up to a multiple of 128 with zero-valued input columns)
    if k % 128 == 0:
        b_i8 = torch.empty((B, n, k), dtype = torch.int8, device = device)
        w_scale = ext.reconstruct_int8_batch(b_i8, t_ptrs, K_rate, mcg, mul1)
        ref = torch.empty((R, n), dtype = out_dtype, device = device)
        ext.igemm_had_ragged(a, b_i8, ref, rs, svh_ptrs, w_scale, counts)
    else:
        pad_k = 64
        trellises_pad = [
            torch.cat([t, torch.zeros((pad_k // 16, n // 16, packed_w), dtype = torch.int16, device = device)], dim = 0).contiguous()
            for t in trellises
        ]
        b_i8 = torch.empty((B, n, k + pad_k), dtype = torch.int8, device = device)
        w_scale = ext.reconstruct_int8_batch(b_i8, ptr_table(trellises_pad, device), K_rate, mcg, mul1)
        a_pad = torch.cat([a, torch.zeros((R, pad_k), dtype = torch.int8, device = device)], dim = 1).contiguous()
        ref = torch.empty((R, n), dtype = out_dtype, device = device)
        ext.igemm_had_ragged(a_pad, b_i8, ref, rs, svh_ptrs, w_scale, counts)

    # Candidate: single-pass online-decoded exl3_igemm_had_ragged with bm_tile
    tiles_list = []
    row_acc = 0
    for e, c in enumerate(counts):
        r = 0
        while r < c:
            tiles_list.append((row_acc + r, min(bm_tile, c - r), e, 0))
            r += bm_tile
        row_acc += c
    tiles = torch.tensor(tiles_list, dtype = torch.int32, device = device)
    got = torch.empty((R, n), dtype = out_dtype, device = device)
    ext.exl3_igemm_had_ragged(a, t_ptrs, got, rs, svh_ptrs, K_rate, mcg, mul1, tiles, bm_tile)
    torch.cuda.synchronize(device)

    assert torch.equal(got, ref), (
        f"exl3_igemm_had_ragged mismatch (bm={bm_tile}, k={k}, K={K_rate}, mcg={mcg}, dtype={out_dtype}): "
        f"max_abs={(got.float() - ref.float()).abs().max().item()}"
    )


@pytest.mark.cc(8, 0)
@torch.inference_mode()
def test_exl3_igemm_had_ragged_validation(device):
    if not getattr(ext, "HAS_EXL3_IGEMM_RAGGED", False):
        pytest.skip("exl3_igemm_had_ragged not in this build")
    a = torch.zeros((4, 128), dtype = torch.int8, device = device)
    t_ptrs = torch.zeros((1,), dtype = torch.long, device = device)
    svh_ptrs = torch.zeros((1,), dtype = torch.long, device = device)
    rs = torch.ones((4,), dtype = torch.float, device = device)
    tiles = torch.tensor([[0, 4, 0, 0]], dtype = torch.int32, device = device)
    y_bad = torch.empty((4, 129), dtype = torch.float, device = device)[:, :128]
    with pytest.raises(RuntimeError, match = "aligned"):
        ext.exl3_igemm_had_ragged(a, t_ptrs, y_bad, rs, svh_ptrs, 3.0, True, False, tiles, 64)
    y_ok = torch.empty((4, 128), dtype = torch.half, device = device)
    a_unaligned = torch.zeros((4 * 128 + 1,), dtype = torch.int8, device = device)[1:].view(4, 128)
    with pytest.raises(RuntimeError, match = "aligned"):
        ext.exl3_igemm_had_ragged(a_unaligned, t_ptrs, y_ok, rs, svh_ptrs, 3.0, True, False, tiles, 64)
    with pytest.raises(RuntimeError, match = "K > 0"):
        ext.exl3_igemm_had_ragged(torch.zeros((4, 0), dtype = torch.int8, device = device), t_ptrs, y_ok, rs, svh_ptrs, 3.0, True, False, tiles, 64)
    with pytest.raises(RuntimeError, match = "N > 0"):
        ext.exl3_igemm_had_ragged(a, t_ptrs, torch.empty((4, 0), dtype = torch.half, device = device), rs, svh_ptrs, 3.0, True, False, tiles, 64)
    with pytest.raises(RuntimeError, match = "bm_tile"):
        ext.exl3_igemm_had_ragged(a, t_ptrs, y_ok, rs, svh_ptrs, 3.0, True, False, tiles, 48)
    with pytest.raises(RuntimeError, match = "bm_tile"):
        ext.exl3_igemm_had_ragged(a, t_ptrs, y_ok, rs, svh_ptrs, 3.0, True, False, tiles, 128)
    with pytest.raises(RuntimeError, match = "K"):
        ext.exl3_igemm_had_ragged(a, t_ptrs, y_ok, rs, svh_ptrs, 6.0, True, False, tiles, 64)
    empty_tiles = torch.empty((0, 4), dtype = torch.int32, device = device)
    with pytest.raises(RuntimeError, match = "num_tiles"):
        ext.exl3_igemm_had_ragged(a, t_ptrs, y_ok, rs, svh_ptrs, 3.0, True, False, empty_tiles, 64)
    # Malformed out-of-bounds tile descriptors must be safely skipped by the device bounds guard (no illegal access),
    # including tile_rows > BM while bm + tile_rows <= R (R=128, tile_rows=65, BM=64)
    a128 = torch.zeros((128, 128), dtype = torch.int8, device = device)
    rs128 = torch.ones((128,), dtype = torch.float, device = device)
    y128 = torch.full((128, 128), 7.0, dtype = torch.half, device = device)
    bad_tiles = torch.tensor([[0, 4, 5, 0], [-1, 4, 0, 0], [126, 4, 0, 0], [0, 65, 0, 0]], dtype = torch.int32, device = device)
    ext.exl3_igemm_had_ragged(a128, t_ptrs, y128, rs128, svh_ptrs, 3.0, True, False, bad_tiles, 64)
    torch.cuda.synchronize(device)
    assert torch.equal(y128, torch.full_like(y128, 7.0))
    _device_still_works(device)


@pytest.mark.nogpu
def test_worst_case_bytes_covers_online_int8_peak(monkeypatch):
    from exllamav3.modules import moe_batch_recon as mbr_mod
    monkeypatch.setattr(mbr_mod, "RECON_MB", 1)
    monkeypatch.setattr(mbr_mod, "RECON_MAX_ROWS", 0)
    monkeypatch.setattr(mbr_mod, "RECON_TILES", 0)
    monkeypatch.setattr(mbr_mod, "RECON_ROWS", 64)
    monkeypatch.setattr(mbr_mod, "RECON_INT8", True)
    monkeypatch.setattr(mbr_mod, "RECON_FUSED_I8", True)
    # Wide-intermediate MoE (kd=1024 > kg+ku=256) with an oversized single expert (512 rows > RECON_ROWS=64):
    # stage_act (g + u + xq_d + rs_d = 512 * (1024*2*2 + 1024 + 4) = 2.502 MiB) strictly dominates stage_gu.
    est = mbr_mod.worst_case_bytes((128, 1024, 3), (128, 1024, 3), (1024, 128, 3), False, 512, True)
    expected_act = 512 * (1024 * 2 * 2 + 1024 + 4)
    assert est >= expected_act, f"worst_case_bytes underestimated oversized online INT8 peak: {est} < {expected_act}"
    # With INT8 disabled, single oversized FP16 ragged expert must also not be truncated to RECON_ROWS=64
    monkeypatch.setattr(mbr_mod, "RECON_INT8", False)
    est_fp16 = mbr_mod.worst_case_bytes((128, 1024, 3), (128, 1024, 3), (1024, 128, 3), False, 512, True)
    assert est_fp16 >= 512 * (128 * 2 + 1024 * 2 * 2), f"worst_case_bytes underestimated FP16 single expert: {est_fp16}"


@pytest.mark.cuda_only
def test_device_plan_keeps_expert_boundaries_and_partial_tiles(device):
    from exllamav3.modules.moe_device_plan import device_plan

    counts = [0, 1, 16, 17, 32, 33, 48, 49, 63, 64, 65, 0, 127, 129, 4096]
    tables, tiles = device_plan(torch.tensor(counts + [0], device = device), sum(counts), 48)
    starts = [0]
    light = [0]
    expected = []
    for e, n in enumerate(counts):
        if n > 48:
            expected.extend([starts[-1] + r, min(n - r, 64), e, 0] for r in range(0, n, 64))
        starts.append(starts[-1] + n)
        light.append(light[-1] + (n if n <= 48 else 0))
    assert tables[0, :-1].tolist() == light[:-1]
    assert tables[1].tolist() == starts
    assert tables[2, :-1].tolist() == [int(0 < n <= 48) for n in counts]
    assert tables[3, :-1].tolist() == [2 * int(n > 48) for n in counts]
    assert tiles[tiles[:, 1] > 0].tolist() == expected
