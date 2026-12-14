"""
Tests for test-time MoE expert reduction and norm rescaling ("Watch Your Norms", arXiv:2612.13386):
- Token alpha (Eq. 4): normalize weights over the training-time top-k set while emitting only top-r
  experts across routing_std (fp16 and fp32 logits, scalar and Tensor-Core fast prefill paths),
  routing_std_bias, routing_dots (sigmoid), routing_sqrtsp, and routing_ds3 (group-limited).
- Global alpha (Eq. 3): rescale top-r renormalized weights by scalar alpha, and for post-norm MoEs
  (e.g. Gemma4 with routed_post_norm) apply global alpha or token alpha after routed_post_norm.
- Bit-exact equivalence between norm_k=0/weight_scale=1.0 and native full top-k routing, and
  consistency between bsz=1, decode-batch, and fast Tensor-Core prefill paths.
"""
import pytest
import torch
import torch.nn.functional as F

from exllamav3.ext import exllamav3_ext as ext
from exllamav3.modules.block_sparse_mlp import BlockSparseMLP
from exllamav3.modules.block_sparse_mlp_routing import (
    routing_dots,
    routing_ds3,
    routing_sqrtsp,
    routing_std,
    routing_std_bias,
)
from tests.testlib.routing import clear_rows, make_cfg, same_sel


def _make_std_cfg(hdim, E, r, k_orig, device, *, f32=True, bias=None, mode="none", alpha=1.0, per_expert_scale=None, seed=None):
    cfg = make_cfg(hdim, E, r, device, seed=(hdim + E + r) if seed is None else seed, bias=bias)
    if f32:
        cfg.logits_dtype = torch.float
        cfg.router_logits_bsz1 = torch.empty(1, E, dtype=torch.float, device=device)
    cfg.per_expert_scale = per_expert_scale
    cfg.orig_num_experts_per_tok = k_orig
    if mode == "token" and r < k_orig:
        cfg.norm_k = k_orig
        cfg.weight_scale = 1.0
    elif mode == "global":
        cfg.norm_k = 0
        cfg.weight_scale = alpha
    else:
        cfg.norm_k = 0
        cfg.weight_scale = 1.0
    return cfg


@pytest.mark.parametrize("f32", [False, True], ids=["fp16", "fp32"])
@pytest.mark.parametrize("with_bias", [False, True], ids=["nobias", "bias"])
@pytest.mark.parametrize("mode,alpha", [("none", 1.0), ("token", 1.0), ("global", 0.70)])
@torch.inference_mode()
def test_routing_std_expert_reduction(device, f32, with_bias, mode, alpha):
    hdim, E, k_orig, r = 512, 256, 8, 4
    g = torch.Generator().manual_seed(42)
    bias = ((torch.rand(E, generator=g) - 0.5) * 0.5).half().to(device) if with_bias else None
    cfg = _make_std_cfg(hdim, E, r, k_orig, device, f32=f32, bias=bias, mode=mode, alpha=alpha)
    fn = routing_std_bias if with_bias else routing_std

    # Exercise bsz=1 (GEMV), bsz=8 (decode), and bsz=128 (fast Tensor-Core prefill for f32)
    n_clear = n_rows = 0
    for R in (1, 8, 128):
        y = torch.randn((R, hdim), generator=torch.Generator().manual_seed(100 + R)).half().to(device)
        sel, w = fn(R, cfg, y, {})
        sel, w = sel.clone(), w.clone()
        assert sel.shape == (R, r) and w.shape == (R, r)

        ref = y.double() @ cfg.gate_tensor.double()
        if bias is not None:
            ref = ref + bias.double()
        top_k_vals, top_k_idx = torch.topk(ref, k_orig, dim=-1)
        ref_r_idx = top_k_idx[:, :r]

        tol_margin = 1e-4 if f32 else 2e-2
        clear = clear_rows(ref, r, tol_margin) & clear_rows(ref, k_orig, tol_margin)
        n_clear += int(clear.sum().item())
        n_rows += R
        if clear.any():
            assert same_sel(sel, ref_r_idx)[clear].all()

        # Reference weights matching Eq. (1)-(4) of arXiv:2612.13386
        full_probs = torch.softmax(ref, dim=-1)
        w_r = full_probs.gather(1, sel)
        sum_r = w_r.sum(dim=-1, keepdim=True)
        sum_k = full_probs.gather(1, top_k_idx).sum(dim=-1, keepdim=True)
        if mode == "token":
            # Eq. (4): alpha_tok * (w_i / sum_r) == w_i / sum_k
            ref_w = w_r / sum_k
            # Verify explicit product identity matches
            alpha_tok = sum_r / sum_k
            assert torch.allclose(ref_w, alpha_tok * (w_r / sum_r), atol=1e-12)
            assert (w.float().sum(dim=-1) <= 1.005).all()
        elif mode == "global":
            # Eq. (3): alpha * (w_i / sum_r)
            ref_w = alpha * (w_r / sum_r)
            assert torch.allclose(w.float().sum(dim=-1), torch.full((R,), alpha, device=device), atol=5e-3)
        else:
            ref_w = w_r / sum_r
            assert torch.allclose(w.float().sum(dim=-1), torch.ones(R, device=device), atol=5e-3)

        rtol = 2 ** -9 if f32 else 2e-2
        atol = 5e-4 if f32 else 5e-3
        if clear.any():
            assert torch.allclose(w.double()[clear], ref_w[clear], rtol=rtol, atol=atol)

        # Row-count independence under deterministic scalar path
        if f32 and R > 1:
            sel_det, w_det = fn(R, cfg, y, {"backend": True})
            sel_det, w_det = sel_det.clone(), w_det.clone()
            s1, w1 = fn(1, cfg, y[:1].contiguous(), {"backend": True})
            assert torch.equal(s1[0], sel_det[0]) and torch.equal(w1[0], w_det[0])

    assert n_clear / n_rows > 0.3


@pytest.mark.parametrize("router_kind", ["dots", "sqrtsp", "ds3_group"])
@pytest.mark.parametrize("mode,alpha", [("token", 1.0), ("global", 0.75)])
@torch.inference_mode()
def test_routing_ds3_family_expert_reduction(device, router_kind, mode, alpha):
    hdim, E, k_orig, r = 256, 128, 8, 4
    g = torch.Generator().manual_seed(7)
    esb = (torch.randn(E, generator=g) * 0.1).to(device)
    scaling = 2.5
    cfg = make_cfg(hdim, E, r, device, seed=11, esb=esb, scaling=scaling)
    cfg.orig_num_experts_per_tok = k_orig
    if router_kind == "ds3_group":
        cfg.n_group = 8
        cfg.topk_group = 4
    if mode == "token":
        cfg.norm_k = k_orig
        cfg.weight_scale = 1.0
    else:
        cfg.norm_k = 0
        cfg.weight_scale = alpha

    # Native top-k (for token bit-exact comparison) and native top-r (for global scaling comparison)
    cfg_full = make_cfg(hdim, E, k_orig, device, seed=11, esb=esb, scaling=scaling)
    cfg_r_std = make_cfg(hdim, E, r, device, seed=11, esb=esb, scaling=scaling)
    if router_kind == "ds3_group":
        cfg_full.n_group = cfg_r_std.n_group = 8
        cfg_full.topk_group = cfg_r_std.topk_group = 4

    fn = {"dots": routing_dots, "sqrtsp": routing_sqrtsp, "ds3_group": routing_ds3}[router_kind]
    for R in (1, 16):
        y = torch.randn((R, hdim), generator=torch.Generator().manual_seed(20 + R)).half().to(device)
        sel, w = fn(R, cfg, y, {})
        sel, w = sel.clone(), w.clone()
        assert sel.shape == (R, r) and w.shape == (R, r)

        if mode == "token":
            # Token alpha (Eq. 4) must be bit-identical to the first r entries of full top-k routing
            sel_k, w_k = fn(R, cfg_full, y, {})
            assert torch.equal(sel, sel_k[:, :r])
            assert torch.equal(w, w_k[:, :r])
        else:
            sel_r, w_r = fn(R, cfg_r_std, y, {})
            assert torch.equal(sel, sel_r)
            assert torch.allclose(w.float(), w_r.float() * alpha, rtol=1e-2, atol=2e-3)


@pytest.mark.parametrize("E,k_orig,r", [(37, 8, 1), (64, 32, 8)])
@torch.inference_mode()
def test_routing_std_edge_shapes_and_per_expert_scale(device, E, k_orig, r):
    hdim = 128
    g = torch.Generator().manual_seed(123 + E)
    scale = (0.5 + torch.rand(E, generator=g)).to(torch.bfloat16).to(device)
    cfg_tok = _make_std_cfg(hdim, E, r, k_orig, device, f32=True, mode="token", per_expert_scale=scale, seed=123 + E)
    cfg_full = _make_std_cfg(hdim, E, k_orig, k_orig, device, f32=True, mode="none", per_expert_scale=scale, seed=123 + E)
    for R in (1, 9):
        y = torch.randn((R, hdim), generator=torch.Generator().manual_seed(50 + R)).half().to(device)
        sel, w = routing_std(R, cfg_tok, y, {})
        sel_k, w_k = routing_std(R, cfg_full, y, {})
        assert torch.equal(sel, sel_k[:, :r])
        assert torch.equal(w, w_k[:, :r])


@torch.inference_mode()
def test_post_norm_rescaling_after_rmsnorm(device):
    """Models with routed_post_norm (e.g. Gemma4) must apply global alpha and token alpha AFTER
    RMSNorm, otherwise RMSNorm rescales and erases the magnitude correction (Section 5, Eq. 3)."""
    H, E, k_orig, r = 64, 16, 8, 4
    g = torch.Generator().manual_seed(99)
    # Build minimal unquantized BlockSparseMLP with routed_post_norm (pure torch forward path)
    from exllamav3.modules.linear import Linear
    from exllamav3.modules.rmsnorm import RMSNorm

    class _DummyNorm(RMSNorm):
        def __init__(self, dim, dev):
            super().__init__(None, "norm", 1e-6, out_dtype=torch.float)
            self.weight = torch.ones(dim, dtype=torch.float, device=dev)
            self.device = dev

        def forward(self, x, params, out_dtype=None):
            xf = x.float()
            out = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * self.weight
            return out if out_dtype is None else out.to(out_dtype)

    def _lin(in_f, out_f, seed, out_dt=torch.half):
        l = Linear(None, f"l_{seed}", in_f, out_f, qmap=None, out_dtype=out_dt, pad_to=1)
        w = (torch.randn(in_f, out_f, generator=torch.Generator().manual_seed(seed)) * (in_f ** -0.5)).half().to(device)

        class _Inner:
            def __init__(self, weight, dt):
                self.weight = weight
                self.bias = None
                self.dt = dt

            def forward(self, x, params, out_dtype=None):
                y = x.half() @ self.weight
                target_dt = out_dtype if out_dtype is not None else self.dt
                return y if target_dt is None else y.to(target_dt)

        l.inner = _Inner(w, out_dt)
        l.device = device
        return l

    gates = [_lin(H, H, 100 + i) for i in range(E)]
    ups = [_lin(H, H, 200 + i) for i in range(E)]
    downs = [_lin(H, H, 300 + i, out_dt=torch.float) for i in range(E)]
    rgate = _lin(H, E, 400)

    mlp = BlockSparseMLP(
        config=None,
        key="test_moe",
        hidden_size=H,
        intermediate_size=H,
        num_experts=E,
        num_experts_per_tok=k_orig,
        routing_gate=rgate,
        gates=gates,
        ups=ups,
        downs=downs,
        routed_post_norm=_DummyNorm(H, device),
        router_dtype=torch.float,
        out_dtype=torch.float,
    )
    mlp.device = device
    mlp.load_routing()

    x = torch.randn((1, 5, H), generator=g).half().to(device)
    mlp.set_expert_reduction(top_k=r, norm_mode="none", norm_alpha=1.0)
    out_std = mlp.forward(x, {}).clone()

    alpha = 0.85
    mlp.set_expert_reduction(top_k=r, norm_mode="global", norm_alpha=alpha)
    out_glob = mlp.forward(x, {}).clone()
    assert torch.allclose(out_glob, out_std * alpha, rtol=1e-4, atol=1e-5)

    mlp.set_expert_reduction(top_k=r, norm_mode="token", norm_alpha=1.0)
    out_tok = mlp.forward(x, {}).clone()
    logits = x.view(-1, H).float() @ rgate.inner.weight.float()
    top_k_vals = torch.topk(logits, k_orig, dim=-1).values
    probs = torch.softmax(top_k_vals, dim=-1)
    expected_alpha = probs[:, :r].sum(dim=-1, keepdim=True).view(1, 5, 1)
    assert torch.allclose(out_tok, out_std * expected_alpha, rtol=1e-4, atol=1e-5)


@torch.inference_mode()
def test_validation_fast_fail(device):
    H, E, k_orig = 128, 16, 8
    cfg = _make_std_cfg(H, E, 4, k_orig, device, f32=True)
    y = torch.randn((2, H), dtype=torch.half, device=device)
    logits = torch.empty((2, E), dtype=torch.float, device=device)
    sel = torch.empty((2, 4), dtype=torch.long, device=device)
    w = torch.empty((2, 4), dtype=torch.half, device=device)
    # negative norm_k, norm_k < K, and norm_k > num_experts must fail fast in CUDA extension
    for bad_nk in (-1, 2, 20):
        with pytest.raises(RuntimeError):
            ext.routing_std(y, cfg.gate_tensor, logits, sel, w, None, cfg.gate_tensor.T.contiguous(), None, None, None, bad_nk, 1.0)

    # In-place reduction must keep _bszn_cap() * r <= loaded scratch rows and enforce _loaded_k_cap < k_orig
    mlp = BlockSparseMLP(
        config=None, key="cap_test", hidden_size=128, intermediate_size=128,
        num_experts=16, num_experts_per_tok=10, routing_gate=None,
    )
    mlp._loaded_k_cap = 8
    mlp._loaded_bszn_rows = min(32, 256 // 10) * 10  # 250
    mlp.set_expert_reduction(top_k=8, norm_mode="token", norm_alpha=1.0)
    assert mlp._bszn_cap() * 8 <= 250
    with pytest.raises(ValueError, match="loaded buffer capacity"):
        mlp.set_expert_reduction(top_k=9, norm_mode="token", norm_alpha=1.0)
    for bad_k in (11, True, 4.5):
        with pytest.raises(ValueError):
            mlp.set_expert_reduction(top_k=bad_k, norm_mode="token", norm_alpha=1.0)
    with pytest.raises(ValueError):
        mlp.set_expert_reduction(top_k=6, norm_mode="invalid", norm_alpha=1.0)
    for bad_a in (0.0, -0.5, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            mlp.set_expert_reduction(top_k=6, norm_mode="global", norm_alpha=bad_a)

    # unload() must reset reduction state so a subsequent default load restores native k
    mlp.unload()
    assert mlp.num_experts_per_tok == 10 and mlp.moe_norm_mode == "none" and mlp.moe_norm_alpha == 1.0
    assert mlp._loaded_k_cap is None and mlp._loaded_bszn_rows is None


def test_model_lifecycle_config_resolution_and_cache_identity():
    from types import SimpleNamespace
    from exllamav3.generator.disk_cache import cache_fingerprint
    from exllamav3.model.config import InferParams
    from exllamav3.model.model import Model

    # 1. InferParams draft vs trunk resolution matrix (including external draft reset on 0)
    ip = InferParams()
    ip.moe_top_k, ip.moe_norm_mode, ip.moe_norm_alpha = 4, "global", 0.7
    ip.draft_moe_top_k, ip.draft_moe_norm_mode, ip.draft_moe_norm_alpha = 0, None, None
    assert ip.resolve_moe_reduction("text") == (4, "global", 0.7)
    assert ip.resolve_moe_reduction("draft") == (0, "none", 1.0)
    draft_ip = InferParams()
    draft_ip.moe_top_k, draft_ip.moe_norm_mode, draft_ip.moe_norm_alpha = 4, "global", 0.7
    ip.apply_draft_moe_reduction(draft_ip)
    assert (draft_ip.moe_top_k, draft_ip.moe_norm_mode, draft_ip.moe_norm_alpha) == (0, "none", 1.0)

    ip.draft_moe_top_k = -1
    assert ip.resolve_moe_reduction("draft") == (4, "global", 0.7)
    ip.draft_moe_top_k = 2
    assert ip.resolve_moe_reduction("draft") == (2, "none", 1.0)
    ip.draft_moe_top_k = -2
    with pytest.raises(ValueError):
        ip.resolve_moe_reduction("draft")

    # 2. Atomic Model.set_moe_expert_reduction + TP fast-fail + disk_cache fingerprint isolation
    m1 = BlockSparseMLP(config=None, key="l0", hidden_size=64, intermediate_size=64, num_experts=16, num_experts_per_tok=8, routing_gate=None)
    m2 = BlockSparseMLP(config=None, key="l1", hidden_size=64, intermediate_size=64, num_experts=16, num_experts_per_tok=4, routing_gate=None)
    model = Model.__new__(Model)
    model.modules = [m1, m2]
    model.config = SimpleNamespace(config_dict={}, directory=None)
    model.loaded_tp = False

    # Fails on l1 (6 > 4) without leaving l0 mutated
    with pytest.raises(ValueError):
        model.set_moe_expert_reduction(top_k=6, norm_mode="token")
    assert m1.num_experts_per_tok == 8 and m1.moe_norm_mode == "none"

    cache = SimpleNamespace(model=model, layers={})
    fp_native, parts_native = cache_fingerprint([cache], [], 0)
    assert "moe_reduction" not in parts_native["caches"][0]

    model.set_moe_expert_reduction(top_k=4, norm_mode="token")
    fp_tok, parts_tok = cache_fingerprint([cache], [], 0)
    assert "moe_reduction" in parts_tok["caches"][0] and fp_tok != fp_native

    model.set_moe_expert_reduction(top_k=4, norm_mode="global", norm_alpha=0.7)
    fp_glb, _ = cache_fingerprint([cache], [], 0)
    assert fp_glb != fp_tok and fp_glb != fp_native

    # 3. Job.prepare_for_queue isolates salt_hash & page_hashes across active reduction configs
    from exllamav3.constants import PAGE_SIZE
    from exllamav3.generator.job import Job
    from exllamav3.generator.pagetable import cache_salt_hash

    gen = SimpleNamespace(
        model=model,
        draft_model=None,
        pagetable=SimpleNamespace(max_pages=64),
        max_total_tokens=64 * PAGE_SIZE,
        max_draft_tokens=0,
        max_batch_size=4,
        mtp_draft=False,
        recurrent_cache=None,
        padded_vocab_size=32,
        ngram_match_min=0,
        hybrid_draft_tokens=0,
        ngram_corpus=None,
    )
    prompt = torch.arange(PAGE_SIZE + 8, dtype=torch.long).unsqueeze(0)

    def _enqueue_sig(salt=None):
        j = Job(input_ids=prompt, max_new_tokens=4, cache_salt=salt)
        j.prepare_for_queue(gen, serial_number=1)
        return j.salt_hash, list(j.sequences[0].page_hashes)

    # Restore native k on each layer
    m1.set_expert_reduction(top_k=0)
    m2.set_expert_reduction(top_k=0)
    sh_nat, ph_nat = _enqueue_sig()
    assert sh_nat == cache_salt_hash(None)
    sh_nat_s, ph_nat_s = _enqueue_sig("tenant-a")
    assert sh_nat_s == cache_salt_hash("tenant-a") and ph_nat_s != ph_nat

    model.set_moe_expert_reduction(top_k=4, norm_mode="token")
    sh_tok, ph_tok = _enqueue_sig()
    assert sh_tok != sh_nat and ph_tok != ph_nat

    model.set_moe_expert_reduction(top_k=4, norm_mode="global", norm_alpha=0.7)
    sh_glb, ph_glb = _enqueue_sig()
    assert sh_glb != sh_tok and sh_glb != sh_nat and ph_glb != ph_tok

    model.loaded_tp = True
    with pytest.raises(RuntimeError, match="tensor-parallel"):
        model.set_moe_expert_reduction(top_k=4, norm_mode="token")
