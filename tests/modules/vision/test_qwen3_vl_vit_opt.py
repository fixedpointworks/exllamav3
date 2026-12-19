"""Unit tests for ViT FA2 attention dispatch and Qwen3-VL ViT VRAM cache bounds."""

from __future__ import annotations

import types
import pytest
import torch
from torch import nn

import torch.nn.functional as F

from exllamav3.modules.attention_fn.common import AttnArgs
from exllamav3.modules.attention_fn.dispatch import attn_dispatch
import exllamav3.modules.attention_fn.sage_triton as sage_triton_mod
from exllamav3.modules.attention_fn.sage_triton import fn_triton_sage_attn_nocache
from exllamav3.modules.attention_fn.torch import fn_torch_sdpa_fa2_nocache, fn_torch_sdpa_fallback_nocache
from exllamav3.modules.attention_fn.triton_paged import fn_triton_attn_nocache
import exllamav3.modules.arch_specific.qwen3_vl as qwen3_vl_mod
from exllamav3.modules.arch_specific.qwen3_vl import Qwen3VLPosEmbedding
import exllamav3.architecture.qwen3_vl as qwen3_vl_arch
from exllamav3.modules.linear import Linear
from exllamav3.modules.quant.fp16 import LinearFP16
import exllamav3.modules.quant.w8a16 as w8a16_mod
from exllamav3.modules.quant.w8a16 import LinearW8A16


def _ref_fast_pos_embed(mod: Qwen3VLPosEmbedding, grid_thw: torch.Tensor) -> torch.Tensor:
    grid_ts, grid_hs, grid_ws = grid_thw[:, 0], grid_thw[:, 1], grid_thw[:, 2]
    idx_list = [[] for _ in range(4)]
    weight_list = [[] for _ in range(4)]
    for t, h, w in zip(grid_ts, grid_hs, grid_ws):
        h_idxs = torch.linspace(0, mod.num_grid_per_side - 1, h)
        w_idxs = torch.linspace(0, mod.num_grid_per_side - 1, w)
        h_floor = h_idxs.int()
        w_floor = w_idxs.int()
        h_ceil = (h_idxs.int() + 1).clip(max = mod.num_grid_per_side - 1)
        w_ceil = (w_idxs.int() + 1).clip(max = mod.num_grid_per_side - 1)
        dh = h_idxs - h_floor
        dw = w_idxs - w_floor
        base_h = h_floor * mod.num_grid_per_side
        base_h_ceil = h_ceil * mod.num_grid_per_side
        indices = [
            (base_h[None].T + w_floor[None]).flatten(),
            (base_h[None].T + w_ceil[None]).flatten(),
            (base_h_ceil[None].T + w_floor[None]).flatten(),
            (base_h_ceil[None].T + w_ceil[None]).flatten(),
        ]
        weights = [
            ((1 - dh)[None].T * (1 - dw)[None]).flatten(),
            ((1 - dh)[None].T * dw[None]).flatten(),
            (dh[None].T * (1 - dw)[None]).flatten(),
            (dh[None].T * dw[None]).flatten(),
        ]
        for i in range(4):
            idx_list[i].extend(indices[i].tolist())
            weight_list[i].extend(weights[i].tolist())
    dev = mod.embedding.weight.device
    idx_tensor = torch.tensor(idx_list, dtype = torch.long, device = dev)
    weight_tensor = torch.tensor(weight_list, dtype = mod.embedding.weight.dtype, device = dev)
    pos_embeds = mod.embedding(idx_tensor) * weight_tensor[:, :, None]
    patch_pos_embeds = pos_embeds[0] + pos_embeds[1] + pos_embeds[2] + pos_embeds[3]
    patch_pos_embeds = patch_pos_embeds.split([h * w for h, w in zip(grid_hs, grid_ws)])
    merge = mod.spatial_merge_size
    out = []
    for pos_embed, t, h, w in zip(patch_pos_embeds, grid_ts, grid_hs, grid_ws):
        pos_embed = pos_embed.repeat(t, 1)
        pos_embed = pos_embed.view(t, h // merge, merge, w // merge, merge, -1).permute(0, 1, 3, 2, 4, 5).flatten(0, 4)
        out.append(pos_embed)
    return torch.cat(out)


def _make_pos_embed(device: str, dtype: torch.dtype = torch.float16, hidden: int = 128) -> Qwen3VLPosEmbedding:
    mod = Qwen3VLPosEmbedding(
        config = None,
        key = "visual.pos_embed",
        num_position_embeddings = 16,
        hidden_size = hidden,
        spatial_merge_size = 2,
        out_dtype = torch.float,
    )
    torch.manual_seed(42)
    mod.embedding = nn.Embedding(16, hidden).to(device = device, dtype = dtype)
    mod.device = torch.device(device)
    return mod


def test_pos_embed_interpolate_bit_exact_lru_and_unload_race(monkeypatch):
    device = f"cuda:{torch.cuda.current_device()}" if torch.cuda.is_available() else "cpu"
    dev = torch.device(device)
    mod = _make_pos_embed(device, dtype = torch.float16, hidden = 128)
    grid = torch.tensor([[1, 12, 16]], dtype = torch.int)
    got = mod.fast_pos_embed_interpolate(grid)
    ref = _ref_fast_pos_embed(mod, grid)
    assert torch.equal(got, ref)

    # Cap at 40000 bytes: fits g1 (16384 B) + g2 (20480 B) = 36864 B, evicts LRU on third entry
    monkeypatch.setattr(qwen3_vl_mod, "_POS_CACHE_MAX_BYTES", 40_000)
    g1 = torch.tensor([[1, 8, 8]], dtype = torch.int)
    g2 = torch.tensor([[1, 8, 10]], dtype = torch.int)
    g3 = torch.tensor([[1, 8, 8]], dtype = torch.int)
    g_new = torch.tensor([[1, 10, 8]], dtype = torch.int)

    mod.forward(torch.zeros(1, 64, 128, device = dev, dtype = torch.float16), {"grid_thw": g1})
    mod.forward(torch.zeros(1, 80, 128, device = dev, dtype = torch.float16), {"grid_thw": g2})
    # Hit g1 so g2 becomes LRU
    mod.forward(torch.zeros(1, 64, 128, device = dev, dtype = torch.float16), {"grid_thw": g3})
    assert list(mod._pos_cache.keys()) == [((1, 8, 10), dev), ((1, 8, 8), dev)]

    # Insert g_new (20480 bytes): must evict g2 (LRU), keeping g1 (MRU)
    mod.forward(torch.zeros(1, 80, 128, device = dev, dtype = torch.float16), {"grid_thw": g_new})
    assert mod._pos_cache_bytes <= 40_000
    assert sum(sz for _, sz, _ in mod._pos_cache.values()) == mod._pos_cache_bytes
    assert ((1, 8, 8), dev) in mod._pos_cache
    assert ((1, 8, 10), dev) not in mod._pos_cache

    # Oversized entry (> cap) runs cleanly and is not retained
    big_g = torch.tensor([[1, 20, 20]], dtype = torch.int)
    before_keys = list(mod._pos_cache.keys())
    mod.forward(torch.zeros(1, 400, 128, device = dev, dtype = torch.float16), {"grid_thw": big_g})
    assert list(mod._pos_cache.keys()) == before_keys

    # Interleaved unload during miss calculation must neither raise AttributeError nor repopulate cache
    orig_interp = mod.fast_pos_embed_interpolate
    def interp_with_unload(grid_arg, embedding = None):
        mod.unload()
        return orig_interp(grid_arg, embedding = embedding)

    monkeypatch.setattr(mod, "fast_pos_embed_interpolate", interp_with_unload)
    mod.forward(torch.zeros(1, 36, 128, device = dev, dtype = torch.float16), {"grid_thw": torch.tensor([[1, 6, 6]], dtype = torch.int)})
    assert len(mod._pos_cache) == 0
    assert mod._pos_cache_bytes == 0


def test_inv_freq_cache_lru_and_unload_race(monkeypatch):
    vision = object.__new__(qwen3_vl_arch.Qwen3VLVisionModel)
    vision.config = types.SimpleNamespace(
        vision = types.SimpleNamespace(head_dim = 72, spatial_merge_size = 2, rope_theta = 10000.0),
        stc = types.SimpleNamespace(release_arena = lambda: None),
    )
    vision._inv_freq_cache_lock = qwen3_vl_arch.threading.Lock()
    vision._inv_freq_cache = qwen3_vl_arch.OrderedDict()
    vision._inv_freq_cache_bytes = 0
    vision._inv_freq_cache_gen = 0
    dev = torch.device(f"cuda:{torch.cuda.current_device()}" if torch.cuda.is_available() else "cpu")
    vision._vision_device = lambda: dev
    vision.modules = []
    vision.pipeline = None
    vision.loaded_tp = False
    vision.caps = {}
    vision.cache_weakrefs = {}

    # (1,16,16) = 36864 bytes; cap 80000 holds 2 entries
    monkeypatch.setattr(qwen3_vl_arch, "_INV_FREQ_CACHE_MAX_BYTES", 80_000)
    t1 = vision._cached_inv_freq((1, 16, 16))
    t2 = vision._cached_inv_freq((1, 16, 18))
    # Hit (1,16,16) to make it MRU and return cached tensor
    t1_hit = vision._cached_inv_freq((1, 16, 16))
    assert t1_hit is t1
    assert list(vision._inv_freq_cache.keys()) == [((1, 16, 18), dev), ((1, 16, 16), dev)]

    # Adding (1,18,16) evicts (1,16,18) while keeping (1,16,16)
    vision._cached_inv_freq((1, 18, 16))
    assert vision._inv_freq_cache_bytes <= 80_000
    assert sum(sz for _, sz, _ in vision._inv_freq_cache.values()) == vision._inv_freq_cache_bytes
    assert ((1, 16, 16), dev) in vision._inv_freq_cache
    assert ((1, 16, 18), dev) not in vision._inv_freq_cache

    # Oversized entry bypasses retention
    before = list(vision._inv_freq_cache.keys())
    big = vision._cached_inv_freq((1, 40, 40))
    assert big.shape[0] == 1600
    assert list(vision._inv_freq_cache.keys()) == before

    # Interleaved unload during miss computation must not repopulate cache
    orig_fn = qwen3_vl_arch.qwen2_position_embedding_grid_2d
    def gen_with_unload(*a, **kw):
        vision.unload()
        return orig_fn(*a, **kw)

    monkeypatch.setattr(qwen3_vl_arch, "qwen2_position_embedding_grid_2d", gen_with_unload)
    vision._cached_inv_freq((1, 12, 12))
    assert len(vision._inv_freq_cache) == 0
    assert vision._inv_freq_cache_bytes == 0


def _current_cuda_supports_fa2() -> bool:
    if not torch.cuda.is_available() or torch.version.hip is not None:
        return False
    return torch.cuda.get_device_capability(torch.cuda.current_device())[0] >= 8


@pytest.mark.skipif(not _current_cuda_supports_fa2(), reason = "Requires NVIDIA SM80+ CUDA GPU")
def test_dispatch_fa2_non_pow2_positive_and_fallback_guards(monkeypatch):
    torch.manual_seed(0)
    dev = torch.device(f"cuda:{torch.cuda.current_device()}")

    # 1. With SageAttention disabled, FP16 non-causal head_dim=72 falls back to FA2 and matches Triton
    monkeypatch.setattr(sage_triton_mod, "_VISION_SAGE_ATTN", False)
    q = torch.randn(2, 256, 16, 72, device = dev, dtype = torch.float16)
    k = torch.randn(2, 256, 16, 72, device = dev, dtype = torch.float16)
    v = torch.randn(2, 256, 16, 72, device = dev, dtype = torch.float16)
    hint = {}
    out_fa = attn_dispatch(q, k, v, causal = False, dispatch_cache = hint)
    assert hint["fn_nc"] is fn_torch_sdpa_fa2_nocache
    args = AttnArgs(2, 256, 16, 72, 256, 16, q, k, v, None, None, False, 72 ** -0.5, None, None, None, 0.0, None, None, None, None, None)
    assert (out_fa - fn_triton_attn_nocache(args)).abs().max().item() < 1e-3

    # 2. Equal-length causal + custom positive scale -> FA2 matches Triton (even with SageAttention enabled)
    monkeypatch.setattr(sage_triton_mod, "_VISION_SAGE_ATTN", True)
    hint_c = {}
    out_c = attn_dispatch(q, k, v, causal = True, sm_scale = 0.05, dispatch_cache = hint_c)
    assert hint_c["fn"] is fn_torch_sdpa_fa2_nocache
    args_c = AttnArgs(2, 256, 16, 72, 256, 16, q, k, v, None, None, True, 0.05, None, None, None, 0.0, None, None, None, None, None)
    assert (out_c - fn_triton_attn_nocache(args_c)).abs().max().item() < 1e-3

    # 3. BF16 head_dim=72 -> FA2 matches generic SDPA
    qb, kb, vb = q.bfloat16(), k.bfloat16(), v.bfloat16()
    hint_b = {}
    out_b = attn_dispatch(qb, kb, vb, causal = False, dispatch_cache = hint_b)
    assert hint_b["fn_nc"] is fn_torch_sdpa_fa2_nocache
    args_b = AttnArgs(2, 256, 16, 72, 256, 16, qb, kb, vb, None, None, False, 72 ** -0.5, None, None, None, 0.0, None, None, None, None, None)
    assert (out_b - fn_torch_sdpa_fallback_nocache(args_b)).abs().max().item() < 2e-2

    # 4. BF16 mismatched V head_dim (72 vs 64) must fall back to generic SDPA without raising
    vb64 = torch.randn(2, 256, 16, 64, device = dev, dtype = torch.bfloat16)
    hint_v = {}
    out_v = attn_dispatch(qb, kb, vb64, causal = False, dispatch_cache = hint_v)
    assert hint_v["fn_nc"] is fn_torch_sdpa_fallback_nocache
    assert out_v.shape == (2, 256, 16, 64)

    # 5. Non-positive sm_scale must fall back to Triton (never hit FA2 -inf * scale)
    hint_neg = {}
    out_neg = attn_dispatch(q, k, v, causal = True, sm_scale = -0.1, dispatch_cache = hint_neg)
    assert hint_neg["fn"] is fn_triton_attn_nocache
    assert torch.isfinite(out_neg).all()

    # 6. Power-of-two head_dim=64 stays on Triton
    q64 = torch.randn(1, 128, 8, 64, device = dev, dtype = torch.float16)
    k64 = torch.randn(1, 128, 8, 64, device = dev, dtype = torch.float16)
    v64 = torch.randn(1, 128, 8, 64, device = dev, dtype = torch.float16)
    hint64 = {}
    attn_dispatch(q64, k64, v64, causal = False, dispatch_cache = hint64)
    assert hint64["fn_nc"] is fn_triton_attn_nocache

    # 7. Asymmetric causal and GQA rejected by FA2
    q_short = torch.randn(2, 64, 16, 72, device = dev, dtype = torch.float16)
    asym = AttnArgs(2, 64, 16, 72, 256, 16, q_short, k, v, None, None, True, 72 ** -0.5, None, None, None, 0.0, None, None, None, None, None)
    assert fn_torch_sdpa_fa2_nocache(asym) is None

    k_gqa = torch.randn(2, 256, 4, 72, device = dev, dtype = torch.float16)
    v_gqa = torch.randn(2, 256, 4, 72, device = dev, dtype = torch.float16)
    gqa = AttnArgs(2, 256, 16, 72, 256, 4, q, k_gqa, v_gqa, None, None, False, 72 ** -0.5, None, None, None, 0.0, None, None, None, None, None)
    assert fn_torch_sdpa_fa2_nocache(gqa) is None


@pytest.mark.skipif(not _current_cuda_supports_fa2(), reason = "Requires NVIDIA SM80+ CUDA GPU")
def test_triton_sage_attn_d72_accuracy_extremes_and_guards(monkeypatch):
    torch.manual_seed(1)
    dev = torch.device(f"cuda:{torch.cuda.current_device()}")
    monkeypatch.setattr(sage_triton_mod, "_VISION_SAGE_ATTN", True)

    # 1. Causal probe sharing the same dispatch_cache must NOT lock subsequent non-causal calls onto FA2
    hint = {}
    q_probe = torch.randn(1, 64, 8, 72, device = dev, dtype = torch.float16)
    k_probe = torch.randn(1, 64, 8, 72, device = dev, dtype = torch.float16)
    v_probe = torch.randn(1, 64, 8, 72, device = dev, dtype = torch.float16)
    attn_dispatch(q_probe, k_probe, v_probe, causal = True, dispatch_cache = hint)
    assert hint["fn"] is fn_torch_sdpa_fa2_nocache
    attn_dispatch(q_probe, k_probe, v_probe, causal = False, dispatch_cache = hint)
    assert hint["fn_nc"] is fn_triton_sage_attn_nocache

    # 2. Dispatch cache stays on SageAttention from small sequences to large sequences
    for seqlen in (1, 17, 63, 64, 65, 128, 513):
        bsz = 2 if seqlen <= 128 else 1
        q = torch.randn(bsz, seqlen, 8, 72, device = dev, dtype = torch.float16)
        # Add per-channel DC offset to K to exercise smooth-K centering
        k = torch.randn(bsz, seqlen, 8, 72, device = dev, dtype = torch.float16) + 5.0
        v = torch.randn(bsz, seqlen, 8, 72, device = dev, dtype = torch.float16)
        out = attn_dispatch(q, k, v, causal = False, dispatch_cache = hint)
        assert hint["fn_nc"] is fn_triton_sage_attn_nocache
        ref = F.scaled_dot_product_attention(
            q.transpose(1, 2).float(),
            k.transpose(1, 2).float(),
            v.transpose(1, 2).float(),
            is_causal = False,
            scale = 72 ** -0.5,
        ).transpose(1, 2)
        out_f = out.float()
        cos = F.cosine_similarity(out_f.reshape(-1, 72), ref.reshape(-1, 72), dim = -1).mean().item()
        rel = ((out_f - ref).norm() / ref.norm().clamp(min = 1e-6)).item()
        assert cos > 0.999, f"seqlen={seqlen}: cos={cos}"
        assert rel < 0.025, f"seqlen={seqlen}: rel={rel}"

    # 3. Non-contiguous views (sliced along seq dim) match FP32 reference
    q_big = torch.randn(2, 200, 8, 72, device = dev, dtype = torch.float16)
    k_big = torch.randn(2, 200, 8, 72, device = dev, dtype = torch.float16)
    v_big = torch.randn(2, 200, 8, 72, device = dev, dtype = torch.float16)
    qv, kv, vv = q_big[:, 10:150:2], k_big[:, 10:150:2], v_big[:, 10:150:2]
    assert not qv.is_contiguous()
    out_nc = attn_dispatch(qv, kv, vv, causal = False, dispatch_cache = {})
    ref_nc = F.scaled_dot_product_attention(
        qv.transpose(1, 2).float(),
        kv.transpose(1, 2).float(),
        vv.transpose(1, 2).float(),
        is_causal = False,
        scale = 72 ** -0.5,
    ).transpose(1, 2)
    assert ((out_nc.float() - ref_nc).norm() / ref_nc.norm()).item() < 0.025

    # 4. Extreme |V| up to FP16 max (65504): neither PV accumulation nor final rounding may overflow to inf
    q_ex = torch.zeros(1, 128, 4, 72, device = dev, dtype = torch.float16)
    k_ex = torch.zeros(1, 128, 4, 72, device = dev, dtype = torch.float16)
    v_ex = torch.full((1, 128, 4, 72), 65504.0, device = dev, dtype = torch.float16)
    v_ex[:, 64:, :, :] = -32768.0
    out_ex = attn_dispatch(q_ex, k_ex, v_ex, causal = False, dispatch_cache = {})
    assert torch.isfinite(out_ex).all()
    expected_val = (65504.0 - 32768.0) / 2.0
    assert (out_ex.float() - expected_val).abs().max().item() / expected_val < 1e-2

    # S=2 all-65504 V with asymmetric softmax weights (~1 and ~0.5001) must clamp cleanly to 65504, not inf
    q_s2 = torch.zeros(1, 2, 2, 72, device = dev, dtype = torch.float16)
    k_s2 = torch.zeros(1, 2, 2, 72, device = dev, dtype = torch.float16)
    q_s2[:, :, :, 0] = 1.0
    k_s2[:, 0, :, 0] = 5.88
    k_s2[:, 1, :, 0] = 0.0
    v_s2 = torch.full((1, 2, 2, 72), 65504.0, device = dev, dtype = torch.float16)
    out_s2 = attn_dispatch(q_s2, k_s2, v_s2, causal = False, dispatch_cache = {})
    assert torch.isfinite(out_s2).all()
    assert torch.equal(out_s2, torch.full_like(out_s2, 65504.0))

    # S=1 with a single +inf channel in V must not zero pv_scale and turn finite channels into NaN
    q_inf = torch.zeros(1, 1, 2, 72, device = dev, dtype = torch.float16)
    k_inf = torch.zeros(1, 1, 2, 72, device = dev, dtype = torch.float16)
    v_inf = torch.full((1, 1, 2, 72), 3.0, device = dev, dtype = torch.float16)
    v_inf[:, :, :, 0] = float("inf")
    out_inf = attn_dispatch(q_inf, k_inf, v_inf, causal = False, dispatch_cache = {})
    assert torch.isinf(out_inf[:, :, :, 0]).all()
    assert torch.isfinite(out_inf[:, :, :, 1:]).all()
    assert (out_inf[:, :, :, 1:].float() - 3.0).abs().max().item() < 1e-2

    # S=2 with one +inf channel and remaining channels at 65504 must still scale finite channels to avoid FP16 PV overflow
    q_mix = torch.zeros(1, 2, 2, 72, device = dev, dtype = torch.float16)
    k_mix = torch.zeros(1, 2, 2, 72, device = dev, dtype = torch.float16)
    v_mix = torch.full((1, 2, 2, 72), 65504.0, device = dev, dtype = torch.float16)
    v_mix[:, 0, :, 0] = float("inf")
    out_mix = attn_dispatch(q_mix, k_mix, v_mix, causal = False, dispatch_cache = {})
    assert torch.isinf(out_mix[:, :, :, 0]).all()
    assert torch.isfinite(out_mix[:, :, :, 1:]).all()
    assert torch.equal(out_mix[:, :, :, 1:], torch.full_like(out_mix[:, :, :, 1:], 65504.0))

    # 5. Guard rejections: causal, dim != 72, bf16, asymmetric lengths, mismatched B or K/V shapes
    q72 = torch.randn(2, 64, 4, 72, device = dev, dtype = torch.float16)
    k72 = torch.randn(2, 64, 4, 72, device = dev, dtype = torch.float16)
    v72 = torch.randn(2, 64, 4, 72, device = dev, dtype = torch.float16)
    assert fn_triton_sage_attn_nocache(AttnArgs(2, 64, 4, 72, 64, 4, q72, k72, v72, None, None, True, 72 ** -0.5, None, None, None, 0.0, None, None, None, None, None)) is None
    assert fn_triton_sage_attn_nocache(AttnArgs(2, 64, 4, 72, 64, 4, q72.bfloat16(), k72.bfloat16(), v72.bfloat16(), None, None, False, 72 ** -0.5, None, None, None, 0.0, None, None, None, None, None)) is None
    k96 = torch.randn(2, 96, 4, 72, device = dev, dtype = torch.float16)
    v96 = torch.randn(2, 96, 4, 72, device = dev, dtype = torch.float16)
    assert fn_triton_sage_attn_nocache(AttnArgs(2, 64, 4, 72, 96, 4, q72, k96, v96, None, None, False, 72 ** -0.5, None, None, None, 0.0, None, None, None, None, None)) is None
    v_b1 = torch.randn(1, 64, 4, 72, device = dev, dtype = torch.float16)
    assert fn_triton_sage_attn_nocache(AttnArgs(2, 64, 4, 72, 64, 4, q72, k72, v_b1, None, None, False, 72 ** -0.5, None, None, None, 0.0, None, None, None, None, None)) is None
    k_d64 = torch.randn(2, 64, 4, 64, device = dev, dtype = torch.float16)
    assert fn_triton_sage_attn_nocache(AttnArgs(2, 64, 4, 72, 64, 4, q72, k_d64, v72, None, None, False, 72 ** -0.5, None, None, None, 0.0, None, None, None, None, None)) is None

    # 6. Qwen3VLVisionModel default_load_params explicitly sets causal=False
    vision = object.__new__(qwen3_vl_arch.Qwen3VLVisionModel)
    assert vision.default_load_params(4096)["causal"] is False


@pytest.mark.cuda_only
def test_sage_d72_native_replay_and_unaligned_fallback(device, monkeypatch):
    if torch.cuda.get_device_capability(device) != (8, 9):
        pytest.skip("Native D72 is tuned for Ada")
    monkeypatch.setattr(sage_triton_mod, "_VISION_SAGE_ATTN", True)
    torch.manual_seed(513)
    stream = torch.cuda.Stream(device = device)
    with torch.cuda.stream(stream):
        q, k, v = torch.randn(3, 2, 257, 3, 72, device = device, dtype = torch.half)
        args = AttnArgs(2, 257, 3, 72, 257, 3, q, k, v, None, None, False, 72 ** -0.5, None, None, None, 0., None, None)
        fn_triton_sage_attn_nocache(args)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream = stream):
            actual = fn_triton_sage_attn_nocache(args)

        # Reuse the captured buffers with different per-head scaling and a one-key tail.
        v[:, :, 1].mul_(8192)
        v[:, -1, 2].fill_(65504)
        graph.replay()
        with monkeypatch.context() as ref:
            ref.setattr(sage_triton_mod, "device_capability", lambda _: (8, 0))
            expected = fn_triton_sage_attn_nocache(args)
        assert torch.equal(actual, expected)

        # Contiguous storage alone does not guarantee 16-byte alignment for cp.async.
        offset = v.new_empty(v.numel() + 1)[1:].view_as(v).copy_(v)
        assert torch.equal(fn_triton_sage_attn_nocache(args._replace(v = offset)), expected)


@pytest.mark.cuda_only
def test_chunked_vision_mlp_weight_lifetime(device, monkeypatch):
    import exllamav3.modules.mlp as mlp_mod
    from exllamav3.modules.mlp import MLP

    torch.manual_seed(7)
    monkeypatch.setattr(mlp_mod, "_mlp_sub_chunk", 64)
    mlp = MLP(None, "mlp", 128, 256, key_up = "up", key_down = "down", activation_fn = "gelu")
    for lin in (mlp.ups[0], mlp.downs[0]):
        w = torch.randn(lin.in_features, lin.out_features, device = device, dtype = torch.half) * 0.05
        lin.inner = LinearW8A16(*w.shape, w, None)
        lin.quant_type = "w8a16"
    x = torch.randn(1, 131, 128, device = device, dtype = torch.half)
    params = {}
    for _ in range(2):
        ref = torch.cat([mlp.forward(chunk, {}) for chunk in x.split(64, dim = 1)], dim = 1)
        assert torch.equal(mlp.forward(x, params), ref)
        mlp.ups[0].inner.w_i8.neg_()


@pytest.mark.skipif(not torch.cuda.is_available(), reason = "Requires CUDA GPU")
def test_linear_w8a16_accuracy_vram_and_contracts(monkeypatch):
    torch.manual_seed(2)
    dev = torch.device(f"cuda:{torch.cuda.current_device()}")

    for K, N, has_bias, out_dt in [
        (1152, 4352, True, torch.float16),
        (4352, 1152, True, torch.float32),
        (256, 128, False, torch.float16),
    ]:
        w = torch.randn(K, N, device = dev, dtype = torch.float16) * 0.05
        b = torch.randn(N, device = dev, dtype = torch.float16) * 0.1 if has_bias else None
        x = torch.randn(2, 128, K, device = dev, dtype = torch.float16)
        lin_fp16 = LinearFP16(K, N, w.clone(), b.clone() if b is not None else None, K, N, 0, 0, out_dtype = out_dt)
        lin_w8 = LinearW8A16(K, N, w, b.clone() if b is not None else None, K, N, 0, 0, out_dtype = out_dt)

        ref = lin_fp16.forward(x, {})
        got = lin_w8.forward(x, {})
        assert got.dtype == out_dt
        cos = F.cosine_similarity(got.float().reshape(-1, N), ref.float().reshape(-1, N), dim = -1).mean().item()
        rel = ((got.float() - ref.float()).norm() / ref.float().norm()).item()
        assert cos > 0.9999, f"({K},{N}): cos={cos}"
        assert rel < 0.008, f"({K},{N}): rel={rel}"
        assert lin_w8.storage_bytes() < w.numel() * w.element_size() * 0.56

        # Contract checks: get_weight_tensor, reconstruct_columns, swap_cpu/unswap_cpu
        w_dq = lin_w8.get_weight_tensor()
        assert w_dq.shape == (K, N) and w_dq.dtype == torch.float16
        cols = torch.tensor([0, 7, N - 1], device = dev)
        col_out = torch.empty((K, 3), device = dev, dtype = torch.float16)
        lin_w8.reconstruct_columns(cols, col_out)
        assert torch.equal(col_out, w_dq[:, cols])

        lin_w8.swap_cpu()
        assert lin_w8.w_i8.device.type == "cpu" and lin_w8.sw.device.type == "cpu"
        lin_w8.unswap_cpu()
        assert lin_w8.w_i8.device == dev and lin_w8.sw.device == dev
        assert torch.equal(lin_w8.forward(x, {}), got)

    # Non-contiguous transposed input with out_dtype=float32 must match contiguous reference
    x_src = torch.zeros(128, 2, device = dev, dtype = torch.float16)
    x_src[:, 1] = 1.0
    x_nc = x_src.T.unsqueeze(0)  # (1, 2, 128), non-contiguous
    assert not x_nc.is_contiguous()
    w_sel = torch.zeros(128, 16, device = dev, dtype = torch.float16)
    w_sel[0, 0] = 1.0
    lin_nc = LinearW8A16(128, 16, w_sel, None, 128, 16, 0, 0, out_dtype = torch.float32)
    out_nc = lin_nc.forward(x_nc, {})
    assert out_nc.dtype == torch.float32
    assert (out_nc[0, 0, 0].item() - 0.0) == 0.0
    assert abs(out_nc[0, 1, 0].item() - 1.0) < 1e-2

    # Real Linear.load_fp16 paths (plain + fused fkey) verify eager/no-arena load, bf16 fallback, conversion guard, pin_weights
    class _FakeSTC:
        def __init__(self, tensors):
            self.tensors = tensors
            self.calls = []
        def has_tensor_group(self, key, suffixes):
            return isinstance(key, str) and all(f"{key}.{s}" in self.tensors for s in suffixes)
        def has_tensor(self, key):
            return key in self.tensors
        def get_tensor(self, key, device, float2half = False, transpose = False, optional = False, pad_to = None, no_defer = False, arena = True):
            self.calls.append((key, no_defer, arena))
            if key not in self.tensors:
                if optional:
                    return None
                raise KeyError(key)
            t = self.tensors[key].to(device)
            if float2half and t.dtype == torch.float32:
                t = t.half()
            if transpose:
                t = t.T.contiguous()
            return t

    monkeypatch.setattr(w8a16_mod, "_VISION_W8A16", True)
    w_plain = torch.randn(128, 128, dtype = torch.float16) * 0.1
    b_plain = torch.randn(128, dtype = torch.float16) * 0.1
    w_qkv = torch.randn(384, 128, dtype = torch.float16) * 0.1
    b_qkv = torch.randn(384, dtype = torch.float16) * 0.1
    w_bf16 = torch.randn(128, 128, dtype = torch.bfloat16) * 0.1
    stc = _FakeSTC({
        "blk.proj.weight": w_plain,
        "blk.proj.bias": b_plain,
        "blk.qkv.weight": w_qkv,
        "blk.qkv.bias": b_qkv,
        "blk.bf16.weight": w_bf16,
    })
    cfg = types.SimpleNamespace(stc = stc, infer_params = types.SimpleNamespace(packed_fp16_source = False))

    # Plain vision linear loads as LinearW8A16 with no_defer=True and arena=False
    lin_p = Linear(cfg, "blk.proj", 128, 128)
    lin_p.vision_w8a16 = True
    lin_p.device = dev
    assert lin_p.load_fp16("blk.proj")
    assert isinstance(lin_p.inner, LinearW8A16) and lin_p.quant_type == "w8a16"
    assert ("blk.proj.weight", True, False) in stc.calls
    assert ("blk.proj.bias", True, False) in stc.calls
    x_test = torch.randn(1, 16, 128, device = dev, dtype = torch.float16)
    y_before_pin = lin_p.forward(x_test, {})
    lin_p.pin_linears()
    assert lin_p.inner._pinned_store is not None
    assert torch.equal(lin_p.forward(x_test, {}), y_before_pin)
    lin_p.inner.swap_cpu()
    assert lin_p.inner.swap_device is None  # pinned store is not duplicated on swap_cpu
    lin_p.unload()

    # Fused fkey vision linear loads as LinearW8A16 with arena=False and matches slice ref
    stc.calls.clear()
    lin_q = Linear(cfg, "blk.q_proj", 128, 128, fkey = "blk.qkv", frange = (0, 128))
    lin_q.vision_w8a16 = True
    lin_q.device = dev
    assert lin_q.load_fp16("blk.q_proj")
    assert isinstance(lin_q.inner, LinearW8A16) and lin_q.quant_type == "w8a16"
    assert ("blk.qkv.weight", True, False) in stc.calls
    ref_q = x_test @ w_qkv[:128].T.to(dev) + b_qkv[:128].to(dev)
    assert ((lin_q.forward(x_test, {}).float() - ref_q.float()).norm() / ref_q.float().norm()).item() < 0.01
    lin_q.unload()

    # Non-FP16 loaded tensor (e.g. bfloat16 when not converted to fp16) falls back cleanly to LinearFP16
    lin_bf = Linear(cfg, "blk.bf16", 128, 128, out_dtype = torch.bfloat16)
    lin_bf.vision_w8a16 = True
    lin_bf.device = dev
    assert lin_bf.load_fp16("blk.bf16")
    assert isinstance(lin_bf.inner, LinearFP16) and lin_bf.quant_type == "fp16"
    y_bf = lin_bf.forward(x_test.bfloat16(), {})
    assert y_bf.dtype == torch.bfloat16 and y_bf.shape == (1, 16, 128)
    lin_bf.unload()

    # Unaligned in_features (not multiple of 128) falls back cleanly to LinearFP16 with matching forward
    w_96 = torch.randn(128, 96, dtype = torch.float16) * 0.1
    stc.tensors["blk.small.weight"] = w_96
    lin_small = Linear(cfg, "blk.small", 96, 128, pad_to = 16)
    lin_small.vision_w8a16 = True
    lin_small.device = dev
    assert lin_small.load_fp16("blk.small")
    assert isinstance(lin_small.inner, LinearFP16) and lin_small.quant_type == "fp16"
    x_96 = torch.randn(1, 8, 96, device = dev, dtype = torch.float16)
    ref_96 = x_96 @ w_96.T.to(dev)
    assert (lin_small.forward(x_96, {}) - ref_96).abs().max().item() < 1e-2
    lin_small.unload()

    # Conversion mode (packed_fp16_source=True) keeps FP16
    cfg.infer_params.packed_fp16_source = True
    lin_conv = Linear(cfg, "blk.proj", 128, 128)
    lin_conv.vision_w8a16 = True
    lin_conv.device = dev
    assert lin_conv.load_fp16("blk.proj")
    assert isinstance(lin_conv.inner, LinearFP16) and lin_conv.quant_type == "fp16"
    lin_conv.unload()
    cfg.infer_params.packed_fp16_source = False

    # _use_w8a16 gating checks
    mod = Linear(cfg, "model.visual.blocks.0.attn.proj", 1152, 1152)
    mod.device = dev
    assert not mod._use_w8a16()  # vision_w8a16 defaults to False
    mod.vision_w8a16 = True
    assert mod._use_w8a16()
    monkeypatch.setattr(w8a16_mod, "_VISION_W8A16", False)
    assert not mod._use_w8a16()
    monkeypatch.setattr(w8a16_mod, "_VISION_W8A16", True)
    mod.device = torch.device("cpu")
    assert not mod._use_w8a16()
