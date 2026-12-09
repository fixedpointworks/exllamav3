"""Unit tests for ViT FA2 attention dispatch and Qwen3-VL ViT VRAM cache bounds."""

from __future__ import annotations

import types
import pytest
import torch
from torch import nn

from exllamav3.modules.attention_fn.common import AttnArgs
from exllamav3.modules.attention_fn.dispatch import attn_dispatch
from exllamav3.modules.attention_fn.torch import fn_torch_sdpa_fa2_nocache, fn_torch_sdpa_fallback_nocache
from exllamav3.modules.attention_fn.triton_paged import fn_triton_attn_nocache
import exllamav3.modules.arch_specific.qwen3_vl as qwen3_vl_mod
from exllamav3.modules.arch_specific.qwen3_vl import Qwen3VLPosEmbedding
import exllamav3.architecture.qwen3_vl as qwen3_vl_arch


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
def test_dispatch_fa2_non_pow2_positive_and_fallback_guards():
    torch.manual_seed(0)
    dev = torch.device(f"cuda:{torch.cuda.current_device()}")

    # 1. FP16 non-causal head_dim=72 -> FA2 matches Triton
    q = torch.randn(2, 256, 16, 72, device = dev, dtype = torch.float16)
    k = torch.randn(2, 256, 16, 72, device = dev, dtype = torch.float16)
    v = torch.randn(2, 256, 16, 72, device = dev, dtype = torch.float16)
    hint = {}
    out_fa = attn_dispatch(q, k, v, causal = False, dispatch_cache = hint)
    assert hint["fn"] is fn_torch_sdpa_fa2_nocache
    args = AttnArgs(2, 256, 16, 72, 256, 16, q, k, v, None, None, False, 72 ** -0.5, None, None, None, 0.0, None, None, None, None, None)
    assert (out_fa - fn_triton_attn_nocache(args)).abs().max().item() < 1e-3

    # 2. Equal-length causal + custom positive scale -> FA2 matches Triton
    hint_c = {}
    out_c = attn_dispatch(q, k, v, causal = True, sm_scale = 0.05, dispatch_cache = hint_c)
    assert hint_c["fn"] is fn_torch_sdpa_fa2_nocache
    args_c = AttnArgs(2, 256, 16, 72, 256, 16, q, k, v, None, None, True, 0.05, None, None, None, 0.0, None, None, None, None, None)
    assert (out_c - fn_triton_attn_nocache(args_c)).abs().max().item() < 1e-3

    # 3. BF16 head_dim=72 -> FA2 matches generic SDPA
    qb, kb, vb = q.bfloat16(), k.bfloat16(), v.bfloat16()
    hint_b = {}
    out_b = attn_dispatch(qb, kb, vb, causal = False, dispatch_cache = hint_b)
    assert hint_b["fn"] is fn_torch_sdpa_fa2_nocache
    args_b = AttnArgs(2, 256, 16, 72, 256, 16, qb, kb, vb, None, None, False, 72 ** -0.5, None, None, None, 0.0, None, None, None, None, None)
    assert (out_b - fn_torch_sdpa_fallback_nocache(args_b)).abs().max().item() < 2e-2

    # 4. BF16 mismatched V head_dim (72 vs 64) must fall back to generic SDPA without raising
    vb64 = torch.randn(2, 256, 16, 64, device = dev, dtype = torch.bfloat16)
    hint_v = {}
    out_v = attn_dispatch(qb, kb, vb64, causal = False, dispatch_cache = hint_v)
    assert hint_v["fn"] is fn_torch_sdpa_fallback_nocache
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
    assert hint64["fn"] is fn_triton_attn_nocache

    # 7. Asymmetric causal and GQA rejected by FA2
    q_short = torch.randn(2, 64, 16, 72, device = dev, dtype = torch.float16)
    asym = AttnArgs(2, 64, 16, 72, 256, 16, q_short, k, v, None, None, True, 72 ** -0.5, None, None, None, 0.0, None, None, None, None, None)
    assert fn_torch_sdpa_fa2_nocache(asym) is None

    k_gqa = torch.randn(2, 256, 4, 72, device = dev, dtype = torch.float16)
    v_gqa = torch.randn(2, 256, 4, 72, device = dev, dtype = torch.float16)
    gqa = AttnArgs(2, 256, 16, 72, 256, 4, q, k_gqa, v_gqa, None, None, False, 72 ** -0.5, None, None, None, 0.0, None, None, None, None, None)
    assert fn_torch_sdpa_fa2_nocache(gqa) is None
