"""
QSAIndexer and BC_Attention MRoPE parity for Qwen4 multimodal sequences:
  1. Non-cached (project / pool_keys / build_mask) vs HF Qwen4ExpTextQSAIndexer with 3D interleaved MRoPE.
  2. Cached prefill (chunked, batched 3D inv_freq, packed_prefill) and eager decode with alt_rope_offset.
  3. BC_Attention CUDA graph (single-job and mixed text+multimodal batched decode across the sparse threshold,
     q_len=1 and MTP q_len=4, capture + replay, and short multimodal prefill fallback when inv_freq is a table).
"""

import pytest
import torch

from exllamav3.cache.qsa import CacheLayer_qsa
from exllamav3.constants import PAGE_SIZE
from exllamav3.modules import Attention, RMSNorm
from exllamav3.modules.qsa_indexer import QSAIndexer, _rope as qsa_rope
from exllamav3.tokenizer import MMEmbedding
from exllamav3.util.rope import RoPE, RopeSettings, RopeStyle
from testlib.attention import hf_qsa_mask
from testlib.checkpoint import module_config
from testlib.exl3 import checkpoint_tensors, generator as make_gen
from testlib.parity import mutated, rfn

HIDDEN = 256
HEAD_DIM = 256
NUM_Q_HEADS = 4
NUM_KV_HEADS = 2
INDEXER_HEADS = 4
INDEXER_DIM = 128
COMPRESS_RATIO = 4
TOKEN_BUDGET = 64       # sparse_threshold = 67, keeps tests fast while exercising sparse selection
ROPE_THETA = 10_000_000.0
MROPE_SECTION = [11, 11, 10]
IMAGE_GRID = (1, 16, 20)   # 8 * 10 = 80 merged image tokens


def _rope_settings():
    return RopeSettings(
        head_dim = HEAD_DIM,
        rope_theta = ROPE_THETA,
        partial_rotary_factor = 0.25,
        rope_style = RopeStyle.NEOX,
        rope_scaling = {
            "rope_type": "default",
            "mrope_interleaved": True,
            "mrope_section": MROPE_SECTION,
        },
    )


def _make_mrope_seq(rope: RoPE, pre: int, post: int, grid = IMAGE_GRID):
    """Build (freqs (1, S, 32) fp32, alt_rope_offset int, cos/sin (1, S, 64) fp16) for a multimodal prompt."""
    n_img = grid[0] * (grid[1] // 2) * (grid[2] // 2)
    ids = torch.cat([
        torch.full((1, pre), 100, dtype = torch.long),
        torch.arange(1_000_000, 1_000_000 + n_img, dtype = torch.long).unsqueeze(0),
        torch.full((1, post), 200, dtype = torch.long),
    ], dim = 1)
    mme = MMEmbedding(
        embeddings = torch.zeros((n_img, 16), dtype = torch.half),
        token_string = torch.zeros((1, n_img), dtype = torch.long),
        grid_thw = grid,
        mrope_merge_size = 2,
    )
    mme.first_index = 1_000_000
    mme.last_index = 1_000_000 + n_img
    freqs, next_pos = rope.get_mrope_freqs(ids, [mme], ids.shape[-1])
    offset = next_pos - ids.shape[-1]
    cos = torch.cat((freqs.cos(), freqs.cos()), dim = -1).half()
    sin = torch.cat((freqs.sin(), freqs.sin()), dim = -1).half()
    return freqs, offset, cos, sin


def _extend_mrope_freqs(rope: RoPE, prompt_freqs: torch.Tensor, offset: int, extra: int) -> torch.Tensor:
    """Append `extra` 1D decode token frequency rows matching positions (prompt_len + k + offset)."""
    p_len = prompt_freqs.shape[1]
    dec_pos = torch.arange(p_len, p_len + extra, dtype = torch.float32) + offset
    dec_freqs = dec_pos[:, None] * rope.inv_freq.detach().cpu().float()[None, :]
    return torch.cat([prompt_freqs, dec_freqs.unsqueeze(0)], dim = 1)


def _build_qsa_attention(tmp_path, device, seed = 42, budget = TOKEN_BUDGET, exl3_indexer = True):
    """Build a standalone QSA Attention module (BC-eligible when exl3_indexer=True) with synthetic weights."""
    g = make_gen(seed)
    key = "layer.self_attn"
    tensors = {}
    tensors.update(checkpoint_tensors(f"{key}.q_proj", HIDDEN, NUM_Q_HEADS * HEAD_DIM * 2, 4, g))
    tensors.update(checkpoint_tensors(f"{key}.k_proj", HIDDEN, NUM_KV_HEADS * HEAD_DIM, 4, g))
    tensors.update(checkpoint_tensors(f"{key}.v_proj", HIDDEN, NUM_KV_HEADS * HEAD_DIM, 4, g))
    tensors.update(checkpoint_tensors(f"{key}.o_proj", NUM_Q_HEADS * HEAD_DIM, HIDDEN, 4, g))
    if exl3_indexer:
        tensors.update(checkpoint_tensors(f"{key}.indexer.index_qk_proj", HIDDEN, (INDEXER_HEADS + 1) * INDEXER_DIM, 4, g))
    else:
        tensors[f"{key}.indexer.index_qk_proj.weight"] = (
            torch.randn((INDEXER_HEADS + 1) * INDEXER_DIM, HIDDEN, generator = g) * 0.05
        ).half()
    tensors[f"{key}.q_norm.weight"] = (torch.randn(HEAD_DIM, generator = g) * 0.1).half()
    tensors[f"{key}.k_norm.weight"] = (torch.randn(HEAD_DIM, generator = g) * 0.1).half()
    tensors[f"{key}.indexer.q_layernorm.weight"] = (torch.randn(INDEXER_DIM, generator = g) * 0.1).half()
    tensors[f"{key}.indexer.k_layernorm.weight"] = (torch.randn(INDEXER_DIM, generator = g) * 0.1).half()

    cfg = module_config(tensors, tmp_path)
    rs = _rope_settings()
    attn = Attention(
        config = cfg,
        key = key,
        layer_idx = 0,
        hidden_size = HIDDEN,
        head_dim = HEAD_DIM,
        num_q_heads = NUM_Q_HEADS,
        num_kv_heads = NUM_KV_HEADS,
        rope_settings = rs,
        sm_scale = None,
        key_q = "q_proj",
        key_k = "k_proj",
        key_v = "v_proj",
        key_o = "o_proj",
        q_norm = RMSNorm(cfg, f"{key}.q_norm", 1e-6, constant_bias = 1.0),
        k_norm = RMSNorm(cfg, f"{key}.k_norm", 1e-6, constant_bias = 1.0),
        out_dtype = torch.half,
        interleaved_gate = True,
        qsa_indexer = QSAIndexer(
            config = cfg,
            key = f"{key}.indexer",
            hidden_size = HIDDEN,
            n_heads = INDEXER_HEADS,
            kv_heads = 1,
            head_dim = INDEXER_DIM,
            token_budget = budget,
            compress_ratio = COMPRESS_RATIO,
            rms_norm_eps = 1e-6,
        ),
    )
    cfg.stc.begin_deferred_load()
    attn.load(device)
    cfg.stc.end_deferred_load()
    cfg.stc.close()
    return cfg, attn


def _ref_qsa_planes(idx: QSAIndexer, raw_hist: torch.Tensor, freqs: torch.Tensor):
    """Recompute reference pooled keys (nb, D) fp16 from raw_hist (S, D) using MRoPE freqs (S, HALF)."""
    cr, dk = idx.compress_ratio, idx.head_dim
    nb = raw_hist.shape[0] // cr
    m = raw_hist[: nb * cr].view(nb, cr, dk).float().mean(dim = 1).half()
    m = idx.k_layernorm.forward(m.unsqueeze(0), {}).squeeze(0)
    starts = torch.arange(nb, device = raw_hist.device) * cr
    fr = freqs[starts]
    cos = torch.cat((fr.cos(), fr.cos()), dim = -1).half()
    sin = torch.cat((fr.sin(), fr.sin()), dim = -1).half()
    return qsa_rope(m, cos, sin)


@torch.inference_mode()
def test_qsa_mrope_vs_hf_indexer(tmp_path, device):
    """Non-cached and cached QSAIndexer (MRoPE prefill + decode offset) match HF Qwen4ExpTextQSAIndexer."""
    transformers = pytest.importorskip("transformers")
    from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig
    from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextQSAIndexer

    cfg, attn = _build_qsa_attention(tmp_path, device, seed = 7, exl3_indexer = False)
    try:
        idx = attn.qsa_indexer
        cpu_rope = RoPE("cpu", _rope_settings())
        pre, post, dec = 24, 36, 40
        p_freqs, offset, _, _ = _make_mrope_seq(cpu_rope, pre, post)
        assert offset < 0
        full_freqs = _extend_mrope_freqs(cpu_rope, p_freqs, offset, dec).to(device)
        S = full_freqs.shape[1]
        p_len = p_freqs.shape[1]

        g = torch.Generator().manual_seed(13)
        x = (torch.randn(1, S, HIDDEN, generator = g) * 0.3).half().to(device)

        # Build matching HF Qwen4ExpTextQSAIndexer with identical FP16 weights
        hf_cfg = Qwen4ExpTextConfig(
            hidden_size = HIDDEN,
            head_dim = HEAD_DIM,
            indexer_n_heads = INDEXER_HEADS,
            indexer_kv_heads = 1,
            indexer_head_dim = INDEXER_DIM,
            indexer_budget = TOKEN_BUDGET,
            indexer_compress_ratio = COMPRESS_RATIO,
            rms_norm_eps = 1e-6,
            rope_parameters = {
                "rope_type": "default",
                "rope_theta": ROPE_THETA,
                "partial_rotary_factor": 0.25,
                "mrope_interleaved": True,
                "mrope_section": MROPE_SECTION,
            },
        )
        hf_idx = Qwen4ExpTextQSAIndexer(hf_cfg, layer_idx = 0).half().to(device)
        w_qk = idx.index_qk_proj.inner.get_weight_tensor().t().contiguous().half()
        hf_idx.index_qk_proj.weight.data.copy_(w_qk)
        hf_idx.q_layernorm.weight.data.copy_(idx.q_layernorm.weight.data)
        hf_idx.k_layernorm.weight.data.copy_(idx.k_layernorm.weight.data)

        cos_full = torch.cat((full_freqs.cos(), full_freqs.cos()), dim = -1).half()
        sin_full = torch.cat((full_freqs.sin(), full_freqs.sin()), dim = -1).half()
        causal = torch.tril(torch.ones(S, S, dtype = torch.bool, device = device)).view(1, 1, S, S)
        hf_mask = hf_qsa_mask(hf_idx, hf_cfg, x, (cos_full, sin_full), causal)

        # 1. Non-cached build_mask with MRoPE inv_freq
        ex_mask, _ = idx.build_mask(x, None, attn.rope, {"inv_freq": full_freqs})
        mismatch = int((hf_mask != ex_mask).sum().item())
        assert mismatch == 0, f"non-cached MRoPE mask mismatch: {mismatch} / {hf_mask.numel()}"

        # 2. Cached chunked prefill (with MRoPE inv_freq table) + eager decode (with alt_rope_offset)
        layer = CacheLayer_qsa(cfg, attn, cache_id = 0, max_num_tokens = PAGE_SIZE * 4)
        layer.alloc(device)
        bt = torch.arange(4, dtype = torch.int32, device = device).unsqueeze(0)
        p_freqs_dev = p_freqs.to(device)

        # Two chunks splitting mid-block across the image span
        split = pre + 45
        idx.update_planes(
            layer, x[:, :split], attn.rope, bt, torch.tensor([0], dtype = torch.int32),
            {"inv_freq": p_freqs_dev}, inv_freq = p_freqs_dev,
        )
        idx.update_planes(
            layer, x[:, split:p_len], attn.rope, bt, torch.tensor([split], dtype = torch.int32),
            {"inv_freq": p_freqs_dev},
            positions = torch.tensor([split], dtype = torch.int32, device = device),
            inv_freq = p_freqs_dev,
        )
        # Eager decode steps with alt_rope_offset (1D inv_freq + shifted positions)
        for step in range(dec):
            kvp = p_len + step
            cs_cpu = torch.tensor([kvp], dtype = torch.int32)
            pos_dev = torch.tensor([kvp + offset], dtype = torch.int32, device = device)
            q_dec = idx.update_planes(
                layer, x[:, kvp:kvp + 1], attn.rope, bt, cs_cpu,
                {}, positions = pos_dev,
            )
            sel = idx.select_indices_paged(layer, q_dec, bt, cs_cpu)[0]
            got_set = set(sel[sel >= 0].tolist())
            ref_set = set(hf_mask[0, kvp].nonzero(as_tuple = False).flatten().tolist())
            overlap = len(got_set & ref_set) / max(1, len(ref_set))
            assert overlap >= 0.95, f"decode step {step}: selection overlap {overlap:.3f} < 0.95"

        # Verify entire pooled plane matches MRoPE reference (image span + decode offset span)
        t_idx = torch.arange(S, device = device)
        raw_stored = layer.raw_k.view(-1, INDEXER_DIM)[bt[0].long()[t_idx // PAGE_SIZE] * PAGE_SIZE + t_idx % PAGE_SIZE]
        ref_pooled = _ref_qsa_planes(idx, raw_stored, full_freqs[0])
        nb = S // COMPRESS_RATIO
        bpp = PAGE_SIZE // COMPRESS_RATIO
        pools = torch.arange(nb, device = device)
        got_pooled = layer.pooled.view(-1, INDEXER_DIM)[bt[0].long()[pools // bpp] * bpp + pools % bpp]
        assert rfn(got_pooled, ref_pooled) < 5e-3, f"cached MRoPE pooled plane rfn {rfn(got_pooled, ref_pooled):.3e}"
    finally:
        attn.unload()


@torch.inference_mode()
def test_qsa_bc_attention_mrope_decode_and_packed_prefill(tmp_path, device):
    """
    BC_Attention with QSA + MRoPE:
      - Short multimodal prefill (seqlen <= 32, inv_freq table) falls back cleanly to eager MRoPE.
      - Single-job and batched mixed text+multimodal decode (distinct alt_rope_offset) across
        sparse_threshold, both q_len=1 and MTP q_len=4, capture + replay match eager reference.
      - Packed prefill mixing a multimodal job and a text-only job writes exact MRoPE pooled keys.
    """
    import exllamav3.modules.attn as attn_mod

    cfg, attn = _build_qsa_attention(tmp_path, device, seed = 99)
    try:
        idx = attn.qsa_indexer
        cpu_rope = RoPE("cpu", _rope_settings())

        # Row 0: multimodal prompt (len 128, alt_rope_offset < 0); Row 1: text-only prompt (len 96, offset 0)
        p0_freqs, off0, _, _ = _make_mrope_seq(cpu_rope, pre = 20, post = 28)   # 20 + 80 + 28 = 128
        assert p0_freqs.shape[1] == 128 and off0 < 0
        len0, len1 = 128, 96
        p1_freqs = (torch.arange(len1, dtype = torch.float32)[:, None] * cpu_rope.inv_freq[None, :]).unsqueeze(0)

        max_pages = 4
        layer = CacheLayer_qsa(cfg, attn, cache_id = 0, max_num_tokens = 2 * max_pages * PAGE_SIZE)
        layer.alloc(device)
        bt = torch.arange(2 * max_pages, dtype = torch.int32, device = device).view(2, max_pages).contiguous()

        g = torch.Generator().manual_seed(21)
        x0 = (torch.randn(1, len0 + 32, HIDDEN, generator = g) * 0.4).half().to(device)
        x1 = (torch.randn(1, len1 + 32, HIDDEN, generator = g) * 0.4).half().to(device)

        # 1. Packed prefill mixing row 0 (MRoPE) and row 1 (1D text) in a single forward
        packed_inv = torch.cat([p0_freqs[0], p1_freqs[0]], dim = 0).unsqueeze(0).contiguous().to(device)
        packed_x = torch.cat([x0[:, :len0], x1[:, :len1]], dim = 1).contiguous()
        attn.forward(packed_x, {
            "attn_mode": "flash_attn",
            "cache": layer,
            "block_table": bt,
            "cache_seqlens": torch.tensor([0, 0], dtype = torch.int32),
            "position_ids": torch.arange(len0 + len1, dtype = torch.int32).unsqueeze(0),
            "packed_prefill": [0, len0, len0 + len1],
            "inv_freq": packed_inv,
            "causal": True,
        })

        # Also exercise short multimodal prefill tail (seqlen=8 <= 32, inv_freq table) -> BC must fall back cleanly
        full0_freqs = _extend_mrope_freqs(cpu_rope, p0_freqs, off0, 32).to(device)
        full1_freqs = _extend_mrope_freqs(cpu_rope, p1_freqs, 0, 32).to(device)
        attn.forward(x0[:, len0:len0 + 8].contiguous(), {
            "attn_mode": "flash_attn",
            "cache": layer,
            "block_table": bt[0:1].contiguous(),
            "cache_seqlens": torch.tensor([len0], dtype = torch.int32),
            "positions": torch.tensor([len0], dtype = torch.int32),
            "inv_freq": full0_freqs[:, :len0 + 8].contiguous(),
            "causal": True,
        })
        attn.forward(x1[:, len1:len1 + 8].contiguous(), {
            "attn_mode": "flash_attn",
            "cache": layer,
            "block_table": bt[1:2].contiguous(),
            "cache_seqlens": torch.tensor([len1], dtype = torch.int32),
            "positions": torch.tensor([len1], dtype = torch.int32),
            "causal": True,
        })

        # 2. Single-job BC sparse decode (q_len=1 and MTP q_len=4) on multimodal row 0 with alt_rope_offset
        kv0 = len0 + 8
        for q_len in (1, 1, 4, 4):
            xt = x0[:, kv0:kv0 + q_len].contiguous()
            p = {
                "attn_mode": "flash_attn",
                "cache": layer,
                "block_table": bt[0:1].contiguous(),
                "cache_seqlens": torch.tensor([kv0], dtype = torch.int32),
                "positions": torch.tensor([kv0 + off0], dtype = torch.int32),
                "causal": True,
            }
            with mutated([attn_mod], "_bc_attn_enable", False):
                o_eager = attn.forward(xt, dict(p)).clone()
            o_bc = attn.forward(xt, dict(p)).clone()
            assert rfn(o_bc, o_eager) < 0.05, f"bsz=1 q_len={q_len} BC vs eager rfn {rfn(o_bc, o_eager):.4f}"
            kv0 += q_len

        # 3. Batched mixed-offset BC sparse decode (bsz=2: row 0 shifted by off0, row 1 unshifted)
        kv1 = len1 + 8
        for q_len in (1, 1, 4, 4):
            xt = torch.cat([x0[:, kv0:kv0 + q_len], x1[:, kv1:kv1 + q_len]], dim = 0).contiguous()
            p = {
                "attn_mode": "flash_attn",
                "cache": layer,
                "block_table": bt,
                "cache_seqlens": torch.tensor([kv0, kv1], dtype = torch.int32),
                "positions": torch.tensor([kv0 + off0, kv1], dtype = torch.int32),
                "causal": True,
            }
            with mutated([attn_mod], "_bc_attn_enable", False):
                o_eager = attn.forward(xt, dict(p)).clone()
            o_bc = attn.forward(xt, dict(p)).clone()
            assert rfn(o_bc, o_eager) < 0.05, f"bsz=2 q_len={q_len} BC vs eager rfn {rfn(o_bc, o_eager):.4f}"
            kv0 += q_len
            kv1 += q_len

        # 4. Audit BOTH rows' entire pooled planes against exact MRoPE + decode-offset torch reference
        bpp = PAGE_SIZE // COMPRESS_RATIO
        for b, (kv_end, f_row) in enumerate(((kv0, full0_freqs[0]), (kv1, full1_freqs[0]))):
            t_idx = torch.arange(kv_end, device = device)
            raw_stored = layer.raw_k.view(-1, INDEXER_DIM)[
                bt[b].long()[t_idx // PAGE_SIZE] * PAGE_SIZE + t_idx % PAGE_SIZE
            ]
            ref_pooled = _ref_qsa_planes(idx, raw_stored, f_row[:kv_end])
            nb = kv_end // COMPRESS_RATIO
            pools = torch.arange(nb, device = device)
            got_pooled = layer.pooled.view(-1, INDEXER_DIM)[
                bt[b].long()[pools // bpp] * bpp + pools % bpp
            ]
            assert rfn(got_pooled, ref_pooled) < 5e-3, \
                f"row {b} pooled plane after packed prefill + BC decode: rfn {rfn(got_pooled, ref_pooled):.3e}"
    finally:
        attn.unload()
