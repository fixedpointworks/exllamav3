from __future__ import annotations

import os
import torch
import triton
import triton.language as tl

from .common import AttnArgs
from .smem import device_capability
from ...ext import exllamav3_ext as ext
from ...util.backend import ROCM

_LOG2E = 1.4426950408889634
_VISION_SAGE_ATTN = os.environ.get("EXL3_VISION_SAGE_ATTN", "1") != "0"

# Guarded per-block PV scaling threshold: BLOCK_N(64) * 512.0 = 32768 < 65504 (fp16 max),
# keeping regular vision activations (typically |V| < 20) unscaled while preventing fp16
# accumulator overflow on arbitrary extreme inputs up to the fp16 limit.
_PV_SAFE_V_MAX = 512.0


@triton.jit
def _quant_q_rowwise_d72_kernel(
    x_ptr,
    q_hi_ptr,
    q_lo_ptr,
    s_ptr,
    S,
    H,
    D: tl.constexpr,
    stride_xb,
    stride_xs,
    stride_xh,
    stride_xd,
    S_pad,
    BLOCK_S: tl.constexpr,
):
    pid_bh = tl.program_id(0)
    pid_blk = tl.program_id(1)
    b = pid_bh // H
    h = pid_bh % H
    offs_s = pid_blk * BLOCK_S + tl.arange(0, BLOCK_S)
    mask_s = offs_s < S
    offs_hi = tl.arange(0, 64)
    offs_lo = tl.arange(0, 32)
    mask_lo = offs_lo < (D - 64)

    base_x = x_ptr + b.to(tl.int64) * stride_xb + h.to(tl.int64) * stride_xh
    offs_s64 = offs_s.to(tl.int64)
    offs_hi64 = offs_hi.to(tl.int64)
    offs_lo64 = (64 + offs_lo).to(tl.int64)
    x_hi = tl.load(
        base_x + offs_s64[:, None] * stride_xs + offs_hi64[None, :] * stride_xd,
        mask = mask_s[:, None],
        other = 0.0,
    ).to(tl.float32)
    x_lo = tl.load(
        base_x + offs_s64[:, None] * stride_xs + offs_lo64[None, :] * stride_xd,
        mask = mask_s[:, None] & mask_lo[None, :],
        other = 0.0,
    ).to(tl.float32)

    rmax = tl.maximum(tl.max(tl.abs(x_hi), axis = 1), tl.max(tl.abs(x_lo), axis = 1))
    scale = tl.maximum(rmax / 127.0, 1e-8)
    inv_scale = 1.0 / scale
    q_hi = tl.maximum(tl.minimum(tl.extra.cuda.libdevice.rint(x_hi * inv_scale[:, None]), 127.0), -127.0).to(tl.int8)
    q_lo = tl.maximum(tl.minimum(tl.extra.cuda.libdevice.rint(x_lo * inv_scale[:, None]), 127.0), -127.0).to(tl.int8)

    bh64 = pid_bh.to(tl.int64)
    s_pad64 = S_pad.to(tl.int64)
    tl.store(q_hi_ptr + bh64 * s_pad64 * 64 + offs_s64[:, None] * 64 + offs_hi[None, :], q_hi)
    tl.store(q_lo_ptr + bh64 * s_pad64 * 32 + offs_s64[:, None] * 32 + offs_lo[None, :], q_lo)
    tl.store(s_ptr + bh64 * s_pad64 + offs_s64, scale)


@triton.jit
def _quant_k_blockwise_d72_kernel(
    x_ptr,
    v_ptr,
    k_hi_ptr,
    k_lo_ptr,
    s_ptr,
    v_blk_max_ptr,
    mean_ptr,
    S,
    H,
    D: tl.constexpr,
    stride_xb,
    stride_xs,
    stride_xh,
    stride_xd,
    stride_vb,
    stride_vs,
    stride_vh,
    stride_vd,
    S_pad,
    NUM_BLOCKS,
    BLOCK_S: tl.constexpr,
):
    pid_bh = tl.program_id(0)
    pid_blk = tl.program_id(1)
    b = pid_bh // H
    h = pid_bh % H
    offs_s = pid_blk * BLOCK_S + tl.arange(0, BLOCK_S)
    mask_s = offs_s < S
    offs_hi = tl.arange(0, 64)
    offs_lo = tl.arange(0, 32)
    mask_lo = offs_lo < (D - 64)
    offs_s64 = offs_s.to(tl.int64)
    offs_hi64 = offs_hi.to(tl.int64)
    offs_lo64 = (64 + offs_lo).to(tl.int64)

    base_x = x_ptr + b.to(tl.int64) * stride_xb + h.to(tl.int64) * stride_xh
    x_hi = tl.load(
        base_x + offs_s64[:, None] * stride_xs + offs_hi64[None, :] * stride_xd,
        mask = mask_s[:, None],
        other = 0.0,
    ).to(tl.float32)
    x_lo = tl.load(
        base_x + offs_s64[:, None] * stride_xs + offs_lo64[None, :] * stride_xd,
        mask = mask_s[:, None] & mask_lo[None, :],
        other = 0.0,
    ).to(tl.float32)

    m_base = mean_ptr + pid_bh.to(tl.int64) * D
    m_hi = tl.load(m_base + offs_hi)
    m_lo = tl.load(m_base + 64 + offs_lo, mask = mask_lo, other = 0.0)
    x_hi = tl.where(mask_s[:, None], x_hi - m_hi[None, :], 0.0)
    x_lo = tl.where(mask_s[:, None] & mask_lo[None, :], x_lo - m_lo[None, :], 0.0)

    bmax = tl.maximum(tl.max(tl.abs(x_hi)), tl.max(tl.abs(x_lo)))
    scale = tl.maximum(bmax / 127.0, 1e-8)
    inv_scale = 1.0 / scale
    k_hi = tl.maximum(tl.minimum(tl.extra.cuda.libdevice.rint(x_hi * inv_scale), 127.0), -127.0).to(tl.int8)
    k_lo = tl.maximum(tl.minimum(tl.extra.cuda.libdevice.rint(x_lo * inv_scale), 127.0), -127.0).to(tl.int8)

    # Co-compute per-block finite |V| max in the same pass (zero temporary allocation).
    # Ignoring non-finite entries keeps pv_scale > 0 and protects finite channels from FP16
    # PV overflow even when another channel in the same head contains +/-inf or NaN.
    base_v = v_ptr + b.to(tl.int64) * stride_vb + h.to(tl.int64) * stride_vh
    v_hi = tl.load(
        base_v + offs_s64[:, None] * stride_vs + offs_hi64[None, :] * stride_vd,
        mask = mask_s[:, None],
        other = 0.0,
    ).to(tl.float32)
    v_lo = tl.load(
        base_v + offs_s64[:, None] * stride_vs + offs_lo64[None, :] * stride_vd,
        mask = mask_s[:, None] & mask_lo[None, :],
        other = 0.0,
    ).to(tl.float32)
    av_hi = tl.abs(v_hi)
    av_lo = tl.abs(v_lo)
    vmax = tl.maximum(
        tl.max(tl.where(av_hi <= 65504.0, av_hi, 0.0)),
        tl.max(tl.where(av_lo <= 65504.0, av_lo, 0.0)),
    )

    bh64 = pid_bh.to(tl.int64)
    s_pad64 = S_pad.to(tl.int64)
    tl.store(k_hi_ptr + bh64 * s_pad64 * 64 + offs_s64[:, None] * 64 + offs_hi[None, :], k_hi)
    tl.store(k_lo_ptr + bh64 * s_pad64 * 32 + offs_s64[:, None] * 32 + offs_lo[None, :], k_lo)
    tl.store(s_ptr + bh64 * NUM_BLOCKS + pid_blk, scale)
    tl.store(v_blk_max_ptr + bh64 * NUM_BLOCKS + pid_blk, vmax)


@triton.jit
def _sage_attn_d72_kernel(
    q_hi_ptr,
    q_lo_ptr,
    qs_ptr,
    k_hi_ptr,
    k_lo_ptr,
    ks_ptr,
    pv_scale_ptr,
    v_clamp_ptr,
    v_ptr,
    o_ptr,
    S,
    H,
    D: tl.constexpr,
    S_pad_q,
    S_pad_k,
    NUM_K_BLKS,
    stride_vb,
    stride_vs,
    stride_vh,
    stride_vd,
    stride_ob,
    stride_os,
    stride_oh,
    stride_od,
    sm_scale_log2,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = pid_bh // H
    h = pid_bh % H

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < S
    offs_hi = tl.arange(0, 64)
    offs_lo32 = tl.arange(0, 32)
    offs_lo16 = tl.arange(0, 16)
    mask_lo16 = offs_lo16 < (D - 64)

    bh64 = pid_bh.to(tl.int64)
    sq64 = S_pad_q.to(tl.int64)
    sk64 = S_pad_k.to(tl.int64)
    offs_m64 = offs_m.to(tl.int64)
    offs_hi64 = offs_hi.to(tl.int64)
    offs_lo16_64 = (64 + offs_lo16).to(tl.int64)

    q_hi = tl.load(q_hi_ptr + bh64 * sq64 * 64 + offs_m64[:, None] * 64 + offs_hi[None, :])
    q_lo = tl.load(q_lo_ptr + bh64 * sq64 * 32 + offs_m64[:, None] * 32 + offs_lo32[None, :])
    q_scale = tl.load(qs_ptr + bh64 * sq64 + offs_m64) * sm_scale_log2
    pv_scale = tl.load(pv_scale_ptr + bh64)
    v_clamp = tl.load(v_clamp_ptr + bh64)

    m_i = tl.full([BLOCK_M], float("-inf"), dtype = tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype = tl.float32)
    acc_hi = tl.zeros([BLOCK_M, 64], dtype = tl.float32)
    acc_lo = tl.zeros([BLOCK_M, 16], dtype = tl.float32)

    base_k_hi = k_hi_ptr + bh64 * sk64 * 64
    base_k_lo = k_lo_ptr + bh64 * sk64 * 32
    base_ks = ks_ptr + bh64 * NUM_K_BLKS
    base_v = v_ptr + b.to(tl.int64) * stride_vb + h.to(tl.int64) * stride_vh

    full_k_blks = S // BLOCK_N
    for n_blk in range(0, full_k_blks):
        offs_n = n_blk * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_n64 = offs_n.to(tl.int64)
        k_hi_t = tl.load(base_k_hi + offs_n64[None, :] * 64 + offs_hi[:, None])
        k_lo_t = tl.load(base_k_lo + offs_n64[None, :] * 32 + offs_lo32[:, None])
        k_scale = tl.load(base_ks + n_blk)

        qk = tl.dot(q_hi, k_hi_t, out_dtype = tl.int32)
        qk = tl.dot(q_lo, k_lo_t, acc = qk, out_dtype = tl.int32)
        qk_f = qk.to(tl.float32) * (q_scale[:, None] * k_scale)

        m_ij = tl.maximum(m_i, tl.max(qk_f, axis = 1))
        p = tl.math.exp2(qk_f - m_ij[:, None])
        alpha = tl.math.exp2(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, axis = 1)
        acc_hi = acc_hi * alpha[:, None]
        acc_lo = acc_lo * alpha[:, None]

        v_hi = tl.load(base_v + offs_n64[:, None] * stride_vs + offs_hi64[None, :] * stride_vd)
        v_lo = tl.load(
            base_v + offs_n64[:, None] * stride_vs + offs_lo16_64[None, :] * stride_vd,
            mask = mask_lo16[None, :],
            other = 0.0,
        )
        p_h = (p * pv_scale).to(tl.float16)
        acc_hi += tl.dot(p_h, v_hi, out_dtype = tl.float16).to(tl.float32)
        acc_lo += tl.dot(p_h, v_lo, out_dtype = tl.float16).to(tl.float32)
        m_i = m_ij

    if full_k_blks < NUM_K_BLKS:
        n_blk = full_k_blks
        offs_n = n_blk * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < S
        offs_n64 = offs_n.to(tl.int64)
        k_hi_t = tl.load(base_k_hi + offs_n64[None, :] * 64 + offs_hi[:, None])
        k_lo_t = tl.load(base_k_lo + offs_n64[None, :] * 32 + offs_lo32[:, None])
        k_scale = tl.load(base_ks + n_blk)

        qk = tl.dot(q_hi, k_hi_t, out_dtype = tl.int32)
        qk = tl.dot(q_lo, k_lo_t, acc = qk, out_dtype = tl.int32)
        qk_f = tl.where(mask_n[None, :], qk.to(tl.float32) * (q_scale[:, None] * k_scale), float("-inf"))

        m_ij = tl.maximum(m_i, tl.max(qk_f, axis = 1))
        p = tl.math.exp2(qk_f - m_ij[:, None])
        alpha = tl.math.exp2(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, axis = 1)
        acc_hi = acc_hi * alpha[:, None]
        acc_lo = acc_lo * alpha[:, None]

        v_hi = tl.load(
            base_v + offs_n64[:, None] * stride_vs + offs_hi64[None, :] * stride_vd,
            mask = mask_n[:, None],
            other = 0.0,
        )
        v_lo = tl.load(
            base_v + offs_n64[:, None] * stride_vs + offs_lo16_64[None, :] * stride_vd,
            mask = mask_n[:, None] & mask_lo16[None, :],
            other = 0.0,
        )
        p_h = (p * pv_scale).to(tl.float16)
        acc_hi += tl.dot(p_h, v_hi, out_dtype = tl.float16).to(tl.float32)
        acc_lo += tl.dot(p_h, v_lo, out_dtype = tl.float16).to(tl.float32)

    # Softmax is a convex combination of V rows, so every finite output satisfies |O| <= v_clamp
    # (the per-head max finite |V|, <= 65504). Clamping only finite values prevents slight FP16 PV
    # rounding near 65504 from overflowing to inf while preserving genuine +/-inf/NaN channels.
    inv_l = 1.0 / (l_i * pv_scale)
    raw_hi = acc_hi * inv_l[:, None]
    raw_lo = acc_lo * inv_l[:, None]
    fin_hi = (raw_hi == raw_hi) & (tl.abs(raw_hi) < float("inf"))
    fin_lo = (raw_lo == raw_lo) & (tl.abs(raw_lo) < float("inf"))
    out_hi_f = tl.where(fin_hi, tl.maximum(tl.minimum(raw_hi, v_clamp), -v_clamp), raw_hi)
    out_lo_f = tl.where(fin_lo, tl.maximum(tl.minimum(raw_lo, v_clamp), -v_clamp), raw_lo)
    out_hi = out_hi_f.to(tl.float16)
    out_lo = out_lo_f.to(tl.float16)

    base_o = o_ptr + b.to(tl.int64) * stride_ob + h.to(tl.int64) * stride_oh
    tl.store(
        base_o + offs_m64[:, None] * stride_os + offs_hi64[None, :] * stride_od,
        out_hi,
        mask = mask_m[:, None],
    )
    tl.store(
        base_o + offs_m64[:, None] * stride_os + offs_lo16_64[None, :] * stride_od,
        out_lo,
        mask = mask_m[:, None] & mask_lo16[None, :],
    )


def fn_triton_sage_attn_nocache(args: AttnArgs) -> torch.Tensor | None:
    """
    Cache-less non-causal SageAttention (per-row INT8 Q, smooth per-block INT8 K,
    two-level FP16-accumulated PV) specialized for head_dim=72 vision self-attention on
    CUDA sm_80+. Use a native attention tile on Ada for aligned images and Triton otherwise.
    """
    if (
        not _VISION_SAGE_ATTN or
        ROCM or
        args.has_kv_cache() or
        args.causal or
        args.is_swa() or
        args.is_varlen() or
        args.is_gqa() or
        args.q_len <= 0 or
        args.q_len != args.kv_len or
        args.softcap != 0.0 or
        args.sinks is not None or
        args.non_causal_spans or
        args.per_query() or
        not (args.sm_scale > 0.0) or
        args.dim != 72 or
        args.k.shape != args.q.shape or
        args.v.shape != args.q.shape or
        args.q.device.type != "cuda" or
        args.k.device != args.q.device or
        args.v.device != args.q.device or
        args.q.dtype != torch.float16 or
        args.k.dtype != torch.float16 or
        args.v.dtype != torch.float16
    ):
        return None

    cap = device_capability(args.q.device)
    if cap is None or cap < (8, 0):
        return None

    q, k, v = args.q, args.k, args.v
    B, S, H, D = q.shape
    BH = B * H
    BLOCK_M, BLOCK_N = 128, 64
    num_q_blks = triton.cdiv(S, BLOCK_M)
    num_k_blks = triton.cdiv(S, BLOCK_N)
    S_pad_q = num_q_blks * BLOCK_M
    S_pad_k = num_k_blks * BLOCK_N

    with torch.cuda.device(q.device):
        q_hi = torch.empty((BH, S_pad_q, 64), dtype = torch.int8, device = q.device)
        q_lo = torch.empty((BH, S_pad_q, 32), dtype = torch.int8, device = q.device)
        qs = torch.empty((BH, S_pad_q), dtype = torch.float32, device = q.device)
        _quant_q_rowwise_d72_kernel[(BH, num_q_blks)](
            q, q_hi, q_lo, qs,
            S, H, D,
            q.stride(0), q.stride(1), q.stride(2), q.stride(3),
            S_pad_q,
            BLOCK_S = BLOCK_M,
            num_warps = 4,
        )

        k_mean = k.mean(dim = 1, dtype = torch.float32).contiguous()
        k_hi = torch.empty((BH, S_pad_k, 64), dtype = torch.int8, device = k.device)
        k_lo = torch.empty((BH, S_pad_k, 32), dtype = torch.int8, device = k.device)
        ks = torch.empty((BH, num_k_blks), dtype = torch.float32, device = k.device)
        v_blk_max = torch.empty((BH, num_k_blks), dtype = torch.float32, device = k.device)
        _quant_k_blockwise_d72_kernel[(BH, num_k_blks)](
            k, v, k_hi, k_lo, ks, v_blk_max, k_mean,
            S, H, D,
            k.stride(0), k.stride(1), k.stride(2), k.stride(3),
            v.stride(0), v.stride(1), v.stride(2), v.stride(3),
            S_pad_k, num_k_blks,
            BLOCK_S = BLOCK_N,
            num_warps = 4,
        )
        del k_mean

        v_head_max = v_blk_max.amax(dim = 1)
        del v_blk_max
        o = torch.empty_like(q)
        if (
            cap == (8, 9) and BH <= 65535 and S * H * D <= 0x7fffffff and
            v.is_contiguous() and v.data_ptr() % 16 == 0 and o.is_contiguous()
        ):
            ext.sage_attn_d72(
                q_hi, q_lo, qs, k_hi, k_lo, ks, v_head_max, v, o,
                args.sm_scale * _LOG2E, _PV_SAFE_V_MAX,
            )
            return o

        pv_scale = torch.where(
            v_head_max > _PV_SAFE_V_MAX,
            _PV_SAFE_V_MAX / v_head_max.clamp(min = _PV_SAFE_V_MAX),
            torch.ones_like(v_head_max),
        ).contiguous()
        v_clamp = v_head_max.clamp(max = 65504.0).contiguous()
        del v_head_max

        _sage_attn_d72_kernel[(num_q_blks, BH)](
            q_hi, q_lo, qs,
            k_hi, k_lo, ks,
            pv_scale,
            v_clamp,
            v, o,
            S, H, D,
            S_pad_q, S_pad_k, num_k_blks,
            v.stride(0), v.stride(1), v.stride(2), v.stride(3),
            o.stride(0), o.stride(1), o.stride(2), o.stride(3),
            args.sm_scale * _LOG2E,
            BLOCK_M = BLOCK_M,
            BLOCK_N = BLOCK_N,
            num_warps = 4,
            num_stages = 2,
        )
        del q_hi, q_lo, qs, k_hi, k_lo, ks, pv_scale, v_clamp

    return o
