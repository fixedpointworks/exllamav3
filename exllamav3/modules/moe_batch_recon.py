"""
Batched reconstruct path for hot MoE experts at prefill.

Experts with more assigned rows than the fused kernel's temp-row capacity run through the
reconstruct path: dequantize the expert's matrices to fp16, run cuBLAS GEMMs. This module groups
experts (up to EXL3_MOE_RECON_BATCH per group, sorted by row count so the padding is small) and
runs each group with a fixed number of launches:

  - one pointer-table reconstruct per projection over all B matrices
  - the rows of each expert are gathered into a [B, cmax, k] slab (padding rows read a zero row
    and target a sink row of the output, so no masking is needed) and multiplied with one
    strided-batched fp16 GEMM per projection (fp32 accumulation, same as hgemm)
  - the Hadamard transforms run once per slab (had_r_128_batch: per-expert suh / svh rows
    picked from stacked [E, dim] tables, fp32 output for the down projection), which is the
    same arithmetic as the per-expert path: the rotated-basis weights are exact in fp16, only
    the activations round. EXL3_MOE_RECON_FOLDED=1 instead folds both transforms into the weights
    (reconstruct_had, the dense Linear prefill formulation): fewer launches, but the folded
    weights round to fp16, roughly doubling the relative error of the expert output
  - the activation runs over the whole slab, and one index_add_ folds the weighted results into
    the accumulator

Weights that would not fit the reconstruct scratch budget (EXL3_MOE_RECON_MB) shrink the group.
"""

from __future__ import annotations
import os
import numpy as np
import torch
from ..ext import exllamav3_ext as ext
from ..util.backend import compute_capability
from ..util.device_copy import host_to_device
from .quant.exl3 import int8_prefill_mode, int8_prefill_max_k

RECON_BATCH = max(1, int(os.environ.get("EXL3_MOE_RECON_BATCH", 16)))
RECON_BATCH_I8 = max(1, int(os.environ.get("EXL3_MOE_RECON_BATCH_I8", 128)))
# Padded rows per group (B * cmax): bounds the gathered input / intermediate slabs
RECON_ROWS = max(1, int(os.environ.get("EXL3_MOE_RECON_ROWS", 16384)))
# Dequantized weight scratch budget (two live projections at a time)
RECON_MB = max(1, int(os.environ.get("EXL3_MOE_RECON_MB", 256)))
# Folded reconstruct (suh / Hadamard / svh applied to the dequantized weights, the dense
# Linear prefill formulation) vs Hadamards on the activation slabs. Default on
RECON_FOLDED = os.environ.get("EXL3_MOE_RECON_FOLDED", "1") != "0"
# INT8 Tensor-Core ragged MoE BatchRecon (CUDA sm_80+, BM=64): default ON when eligible
RECON_INT8 = os.environ.get("EXL3_MOE_RECON_INT8", "1") != "0"
# Online-trellis-decoded INT8 ragged MoE GEMM (BM=32/64, zero reconstruct_int8_batch / w_scratch): default ON
RECON_FUSED_I8 = os.environ.get("EXL3_MOE_RECON_FUSED_I8", "1") != "0"
# Row threshold below which experts stay on fused exl3_moe when INT8 ragged BatchRecon is active
RECON_INT8_MIN_ROWS = max(0, int(os.environ.get("EXL3_MOE_RECON_INT8_MIN_ROWS", 48)))
# Max activation width covered by float SMEM in had_r_128_quant_int8_moe_rows / act_mul_had_r_128_quant_int8_ragged
# (12160 * 4 = 48640 B, leaving headroom for static SMEM under the 48 KiB default limit)
_INT8_MAX_SMEM_COLS = 12160
_INT8_ACT_TYPES = {"silu": 0, "gelu": 1, "relu2": 2}
# The batched tier takes every expert up to the padded-rows budget (RECON_ROWS): its one-launch
# reconstruct and the library GEMM over the slab beat the per-expert reconstruct path (one
# dequant + three GEMMs + a gather and a scatter per expert) at every row count, large experts
# included, so the tier is no longer limited to experts whose GEMM could not fill the GPU on
# its own. EXL3_MOE_RECON_TILES restores that limit (ceil(m/128) * ceil(n/128) output tiles per
# expert GEMM, as a budget); EXL3_MOE_RECON_MAX_ROWS caps rows directly. Both stay within
# RECON_ROWS, which the autosplit worst-case measure assumes for a single group
RECON_TILES = int(os.environ.get("EXL3_MOE_RECON_TILES", 0))
RECON_MAX_ROWS = int(os.environ.get("EXL3_MOE_RECON_MAX_ROWS", 0))
# Give up on adding a smaller expert to a group once padded rows would exceed this multiple of
# the real rows: a group of very uneven experts wastes GEMM work on zeros.
PAD_MAX = float(os.environ.get("EXL3_MOE_RECON_PAD", 1.1))
# Accumulation when the tier is not writing into the layer's slot scratch (the streamed CPU
# tier, and the GPU path with EXL3_MOE_FUSED_DET=0): one index_add_ per expert (bit-
# reproducible, up to B launches per group) or a single atomic index_add_ over the padded slab.
# Follows EXL3_MOE_FUSED_DET unless EXL3_MOE_RECON_DET is set explicitly
DETERMINISTIC = os.environ.get("EXL3_MOE_RECON_DET", os.environ.get("EXL3_MOE_FUSED_DET", "0")) != "0"

# act(g, u) -> a kernels; gateless relu2 rides relu_mul(u, u, a) = relu2(u)
_ACT_CALLS_GATED = {
    "silu": ext.silu_mul,
    "gelu": ext.gelu_mul,
    "swiglu_oai": ext.silu_oai_mul,
    "relu2": ext.relu2_mul,
}
_ACT_CALLS_GATELESS = {"relu2": ext.relu_mul}
# MoeCpuHost spec["activation"] indices
_ACT_IDX = {0: "silu", 1: "gelu", 2: "relu2", 3: "swiglu_oai", 5: "swiglu_softcap"}


def plan_groups(experts, count_of, batch_max = None, ragged = False):
    """Split `experts` (ids) into groups for run_group, largest first, so each group's padding
    stays small. count_of: id -> row count. ragged: the group's products take each expert's own
    row count (BatchReconLayer.ragged), so nothing is padded and a group fills up to the batch
    and row caps whatever its experts' sizes"""
    batch_max = batch_max or RECON_BATCH
    order = sorted(experts, key = lambda e: -count_of(e))
    groups, cur, cmax, real = [], [], 0, 0
    for e in order:
        c = count_of(e)
        if cur:
            nb = len(cur) + 1
            if ragged:
                full = nb > batch_max or real + c > RECON_ROWS
            else:
                full = nb > batch_max or nb * cmax > RECON_ROWS or nb * cmax > PAD_MAX * (real + c)
            if full:
                groups.append(cur)
                cur = []
        if not cur:
            cmax, real = c, 0
        cur.append(e)
        real += c
    if cur:
        groups.append(cur)
    return groups


def _ragged_kernel(device, dims) -> bool:
    """Whether the ragged products of these projection shapes (k, n, K) run as single launches of the
    fp16-accumulator kernel on this device (else ext.hgemm_ragged falls back to a product per expert, which
    the padded groups beat)"""
    if not getattr(ext, "HAS_HGEMM_F16ACC", False):
        return False
    d = torch.device(device)
    if d.type != "cuda":
        return False
    if any(p is not None and (p[0] % 64 or p[1] % 128) for p in dims):
        return False
    return ext.hgemm_f16acc_status(d.index if d.index is not None else torch.cuda.current_device()) == 1


def _int8_ragged_eligible(device, dims_g, dims_u, dims_d, cb_g, cb_u, cb_d, act: str) -> bool:
    if not RECON_INT8 or int8_prefill_mode == 0:
        return False
    if not (getattr(ext, "HAS_IGEMM_RAGGED", False) and getattr(ext, "HAS_INT8_PREFILL", False)):
        return False
    if dims_g is None or act not in _INT8_ACT_TYPES:
        return False
    d = torch.device(device)
    if d.type != "cuda" or compute_capability(d) < (8, 0):
        return False
    for dims, cb in ((dims_g, cb_g), (dims_u, cb_u), (dims_d, cb_d)):
        k, n, K = dims
        mcg, mul1 = cb
        if k % 128 or n % 128 or k > _INT8_MAX_SMEM_COLS:
            return False
        if not (0 < K <= int8_prefill_max_k):
            return False
        if bool(mcg) == bool(mul1):
            return False
        if not float(K).is_integer() and not mul1:
            return False
    return True


def _addr_table_np(t) -> np.ndarray:
    """[E] int64 host array of per-expert row addresses: rows of a stacked [E, dim] tensor
    or the data pointers of a list of per-expert vectors"""
    if torch.is_tensor(t):
        assert t.dim() == 2 and t.is_contiguous()
        step = t.shape[1] * t.element_size()
        return np.arange(t.shape[0], dtype = np.int64) * step + t.data_ptr()
    return np.fromiter((x.data_ptr() for x in t), dtype = np.int64, count = len(t))


def _addr_table(t, device):
    """[E] int64 device tensor of per-expert row addresses: rows of a stacked [E, dim] tensor
    or the data pointers of a list of per-expert vectors"""
    if torch.is_tensor(t):
        assert t.dim() == 2 and t.is_contiguous()
        step = t.shape[1] * t.element_size()
        return t.data_ptr() + torch.arange(t.shape[0], dtype = torch.long, device = device) * step
    return torch.tensor([x.data_ptr() for x in t], dtype = torch.long, device = device)


def _stacked(t):
    return t.contiguous() if torch.is_tensor(t) else torch.stack(list(t)).contiguous()


def batch_cap(dims_g, dims_u, dims_d):
    """Largest group the weight scratch budget allows for these projection shapes (gate and up
    are live together, down reuses the gate scratch)"""
    kg, ng = (dims_g[0], dims_g[1]) if dims_g else (0, 0)
    per = 2 * (max(kg * ng, dims_d[0] * dims_d[1]) + dims_u[0] * dims_u[1])
    return max(1, min(RECON_BATCH, (RECON_MB << 20) // per))


def max_group_rows(dims_u, dims_d):
    """Row cap for an expert to join the batched tier (see RECON_TILES / RECON_MAX_ROWS)"""
    if RECON_MAX_ROWS > 0:
        return min(RECON_MAX_ROWS, RECON_ROWS)
    if RECON_TILES > 0:
        n_min = min(dims_u[1], dims_d[1])
        return max(128, min(RECON_ROWS, (RECON_TILES * 128 * 128) // n_min))
    return RECON_ROWS


def worst_case_bytes(dims_g, dims_u, dims_d, interm_fp32: bool, assignments: int,
                     slot_mode: bool) -> int:
    """Upper bound on one group's per-call temporaries (weight slabs, gathered input,
    gate / up slabs, activation, and the fp32 down slab unless it lands in the caller's slot
    scratch) for `assignments` routed rows in total: the autosplit loader's worst-case
    measure. Computes the peak across FP16, legacy INT8 (with weight scratch), and online-decoded
    INT8 (zero weight scratch, higher batch cap) paths and returns their maximum."""
    ku, nu = dims_u[0], dims_u[1]
    kd, nd = dims_d[0], dims_d[1]
    kg, ng = (dims_g[0], dims_g[1]) if dims_g else (0, 0)
    cmax = min(max_group_rows(dims_u, dims_d), assignments)
    idt = 4 if interm_fp32 else 2

    single_max = assignments if (RECON_MAX_ROWS <= 0 and RECON_TILES <= 0) else cmax

    # FP16 BatchRecon peak (include extra xh slab of width max(ku, kd) when unfolded, and single oversized ragged expert)
    def fp16_peak(rows: int, w_bytes: int) -> int:
        total = w_bytes + rows * ku * 2 + rows * nu * idt * (2 if dims_g else 1)
        if not RECON_FOLDED:
            total += rows * max(ku, kd) * 2
        if interm_fp32:
            total += rows * nu * 2
        if not slot_mode:
            total += rows * nd * 4
        return total

    cap_fp16 = batch_cap(dims_g, dims_u, dims_d)
    per_fp16 = 2 * (max(kg * ng, kd * nd) + ku * nu)
    rows_fp16 = min(cap_fp16 * cmax, RECON_ROWS, int(assignments * PAD_MAX) + cmax)
    total_fp16 = max(fp16_peak(rows_fp16, cap_fp16 * per_fp16), fp16_peak(single_max, per_fp16))

    if not (RECON_INT8 and dims_g is not None):
        return total_fp16

    def int8_peak(rows: int, w_bytes: int) -> int:
        # Peak live buffers during _run_group_int8_ragged:
        #   stage 1 (u + g): xq_g + xq_u + rs_g + rs_u + u + g + w_bytes
        #   stage 2 (act_mul): g + u + xq_d + rs_d + w_bytes
        #   stage 3 (down): xq_d + rs_d + d (if not slot_mode) + w_bytes
        #   stage 4 (non-slot scatter, after freeing xq_d/rs_d/w_scratch): d + src + tok + weights
        stage_gu = w_bytes + rows * (kg + ku + 8) + rows * (nu + ng) * idt
        stage_act = w_bytes + rows * (ng + nu) * idt + rows * (kd + 4)
        stage_down = w_bytes + rows * (kd + 4) + (0 if slot_mode else rows * nd * 4)
        stage_scatter = 0 if slot_mode else rows * (nd * 4 + 24)
        return max(stage_gu, stage_act, stage_down, stage_scatter)

    per_i8 = max(kg * ng, kd * nd, ku * nu)
    cap_legacy = max(1, min(RECON_BATCH_I8, (RECON_MB << 20) // per_i8)) if per_i8 > 0 else 1
    rows_legacy = min(cap_legacy * cmax, RECON_ROWS, assignments)
    total_legacy = max(int8_peak(rows_legacy, cap_legacy * per_i8), int8_peak(single_max, per_i8))
    if RECON_FUSED_I8:
        rows_online = min(RECON_BATCH_I8 * cmax, RECON_ROWS, assignments)
        total_online = max(int8_peak(rows_online, 0), int8_peak(single_max, 0))
    else:
        total_online = 0
    return max(total_fp16, total_legacy, total_online)


class BatchReconLayer:
    """Per-layer constants for the batched path: projection dims, codebook flags, activation,
    and the stacked per-expert sign vectors. Trellis pointer tables are supplied per call (they
    differ between GPU-resident and streamed experts)."""

    def __init__(self, dims_g, dims_u, dims_d, cb_g, cb_u, cb_d, activation, act_limit, device,
                 scales, folded = None, interm_fp32 = False, act_limit2 = None, ragged = None, int8 = None):
        # dims: (k, n, K); cb: (mcg, mul1); scales: per projection ("g", "u", "d") a pair of
        # lists of per-expert suh (k) and svh (n) half tensors, stacked here into [E, dim]
        # tables
        self.gated = dims_g is not None
        self.dims_g, self.dims_u, self.dims_d = dims_g, dims_u, dims_d
        self.cb_g, self.cb_u, self.cb_d = cb_g, cb_u, cb_d
        act = _ACT_IDX[activation] if isinstance(activation, int) else activation
        self.act_limit = float(act_limit or 0.0)
        if act == "swiglu_softcap":
            # Two limits: act_limit caps the gate's linear factor, act_limit2 the up projection
            assert self.gated
            limit2 = float(act_limit2)
            self.act_call = lambda g, u, a, limit: ext.softcap_swiglu_mul(g, u, a, limit, limit2)
        else:
            self.act_call = (_ACT_CALLS_GATED if self.gated else _ACT_CALLS_GATELESS)[act]
        self.device = device
        self.cap = batch_cap(dims_g, dims_u, dims_d)
        self.max_rows = max_group_rows(dims_u, dims_d)
        # Static per-expert trellis pointer tables ([E] int64, device + host mirror) when the
        # experts are resident: the per-group tables are packed on host into a single H2D copy
        # per layer, avoiding per-group device index_select launches.
        self.ptr_tables = None
        self.ptr_tables_h = None
        self.folded = RECON_FOLDED if folded is None else folded
        self.int8_act_type = _INT8_ACT_TYPES.get(act, -1)
        self.int8_ragged = (
            (int8 is not False) and (ragged is None or bool(ragged)) and
            _int8_ragged_eligible(device, dims_g, dims_u, dims_d, cb_g, cb_u, cb_d, act)
        )
        self.int8_fused_online = (
            self.int8_ragged and RECON_FUSED_I8 and getattr(ext, "HAS_EXL3_IGEMM_RAGGED", False) and
            dims_g[2] <= 5 and dims_u[2] <= 5 and dims_d[2] <= 5
        )
        self._per_i8_bytes = 0
        self._legacy_i8_cap = 0
        if self.int8_ragged:
            self.ragged = True
            self._per_i8_bytes = max(dims_g[0] * dims_g[1], dims_u[0] * dims_u[1], dims_d[0] * dims_d[1])
            self._legacy_i8_cap = max(1, min(RECON_BATCH_I8, (RECON_MB << 20) // self._per_i8_bytes))
            self.cap = RECON_BATCH_I8 if self.int8_fused_online else self._legacy_i8_cap
        else:
            # Ragged groups: a group's rows sit back to back, every expert with its own row count, and each
            # projection is one launch over all of them (ext.hgemm_ragged). Nothing is padded, so groups are
            # not held to experts of similar size. Needs the transforms folded into the weights (the Hadamards
            # on the activation slabs work on equal row blocks) and pays where the fp16-accumulator kernel runs
            if ragged is None:
                ragged = self.folded and _ragged_kernel(device, (dims_g, dims_u, dims_d))
            self.ragged = bool(ragged) and self.folded and getattr(ext, "HAS_HGEMM_F16ACC", False)
        # Ragged: an expert with more rows than a group's budget runs as a group of its own, which takes less
        # than the per-expert path would for the same rows, so no expert is left to that path (unless a row
        # cap was asked for)
        if self.ragged and RECON_MAX_ROWS <= 0 and RECON_TILES <= 0:
            self.max_rows = 1 << 62
        # fp32 gate / up outputs (models whose intermediates overflow fp16, e.g. gemma4): the
        # activation kernels take fp32 in and write the fp16 activation the down GEMM consumes
        self.interm_fp32 = interm_fp32
        # Per-expert sign vectors. Folded / INT8 ragged: [E] int64 address tables pointing into the
        # caller's own suh/svh tensors, no copy (expert swaps copy_ in place, so the addresses
        # stay valid; a stacked copy cost ~7.5 MiB per 512-expert layer, 180 MiB per device on
        # Qwen3.8). Unfolded: stacked [E, dim] tables for had_r_128_batch, shared when the
        # caller's tables are already stacked
        self.scales = {}
        self.scale_ptrs = {}
        self.scale_ptrs_h = {}
        self._need_scale_ptrs = self.folded or self.int8_ragged
        for p in ("g", "u", "d") if self.gated else ("u", "d"):
            suh, svh = scales[p]
            if self._need_scale_ptrs:
                self.scale_ptrs[p] = (_addr_table(suh, device), _addr_table(svh, device))
                self.scale_ptrs_h[p] = (_addr_table_np(suh), _addr_table_np(svh))
            else:
                self.scales[p] = (_stacked(suh), _stacked(svh))

    def worst_case_bytes(self, assignments: int, slot_mode: bool) -> int:
        return worst_case_bytes(self.dims_g, self.dims_u, self.dims_d, self.interm_fp32, assignments,
                                slot_mode)

    def plan(self, experts, count_of):
        """Groups for run_group over `experts` (ids), count_of: id -> row count"""
        return plan_groups(experts, count_of, self.cap, ragged = self.ragged)

    def layout(self, counts: list[int]) -> tuple[list[int], int]:
        """Row offset of each expert of a group within the group's output slab, and the slab's rows:
        back to back when ragged, else every expert padded to the group's largest"""
        if self.ragged:
            offs, n = [], 0
            for c in counts:
                offs.append(n)
                n += c
            return offs, n
        cmax = max(counts)
        return [b * cmax for b in range(len(counts))], len(counts) * cmax

    def _linear(self, x, W, p, ids, out_n, out_dtype = torch.half, out = None):
        """x: [B, cmax, k] input slab, W: [B, k, n] -> [B, cmax, n]. Unfolded: the same
        arithmetic as the per-expert path (had_r_128 with fp16 pre-scale in, fp16/fp32 post-
        scale out), with the per-expert scale rows picked from the stacked tables"""
        B, cmax, k = x.shape
        if not self.folded:
            suh, svh = self.scales[p]
            xh = torch.empty_like(x)
            ext.had_r_128_batch(x.view(B * cmax, k), xh.view(B * cmax, k), suh, None, ids, cmax, 1.0)
            x = xh
        y = out if out is not None else torch.empty((B, cmax, out_n), dtype = out_dtype, device = x.device)
        ext.hgemm_batched(x, W, y)
        if not self.folded:
            y2 = y.view(B * cmax, out_n)
            ext.had_r_128_batch(y2, y2, None, svh, ids, cmax, 1.0)
        return y

    def _recon(self, W, ptrs, p, ids_d, K, cb, scale_p = None):
        ptrs = ptrs.contiguous()
        if self.folded:
            # Per-matrix suh/svh addresses (pre-packed in meta_d when available)
            if scale_p is not None:
                suh_p, svh_p = scale_p
            else:
                suh_t, svh_t = self.scale_ptrs[p]
                suh_p, svh_p = suh_t.index_select(0, ids_d), svh_t.index_select(0, ids_d)
            ext.reconstruct_had_batch(W, ptrs, suh_p, svh_p, K, *cb)
        else:
            ext.reconstruct_batch(W, ptrs, K, *cb)

    def set_static_pointers(self, ptrs_g, ptrs_u, ptrs_d):
        """Resident experts: [E] int64 device tensors of trellis addresses per projection"""
        self.ptr_tables = (ptrs_g, ptrs_u, ptrs_d)
        self.ptr_tables_h = tuple(
            p.detach().cpu().numpy().astype(np.int64, copy = True) if p is not None else None
            for p in (ptrs_g, ptrs_u, ptrs_d)
        )

    def _fill_meta_h(self, meta_h, off, ids, starts, counts, ptrs = None):
        B = len(ids)
        sl = slice(off, off + B)
        ids_np = np.asarray(ids, dtype = np.int64)
        meta_h[0, sl] = ids_np
        meta_h[1, sl] = starts
        meta_h[2, sl] = counts
        if ptrs is not None:
            for i, pl in enumerate(ptrs):
                if pl is not None:
                    meta_h[3 + i, sl] = pl
        elif self.ptr_tables_h is not None:
            for i, ph in enumerate(self.ptr_tables_h):
                if ph is not None:
                    meta_h[3 + i, sl] = ph[ids_np]
        if self._need_scale_ptrs:
            if self.gated:
                sh = self.scale_ptrs_h["g"]
                meta_h[6, sl] = sh[0][ids_np]
                meta_h[7, sl] = sh[1][ids_np]
            sh = self.scale_ptrs_h["u"]
            meta_h[8, sl] = sh[0][ids_np]
            meta_h[9, sl] = sh[1][ids_np]
            sh = self.scale_ptrs_h["d"]
            meta_h[10, sl] = sh[0][ids_np]
            meta_h[11, sl] = sh[1][ids_np]

    def pack_groups_meta(self, groups, starts_by_e, counts_by_e) -> torch.Tensor:
        """Pack metadata and pointer tables for all groups of a layer into a single [12, total_B]
        int64 device tensor (one H2D copy per layer, zero per-group index_select launches)."""
        total_b = sum(len(g) for g in groups)
        meta_h = np.zeros((12, total_b), dtype = np.int64)
        off = 0
        for grp in groups:
            self._fill_meta_h(
                meta_h, off, grp,
                [starts_by_e[e] for e in grp],
                [counts_by_e[e] for e in grp],
            )
            off += len(grp)
        return host_to_device(torch.from_numpy(meta_h), self.device)

    def run_group(
        self,
        y_ext: torch.Tensor,       # (rows [+ 1], k_in) half; k_in == dims_u[0]
        out_ext: torch.Tensor,     # (rows + 1, ho) float; last row is the padding sink (unused in slot mode)
        tok_ext: torch.Tensor,     # (A [+ 1],) long: expert-sorted token ids
        w_ext: torch.Tensor,       # (A [+ 1],) half: matching routing weights (unused in slot mode)
        ids: list[int],            # expert ids of the group (index into scale / pointer tables)
        starts: list[int],         # per expert: segment start in tok_ext
        counts: list[int],         # per expert: rows
        ptrs: tuple | None = None, # streamed experts: per projection (g, u, d) lists of B
                                   # trellis addresses; None = gather from set_static_pointers
        out_slab: torch.Tensor | None = None,  # fp32 view of the layer's slot scratch, rows as
                                   # layout(counts) gives them: the down projection is written
                                   # there unweighted and nothing is accumulated here
                                   # (exl3_moe_gather sums the slots)
        meta_d: torch.Tensor | None = None,    # pre-packed [12, B] device slice from pack_groups_meta
    ):
        B = len(counts)
        assert B <= self.cap
        cmax = max(counts)
        dev = y_ext.device
        ku, nu, Ku = self.dims_u
        kd, nd, Kd = self.dims_d

        if meta_d is None:
            # One host->device copy per group: [ids | starts | counts | ptr_g/u/d | suh/svh_g/u/d].
            # The source is a fresh pageable tensor: CUDA stages those immediately without waiting
            # on the stream, and nothing here is read back.
            meta_h = np.zeros((12, B), dtype = np.int64)
            self._fill_meta_h(meta_h, 0, ids, starts, counts, ptrs)
            meta = host_to_device(torch.from_numpy(meta_h), dev)
        else:
            meta = meta_d
        ids_d = meta[0]
        if ptrs is not None or self.ptr_tables_h is not None:
            ptr_g = meta[3] if self.gated else None
            ptr_u, ptr_d = meta[4], meta[5]
        else:
            tg, tu, td = self.ptr_tables
            ptr_g = tg.index_select(0, ids_d) if tg is not None else None
            ptr_u = tu.index_select(0, ids_d)
            ptr_d = td.index_select(0, ids_d)
        sp_g = (meta[6], meta[7]) if (self._need_scale_ptrs and self.gated) else None
        sp_u = (meta[8], meta[9]) if self._need_scale_ptrs else None
        sp_d = (meta[10], meta[11]) if self._need_scale_ptrs else None

        if self.int8_ragged:
            return self._run_group_int8_ragged(
                y_ext, out_ext, tok_ext, w_ext, meta,
                (ptr_g, ptr_u, ptr_d), (sp_g, sp_u, sp_d),
                [int(c) for c in counts], out_slab
            )
        if self.ragged:
            return self._run_group_ragged(
                y_ext, out_ext, tok_ext, w_ext, meta, ids_d,
                (ptr_g, ptr_u, ptr_d), (sp_g, sp_u, sp_d),
                [int(c) for c in counts], out_slab
            )

        # Fused padded input gather directly from y into [B, cmax, ku] (zeros rows past count)
        x = torch.empty((B, cmax, ku), dtype = torch.half, device = dev)
        ext.exl3_moe_rows(y_ext, tok_ext, meta[1], meta[2], x.view(B * cmax, ku), cmax)

        # Gate / up. Weight scratch is prefill-shaped and comes from the caching allocator per
        # call (the down projection reuses the gate slab, which is dead after the activation)
        kg, ng = (self.dims_g[0], self.dims_g[1]) if self.gated else (0, 0)
        scratch1 = torch.empty(B * max(kg * ng, kd * nd), dtype = torch.half, device = dev)
        idt = torch.float if self.interm_fp32 else torch.half
        Wu = torch.empty((B, ku, nu), dtype = torch.half, device = dev)
        self._recon(Wu, ptr_u, "u", ids_d, Ku, self.cb_u, sp_u)
        u = self._linear(x, Wu, "u", ids_d, nu, out_dtype = idt)
        del Wu
        if self.gated:
            Kg = self.dims_g[2]
            Wg = scratch1[:B * kg * ng].view(B, kg, ng)
            self._recon(Wg, ptr_g, "g", ids_d, Kg, self.cb_g, sp_g)
            g = self._linear(x, Wg, "g", ids_d, ng, out_dtype = idt)
            g2, u2 = g.view(B * cmax, ng), u.view(B * cmax, nu)
        else:
            g2 = u2 = u.view(B * cmax, nu)
        if self.interm_fp32:
            a = torch.empty((B * cmax, nu), dtype = torch.half, device = dev)
            self.act_call(g2, u2, a, self.act_limit)
            u = a.view(B, cmax, nu)
        else:
            self.act_call(g2, u2, u2, self.act_limit)      # in place into u
        if self.gated:
            del g

        # Down: fp32 output, as the per-expert DQ path (hgemm into fp32, fp32 output Hadamard)
        Wd = scratch1[:B * kd * nd].view(B, kd, nd)
        self._recon(Wd, ptr_d, "d", ids_d, Kd, self.cb_d, sp_d)
        # Slot mode: the down projection lands straight in the layer scratch, unweighted; the
        # caller's exl3_moe_gather sums each token's slots in k order (deterministic, one launch
        # per layer, no copy). Otherwise accumulate here
        if out_slab is not None:
            assert nd == out_slab.shape[1], "slot scratch width must match the down projection"
            self._linear(u, Wd, "d", ids_d, nd, out_dtype = torch.float, out = out_slab.view(B, cmax, nd))
            return
        A = tok_ext.shape[0] - 1
        ar = torch.arange(cmax, device = dev)
        src = meta[1].unsqueeze(1) + ar.unsqueeze(0)
        src = torch.where(ar.unsqueeze(0) < meta[2].unsqueeze(1), src, A).view(-1)
        tok = tok_ext.index_select(0, src)
        w = w_ext.index_select(0, src)
        d = self._linear(u, Wd, "d", ids_d, nd, out_dtype = torch.float)
        d2 = d.view(B * cmax, nd)
        ho = out_ext.shape[1]
        if DETERMINISTIC:
            # One index_add_ per expert (unique indices per launch, so bit-reproducible; up to B
            # launches per group). The GPU path uses slot mode instead
            d2[:, :ho].mul_(w.float().unsqueeze(1))
            for b, c in enumerate(counts):
                r0 = b * cmax
                out_ext.index_add_(0, tok[r0 : r0 + c], d2[r0 : r0 + c, :ho])
        else:
            # Single atomic index_add_ (a token appears once per expert of the group): fastest,
            # but the arrival order of the atomics makes it non-reproducible
            d2[:, :ho].mul_(w.float().unsqueeze(1))
            out_ext.index_add_(0, tok, d2[:, :ho])


    def _run_group_ragged(self, y_ext, out_ext, tok_ext, w_ext, meta, ids_d, ptrs, scale_ptrs, counts, out_slab):
        """run_group without padding: the group's assignments are whole segments of the sorted list, taken
        back to back, and every product is one ragged launch over them"""
        B, R = len(counts), sum(counts)
        dev = y_ext.device
        ku, nu, Ku = self.dims_u
        kd, nd, Kd = self.dims_d
        ptr_g, ptr_u, ptr_d = ptrs
        sp_g, sp_u, sp_d = scale_ptrs

        x = torch.empty((R, ku), dtype = torch.half, device = dev)
        ext.exl3_moe_rows(y_ext, tok_ext, meta[1], meta[2], x)

        kg, ng = (self.dims_g[0], self.dims_g[1]) if self.gated else (0, 0)
        scratch1 = torch.empty(B * max(kg * ng, kd * nd), dtype = torch.half, device = dev)
        idt = torch.float if self.interm_fp32 else torch.half
        Wu = torch.empty((B, ku, nu), dtype = torch.half, device = dev)
        self._recon(Wu, ptr_u, "u", ids_d, Ku, self.cb_u, sp_u)
        u = torch.empty((R, nu), dtype = idt, device = dev)
        ext.hgemm_ragged(x, Wu, u, counts)
        del Wu
        if self.gated:
            Wg = scratch1[:B * kg * ng].view(B, kg, ng)
            self._recon(Wg, ptr_g, "g", ids_d, self.dims_g[2], self.cb_g, sp_g)
            g = torch.empty((R, ng), dtype = idt, device = dev)
            ext.hgemm_ragged(x, Wg, g, counts)
        else:
            g = u
        if self.interm_fp32:
            a = torch.empty((R, nu), dtype = torch.half, device = dev)
            self.act_call(g, u, a, self.act_limit)
            u = a
        else:
            self.act_call(g, u, u, self.act_limit)      # in place into u
        del g

        Wd = scratch1[:B * kd * nd].view(B, kd, nd)
        self._recon(Wd, ptr_d, "d", ids_d, Kd, self.cb_d, sp_d)
        if out_slab is not None:
            assert out_slab.shape == (R, nd), "slot scratch must match the group's rows and the down projection"
            ext.hgemm_ragged(u, Wd, out_slab, counts)
            return
        d = torch.empty((R, nd), dtype = torch.float, device = dev)
        ext.hgemm_ragged(u, Wd, d, counts)
        cnt = meta[2]
        first = meta[1] - (torch.cumsum(cnt, 0) - cnt)
        src = torch.arange(R, device = dev) + torch.repeat_interleave(first, cnt, output_size = R)
        tok = tok_ext.index_select(0, src)
        ho = out_ext.shape[1]
        d[:, :ho].mul_(w_ext.index_select(0, src).float().unsqueeze(1))
        if DETERMINISTIC:
            r0 = 0
            for c in counts:
                out_ext.index_add_(0, tok[r0 : r0 + c], d[r0 : r0 + c, :ho])
                r0 += c
        else:
            out_ext.index_add_(0, tok, d[:, :ho])


    def _run_group_int8_ragged(self, y_ext, out_ext, tok_ext, w_ext, meta, ptrs, scale_ptrs, counts, out_slab):
        """INT8 Tensor-Core ragged group: online-decoded BM=32/64 exl3_igemm_had_ragged when
        eligible (zero weight scratch / reconstruct_int8_batch), else BM=64 igemm_had_ragged."""
        B, R = len(counts), sum(counts)
        dev = y_ext.device
        offs_np = np.empty(B + 1, dtype = np.int64)
        offs_np[0] = 0
        np.cumsum(counts, out = offs_np[1:])
        seg_offsets = host_to_device(torch.from_numpy(offs_np), dev)

        # Use online trellis decode unless a degenerate super-hot group (avg > 512 rows/expert, e.g. 1 expert x 4096)
        # fits within the actual RECON_MB weight scratch budget, where decoding once amortizes over > 8 BM=64 tiles.
        fused_online = self.int8_fused_online and not (
            R > B * 512 and B * self._per_i8_bytes <= (RECON_MB << 20)
        )
        bm = 32 if (fused_online and max(counts) <= 32) else 64
        tiles_list = []
        row_acc = 0
        for e, c in enumerate(counts):
            r = 0
            while r < c:
                tiles_list.append((row_acc + r, min(bm, c - r), e, 0))
                r += bm
            row_acc += c
        tiles_d = host_to_device(torch.from_numpy(np.asarray(tiles_list, dtype = np.int32)), dev)

        d = self._run_int8_tiles(y_ext, tok_ext, meta[1], ptrs, scale_ptrs, out_slab, seg_offsets, tiles_d,
                                 bm, R, None if fused_online else counts)
        if out_slab is not None:
            return
        cnt = meta[2]
        first = meta[1] - (torch.cumsum(cnt, 0) - cnt)
        src = torch.arange(R, device = dev) + torch.repeat_interleave(first, cnt, output_size = R)
        tok = tok_ext.index_select(0, src)
        ho = out_ext.shape[1]
        d[:, :ho].mul_(w_ext.index_select(0, src).float().unsqueeze(1))
        if DETERMINISTIC:
            r0 = 0
            for c in counts:
                out_ext.index_add_(0, tok[r0 : r0 + c], d[r0 : r0 + c, :ho])
                r0 += c
        else:
            out_ext.index_add_(0, tok, d[:, :ho])


    def run_device_tiles(self, y, tokens, offsets, tiles, out_slab):
        scales = self.scale_ptrs
        self._run_int8_tiles(y, tokens, offsets[:-1], self.ptr_tables, (scales["g"], scales["u"], scales["d"]),
                             out_slab, offsets, tiles, 64, tokens.numel(), partial = True)


    def _run_int8_tiles(self, y_ext, tok_ext, starts, ptrs, scale_ptrs, out_slab, seg_offsets, tiles_d,
                        bm, R, counts = None, partial = False):
        fused_online = counts is None
        # The device plan leaves the light experts' rows to the fused tier. Zero
        # those holes before the activation kernel, which visits every row.
        alloc = torch.zeros if partial else torch.empty
        dev = y_ext.device
        kg, ng, Kg = self.dims_g
        ku, nu, Ku = self.dims_u
        kd, nd, Kd = self.dims_d
        ptr_g, ptr_u, ptr_d = ptrs
        sp_g, sp_u, sp_d = scale_ptrs

        if fused_online:
            def run_proj(xq, ptr, out, rs, svh_p, Kp, cb):
                ext.exl3_igemm_had_ragged(xq, ptr, out, rs, svh_p, Kp, cb[0], cb[1], tiles_d, bm)

        xq_g = torch.empty((R, kg), dtype = torch.int8, device = dev)
        rs_g = torch.empty((R,), dtype = torch.float32, device = dev)
        xq_u = torch.empty((R, ku), dtype = torch.int8, device = dev)
        rs_u = torch.empty((R,), dtype = torch.float32, device = dev)
        ext.had_r_128_quant_int8_moe_rows(
            y_ext, tok_ext, starts.contiguous(), seg_offsets,
            sp_g[0].contiguous(), xq_g, rs_g,
            sp_u[0].contiguous(), xq_u, rs_u,
            1.0,
        )

        idt = torch.float if self.interm_fp32 else torch.half
        if fused_online:
            u = alloc((R, nu), dtype = idt, device = dev)
            run_proj(xq_u, ptr_u.contiguous(), u, rs_u, sp_u[1].contiguous(), Ku, self.cb_u)
            del xq_u, rs_u

            g = alloc((R, ng), dtype = idt, device = dev)
            run_proj(xq_g, ptr_g.contiguous(), g, rs_g, sp_g[1].contiguous(), Kg, self.cb_g)
            del xq_g, rs_g

            xq_d = torch.empty((R, kd), dtype = torch.int8, device = dev)
            rs_d = torch.empty((R,), dtype = torch.float32, device = dev)
            ext.act_mul_had_r_128_quant_int8_ragged(
                g, u, seg_offsets, sp_d[0].contiguous(), xq_d, rs_d,
                self.int8_act_type, self.act_limit, 1.0,
            )
            del g, u

            if out_slab is not None:
                assert out_slab.shape == (R, nd), "slot scratch must match the group's rows and the down projection"
                run_proj(xq_d, ptr_d.contiguous(), out_slab, rs_d, sp_d[1].contiguous(), Kd, self.cb_d)
                return
            d = torch.empty((R, nd), dtype = torch.float, device = dev)
            run_proj(xq_d, ptr_d.contiguous(), d, rs_d, sp_d[1].contiguous(), Kd, self.cb_d)
            del xq_d, rs_d
        else:
            B = len(counts)
            w_scratch = torch.empty(B * max(kg * ng, ku * nu, kd * nd), dtype = torch.int8, device = dev)
            Wu = w_scratch[:B * nu * ku].view(B, nu, ku)
            ws_u = ext.reconstruct_int8_batch(Wu, ptr_u.contiguous(), Ku, *self.cb_u)
            u = torch.empty((R, nu), dtype = idt, device = dev)
            ext.igemm_had_ragged(xq_u, Wu, u, rs_u, sp_u[1].contiguous(), ws_u, counts, tiles_d)
            del xq_u, rs_u, Wu

            Wg = w_scratch[:B * ng * kg].view(B, ng, kg)
            ws_g = ext.reconstruct_int8_batch(Wg, ptr_g.contiguous(), Kg, *self.cb_g)
            g = torch.empty((R, ng), dtype = idt, device = dev)
            ext.igemm_had_ragged(xq_g, Wg, g, rs_g, sp_g[1].contiguous(), ws_g, counts, tiles_d)
            del xq_g, rs_g, Wg

            xq_d = torch.empty((R, kd), dtype = torch.int8, device = dev)
            rs_d = torch.empty((R,), dtype = torch.float32, device = dev)
            ext.act_mul_had_r_128_quant_int8_ragged(
                g, u, seg_offsets, sp_d[0].contiguous(), xq_d, rs_d,
                self.int8_act_type, self.act_limit, 1.0,
            )
            del g, u

            Wd = w_scratch[:B * nd * kd].view(B, nd, kd)
            ws_d = ext.reconstruct_int8_batch(Wd, ptr_d.contiguous(), Kd, *self.cb_d)
            if out_slab is not None:
                assert out_slab.shape == (R, nd), "slot scratch must match the group's rows and the down projection"
                ext.igemm_had_ragged(xq_d, Wd, out_slab, rs_d, sp_d[1].contiguous(), ws_d, counts, tiles_d)
                return
            d = torch.empty((R, nd), dtype = torch.float, device = dev)
            ext.igemm_had_ragged(xq_d, Wd, d, rs_d, sp_d[1].contiguous(), ws_d, counts, tiles_d)
            del xq_d, rs_d, Wd, w_scratch
        return d
