"""Prepare the resident MoE slot tables and online INT8 tiles without a host readback."""

import torch
import triton
import triton.language as tl


@triton.jit
def _plan(counts, tables, tiles, E: tl.constexpr, LIMIT: tl.constexpr, BLOCK: tl.constexpr):
    e = tl.program_id(0)
    ids = tl.arange(0, BLOCK)
    prefix = tl.load(counts + ids, ids < e, 0).to(tl.int32)
    start = tl.sum(prefix, 0)
    base = tl.sum(tl.where(prefix <= LIMIT, prefix, 0), 0)
    count = tl.load(counts + e).to(tl.int32)
    stride: tl.constexpr = E + 1
    tl.store(tables + e, base)
    tl.store(tables + stride + e, start)
    tl.store(tables + 2 * stride + e, (count > 0) & (count <= LIMIT))
    tl.store(tables + 3 * stride + e, tl.where(count > LIMIT, 2, 0))
    if e == E - 1:
        tl.store(tables + stride + E, start + count)

    # A gap of one tile per expert accommodates partial last tiles. Empty tiles
    # are skipped by the GEMM's bounds guard, so its launch size is data independent.
    if count > LIMIT:
        i = tl.arange(0, 64)
        tile = tiles + (start // 64 + e + i) * 4
        valid = i * 64 < count
        tl.store(tile, start + i * 64, valid)
        tl.store(tile + 1, tl.minimum(count - i * 64, 64), valid)
        tl.store(tile + 2, e, valid)


def device_plan(counts, assignments, limit):
    experts = counts.numel() - 1
    tables = counts.new_empty((4, experts + 1))
    tiles = torch.zeros((assignments // 64 + experts, 4), dtype = torch.int32, device = counts.device)
    _plan[(experts,)](counts, tables, tiles, experts, limit, triton.next_power_of_2(experts), num_warps = 1)
    return tables, tiles
