from __future__ import annotations

import os
import torch
import triton
import triton.language as tl

from ...ext import exllamav3_ext as ext
from .fp16 import LinearFP16

_VISION_W8A16 = os.environ.get("EXL3_VISION_W8A16", "1") != "0"
_GROUP_SIZE = 128


@triton.jit
def _dequant_w8_g128_kernel(
    wq_ptr,
    sw_ptr,
    out_ptr,
    K,
    N,
    BLOCK_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_k = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_k = offs_k < K
    mask_n = offs_n < N
    mask = mask_k[:, None] & mask_n[None, :]
    wq = tl.load(
        wq_ptr + offs_k[:, None].to(tl.int64) * N + offs_n[None, :],
        mask = mask,
        other = 0,
    ).to(tl.float32)
    g_idx = offs_k // 128
    sw = tl.load(
        sw_ptr + g_idx[:, None].to(tl.int64) * N + offs_n[None, :],
        mask = mask,
        other = 0.0,
    )
    tl.store(
        out_ptr + offs_k[:, None].to(tl.int64) * N + offs_n[None, :],
        (wq * sw).to(tl.float16),
        mask = mask,
    )


def _dequant_w8_g128(w_i8: torch.Tensor, sw: torch.Tensor, device: torch.device | None = None) -> torch.Tensor:
    dev = device if device is not None else w_i8.device
    if dev.type != "cuda":
        K, N = w_i8.shape
        G = K // _GROUP_SIZE
        w = (w_i8.to(dev).view(G, _GROUP_SIZE, N).float() * sw.to(dev).unsqueeze(1)).view(K, N).half()
        return w.contiguous()
    wq = w_i8 if w_i8.device == dev else w_i8.to(dev)
    s = sw if sw.device == dev else sw.to(dev)
    K, N = wq.shape
    out = torch.empty((K, N), dtype = torch.float16, device = dev)
    with torch.cuda.device(dev):
        grid = (K // _GROUP_SIZE, triton.cdiv(N, 64))
        _dequant_w8_g128_kernel[grid](
            wq, s, out,
            K, N,
            BLOCK_K = _GROUP_SIZE,
            BLOCK_N = 64,
            num_warps = 4,
        )
    return out


class LinearW8A16:
    """
    Weight-only group-128 symmetric INT8 linear inner with on-the-fly FP16 dequantization.
    Halves resident weight VRAM while keeping activations in FP16 to preserve outlier channels.
    """

    quant_type: str = "w8a16"

    in_features: int
    out_features: int

    def __init__(
        self,
        in_features: int,
        out_features: int,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        full_in_features: int | None = None,
        full_out_features: int | None = None,
        first_in_feature: int | None = None,
        first_out_feature: int | None = None,
        out_dtype: torch.dtype | None = None,
        key: str | None = None,
    ):
        assert weight.dim() == 2 and weight.shape[0] % _GROUP_SIZE == 0, \
            f"{key}: LinearW8A16 requires 2D weight with in_features % {_GROUP_SIZE} == 0, got {tuple(weight.shape)}"
        K, N = weight.shape
        G = K // _GROUP_SIZE
        wg = weight.float().view(G, _GROUP_SIZE, N)
        wmax = wg.abs().amax(dim = 1).clamp(min = 1e-8)
        self.sw = (wmax / 127.0).contiguous()
        self.w_i8 = (wg / self.sw.unsqueeze(1)).round().clamp(-127, 127).to(torch.int8).view(K, N).contiguous()
        if bias is not None and bias.dtype == torch.float:
            bias = bias.to(torch.half)
        self.bias = bias
        self._pinned_store = None
        self._pinned_arena = None
        self.in_features = in_features
        self.out_features = out_features
        self.full_in_features = full_in_features if full_in_features is not None else in_features
        self.full_out_features = full_out_features if full_out_features is not None else out_features
        self.first_in_feature = first_in_feature if first_in_feature is not None else 0
        self.first_out_feature = first_out_feature if first_out_feature is not None else 0
        self.out_dtype = out_dtype
        self.key = key
        self.swap_device = None
        self.bc = None

    def unload(self):
        self.w_i8 = None
        self.sw = None
        self.bias = None
        self._pinned_store = None
        self._pinned_arena = None

    def storage_bytes(self) -> int:
        n = 0
        for t in (self.w_i8, self.sw, self.bias):
            if t is not None:
                n += t.numel() * t.element_size()
        return n

    def dequant_weight(self, device: torch.device | None = None) -> torch.Tensor:
        w_i8 = self.w_i8
        pinned = self._pinned_store
        if pinned is not None:
            dev = device if device is not None else self.sw.device
            w_i8 = torch.empty(pinned.shape, dtype = pinned.dtype, device = dev)
            w_i8.copy_(pinned, non_blocking = True)
        return _dequant_w8_g128(w_i8, self.sw, device = device)

    def get_weight_tensor(self) -> torch.Tensor:
        return self.dequant_weight()

    def staged_weight(self) -> torch.Tensor:
        return self.dequant_weight()

    def get_bias_tensor(self) -> torch.Tensor | None:
        return self.bias

    def get_tensors(self, key: str):
        t = {f"{key}.weight": self.dequant_weight().T.contiguous()}
        if self.bias is not None:
            t[f"{key}.bias"] = self.bias
        return t

    def reconstruct_columns(self, cols: torch.Tensor, out: torch.Tensor):
        w = self.dequant_weight(device = out.device)
        torch.index_select(w, 1, cols, out = out)

    def forward(
        self,
        x: torch.Tensor,
        params: dict,
        out_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        out_shape = x.shape[:-1] + (self.out_features,)
        x2 = x.reshape(-1, x.shape[-1])
        dtype = out_dtype or self.out_dtype or torch.half
        weights = params.get("w8a16_weights") if params else None
        w_fp16 = weights[self] if weights is not None else self.dequant_weight(device = x.device)
        if x2.dtype != torch.half:
            x2 = x2.half()
        y = torch.empty((x2.shape[0], self.out_features), dtype = dtype, device = x.device)
        if dtype == torch.half:
            torch.matmul(x2, w_fp16, out = y)
        else:
            if not x2.is_contiguous():
                x2 = x2.contiguous()
            ext.hgemm(x2, w_fp16, y)
        del w_fp16
        if self.bias is not None:
            y += self.bias
        return y.view(out_shape)

    def swap_cpu(self):
        if self.swap_device is not None or self._pinned_store is not None:
            return
        self.swap_device = self.w_i8.device
        self.w_i8 = self.w_i8.cpu()
        self.sw = self.sw.cpu()
        if self.bias is not None:
            self.bias = self.bias.cpu()

    def unswap_cpu(self):
        if self.swap_device is None or self._pinned_store is not None:
            return
        self.w_i8 = self.w_i8.to(self.swap_device)
        self.sw = self.sw.to(self.swap_device)
        if self.bias is not None:
            self.bias = self.bias.to(self.swap_device)
        self.swap_device = None

    def tp_export(self, plan, producer):
        return {
            "cls": LinearFP16,
            "in_features": self.in_features,
            "out_features": self.out_features,
            "weight": producer.send(self.dequant_weight()),
            "bias": producer.send(self.bias),
            "out_dtype": self.out_dtype,
        }
