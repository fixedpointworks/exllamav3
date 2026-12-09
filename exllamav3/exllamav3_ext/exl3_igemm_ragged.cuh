#pragma once

#include <ATen/Tensor.h>

#if !defined(USE_ROCM)
// Online-trellis-decoded INT8 Tensor-Core ragged GEMM with fused 128-point output Hadamard + dequant.
// CUDA builds only (exl3_igemm_ragged.cu).
void exl3_igemm_had_ragged
(
    const at::Tensor& a,
    const at::Tensor& trellis_ptrs,
    const at::Tensor& y,
    const at::Tensor& row_scales,
    const at::Tensor& svh_ptrs,
    float K_,
    bool mcg,
    bool mul1,
    const at::Tensor& tiles,
    int bm_tile
);
#endif
