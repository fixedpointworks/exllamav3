#pragma once

#include <cuda_fp16.h>
#include <stdint.h>
#include "exl3_dq.cuh"

// Global weight scale for mul1 INT8 trellis decode:
// exact codebook is (byte_sum - 510.2683) * K_INV with K_INV = 1774 / 262144.
// q = (byte_sum - 509) >> 2 maps [0, 1020] -> [-128, 127] with bin center 4*q + 510.5, zero clipping.
static constexpr float RECON_INT8_SCALE_MUL1 = 4.0f * (1774.0f / 262144.0f);
// Exact max |decode_3inst<1>(w)| across all 65,536 mcg entries is 3.94921875 (half 0x43e6).
static constexpr float RECON_INT8_SCALE_MCG = 3.94921875f / 127.0f;
static constexpr float RECON_INT8_INV_SCALE_MCG = 127.0f / 3.94921875f;

__device__ __forceinline__ uint32_t mcg_pair_to_i8(uint32_t w0, uint32_t w1)
{
    half2 h = decode_3inst_2<1>(w0, w1);
    float2 f = __half22float2(h);
    int q0 = __float2int_rn(f.x * RECON_INT8_INV_SCALE_MCG);
    int q1 = __float2int_rn(f.y * RECON_INT8_INV_SCALE_MCG);
    return __byte_perm((uint32_t) q0, (uint32_t) q1, 0x0040u);
}

__device__ __forceinline__ uint32_t mul1_to_i8_byte(uint32_t w)
{
#if defined(USE_ROCM)
    uint32_t prod;
#if defined(__GFX10__) || defined(__GFX11__) || defined(__GFX12__)
    // Full-rate 16x32 multiply on RDNA (replaces quarter-rate v_mul_lo_u32)
    constexpr uint32_t k_hi = 0x83DC0000u;
    constexpr uint32_t c_lo = 0xD12Du;
    uint32_t r;
    asm ("v_pk_mul_lo_u16 %0, %1, %2 op_sel_hi:[0,1]" : "=v"(r) : "v"(w), "s"(k_hi));
    asm ("v_mad_u32_u16 %0, %1, %2, %3" : "=v"(prod) : "v"(w), "s"(c_lo), "v"(r));
#else
    prod = w * 0x83DCD12Du;
#endif
    int s = (int) __builtin_amdgcn_sad_u8(prod, 0u, 0u) - 509;
    return (uint32_t) (s >> 2);
#else
    uint32_t prod = w * 0x83DCD12Du;
    int s;
    asm ("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(s) : "r"(prod), "r"(0x01010101u), "r"(-509));
    return (uint32_t) (s >> 2);
#endif
}
