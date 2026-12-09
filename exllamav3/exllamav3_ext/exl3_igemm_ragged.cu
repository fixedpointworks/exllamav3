// CUDA-only online-trellis-decoded INT8 Tensor-Core ragged GEMM with fused 128-point Hadamard + dequant.
// Eliminates reconstruct_int8_batch global write/read roundtrips by streaming packed EXL3 trellis tiles via
// cp.async and decoding directly into mma.m16n8k32 B-fragments in warp registers.
// Excluded from ROCm builds via HIP_EXCLUDED_SOURCES (util/cuda_flags.py).

#include <cuda_fp16.h>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include <array>
#include <climits>
#include <mutex>
#include "exl3_igemm_ragged.cuh"
#include "util.h"
#include "util.cuh"
#include "ptx.cuh"
#include "quant/exl3_dq.cuh"
#include "quant/exl3_int8_decode.cuh"
#include "quant/hadamard_inner.cuh"
#include "quant/exl3_devctx.cuh"

namespace exl3_igemm_rag
{

__device__ __forceinline__ uint32_t smem_u32(const void* p)
{
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void cp_async16_u32(uint32_t smem_addr, const void* gmem, bool pred)
{
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    int src_size = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr), "l"(gmem), "r"(src_size));
#else
    (void) smem_addr; (void) gmem; (void) pred;
#endif
}

__device__ __forceinline__ void cp_async16_u32_unpred(uint32_t smem_addr, const void* gmem)
{
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 :: "r"(smem_addr), "l"(gmem));
#else
    (void) smem_addr; (void) gmem;
#endif
}

__device__ __forceinline__ void cp_async_commit()
{
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}

template <int N>
__device__ __forceinline__ void cp_async_wait()
{
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
#else
    (void) N;
#endif
}

__device__ __forceinline__ void ldmatrix_x4_u32(uint32_t* r, uint32_t smem_addr)
{
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 750
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(smem_addr));
#else
    (void) r; (void) smem_addr;
#endif
}

__device__ __forceinline__ void mma_s8(int32_t* c, const uint32_t* a, const uint32_t* b)
{
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
    (void) c; (void) a; (void) b;
#endif
}

constexpr int BN = 128;
constexpr int BK = 64;
constexpr int STAGES = 3;
constexpr int GROUP_M = 8;
constexpr int EP_STRIDE = 132;  // 128 + 4 ints (16B aligned)

// Decode one 16x16 EXL3 trellis tile directly into two mma.m16n8k32 B-fragment words
// (rows 0..7 -> frag_n0, rows 8..15 -> frag_n1, 4 k-bytes per lane across 4-lane groups).
template <int K_BITS, int CB, bool HALF>
__device__ __forceinline__ void decode_tile_to_b_frags
(
    const uint32_t* __restrict__ tile_ptr,
    const DqLaneMeta<K_BITS, HALF>& dq_meta,
    const int lane,
    const int swap12,
    uint32_t& frag_n0,
    uint32_t& frag_n1
)
{
    uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
    dq_extract_w8_pre<K_BITS, HALF>(tile_ptr, dq_meta, w0, w1, w2, w3, w4, w5, w6, w7);

    uint32_t p01, p23, p45, p67;
    if constexpr (CB == 2)
    {
        p01 = __byte_perm(mul1_to_i8_byte(w0), mul1_to_i8_byte(w1), 0x0040u);
        p23 = __byte_perm(mul1_to_i8_byte(w2), mul1_to_i8_byte(w3), 0x0040u);
        p45 = __byte_perm(mul1_to_i8_byte(w4), mul1_to_i8_byte(w5), 0x0040u);
        p67 = __byte_perm(mul1_to_i8_byte(w6), mul1_to_i8_byte(w7), 0x0040u);
    }
    else
    {
        p01 = mcg_pair_to_i8(w0, w1);
        p23 = mcg_pair_to_i8(w2, w3);
        p45 = mcg_pair_to_i8(w4, w5);
        p67 = mcg_pair_to_i8(w6, w7);
    }

    uint32_t q01 = __shfl_xor_sync(0xFFFFFFFFu, p01, 1);
    uint32_t q23 = __shfl_xor_sync(0xFFFFFFFFu, p23, 1);
    uint32_t pk0 = (lane & 1) ? __byte_perm(q23, p23, 0x5410u) : __byte_perm(p01, q01, 0x5410u);
    frag_n0 = __shfl_sync(0xFFFFFFFFu, pk0, swap12);

    uint32_t q45 = __shfl_xor_sync(0xFFFFFFFFu, p45, 1);
    uint32_t q67 = __shfl_xor_sync(0xFFFFFFFFu, p67, 1);
    uint32_t pk1 = (lane & 1) ? __byte_perm(q67, p67, 0x5410u) : __byte_perm(p45, q45, 0x5410u);
    frag_n1 = __shfl_sync(0xFFFFFFFFu, pk1, swap12);
}

// BM=32 and BM=64 both use WARPS_M=1, WARPS_N=4 (128 threads, 4 CTAs/SM -> 512 threads/SM, zero duplicate B decode).
template <int BM, int K_BITS, int CB, bool HALF, bool OUT_F32>
__global__ void __launch_bounds__(128, 4)
exl3_igemm_had_ragged_kernel
(
    const int8_t* __restrict__ A,
    const uintptr_t* __restrict__ trellis_ptrs,
    void* __restrict__ Y,
    const float* __restrict__ row_scales,
    const uintptr_t* __restrict__ svh_ptrs,
    const int* __restrict__ tiles,
    const int R,
    const int B,
    const int N,
    const int K,
    const int64_t ldy
)
{
    static_assert(BM == 32 || BM == 64, "BM must be 32 or 64");
    constexpr int WARPS_N = 4;
    constexpr int THREADS = WARPS_N * 32;
    constexpr int WN = BN / WARPS_N;       // 32
    constexpr int MT = BM / 16;            // 2 for BM=32, 4 for BM=64
    constexpr int NT = WN / 8;             // 4
    constexpr bool DUAL_A = (BM == 64);
    constexpr int A_ROW_HALF = 32;

    constexpr int PACKED_SIZE = 16 * K_BITS + (HALF ? 8 : 0);   // uint16s per 16x16 tile
    constexpr int PACKED_BYTES = PACKED_SIZE * 2;                // multiple of 16 B
    constexpr int A_STAGE = BM * BK;                             // bytes
    constexpr int B_STAGE = 4 * 8 * PACKED_BYTES;                // 4 k-tiles x 8 n-tiles
    constexpr int STAGE_STRIDE = A_STAGE + B_STAGE;
    constexpr int PIPE_BYTES = STAGES * STAGE_STRIDE;
    constexpr int EP_ROWS = 32;
    constexpr int EP_BYTES = EP_ROWS * EP_STRIDE * (int) sizeof(int32_t);
    constexpr int SMEM_BYTES = (PIPE_BYTES > EP_BYTES) ? PIPE_BYTES : EP_BYTES;
    static_assert(SMEM_BYTES <= 49152, "static SMEM exceeds 48 KiB default limit");

    constexpr int B_ROW_INT4 = 8 * (PACKED_BYTES / 16);
    constexpr int B_TOTAL_INT4 = 4 * B_ROW_INT4;
    constexpr int B_LOAD_ITERS = (B_TOTAL_INT4 + THREADS - 1) / THREADS;

    __shared__ __align__(16) int8_t smem[SMEM_BYTES];
    const uint32_t smem_base = smem_u32(smem);

    const int grid_n = gridDim.x;
    const int grid_m = gridDim.y;
    const int bid = blockIdx.y * grid_n + blockIdx.x;
    const int group_size = GROUP_M * grid_n;
    const int group = bid / group_size;
    const int first_m = group * GROUP_M;
    const int gm_eff = min(GROUP_M, grid_m - first_m);
    const int in_group = bid - group * group_size;
    const int mt = first_m + in_group % gm_eff;
    const int bn = (in_group / gm_eff) * BN;

    const int bm = tiles[4 * mt];
    const int tile_rows = tiles[4 * mt + 1];
    const int expert_b = tiles[4 * mt + 2];

    // Uniform CTA-wide bounds guard against malformed tile descriptors (zero D2H sync)
    if ((unsigned) expert_b >= (unsigned) B || bm < 0 || tile_rows <= 0 || tile_rows > BM || (int64_t) bm + tile_rows > R)
        return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wn = warp;

    // A cp.async setup: r0 covers [0..A_ROW_HALF-1], r1 covers [A_ROW_HALF..BM-1] when DUAL_A
    const int r0 = tid >> 2, ch0 = tid & 3;
    const int sw0 = ch0 ^ ((r0 >> 1) & 3);
    const bool pred0 = r0 < tile_rows;
    const int8_t* gA0 = A + (size_t) (pred0 ? (bm + r0) : 0) * K + ch0 * 16;
    const uint32_t sA_wr0 = smem_base + r0 * BK + sw0 * 16;

    const int r1 = r0 + A_ROW_HALF;
    const int sw1 = ch0 ^ ((r1 >> 1) & 3);
    const bool pred1 = DUAL_A && (r1 < tile_rows);
    const int8_t* gA1 = A + (size_t) (pred1 ? (bm + r1) : 0) * K + ch0 * 16;
    const uint32_t sA_wr1 = smem_base + r1 * BK + sw1 * 16;

    // Packed trellis cp.async setup: 4 k-tiles x 8 n-tiles per BK=64 stage
    const int packed_blocks_n = N >> 4;
    const uint8_t* g_packed_bytes = reinterpret_cast<const uint8_t*>(trellis_ptrs[expert_b]);
    const size_t gB_step_bytes = (size_t) 4 * packed_blocks_n * PACKED_BYTES;

    const uint8_t* gB_p[B_LOAD_ITERS];
    uint32_t sB_wr[B_LOAD_ITERS];
    bool b_pred[B_LOAD_ITERS];
    #pragma unroll
    for (int u = 0; u < B_LOAD_ITERS; ++u)
    {
        int idx = tid + u * THREADS;
        b_pred[u] = idx < B_TOTAL_INT4;
        if (b_pred[u])
        {
            int ki = idx / B_ROW_INT4;
            int off_int4 = idx - ki * B_ROW_INT4;
            gB_p[u] = g_packed_bytes +
                ((size_t) ki * packed_blocks_n + (bn >> 4)) * PACKED_BYTES +
                (size_t) off_int4 * 16;
            sB_wr[u] = smem_base + A_STAGE + idx * 16;
        }
        else
        {
            gB_p[u] = nullptr;
            sB_wr[u] = 0;
        }
    }

    // A ldmatrix addresses (XOR-swizzled)
    const int lrow = lane & 15;
    const int lchunk = lane >> 4;
    uint32_t sA_rd[MT][2];
    #pragma unroll
    for (int i = 0; i < MT; ++i)
    {
        int ra = i * 16 + lrow;
        int sw = (ra >> 1) & 3;
        sA_rd[i][0] = smem_base + ra * BK + (lchunk ^ sw) * 16;
        sA_rd[i][1] = smem_base + ra * BK + ((2 + lchunk) ^ sw) * 16;
    }

    const DqLaneMeta<K_BITS, HALF> dq_meta(lane);
    const int swap12 = (lane & ~3) | ((lane & 1) << 1) | ((lane & 2) >> 1);

    int32_t acc[MT][NT][4];
    #pragma unroll
    for (int i = 0; i < MT; ++i)
        #pragma unroll
        for (int j = 0; j < NT; ++j)
            acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0;

    const int KT = K / BK;
    auto issue_stage = [&](uint32_t st_off)
    {
        cp_async16_u32(sA_wr0 + st_off, gA0, pred0);
        gA0 += BK;
        if constexpr (DUAL_A)
        {
            cp_async16_u32(sA_wr1 + st_off, gA1, pred1);
            gA1 += BK;
        }
        #pragma unroll
        for (int u = 0; u < B_LOAD_ITERS; ++u)
        {
            if (b_pred[u])
            {
                cp_async16_u32_unpred(sB_wr[u] + st_off, gB_p[u]);
                gB_p[u] += gB_step_bytes;
            }
        }
    };

    if (0 < KT) issue_stage(0);
    cp_async_commit();
    if (1 < KT) issue_stage(STAGE_STRIDE);
    cp_async_commit();

    uint32_t af[2][4];
    uint32_t bf[2][NT][2];
    auto decode_b_tile = [&](int buf, uint32_t st_off, int kk, int t_idx)
    {
        const int ni = t_idx >> 1;
        const int kh = t_idx & 1;
        const int n_tile = wn * 2 + ni;
        const int ki = kk * 2 + kh;
        const uint32_t* tp = reinterpret_cast<const uint32_t*>(
            smem + st_off + A_STAGE + (ki * 8 + n_tile) * PACKED_BYTES);
        decode_tile_to_b_frags<K_BITS, CB, HALF>(
            tp, dq_meta, lane, swap12,
            bf[buf][ni * 2 + 0][kh], bf[buf][ni * 2 + 1][kh]);
    };
    auto decode_b_all = [&](int buf, uint32_t st_off, int kk)
    {
        #pragma unroll
        for (int t_idx = 0; t_idx < 4; ++t_idx)
            decode_b_tile(buf, st_off, kk, t_idx);
    };

    uint32_t rd_off = 0;
    uint32_t next_rd_off = STAGE_STRIDE;
    uint32_t wr_off = 2 * STAGE_STRIDE;

    cp_async_wait<1>();
    __syncthreads();
    if (0 < KT) decode_b_all(0, rd_off, 0);

    for (int kt = 0; kt < KT; ++kt)
    {
        // kk = 0: overlap decoding bf[1] (kk=1 of current stage) across MT iterations
        ldmatrix_x4_u32(af[0], sA_rd[0][0] + rd_off);
        #pragma unroll
        for (int i = 0; i < MT; ++i)
        {
            if (i + 1 < MT) ldmatrix_x4_u32(af[(i + 1) & 1], sA_rd[i + 1][0] + rd_off);
            const int cur = i & 1;
            if constexpr (MT == 4)
                decode_b_tile(1, rd_off, 1, i);
            else
            {
                decode_b_tile(1, rd_off, 1, i * 2 + 0);
                decode_b_tile(1, rd_off, 1, i * 2 + 1);
            }
            #pragma unroll
            for (int j = 0; j < NT; ++j)
                mma_s8(acc[i][j], af[cur], bf[0][j]);
        }

        // Wait for all warps to finish reading wr_off (from kt-1) before overwriting it, then
        // issue kt+2 into wr_off and wait for kt+1 (next_rd_off) so kk=1 can overlap bf[0] prefetch.
        if (kt > 0) __syncthreads();
        if (kt + 2 < KT) issue_stage(wr_off);
        cp_async_commit();
        if (kt + 1 < KT)
        {
            cp_async_wait<1>();
            __syncthreads();
        }

        // kk = 1: overlap decoding bf[0] (kk=0 of next stage kt+1) across MT iterations
        ldmatrix_x4_u32(af[0], sA_rd[0][1] + rd_off);
        #pragma unroll
        for (int i = 0; i < MT; ++i)
        {
            if (i + 1 < MT) ldmatrix_x4_u32(af[(i + 1) & 1], sA_rd[i + 1][1] + rd_off);
            const int cur = i & 1;
            if (kt + 1 < KT)
            {
                if constexpr (MT == 4)
                    decode_b_tile(0, next_rd_off, 0, i);
                else
                {
                    decode_b_tile(0, next_rd_off, 0, i * 2 + 0);
                    decode_b_tile(0, next_rd_off, 0, i * 2 + 1);
                }
            }
            #pragma unroll
            for (int j = 0; j < NT; ++j)
                mma_s8(acc[i][j], af[cur], bf[1][j]);
        }

        uint32_t old_rd = rd_off;
        rd_off = next_rd_off;
        next_rd_off = wr_off;
        wr_off = old_rd;
    }

    cp_async_wait<0>();
    __syncthreads();

    constexpr float w_scale = (CB == 2) ? RECON_INT8_SCALE_MUL1 : RECON_INT8_SCALE_MCG;
    constexpr float w_scale_r = w_scale * 0.08838834764831845f;  // * 1 / sqrt(128)

    const half* svh_e = reinterpret_cast<const half*>(svh_ptrs[expert_b]);
    half4 svh_reg = ((const half4*) (svh_e + bn))[lane];

    int32_t* s_ep = reinterpret_cast<int32_t*>(smem);
    const int g = lane >> 2;
    const int t = lane & 3;
    constexpr int EP_PASSES = (BM == 64) ? 2 : 1;

    #pragma unroll
    for (int p = 0; p < EP_PASSES; ++p)
    {
        if (p > 0) __syncthreads();
        const int i_base = p * 2;

        #pragma unroll
        for (int ii = 0; ii < 2; ++ii)
        {
            const int i = i_base + ii;
            #pragma unroll
            for (int j = 0; j < NT; ++j)
            {
                int col = wn * WN + j * 8 + t * 2;
                int ep_r0 = ii * 16 + g;
                int ep_r1 = ep_r0 + 8;
                *reinterpret_cast<int2*>(s_ep + ep_r0 * EP_STRIDE + col) = make_int2(acc[i][j][0], acc[i][j][1]);
                *reinterpret_cast<int2*>(s_ep + ep_r1 * EP_STRIDE + col) = make_int2(acc[i][j][2], acc[i][j][3]);
            }
        }
        __syncthreads();

        #pragma unroll
        for (int rr = 0; rr < 8; ++rr)
        {
            int r = warp + rr * WARPS_N;
            int local_m = i_base * 16 + r;
            if (local_m >= tile_rows) continue;
            int grow = bm + local_m;

            int4 vi = ((const int4*) (s_ep + r * EP_STRIDE))[lane];
            float v0 = (float) vi.x;
            float v1 = (float) vi.y;
            float v2 = (float) vi.z;
            float v3 = (float) vi.w;
            float s0 = v0 + v1, d0 = v0 - v1;
            float s1 = v2 + v3, d1 = v2 - v3;
            float h0 = s0 + s1, h1 = d0 + d1;
            float h2 = s0 - s1, h3 = d0 - d1;
            shuffle_had_f4x32(h0, h1, h2, h3, lane);

            float sc = row_scales[grow] * w_scale_r;
            h0 *= sc; h1 *= sc; h2 *= sc; h3 *= sc;

            if constexpr (OUT_F32)
            {
                h0 *= __half2float(__low2half(svh_reg.x));
                h1 *= __half2float(__high2half(svh_reg.x));
                h2 *= __half2float(__low2half(svh_reg.y));
                h3 *= __half2float(__high2half(svh_reg.y));
                float* dst = reinterpret_cast<float*>(Y) + (size_t) grow * ldy + bn;
                ((float4*) dst)[lane] = make_float4(h0, h1, h2, h3);
            }
            else
            {
                half4 out_h;
                out_h.x = __floats2half2_rn(h0, h1);
                out_h.y = __floats2half2_rn(h2, h3);
                out_h.x = __hmul2(out_h.x, svh_reg.x);
                out_h.y = __hmul2(out_h.y, svh_reg.y);
                half* dst = reinterpret_cast<half*>(Y) + (size_t) grow * ldy + bn;
                ((half4*) dst)[lane] = out_h;
            }
        }
    }
}

using fp_exl3_igemm_rag = void (*)(
    const int8_t*, const uintptr_t*, void*, const float*, const uintptr_t*, const int*, int, int, int, int, int64_t);

// Rate index mapping (13 entries):
//   0..4:   mul1 K = 1..5
//   5..7:   mul1 K = 1.5, 2.5, 3.5
//   8..12:  mcg  K = 1..5
template <int BM, bool OUT_F32>
constexpr std::array<fp_exl3_igemm_rag, 13> make_table()
{
    return {
        exl3_igemm_had_ragged_kernel<BM, 1, 2, false, OUT_F32>,
        exl3_igemm_had_ragged_kernel<BM, 2, 2, false, OUT_F32>,
        exl3_igemm_had_ragged_kernel<BM, 3, 2, false, OUT_F32>,
        exl3_igemm_had_ragged_kernel<BM, 4, 2, false, OUT_F32>,
        exl3_igemm_had_ragged_kernel<BM, 5, 2, false, OUT_F32>,
        exl3_igemm_had_ragged_kernel<BM, 1, 2, true,  OUT_F32>,
        exl3_igemm_had_ragged_kernel<BM, 2, 2, true,  OUT_F32>,
        exl3_igemm_had_ragged_kernel<BM, 3, 2, true,  OUT_F32>,
        exl3_igemm_had_ragged_kernel<BM, 1, 1, false, OUT_F32>,
        exl3_igemm_had_ragged_kernel<BM, 2, 1, false, OUT_F32>,
        exl3_igemm_had_ragged_kernel<BM, 3, 1, false, OUT_F32>,
        exl3_igemm_had_ragged_kernel<BM, 4, 1, false, OUT_F32>,
        exl3_igemm_had_ragged_kernel<BM, 5, 1, false, OUT_F32>,
    };
}

static constexpr auto k_tbl_32_f16 = make_table<32, false>();
static constexpr auto k_tbl_32_f32 = make_table<32, true>();
static constexpr auto k_tbl_64_f16 = make_table<64, false>();
static constexpr auto k_tbl_64_f32 = make_table<64, true>();

static bool g_carveout_set[MAX_DEVICES] = {};
static std::mutex g_carveout_mu;

static void ensure_carveout(int device)
{
    if (device < 0 || device >= MAX_DEVICES || g_carveout_set[device]) return;
    std::lock_guard<std::mutex> lk(g_carveout_mu);
    if (g_carveout_set[device]) return;
    auto set_all = [](const std::array<fp_exl3_igemm_rag, 13>& tbl)
    {
        for (auto fn : tbl)
            cudaFuncSetAttribute((const void*) fn,
                                 cudaFuncAttributePreferredSharedMemoryCarveout,
                                 cudaSharedmemCarveoutMaxShared);
    };
    set_all(k_tbl_32_f16);
    set_all(k_tbl_32_f32);
    set_all(k_tbl_64_f16);
    set_all(k_tbl_64_f32);
    g_carveout_set[device] = true;
}

}  // namespace exl3_igemm_rag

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
)
{
    const at::cuda::OptionalCUDAGuard device_guard(a.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK(a.is_cuda() && trellis_ptrs.is_cuda() && y.is_cuda() &&
                row_scales.is_cuda() && svh_ptrs.is_cuda() && tiles.is_cuda(),
                "exl3_igemm_had_ragged: all tensors must be CUDA");
    TORCH_CHECK(a.device() == trellis_ptrs.device() && a.device() == y.device() &&
                a.device() == row_scales.device() && a.device() == svh_ptrs.device() &&
                a.device() == tiles.device(),
                "exl3_igemm_had_ragged: all tensors must be on the same CUDA device");
    const auto* prop = at::cuda::getDeviceProperties(a.get_device());
    TORCH_CHECK(prop->major >= 8, "exl3_igemm_had_ragged: requires CUDA compute capability >= 8.0");

    TORCH_CHECK(bm_tile == 32 || bm_tile == 64,
                "exl3_igemm_had_ragged: bm_tile must be 32 or 64");
    TORCH_CHECK(mcg != mul1, "exl3_igemm_had_ragged: requires exactly one of mcg or mul1");

    int k2 = (int) lroundf(K_ * 2.0f);
    TORCH_CHECK(fabsf(K_ * 2.0f - (float) k2) < 1e-4f, "exl3_igemm_had_ragged: unsupported bitrate K");
    int rate_idx = -1;
    if (mul1)
    {
        if (k2 == 2 || k2 == 4 || k2 == 6 || k2 == 8 || k2 == 10)
            rate_idx = (k2 / 2) - 1;
        else if (k2 == 3 || k2 == 5 || k2 == 7)
            rate_idx = 5 + ((k2 - 3) / 2);
    }
    else
    {
        if (k2 == 2 || k2 == 4 || k2 == 6 || k2 == 8 || k2 == 10)
            rate_idx = 8 + (k2 / 2) - 1;
    }
    TORCH_CHECK(rate_idx >= 0, "exl3_igemm_had_ragged: requires K in 1..5 (or 1.5/2.5/3.5 for mul1)");

    TORCH_CHECK(a.dtype() == at::kChar, "exl3_igemm_had_ragged: a must be int8");
    TORCH_CHECK(trellis_ptrs.dtype() == at::kLong, "exl3_igemm_had_ragged: trellis_ptrs must be int64");
    TORCH_CHECK(row_scales.dtype() == at::kFloat, "exl3_igemm_had_ragged: row_scales must be float32");
    TORCH_CHECK(svh_ptrs.dtype() == at::kLong, "exl3_igemm_had_ragged: svh_ptrs must be int64");
    TORCH_CHECK(tiles.dtype() == at::kInt, "exl3_igemm_had_ragged: tiles must be int32");
    const bool out_f32 = (y.dtype() == at::kFloat);
    TORCH_CHECK(out_f32 || y.dtype() == at::kHalf, "exl3_igemm_had_ragged: y must be float16 or float32");

    TORCH_CHECK(a.dim() == 2 && trellis_ptrs.dim() == 1 && y.dim() == 2 &&
                row_scales.dim() == 1 && svh_ptrs.dim() == 1 && tiles.dim() == 2 && tiles.size(1) == 4,
                "exl3_igemm_had_ragged: invalid tensor ranks");
    TORCH_CHECK(a.is_contiguous() && trellis_ptrs.is_contiguous() && row_scales.is_contiguous() &&
                svh_ptrs.is_contiguous() && tiles.is_contiguous(),
                "exl3_igemm_had_ragged: a, trellis_ptrs, row_scales, svh_ptrs, and tiles must be contiguous");
    TORCH_CHECK(y.stride(1) == 1, "exl3_igemm_had_ragged: y must have contiguous columns");

    const int64_t R = a.size(0);
    const int64_t K = a.size(1);
    const int64_t B = trellis_ptrs.size(0);
    const int64_t N = y.size(1);
    const int64_t ldy = y.stride(0);
    const int64_t num_tiles = tiles.size(0);
    TORCH_CHECK(y.size(0) == R, "exl3_igemm_had_ragged: shape mismatch (a [R,K], y [R,N])");
    TORCH_CHECK(row_scales.numel() == R && svh_ptrs.numel() == B,
                "exl3_igemm_had_ragged: row_scales or svh_ptrs size mismatch");
    TORCH_CHECK(K > 0 && K % 64 == 0 && N > 0 && N % 128 == 0,
                "exl3_igemm_had_ragged: requires K > 0 (K % 64 == 0) and N > 0 (N % 128 == 0)");
    TORCH_CHECK(ldy >= N, "exl3_igemm_had_ragged: invalid y row stride");
    const size_t y_align = out_f32 ? 16 : 8;
    const size_t y_elem = out_f32 ? 4 : 2;
    TORCH_CHECK((((uintptr_t) a.data_ptr()) & 15) == 0 &&
                (((uintptr_t) y.data_ptr()) & (y_align - 1)) == 0 &&
                ((size_t) ldy * y_elem % y_align) == 0,
                "exl3_igemm_had_ragged: a (16B) and y rows (float4/half4) must be vector-aligned");
    TORCH_CHECK(R <= INT_MAX && B <= INT_MAX && N <= INT_MAX && K <= INT_MAX,
                "exl3_igemm_had_ragged: tensor dimensions exceed int32 kernel indexing");

    if (R == 0 || B == 0)
    {
        TORCH_CHECK(R == 0 || B > 0, "exl3_igemm_had_ragged: non-empty a requires B > 0");
        return;
    }
    TORCH_CHECK(num_tiles > 0 && num_tiles <= 65535 && (N / exl3_igemm_rag::BN) * num_tiles <= INT_MAX,
                "exl3_igemm_had_ragged: num_tiles out of grid bounds");

    exl3_igemm_rag::ensure_carveout(a.get_device());

    exl3_igemm_rag::fp_exl3_igemm_rag fn = (bm_tile == 32)
        ? (out_f32 ? exl3_igemm_rag::k_tbl_32_f32[rate_idx] : exl3_igemm_rag::k_tbl_32_f16[rate_idx])
        : (out_f32 ? exl3_igemm_rag::k_tbl_64_f32[rate_idx] : exl3_igemm_rag::k_tbl_64_f16[rate_idx]);

    dim3 block(128u);
    dim3 grid((unsigned) (N / exl3_igemm_rag::BN), (unsigned) num_tiles);
    fn<<<grid, block, 0, stream>>>(
        reinterpret_cast<const int8_t*>(a.data_ptr()),
        reinterpret_cast<const uintptr_t*>(trellis_ptrs.data_ptr()),
        y.data_ptr(),
        reinterpret_cast<const float*>(row_scales.data_ptr()),
        reinterpret_cast<const uintptr_t*>(svh_ptrs.data_ptr()),
        reinterpret_cast<const int*>(tiles.data_ptr()),
        (int) R, (int) B, (int) N, (int) K, ldy
    );
    cuda_check(cudaPeekAtLastError());
}
