// Non-causal visual SageAttention, D = 72. Reuse the row-wise Q and centered
// block-wise K quantization from sage_triton. Each warp owns 16 queries.
// The final 8 channels need one K=16 IMMA (zero padded) and one N=8 HMMA.
#if !defined(USE_ROCM)

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <math_constants.h>
#include "attention.cuh"
#include "ptx.cuh"
#include "util.h"

namespace
{
constexpr int threads = 256;
constexpr int queries = threads / 32 * 16;
constexpr int keys = 64;

#if !EXL3_SM75
using u32 = uint32_t;
struct Score { int x[4]; };

// Store the two tails separately so that the full tiles can be XOR-swizzled
// for bank-conflict-free ldmatrix loads.
struct Tile
{
    uint4 k[64][4], kt[64];
    uint4 v[64][8], vt[64];
};

__device__ inline void copy_value(uint4* dst, const half* src, bool valid)
{
    const u32 ptr = static_cast<u32>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                 :: "r"(ptr), "l"(src), "r"(valid ? 16 : 0) : "memory");
}

template<bool tail>
__device__ inline void fetch(Tile& sm, const uint4* kh, const uint4* kl, const half* v, int stride, int valid)
{
    const int t = threadIdx.x;
    const int r = t / 4;
    cp_async(&sm.k[r][(t % 4) ^ (r / 2 % 4)], kh + t);
    if (t < keys) cp_async(&sm.kt[t], kl + t * 2);

    // K is already padded. Zero the missing V rows without reading past the image.
    #pragma unroll
    for (int i = 0; i < 512; i += threads)
    {
        const int x = t + i, row = x / 8, col = x % 8;
        const bool keep = !tail || row < valid;
        copy_value(&sm.v[row][col ^ (row % 8)], v + (keep ? row * stride + col * 8 : 0), keep);
    }
    if (t < keys)
    {
        const bool keep = !tail || t < valid;
        copy_value(&sm.vt[t], v + (keep ? t * stride + 64 : 0), keep);
    }
    cp_async_fence();
}

__device__ inline void load_v(FragB& lo, FragB& hi, const uint4* addr)
{
    const u32 ptr = static_cast<u32>(__cvta_generic_to_shared(addr));
    u32* a = reinterpret_cast<u32*>(&lo);
    u32* b = reinterpret_cast<u32*>(&hi);
    asm("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(a[0]), "=r"(a[1]), "=r"(b[0]), "=r"(b[1]) : "r"(ptr) : "memory");
}

__device__ inline void load_v_tail(FragB& tail, const uint4* addr)
{
    const u32 ptr = static_cast<u32>(__cvta_generic_to_shared(addr));
    u32* a = reinterpret_cast<u32*>(&tail);
    asm("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
        : "=r"(a[0]), "=r"(a[1]) : "r"(ptr) : "memory");
}

__device__ inline void dot32(Score& a, const u32* q, u32 k0, u32 k1)
{
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(a.x[0]), "+r"(a.x[1]), "+r"(a.x[2]), "+r"(a.x[3])
        : "r"(q[0]), "r"(q[1]), "r"(q[2]), "r"(q[3]), "r"(k0), "r"(k1));
}

__device__ inline void dot16(Score& a, const u32* q, u32 k0)
{
    asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
        : "+r"(a.x[0]), "+r"(a.x[1]), "+r"(a.x[2]), "+r"(a.x[3])
        : "r"(q[0]), "r"(q[1]), "r"(k0));
}

__device__ inline float ex2(float x)
{
    float y;
    asm("ex2.approx.ftz.f32 %0,%1;" : "=f"(y) : "f"(x));
    return y;
}

struct Query
{
    u32 q[2][4], qt[2];
    float scales[2], maxs[2], sums[2];
    float2 out[9][2];

    __device__ void init(const u32* hi, const u32* lo, const float* scale, int row, int sub, float sm)
    {
        #pragma unroll
        for (int r = 0; r < 2; r++)
        {
            const int off = row + 8 * r;
            scales[r] = scale[off] * sm;
            maxs[r] = -CUDART_INF_F;
            sums[r] = 0.f;
            #pragma unroll
            for (int k = 0; k < 2; k++)
            {
                q[k][r] = hi[off * 16 + 8 * k + sub];
                q[k][2 + r] = hi[off * 16 + 8 * k + sub + 4];
            }
            qt[r] = lo[off * 8 + sub];
            #pragma unroll
            for (int j = 0; j < 9; j++) out[j][r] = make_float2(0.f, 0.f);
        }
    }

    __device__ void store(half* o, int row, int sub, int stride, int n, float pv_scale, float cap) const
    {
        #pragma unroll
        for (int r = 0; r < 2; r++)
        {
            const int off = row + r * 8;
            if (off >= n) continue;
            const float inv = __fdividef(1.f, sums[r] * pv_scale);
            #pragma unroll
            for (int j = 0; j < 9; j++)
            {
                float a = out[j][r].x * inv, b = out[j][r].y * inv;
                // Bound rounding near the fp16 limit, preserving non-finite V channels.
                if (isfinite(a)) a = fminf(cap, fmaxf(a, -cap));
                if (isfinite(b)) b = fminf(cap, fmaxf(b, -cap));
                *reinterpret_cast<half2*>(o + off * stride + j * 8 + sub * 2) = __floats2half2_rn(a, b);
            }
        }
    }
};

template<bool tail>
__device__ inline void attend(const Tile& tile, Query& q, float kscale, float pv_scale, int valid)
{
    const int lane = threadIdx.x % 32;
    Score qk[8] = {};
    #pragma unroll
    for (int k = 0; k < 2; k++)
    {
        #pragma unroll
        for (int j = 0; j < 4; j++)
        {
            const int row = 16 * j + lane % 16;
            const int col = (k * 2 + lane / 16) ^ (row / 2 % 4);
            FragA frag;
            ldsm4(frag, &tile.k[row][col]);
            const u32* b = reinterpret_cast<const u32*>(&frag);
            dot32(qk[j * 2], q.q[k], b[0], b[2]);
            dot32(qk[j * 2 + 1], q.q[k], b[1], b[3]);
        }
    }
    #pragma unroll
    for (int j = 0; j < 2; j++)
    {
        FragA frag;
        ldsm4(frag, &tile.kt[j * 32 + lane]);
        const u32* b = reinterpret_cast<const u32*>(&frag);
        #pragma unroll
        for (int a = 0; a < 4; a++) dot16(qk[4 * j + a], q.qt, b[a]);
    }

    // Four lanes share each row. The quantization scales are positive, so
    // reduce the maximum in int32 before scaling. Keep Triton's sum order.
    FragA prob[4];
    float alpha[2];
    #pragma unroll
    for (int i = 0; i < 2; i++)
    {
        const float scale = q.scales[i] * kscale;
        int m = INT_MIN;
        #pragma unroll
        for (int j = 0; j < 8; j++)
        {
            #pragma unroll
            for (int l = 0; l < 2; l++)
                if (!tail || j * 8 + (lane % 4) * 2 + l < valid) m = max(m, qk[j].x[i * 2 + l]);
        }
        m = max(m, __shfl_xor_sync(0xffffffffu, m, 2));
        m = max(m, __shfl_xor_sync(0xffffffffu, m, 1));
        const float mx = fmaxf(q.maxs[i], __fmul_rn(float(m), scale));
        alpha[i] = ex2(q.maxs[i] - mx);
        q.maxs[i] = mx;
        float sum = 0.f;
        #pragma unroll
        for (int j = 0; j < 8; j++)
        {
            float p[2];
            #pragma unroll
            for (int l = 0; l < 2; l++)
            {
                const float s = float(qk[j].x[i * 2 + l]);
                // The reference masks the last tile between multiplication and subtraction.
                const float val = tail ? __fmul_rn(s, scale) - mx : __fmaf_rn(s, scale, -mx);
                p[l] = (!tail || j * 8 + (lane % 4) * 2 + l < valid) ? ex2(val) : 0.f;
                sum += p[l];
            }
            prob[j / 2][i + (j % 2) * 2] = __floats2half2_rn(p[0] * pv_scale, p[1] * pv_scale);
        }
        sum += __shfl_xor_sync(0xffffffffu, sum, 2);
        sum += __shfl_xor_sync(0xffffffffu, sum, 1);
        q.sums[i] = __fmaf_rn(q.sums[i], alpha[i], sum);
    }

    // Accumulate PV in fp16 within a 64-key block and fp32 across blocks.
    FragC_h d[9] = {};
    #pragma unroll
    for (int k = 0; k < 4; k++)
    {
        const int row = k * 16 + lane % 16;
        #pragma unroll
        for (int j = 0; j < 4; j++)
        {
            const int col = (j * 2 + lane / 16) ^ (row % 8);
            FragB lo, hi;
            load_v(lo, hi, &tile.v[row][col]);
            ptx_mma_m16n8k16(prob[k], lo, d[j * 2]);
            ptx_mma_m16n8k16(prob[k], hi, d[j * 2 + 1]);
        }
        FragB last;
        load_v_tail(last, &tile.vt[row]);
        ptx_mma_m16n8k16(prob[k], last, d[8]);
    }
    #pragma unroll
    for (int j = 0; j < 9; j++)
    {
        #pragma unroll
        for (int i = 0; i < 2; i++)
        {
            const float2 x = __half22float2(d[j][i]);
            q.out[j][i].x = __fmaf_rn(q.out[j][i].x, alpha[i], x.x);
            q.out[j][i].y = __fmaf_rn(q.out[j][i].y, alpha[i], x.y);
        }
    }
}
#endif

__global__ __launch_bounds__(threads, 2) void sage_attn_d72_kernel
(
    const uint32_t* qh, const uint32_t* ql, const float* qs,
    const uint4* kh, const uint4* kl, const float* ks,
    const float* vmax, const half* v, half* o,
    int n, int h, int sq, int sk, float scale, float pv_limit
)
{
#if !EXL3_SM75
    __shared__ Tile tiles[2];
    const int bh = blockIdx.y;
    const int row = blockIdx.x * queries + threadIdx.x / 32 * 16 + threadIdx.x % 32 / 4;
    const int sub = threadIdx.x % 4;
    const int stride = h * 72;
    const int64_t start = int64_t(bh / h) * n * stride + (bh % h) * 72;
    const int count = sk / keys;
    v += start;
    kh += int64_t(bh) * sk * 4;
    kl += int64_t(bh) * sk * 2;
    ks += int64_t(bh) * count;
    // Quantization reduces finite |V|, so the head maximum also bounds the output.
    const float cap = vmax[bh];
    const float pv_scale = cap > pv_limit ? __fdiv_rn(pv_limit, cap) : 1.f;
    fetch<true>(tiles[0], kh, kl, v, stride, n);
    const int64_t base = int64_t(bh) * sq;
    Query q;
    q.init(qh + base * 16, ql + base * 8, qs + base, row, sub, scale);

    // Overlap the next tile's copy with the current tile's MMA and softmax.
    // Only the final two iterations can read or prefetch a partial block.
    int j = 0;
    #pragma unroll 1
    for (; j < n / keys - 1; j++)
    {
        const float k_scale = ks[j];
        cp_async_wait<0>();
        __syncthreads();
        const int next = j + 1;
        fetch<false>(tiles[next % 2], kh + next * 256, kl + next * 128, v + next * keys * stride, stride, keys);
        attend<false>(tiles[j % 2], q, k_scale, pv_scale, keys);
    }
    #pragma unroll 1
    for (; j < count; j++)
    {
        const float k_scale = ks[j];
        cp_async_wait<0>();
        __syncthreads();
        const int next = j + 1;
        if (next < count)
            fetch<true>(tiles[next % 2], kh + next * 256, kl + next * 128, v + next * keys * stride, stride, n % keys);
        if (j < n / keys) attend<false>(tiles[j % 2], q, k_scale, pv_scale, keys);
        else attend<true>(tiles[j % 2], q, k_scale, pv_scale, n % keys);
    }
    q.store(o + start, row, sub, stride, n, pv_scale, cap);
#endif
}
} // namespace

void sage_attn_d72
(
    const at::Tensor& qh, const at::Tensor& ql, const at::Tensor& qs,
    const at::Tensor& kh, const at::Tensor& kl, const at::Tensor& ks,
    const at::Tensor& vmax, const at::Tensor& v, const at::Tensor& o,
    float scale, float pv_limit
)
{
    TORCH_CHECK_DIM(v, 4);
    TORCH_CHECK_SIZE(v, 3, 72);
    TORCH_CHECK_SHAPES_FULL(v, o);
    TORCH_CHECK(v.is_cuda() && v.numel() > 0, "Expected non-empty CUDA values");
    const at::cuda::OptionalCUDAGuard guard(v.device());
    TORCH_CHECK(at::cuda::getCurrentDeviceProperties()->major >= 8, "SageAttention requires SM80+");
    const int64_t n = v.size(1), h = v.size(2), bh = v.size(0) * h;
    TORCH_CHECK(bh <= 65535 && n * h * 72 <= INT_MAX, "Image too large");
    const int64_t sq = CEIL_DIVIDE(n, queries) * queries, sk = CEIL_DIVIDE(n, keys) * keys;
    auto check = [&](const at::Tensor& t, at::ScalarType type, int64_t size)
    {
        TORCH_CHECK(t.device() == v.device() && t.scalar_type() == type && t.numel() == size &&
                    t.is_contiguous() && uintptr_t(t.data_ptr()) % 16 == 0, "Invalid SageAttention tensor");
    };
    check(v, at::kHalf, v.numel());
    check(o, at::kHalf, v.numel());
    check(qh, at::kChar, bh * sq * 64);
    check(ql, at::kChar, bh * sq * 32);
    check(qs, at::kFloat, bh * sq);
    check(kh, at::kChar, bh * sk * 64);
    check(kl, at::kChar, bh * sk * 32);
    check(ks, at::kFloat, bh * sk / keys);
    check(vmax, at::kFloat, bh);

    const dim3 grid(sq / queries, bh);
    sage_attn_d72_kernel<<<grid, threads, 0, at::cuda::getCurrentCUDAStream()>>>
    (
        (const uint32_t*) qh.data_ptr(), (const uint32_t*) ql.data_ptr(), qs.data_ptr<float>(),
        (const uint4*) kh.data_ptr(), (const uint4*) kl.data_ptr(), ks.data_ptr<float>(),
        vmax.data_ptr<float>(), (const half*) v.data_ptr(), (half*) o.data_ptr(),
        n, h, sq, sk, scale, pv_limit
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
#endif
