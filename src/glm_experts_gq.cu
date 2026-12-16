// See glm_experts_gq.h. The kernels are glm_experts.cu's glm_gu_kernel / glm_gu_col1_kernel / glm_down_kernel /
// glm_down_col1_kernel with the dot product taken from the generic tier's type table (gq_vecdot.cuh).
#include "glm_experts_gq.h"

#include "gq_vecdot.cuh"

namespace kurhah::glm {
namespace {

constexpr int kRowsPerBlock = 8;                       // Moe order: one warp per row, 256 threads
constexpr int kCol1Threads = 128, kCol1RowsPerBlock = 256 / kCol1Threads;   // Col1 order: four warps per row

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// ggml: call k = (block k / ipb, iqs = vdr * (k % ipb)), ipb = qi / vdr
template <int TY>
__device__ __forceinline__ float row_dot(const uint8_t* row, const block_q8_1* x, int nb, int lane) {
    using F = gq::Type<TY>;
    constexpr int ipb = F::qi / F::vdr;
    float s = 0.0f;
    for (int k = lane; k < nb * ipb; k += 32) {
        const int kbx = k / ipb, iqs = F::vdr * (k % ipb);
        s += F::dot(row, x + kbx * (F::qk / 32), kbx, iqs);
    }
    return warp_sum(s);
}

template <int TY>
__device__ __forceinline__ float row_dot_col1(const uint8_t* row, const block_q8_1* x, int nb, int tid, float (*sh)[32]) {
    using F = gq::Type<TY>;
    constexpr int ipb = F::qi / F::vdr;
    float s = 0.0f;
    for (int k = tid; k < nb * ipb; k += kCol1Threads) {
        const int kbx = k / ipb, iqs = F::vdr * (k % ipb);
        s += F::dot(row, x + kbx * (F::qk / 32), kbx, iqs);
    }
    const int w = tid >> 5, lane = tid & 31;
    if (w > 0) sh[w - 1][lane] = s;
    __syncthreads();
    if (w == 0) {
#pragma unroll
        for (int l = 0; l < kCol1Threads / 32 - 1; ++l) s += sh[l][lane];
        s = warp_sum(s);
    }
    __syncthreads();
    return s;
}

template <int TG>
__global__ void __launch_bounds__(256) gu_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                                                 const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_tok,
                                                 const block_q8_1* __restrict__ xq, GlmExpertLayout L, float* __restrict__ gate,
                                                 float* __restrict__ up) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * kRowsPerBlock + warp;
    if (row >= 2 * L.n_ff) return;
    const bool is_up = row >= L.n_ff;
    const int r = is_up ? row - (int) L.n_ff : row;
    const size_t off = (is_up ? L.up_off : 0) + (size_t) r * L.gu_row;
    const int nb = (int) (L.n_embd / gq::Type<TG>::qk), xb = (int) (L.n_embd / 32);
    const int ng = *n_groups;
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        const uint8_t* wr = (const uint8_t*) grp_ptr[g] + off;
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        for (int e = e0; e < e1; ++e) {
            const float s = row_dot<TG>(wr, xq + (size_t) ent_tok[e] * xb, nb, lane);
            if (lane == 0) (is_up ? up : gate)[(size_t) e * L.n_ff + r] = s;
        }
    }
}

template <int TG>
__global__ void __launch_bounds__(256) gu_col1_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                                                      const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_tok,
                                                      const block_q8_1* __restrict__ xq, GlmExpertLayout L, float* __restrict__ gate,
                                                      float* __restrict__ up) {
    __shared__ float sh[kCol1RowsPerBlock][kCol1Threads / 32 - 1][32];
    const int rr = threadIdx.x / kCol1Threads, tid = threadIdx.x % kCol1Threads;
    const int row = blockIdx.x * kCol1RowsPerBlock + rr;
    const bool valid = row < 2 * L.n_ff;
    const int rw = valid ? row : 0;
    const bool is_up = rw >= L.n_ff;
    const int r = is_up ? rw - (int) L.n_ff : rw;
    const size_t off = (is_up ? L.up_off : 0) + (size_t) r * L.gu_row;
    const int nb = (int) (L.n_embd / gq::Type<TG>::qk), xb = (int) (L.n_embd / 32);
    const int ng = *n_groups;
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        const uint8_t* wr = (const uint8_t*) grp_ptr[g] + off;
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        for (int e = e0; e < e1; ++e) {
            const float s = row_dot_col1<TG>(wr, xq + (size_t) ent_tok[e] * xb, nb, tid, sh[rr]);
            if (valid && tid == 0) (is_up ? up : gate)[(size_t) e * L.n_ff + r] = s;
        }
    }
}

template <int TD>
__global__ void __launch_bounds__(256) down_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                                                   const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_dst,
                                                   const block_q8_1* __restrict__ hq, GlmExpertLayout L, float* __restrict__ out) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x * kRowsPerBlock + warp;
    if (r >= L.n_embd) return;
    const size_t off = L.down_off + (size_t) r * L.d_row;
    const int nb = (int) (L.n_ff / gq::Type<TD>::qk), hb = (int) (L.n_ff / 32);
    const int ng = *n_groups;
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        const uint8_t* wr = (const uint8_t*) grp_ptr[g] + off;
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        for (int e = e0; e < e1; ++e) {
            const float s = row_dot<TD>(wr, hq + (size_t) e * hb, nb, lane);
            if (lane == 0) out[(size_t) ent_dst[e] * L.n_embd + r] = s;
        }
    }
}

template <int TD>
__global__ void __launch_bounds__(256) down_col1_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                                                        const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_dst,
                                                        const block_q8_1* __restrict__ hq, GlmExpertLayout L, float* __restrict__ out) {
    __shared__ float sh[kCol1RowsPerBlock][kCol1Threads / 32 - 1][32];
    const int rr = threadIdx.x / kCol1Threads, tid = threadIdx.x % kCol1Threads;
    const int row = blockIdx.x * kCol1RowsPerBlock + rr;
    const bool valid = row < L.n_embd;
    const int r = valid ? row : 0;
    const size_t off = L.down_off + (size_t) r * L.d_row;
    const int nb = (int) (L.n_ff / gq::Type<TD>::qk), hb = (int) (L.n_ff / 32);
    const int ng = *n_groups;
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        const uint8_t* wr = (const uint8_t*) grp_ptr[g] + off;
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        for (int e = e0; e < e1; ++e) {
            const float s = row_dot_col1<TD>(wr, hq + (size_t) e * hb, nb, tid, sh[rr]);
            if (valid && tid == 0) out[(size_t) ent_dst[e] * L.n_embd + r] = s;
        }
    }
}

#define GLM_GQ_TYPES(F) \
    case 2: F(2); break; case 3: F(3); break; case 6: F(6); break; case 7: F(7); break; case 8: F(8); break; case 20: F(20); break; case 39: F(39); break;

}  // namespace

bool glm_gq_expert_type(int t) noexcept { return t == 2 || t == 3 || t == 6 || t == 7 || t == 8 || t == 20 || t == 39; }

size_t glm_gq_row_bytes(int t, int64_t n) noexcept {
    switch (t) {
        case 2: return (size_t) (n / 32) * sizeof(block_q4_0);
        case 3: return (size_t) (n / 32) * sizeof(block_q4_1);
        case 6: return (size_t) (n / 32) * sizeof(block_q5_0);
        case 7: return (size_t) (n / 32) * sizeof(block_q5_1);
        case 8: return (size_t) (n / 32) * sizeof(block_q8_0);
        case 20: return (size_t) (n / 32) * sizeof(block_iq4_nl);
        case 39: return (size_t) (n / 32) * sizeof(block_mxfp4);
        default: return 0;
    }
}

bool glm_gq_gu(int type, bool col1, dim3 grid, cudaStream_t s, const unsigned long long* grp_ptr, const int32_t* grp_start,
               const int32_t* n_groups, const int32_t* ent_tok, const void* xq, const GlmExpertLayout& L, float* gate, float* up) {
    const auto* X = (const block_q8_1*) xq;
#define GLM_GQ_GU(TY)                                                                                                  \
    if (col1) gu_col1_kernel<TY><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);        \
    else gu_kernel<TY><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up)
    switch (type) {
        GLM_GQ_TYPES(GLM_GQ_GU)
        default: return false;
    }
#undef GLM_GQ_GU
    return true;
}

bool glm_gq_down(int type, bool col1, dim3 grid, cudaStream_t s, const unsigned long long* grp_ptr, const int32_t* grp_start,
                 const int32_t* n_groups, const int32_t* ent_dst, const void* hq, const GlmExpertLayout& L, float* out) {
    const auto* H = (const block_q8_1*) hq;
#define GLM_GQ_DOWN(TY)                                                                                              \
    if (col1) down_col1_kernel<TY><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, H, L, out);          \
    else down_kernel<TY><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, H, L, out)
    switch (type) {
        GLM_GQ_TYPES(GLM_GQ_DOWN)
        default: return false;
    }
#undef GLM_GQ_DOWN
    return true;
}

}  // namespace kurhah::glm
