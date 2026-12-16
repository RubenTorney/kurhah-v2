// BATCH INVARIANCE (architecture rule, docs/INVARIANCE-BATCH.fr.md): a kernel that processes T rows (T = 1..8, the speculative
// window) must give, for every row, exactly the bits it gives on that row alone (T = 1). The per-row reduction order is fixed and
// independent of T: no split-K whose slice count or order depends on T, no float atomics, no block / warp count or tile chosen from
// T that changes a row's reduction tree, no cuBLAS/CUTLASS algorithm selection, no fused/unfused switch between T = 1 and T > 1.
// T may only change how many independent accumulators run side by side. Exempt: prefill fast paths and Turbo-only code (marked
// "NOT exact"). Any change to this file: run tools/gpu_run.sh build/kurhah-batch-invariance-check (every kernel x type x T = 1..8).
// DeepSeek-V4.1 router and combine (see ds_router.h). Compiled with -use_fast_math as the reference ggml-cuda.
// Transcribed from llama.cpp tree 1cbfdd014 (PR #30817 b72050d + unsloth#292), MIT, Copyright (c) 2023-2026 The ggml
// authors: ggml-cuda/unary.cu (op_softplus, op_sqrt), ggml-cuda/argsort.cu (k_argsort_f32_i32, bitonic_step),
// ggml-cuda/reduce_rows.cuh + common.cuh (the sum_rows block tree), ggml-cuda/binbcast.cu (op_div), ggml-cuda/scale.cu.
#include "ds_router.h"

#include <stdexcept>
#include <string>

namespace kurhah::ds {

namespace {

constexpr int kPad = 512;       // next_power_of_2(384): the bitonic network's width
constexpr int kThreads = 512;   // one thread per padded column; also the sum_rows block (nrows / n_SM < 2)
constexpr int kMaxK = 8;

__device__ __forceinline__ float op_softplus(float x) { return (x > 20.0f) ? x : log1pf(expf(x)); }   // unary.cu
__device__ __forceinline__ float op_sqrt(float x) { return sqrtf(x); }                               // unary.cu

__device__ __forceinline__ float warp_reduce_sum(float x) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) x += __shfl_xor_sync(0xffffffff, x, offset, 32);
    return x;
}

// argsort.cu bitonic_step<GGML_SORT_ORDER_DESC>
__device__ __forceinline__ void bitonic_step_desc(const float* x_row, int* dst_row, const int ncols, const int col, const int k,
                                                  const int j) {
    const int ixj = col ^ j;
    if (ixj <= col) return;
    if ((col & k) == 0) {
        if (dst_row[col] >= ncols || (dst_row[ixj] < ncols && x_row[dst_row[col]] < x_row[dst_row[ixj]])) {
            const int t = dst_row[col]; dst_row[col] = dst_row[ixj]; dst_row[ixj] = t;
        }
    } else {
        if (dst_row[ixj] >= ncols || (dst_row[col] < ncols && x_row[dst_row[col]] > x_row[dst_row[ixj]])) {
            const int t = dst_row[col]; dst_row[col] = dst_row[ixj]; dst_row[ixj] = t;
        }
    }
}

__device__ __forceinline__ bool better(float sa, int ia, float sb, int ib) {   // larger score, then lower index
    if (ia < 0) return false;
    if (ib < 0) return true;
    return sa > sb || (sa == sb && ia < ib);
}

__global__ void __launch_bounds__(kThreads) router_kernel(const float* __restrict__ logits, const float* __restrict__ bias, int n_expert,
                                                          int k, bool norm, float w_scale, float sum_eps, int32_t* __restrict__ ids,
                                                          float* __restrict__ wout, float* __restrict__ probs_out, int* n_fallback,
                                                          int topn, int32_t* __restrict__ tids, float* __restrict__ tsel,
                                                          float* __restrict__ tprob) {
    __shared__ float s_prob[kPad];
    __shared__ float s_sel[kPad];
    __shared__ int s_idx[kPad];
    __shared__ int s_pick[kMaxTopN];
    __shared__ int s_need_sort;
    __shared__ float s_red[32];
    const int row = blockIdx.x, tid = threadIdx.x;
    const float* lg = logits + (size_t)row * n_expert;
    if (tid == 0) s_need_sort = 0;
    __syncthreads();
    for (int e = tid; e < kPad; e += kThreads) {
        float p = 0.0f, sv = -INFINITY;
        if (e < n_expert) {
            p = op_sqrt(op_softplus(lg[e]));   // ggml_softplus, ggml_sqrt (two kernels, each output an fp32 value)
            sv = p + bias[e];                  // ggml_add (selection_probs)
            if (sv != sv) s_need_sort = 1;     // NaN: comparisons are not a total order; run the network
            if (probs_out) probs_out[(size_t)row * n_expert + e] = p;
        }
        s_prob[e] = p;
        s_sel[e] = sv;
    }
    __syncthreads();

    // the picks kept: the k routed ones and, with the top-N record, the N best (at least the k + 1 the tie check reads)
    const int kp = topn > k ? topn : k;
    // fast path: argmax rounds in warp 0 (each lane owns e = lane + 32 j); k + 1 rounds, or kp when the record needs more
    if (tid < 32 && !s_need_sort) {
        const int lane = tid;
        unsigned taken = 0u;   // bit j: element lane + 32 j already picked
        float prev = 0.0f;
        const int rounds = kp > k + 1 ? kp : k + 1;
        for (int r = 0; r < rounds && r < n_expert; ++r) {
            float bs = 0.0f;
            int bi = -1;
            for (int j = 0; j < kPad / 32; ++j) {
                const int e = lane + 32 * j;
                if (e < n_expert && !((taken >> j) & 1u) && better(s_sel[e], e, bs, bi)) { bs = s_sel[e]; bi = e; }
            }
            for (int o = 16; o > 0; o >>= 1) {
                const float so = __shfl_xor_sync(0xffffffffu, bs, o);
                const int io = __shfl_xor_sync(0xffffffffu, bi, o);
                if (better(so, io, bs, bi)) { bs = so; bi = io; }
            }
            if (bi >= 0 && (bi & 31) == lane) taken |= 1u << (bi >> 5);
            if (lane == 0) {
                if (r > 0 && r <= k && bs == prev) s_need_sort = 1;   // an exact tie among ranks 0..k: let the network decide
                if (r < kp) s_pick[r] = bi;
            }
            prev = bs;
        }
    }
    __syncthreads();

    if (s_need_sort) {   // argsort.cu k_argsort_f32_i32<DESC> over the row padded to next_power_of_2(n_expert)
        int ncols_pad = 1;
        while (ncols_pad < n_expert) ncols_pad *= 2;
        for (int col = tid; col < ncols_pad; col += kThreads) s_idx[col] = col;
        __syncthreads();
        for (int kk = 2; kk <= ncols_pad; kk *= 2) {
            for (int j = kk / 2; j > 0; j /= 2) {
                for (int col = tid; col < ncols_pad; col += kThreads) bitonic_step_desc(s_sel, s_idx, n_expert, col, kk, j);
                __syncthreads();
            }
        }
        if (tid < kp) s_pick[tid] = s_idx[tid];
        if (tid == 0 && n_fallback) atomicAdd(n_fallback, 1);
        __syncthreads();
    }

    // weights = get_rows(probs, ids) (unbiased); sum_rows: thread i < k holds w_i (reduce_row_f32: (0 + w_i) then zeros),
    // block_reduce over 512 threads (warp trees, 16 warp partials, second warp tree)
    const float wv = tid < k ? s_prob[s_pick[tid]] : 0.0f;
    float sum = 0.0f;
    {
        float sum_temp0 = 0.0f;
        sum_temp0 += wv;   // the 8 unrolled partials: only the first is non-zero for ncols = k <= 8 < 512
        sum += sum_temp0;
        for (int j = 1; j < 8; ++j) sum += 0.0f;
    }
    sum = warp_reduce_sum(sum);
    if ((tid & 31) == 0) s_red[tid >> 5] = sum;
    __syncthreads();
    sum = (tid & 31) < kThreads / 32 ? s_red[tid & 31] : 0.0f;
    sum = warp_reduce_sum(sum);
    if (tid < k) {
        float v = wv;
        if (norm) {
            const float den = 1.0f * sum + sum_eps;   // ggml_scale_bias(weights_sum, 1, 1e-20): scale * x + bias
            v = v / den;                             // ggml_div (binbcast op_div)
        }
        if (w_scale != 0.0f && w_scale != 1.0f) v = w_scale * v + 0.0f;   // ggml_scale(weights, 1.5): scale * x + bias
        ids[(size_t)row * k + tid] = s_pick[tid];
        wout[(size_t)row * k + tid] = v;
    }
    if (topn > 0 && tid < topn) {   // the top-N record: the picks in rank order with their selection score and probability
        const int e = s_pick[tid];
        tids[(size_t)row * topn + tid] = e;
        tsel[(size_t)row * topn + tid] = e >= 0 ? s_sel[e] : -INFINITY;
        tprob[(size_t)row * topn + tid] = e >= 0 ? s_prob[e] : 0.0f;
    }
}

template <bool FUSED>
__global__ void __launch_bounds__(256) combine_kernel(const float* __restrict__ down, const float* __restrict__ w,
                                                      const float* __restrict__ shexp, float* __restrict__ out, int k, int n_embd,
                                                      int n_rows) {
    const int64_t i = (int64_t)blockIdx.x * 256 + threadIdx.x;
    if (i >= (int64_t)n_embd * n_rows) return;
    const int64_t t = i / n_embd, c = i % n_embd;
    const float* d = down + t * k * n_embd + c;
    float acc;
    if (FUSED) {   // moe-weighted-reduction.cu moe_weighted_reduction_f32 (expert_scale = nullptr: scale 1.0f, exact)
        acc = __fmul_rn(d[0], w[t * k]);
        for (int e = 1; e < k; ++e) acc = __fmaf_rn(d[(int64_t)e * n_embd], w[t * k + e], acc);   // sum += (x * 1) * w
    } else {
        acc = __fmul_rn(d[0], w[t * k]);                                                          // ggml_mul(experts, weights)
        for (int e = 1; e < k; ++e) acc = __fadd_rn(acc, __fmul_rn(d[(int64_t)e * n_embd], w[t * k + e]));   // add chain
    }
    if (shexp) acc = __fadd_rn(acc, shexp[i]);                                                    // + ffn_shexp
    out[i] = acc;
}

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

}  // namespace

void ds_router(const float* logits, const float* bias, const DsRouterParams& p, int n_rows, int32_t* ids, float* w, cudaStream_t s,
               float* probs_out, int* n_fallback, const DsRouterTopN* top) {
    if (p.n_expert < 1 || p.n_expert > kPad || p.k < 1 || p.k > kMaxK || p.k > p.n_expert) throw std::runtime_error("ds_router: shape");
    if (top && (top->n < 0 || top->n > kMaxTopN || top->n > p.n_expert)) throw std::runtime_error("ds_router: top-N out of range");
    if (n_rows <= 0) return;
    const int topn = top ? top->n : 0;
    router_kernel<<<n_rows, kThreads, 0, s>>>(logits, bias, p.n_expert, p.k, p.norm && p.k > 1, p.scale, p.sum_eps, ids, w, probs_out,
                                              n_fallback, topn, top ? top->ids : nullptr, top ? top->sel : nullptr,
                                              top ? top->prob : nullptr);
    check("ds_router");
}

void ds_moe_combine(const float* down, const float* w, const float* shexp, float* out, int k, int n_embd, int n_rows, cudaStream_t s,
                    DsCombine mode) {
    if (n_rows <= 0) return;
    const unsigned g = (unsigned)(((int64_t)n_embd * n_rows + 255) / 256);
    if (mode == DsCombine::Fused) combine_kernel<true><<<g, 256, 0, s>>>(down, w, shexp, out, k, n_embd, n_rows);
    else combine_kernel<false><<<g, 256, 0, s>>>(down, w, shexp, out, k, n_embd, n_rows);
    check("ds_moe_combine");
}

}  // namespace kurhah::ds
