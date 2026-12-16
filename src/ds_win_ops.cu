// BATCH INVARIANCE (architecture rule, docs/INVARIANCE-BATCH.fr.md): a kernel that processes T rows (T = 1..8, the speculative
// window) must give, for every row, exactly the bits it gives on that row alone (T = 1). The per-row reduction order is fixed and
// independent of T: no split-K whose slice count or order depends on T, no float atomics, no block / warp count or tile chosen from
// T that changes a row's reduction tree, no cuBLAS/CUTLASS algorithm selection, no fused/unfused switch between T = 1 and T > 1.
// T may only change how many independent accumulators run side by side. Exempt: prefill fast paths and Turbo-only code (marked
// "NOT exact"). Any change to this file: run tools/gpu_run.sh build/kurhah-batch-invariance-check (every kernel x type x T = 1..8).
// DeepSeek-V4.1 window glue kernels (ds_win_ops.h). Kurhah's own code.
//  - ds_swiglu_clamp: the elementwise form of glm_experts.cu glm_swiglu_q8_1_kernel<Llama> (llama.cpp CUDA silu in a
//    fast-math build), without the q8_1 packing.
//  - ds_combine_cpu: kernels.cu combine_cpu_kernel<K> instantiated for K = 6 (the fused moe_weighted_reduction_f32 order:
//    the first product rounded, one fmaf per further expert in index order, then + shared).
#include "ds_win_ops.h"
#include "wait_bound.cuh"

#include <cuda_fp16.h>

#include <stdexcept>
#include <string>

namespace kurhah::ds {

namespace {

inline unsigned blocks(int64_t n, int bs) { return (unsigned)((n + bs - 1) / bs); }
void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

__global__ void group_split_kernel(const float* __restrict__ src, float* __restrict__ dst, int G, int T, int L) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;   // index in dst [G][T][L]
    if (i >= (int64_t)G * T * L) return;
    const int l = (int)(i % L);
    const int t = (int)((i / L) % T);
    const int g = (int)(i / ((int64_t)L * T));
    dst[i] = src[((int64_t)t * G + g) * L + l];
}

__global__ void group_merge_kernel(const float* __restrict__ src, float* __restrict__ dst, int G, int T, int R) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;   // index in dst [T][G][R]
    if (i >= (int64_t)G * T * R) return;
    const int r = (int)(i % R);
    const int g = (int)((i / R) % G);
    const int t = (int)(i / ((int64_t)R * G));
    dst[i] = src[((int64_t)g * T + t) * R + r];
}

__global__ void swiglu_kernel(const float* __restrict__ gate, const float* __restrict__ up, float* out, int64_t total, float limit) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    float g = gate[i], u = up[i];
    g = limit < g ? limit : g;                           // std::min(gate, limit)
    u = u < -limit ? -limit : (limit < u ? limit : u);   // std::clamp(up, -limit, limit)
    const float e = __expf(-g);
    const float s = __fdividef(g, 1.0f + e);
    out[i] = __fmul_rn(s, u);
}

template <int K>
__global__ void combine_cpu_kernel(const volatile uint32_t* flag, uint32_t value, const int32_t* __restrict__ cpu_list,
                                   const float4* rows4, const float4* __restrict__ parts4, const float* __restrict__ weights,
                                   const float4* __restrict__ shared4, float4* __restrict__ output4, int64_t n4,
                                   const int32_t* __restrict__ nc_dev, const uint32_t* __restrict__ skip_mask) {
    __shared__ unsigned char from_cpu[8];
    const int64_t tk = blockIdx.y;
    // the count from device memory when the plan left a copy there (no read of mapped memory across a busy link when 0)
    const int nc = nc_dev ? (*nc_dev > 0 ? cpu_list[0] : 0) : cpu_list[0];
    if (threadIdx.x < 8) from_cpu[threadIdx.x] = 0;
    __syncthreads();
    if (threadIdx.x == 0 && nc > 0) {
        for (int i = 0; i < nc; ++i) {
            const int ent = cpu_list[1 + i];
            if (ent / K == tk) from_cpu[ent % K] = 1;
        }
        bounded_wait(flag, value, 2u, false);
        __threadfence_system();
    }
    __syncthreads();
    const int64_t c4 = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c4 >= n4) return;
    // miss skip: an entry whose bit is set contributes a zero part (its expert was not fetched, or not wanted in this row)
    const uint32_t skip = skip_mask ? skip_mask[tk] : 0u;
    auto part = [&](int e) {
        const int64_t at = (tk * K + e) * n4 + c4;
        if (skip >> e & 1u) return make_float4(0.f, 0.f, 0.f, 0.f);
        return from_cpu[e] ? __ldcv(rows4 + at) : parts4[at];
    };
    weights += tk * K;
    const float w0 = __ldg(weights + 0);
    const float4 p0 = part(0);
    float4 sum = make_float4(__fmul_rn(p0.x, w0), __fmul_rn(p0.y, w0), __fmul_rn(p0.z, w0), __fmul_rn(p0.w, w0));
#pragma unroll
    for (int expert = 1; expert < K; ++expert) {
        const float w = __ldg(weights + expert);
        const float4 p = part(expert);
        sum.x = fmaf(p.x, w, sum.x);
        sum.y = fmaf(p.y, w, sum.y);
        sum.z = fmaf(p.z, w, sum.z);
        sum.w = fmaf(p.w, w, sum.w);
    }
    const float4 sh = shared4[tk * n4 + c4];
    sum.x = __fadd_rn(sum.x, sh.x);
    sum.y = __fadd_rn(sum.y, sh.y);
    sum.z = __fadd_rn(sum.z, sh.z);
    sum.w = __fadd_rn(sum.w, sh.w);
    output4[tk * n4 + c4] = sum;
}

__global__ void gather_rows_kernel(const float* __restrict__ src, const int32_t* __restrict__ idx, float* __restrict__ dst, int n_rows,
                                   int width) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t)n_rows * width) return;
    const int r = (int)(i / width), c = (int)(i % width);
    dst[i] = src[(int64_t)idx[r] * width + c];
}

__global__ void iota_kernel(int32_t* dst, int n, int32_t first) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = first + i;
}

}  // namespace

void ds_group_split(const float* src, float* dst, int G, int T, int L, cudaStream_t s) {
    const int64_t n = (int64_t)G * T * L;
    group_split_kernel<<<blocks(n, 256), 256, 0, s>>>(src, dst, G, T, L);
    check("ds_group_split");
}

void ds_group_merge(const float* src, float* dst, int G, int T, int R, cudaStream_t s) {
    const int64_t n = (int64_t)G * T * R;
    group_merge_kernel<<<blocks(n, 256), 256, 0, s>>>(src, dst, G, T, R);
    check("ds_group_merge");
}

void ds_swiglu_clamp(const float* gate, const float* up, float* out, int n, int rows, float limit, cudaStream_t s) {
    const int64_t total = (int64_t)n * rows;
    if (total <= 0) return;
    swiglu_kernel<<<blocks(total, 256), 256, 0, s>>>(gate, up, out, total, limit);
    check("ds_swiglu_clamp");
}

void ds_combine_cpu(const uint32_t* flag, uint32_t value, const int32_t* cpu_list, const float* rows, const float* parts,
                    const float* weights, const float* shared, float* output, int64_t n_embd, int n_tok, cudaStream_t s,
                    const int32_t* nc_dev, const uint32_t* skip_mask) {
    if (n_embd % 4 || ((uintptr_t)rows | (uintptr_t)parts | (uintptr_t)shared | (uintptr_t)output) & 15u)
        throw std::runtime_error("ds_combine_cpu: rows must be 16-byte aligned float4 rows");
    const int64_t n4 = n_embd / 4;
    const dim3 grid((unsigned)((n4 + 127) / 128), (unsigned)n_tok);
    combine_cpu_kernel<6><<<grid, 128, 0, s>>>(flag, value, cpu_list, (const float4*)rows, (const float4*)parts, weights,
                                              (const float4*)shared, (float4*)output, n4, nc_dev, skip_mask);
    check("ds_combine_cpu");
}

namespace {
// out[t*k+e] = w[t*k+e] * (sum of the row's k weights / sum of the weights not skipped): the remaining routed weights
// renormalized to the row's total. A row with nothing kept keeps its weights (its combine is the shared expert alone).
__global__ void renorm_skipped_kernel(const float* __restrict__ w, const uint32_t* __restrict__ skip, int n_rows, int k,
                                      float* __restrict__ out) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n_rows) return;
    float all = 0.f, kept = 0.f;
    for (int e = 0; e < k; ++e) {
        const float v = w[t * k + e];
        all += v;
        if (!(skip[t] >> e & 1u)) kept += v;
    }
    const float scale = kept > 0.f ? all / kept : 1.f;
    for (int e = 0; e < k; ++e) out[t * k + e] = (skip[t] >> e & 1u) ? 0.f : w[t * k + e] * scale;
}
}  // namespace

void ds_renorm_skipped(const float* w, const uint32_t* skip, int n_rows, int k, float* out, cudaStream_t s) {
    renorm_skipped_kernel<<<(n_rows + 63) / 64, 64, 0, s>>>(w, skip, n_rows, k, out);
    check("ds_renorm_skipped");
}

// ---- resident substitution (opt-in, NOT exact). One block per row. The router's selection scores of the row's NE experts
// (sel = sqrt(softplus(logit)) + bias, the router's formula), the top 12 by a block-wide argmax (ties: lowest index). Replay rule
// (tools/expert_map/replay/rules.py): a routed slot 4..6 (0-based 3..5) whose expert is in the arena (missing) takes the
// highest-sel resident candidate among the router's ranks 7..12 with sel >= sel_6 - delta; each candidate once per row.
// The substitute takes fw x the missing entry's weight (fw 1: transfer, 0.5: half, 0: a zero-weight control of the same
// slot). renorm: the six weights are recomputed as the router does, 1.5 x p / sum(p) over the new six.
// delta: *delta_ptr (per layer, device); a huge negative value disables the rule for a layer (no candidate qualifies).
__device__ __forceinline__ bool subst_resident(int32_t e, const int32_t* res, const unsigned long long* slot_off, const uint8_t* cb,
                                               const uint8_t* lo, const uint8_t* hi) {
    const uint8_t* p = cb + (size_t) slot_off[res[e]];
    return !(p >= lo && p < hi);
}

__global__ void subst_kernel(const float* __restrict__ logits, const float* __restrict__ bias, int NE, int K,
                             int32_t* __restrict__ ids, float* __restrict__ w, const int32_t* __restrict__ res,
                             const unsigned long long* __restrict__ slot_off, const uint8_t* cb, const uint8_t* lo,
                             const uint8_t* hi, const float* __restrict__ delta_ptr, float fw, int renorm) {
    __shared__ float s_sel[512], s_prob[512], s_red_v[16];
    __shared__ int s_red_i[16];
    __shared__ int32_t top[12];
    __shared__ float top_sel[12];
    const int t = blockIdx.x, tid = threadIdx.x;
    const int lane = tid & 31, wp = tid >> 5;
    for (int e = tid; e < NE; e += blockDim.x) {
        const float x = logits[(size_t) t * NE + e];
        const float sp = x > 20.f ? x : log1pf(expf(x));
        const float pr = sqrtf(sp);
        s_prob[e] = pr;
        s_sel[e] = pr + bias[e];
    }
    for (int e = NE + tid; e < 512; e += blockDim.x) { s_sel[e] = -3.0e38f; s_prob[e] = 0.f; }
    __syncthreads();
    for (int pass = 0; pass < 12; ++pass) {
        float bv = -3.0e38f;
        int bi = 0x7fffffff;
        for (int e = tid; e < 512; e += blockDim.x) {
            const float v = s_sel[e];
            if (v > bv || (v == bv && e < bi)) { bv = v; bi = e; }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bv, off);
            const int oi = __shfl_down_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { s_red_v[wp] = bv; s_red_i[wp] = bi; }
        __syncthreads();
        if (tid == 0) {
            float v = s_red_v[0];
            int i = s_red_i[0];
            for (int q = 1; q < (int) (blockDim.x >> 5); ++q)
                if (s_red_v[q] > v || (s_red_v[q] == v && s_red_i[q] < i)) { v = s_red_v[q]; i = s_red_i[q]; }
            top[pass] = i;
            top_sel[pass] = v;
            s_sel[i] = -3.0e38f;
        }
        __syncthreads();
    }
    if (tid == 0 && K == 6) {
        const float delta = *delta_ptr;
        const float thr = top_sel[5] - delta;
        int32_t cur[6];
        float wv[6], wn[6];
        for (int s = 0; s < 6; ++s) { cur[s] = ids[t * 6 + s]; wv[s] = w[t * 6 + s]; wn[s] = wv[s]; }
        bool used[12] = {false, false, false, false, false, false, false, false, false, false, false, false};
        bool changed = false;
        for (int s = 3; s < 6; ++s) {
            if (subst_resident(cur[s], res, slot_off, cb, lo, hi)) continue;   // not missing
            int best = -1;
            for (int j = 6; j < 12; ++j) {
                if (used[j] || top_sel[j] < thr || !subst_resident(top[j], res, slot_off, cb, lo, hi)) continue;
                best = j;   // the list is in descending order: the first qualifying candidate is the best one
                break;
            }
            if (best < 0) continue;
            used[best] = true;
            cur[s] = top[best];
            wn[s] = fw * wv[s];
            changed = true;
        }
        if (changed) {
            if (renorm) {
                float tot = 0.f;
                for (int s = 0; s < 6; ++s) tot += s_prob[cur[s]];
                for (int s = 0; s < 6; ++s) wn[s] = 1.5f * s_prob[cur[s]] / tot;
            }
            for (int s = 0; s < 6; ++s) { ids[t * 6 + s] = cur[s]; w[t * 6 + s] = wn[s]; }
        }
    }
}

void ds_subst(const float* logits, const float* bias, int NE, int T, int32_t* ids, float* w, const int32_t* res,
              const unsigned long long* slot_off, const uint8_t* cache_base, const uint8_t* lo, const uint8_t* hi,
              const float* delta, float fw, bool renorm, cudaStream_t s) {
    if (NE > 512) throw std::runtime_error("ds_subst: more than 512 experts");
    subst_kernel<<<T, 512, 0, s>>>(logits, bias, NE, 6, ids, w, res, slot_off, cache_base, lo, hi, delta, fw, renorm ? 1 : 0);
    check("ds_subst");
}

namespace {
// The CPU lane's doorbell (Kurhah's protocol): the layer's routing (ids, weights) and input go to the host's mapped memory, a
// system-scope fence orders those stores before the sequence word, and the host spins on the word. The word is written
// last, by one thread, with a volatile store (a plain store to mapped pinned memory may stay in the GPU's L2). Here the number
// is the constant `value` (the layer + 1: no read of the mapped word), and with nc_dev the payload is only copied when the
// plan left the layer's experts to the CPU (*nc_dev > 0: the host reads it only then).
__global__ void ds_doorbell_kernel(const float* __restrict__ x, const int32_t* __restrict__ ids, const float* __restrict__ w,
                                   int n, int k, float* x_out, int32_t* ids_out, float* w_out, uint32_t* seq, uint32_t value,
                                   const int32_t* __restrict__ nc_dev) {
    if (!nc_dev || *nc_dev > 0) {
        for (int i = threadIdx.x; i < n; i += blockDim.x) x_out[i] = x[i];
        if ((int)threadIdx.x < k) {
            ids_out[threadIdx.x] = ids[threadIdx.x];
            if (w_out != nullptr) w_out[threadIdx.x] = w[threadIdx.x];
        }
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) *(volatile uint32_t*)seq = value;
}
}  // namespace

void ds_doorbell(const float* x, const int32_t* ids, const float* w, int64_t n, int64_t k, float* x_out, int32_t* ids_out,
                 float* w_out, uint32_t* seq, uint32_t value, const int32_t* nc_dev, cudaStream_t s) {
    ds_doorbell_kernel<<<1, 1024, 0, s>>>(x, ids, w, (int)n, (int)k, x_out, ids_out, w_out, seq, value, nc_dev);
    check("ds_doorbell");
}

namespace {
// The same handshake with a counting word: *seq = *seq + 1 after the payload (k <= 1024 threads of the one block)
__global__ void ds_doorbell_publish_kernel(const float* __restrict__ x, const int32_t* __restrict__ ids, const float* __restrict__ w, int n,
                                           int k, float* x_out, int32_t* ids_out, float* w_out, uint32_t* seq) {
    for (int i = threadIdx.x; i < n; i += blockDim.x) x_out[i] = x[i];
    if ((int)threadIdx.x < k) {
        ids_out[threadIdx.x] = ids[threadIdx.x];
        if (w_out != nullptr) w_out[threadIdx.x] = w[threadIdx.x];
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) *(volatile uint32_t*)seq = *(volatile uint32_t*)seq + 1u;
}

__global__ void ds_copy_i32_from_mapped_kernel(int32_t* __restrict__ dst, const volatile int32_t* src, int n) {
    for (int i = threadIdx.x; i < n; i += blockDim.x) dst[i] = src[i];
}

__device__ __forceinline__ float q8_1_finite(const float v) { return fabsf(v) > 65504.0f ? copysignf(65504.0f, v) : v; }

// ggml quantize.cu quantize_q8_1 (MIT, The ggml authors): one thread a value, one warp a block of 32
__global__ void quantize_q8_1_rows_kernel(const float* __restrict__ x, void* __restrict__ yv, long long n) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;   // n is a multiple of 32: only whole warps return
    const float xi = x[i];
    float amax = fabsf(xi), sum = xi;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        sum += __shfl_xor_sync(0xffffffffu, sum, o);
    }
    const float d = q8_1_finite(amax / 127.0f);
    int8_t q = 0;
    if (amax != 0.0f) {
        const float r = roundf(xi / d);
        q = (int8_t)(r > 127.0f ? 127.0f : r < -127.0f ? -127.0f : r);
    }
    uint8_t* blk = (uint8_t*)yv + (i / 32) * 36;   // {half2 ds; int8 qs[32]}
    ((int8_t*)(blk + 4))[i % 32] = q;
    if (i % 32 == 0) *(__half2*)blk = make_half2(__float2half(q8_1_finite(d)), __float2half(q8_1_finite(sum)));
}
}  // namespace

void ds_doorbell_publish(const float* x, const int32_t* ids, const float* w, int64_t n, int64_t k, float* x_out, int32_t* ids_out,
                         float* w_out, uint32_t* seq, cudaStream_t s) {
    if (k > 1024) throw std::runtime_error("ds_doorbell_publish: k too large");
    ds_doorbell_publish_kernel<<<1, 1024, 0, s>>>(x, ids, w, (int)n, (int)k, x_out, ids_out, w_out, seq);
    check("ds_doorbell_publish");
}

void ds_copy_i32_from_mapped(int32_t* dst, const int32_t* src, int64_t n, cudaStream_t s) {
    if (n <= 0) return;
    ds_copy_i32_from_mapped_kernel<<<1, 128, 0, s>>>(dst, (const volatile int32_t*)src, (int)n);
    check("ds_copy_i32_from_mapped");
}

namespace {
// The L2 norm of one row of n_embd floats by a fixed tree over a block of 256 threads (every thread returns the same value).
__device__ float block_row_norm(const float* __restrict__ row, int64_t n_embd, float* s) {
    float acc = 0.0f;
    for (int64_t j = threadIdx.x; j < n_embd; j += blockDim.x) acc = fmaf(row[j], row[j], acc);
    s[threadIdx.x] = acc;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if (threadIdx.x < off) s[threadIdx.x] += s[threadIdx.x + off];
        __syncthreads();
    }
    return sqrtf(s[0]);
}

// one block per routed entry: the class and the weight to the mapped outputs; the GPU's entries (class & 3 != 1) also the
// norm of their output row (the block's threads all take the same branch)
__global__ void ds_trace_entries_kernel(const uint8_t* __restrict__ tcls, const float* __restrict__ w, const float* __restrict__ parts,
                                        int64_t n_embd, uint8_t* __restrict__ out_cls, float* __restrict__ out_w,
                                        float* __restrict__ out_norm) {
    __shared__ float s[256];
    const int i = blockIdx.x;
    const int tc = tcls[i];
    if (threadIdx.x == 0) {
        out_cls[i] = (uint8_t)tc;
        out_w[i] = w[i];
    }
    if ((tc & 3) == 1) return;   // the CPU lane: the host writes this entry's norm
    const float v = block_row_norm(parts + (int64_t)i * n_embd, n_embd, s);
    if (threadIdx.x == 0) out_norm[i] = v;
}

// one block per row of rows[r * n_embd ..]: its norm to out[r]
__global__ void ds_row_norms_kernel(const float* __restrict__ rows, int64_t n_embd, float* __restrict__ out) {
    __shared__ float s[256];
    const float v = block_row_norm(rows + (int64_t)blockIdx.x * n_embd, n_embd, s);
    if (threadIdx.x == 0) out[blockIdx.x] = v;
}
}  // namespace

void ds_trace_entries(const uint8_t* tcls, const float* w, const float* parts, int64_t n_embd, int n_entries, uint8_t* out_cls,
                      float* out_w, float* out_norm, cudaStream_t s) {
    if (n_entries <= 0) return;
    ds_trace_entries_kernel<<<n_entries, 256, 0, s>>>(tcls, w, parts, n_embd, out_cls, out_w, out_norm);
    check("ds_trace_entries");
}

void ds_row_norms(const float* rows, int64_t n_embd, int n_rows, float* out, cudaStream_t s) {
    if (n_rows <= 0) return;
    ds_row_norms_kernel<<<n_rows, 256, 0, s>>>(rows, n_embd, out);
    check("ds_row_norms");
}

void ds_quantize_q8_1_rows(const float* x, int64_t n_rows, int64_t n_cols, void* y, cudaStream_t s) {
    const long long n = (long long)n_rows * n_cols;
    if (n <= 0) return;
    quantize_q8_1_rows_kernel<<<(unsigned)((n + 255) / 256), 256, 0, s>>>(x, y, n);
    check("ds_quantize_q8_1_rows");
}

void ds_gather_rows(const float* src, const int32_t* idx, float* dst, int n_rows, int width, cudaStream_t s) {
    const int64_t n = (int64_t)n_rows * width;
    if (n <= 0) return;
    gather_rows_kernel<<<blocks(n, 256), 256, 0, s>>>(src, idx, dst, n_rows, width);
    check("ds_gather_rows");
}

void ds_iota(int32_t* dst, int n, int32_t first, cudaStream_t s) {
    if (n <= 0) return;
    iota_kernel<<<blocks(n, 256), 256, 0, s>>>(dst, n, first);
    check("ds_iota");
}

void wait_init(uint32_t* err, unsigned long long limit_ns) {
    WaitCtx c{err, limit_ns};
    cudaMemcpyToSymbol(g_wait, &c, sizeof c);
}

}  // namespace kurhah::ds
