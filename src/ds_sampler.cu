// DeepSeek-V4.1 sampler: see ds_sampler.h. Kurhah's own code (not compiled with fast-math: the double and float arithmetic of
// the chain is the IEEE one). One block of 1024 threads per row: the greedy argmax, or the k selection rounds of the sampled
// chain (each an argmax over the logits that come strictly after the previous pick in the selection order) and the tail on
// the block's first thread.
#include "ds_sampler.h"

#include <algorithm>
#include <cmath>
#include <vector>
#include <cstdio>
#include <cstdlib>

namespace kurhah::ds {

namespace {

constexpr int kSelMax = 64;

__device__ __forceinline__ float philox_uniform(uint64_t seed, uint64_t counter) {
    uint32_t c0 = (uint32_t) counter, c1 = (uint32_t) (counter >> 32);
    uint32_t c2 = (uint32_t) seed, c3 = (uint32_t) (seed >> 32);
    for (int i = 0; i < 10; ++i) {   // Philox-4x32 round i, key (i, 0): multipliers 0x9E3779B9 and 0xBB67AE85
        const uint32_t hi0 = __umulhi(0x9E3779B9u, c0);
        const uint32_t hi1 = __umulhi(0xBB67AE85u, c2);
        const uint32_t lo0 = 0x9E3779B9u * c0;
        const uint32_t lo1 = 0xBB67AE85u * c2;
        const uint32_t n0 = hi1 ^ c1 ^ (uint32_t) i;
        const uint32_t n1 = lo1;
        const uint32_t n2 = hi0 ^ c3 ^ 0u;
        const uint32_t n3 = lo0;
        c0 = n0; c1 = n1; c2 = n2; c3 = n3;
    }
    return (float) (c0 >> 8) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ int history_count(const int* __restrict__ h, int n, int v) {
    int c = 0;
    for (int i = 0; i < n; ++i) if (h[i] == v) ++c;
    return c;
}

// llama_sampler_penalties_apply
__device__ __forceinline__ float apply_penalties(float logit, int count, const SamplerParams& p) {
    if (count <= 0) return logit;
    if (logit <= 0.0f) logit *= p.penalty_repeat;
    else               logit /= p.penalty_repeat;
    logit -= (float) count * p.penalty_freq + (count > 0 ? 1.0f : 0.0f) * p.penalty_present;
    return logit;
}

// The row's penalty window (the tail of its history) and a membership bitmap of the ids in it in shared memory.
struct Penalty {
    const int* hrow = nullptr;
    int hlen = 0;
    bool use_bits = false;
    unsigned int* bits = nullptr;
    __device__ int count(int v) const {
        if (!use_bits || !(bits[v >> 5] & (1u << (v & 31)))) return 0;
        return history_count(hrow, hlen, v);
    }
};

__device__ void penalty_setup(Penalty& pen, unsigned int* bits, const int* history, int history_len, int row, int n_vocab,
                              const SamplerParams& p) {
    pen.hrow = history ? history + (size_t) row * history_len : nullptr;
    pen.hlen = 0;
    if (pen.hrow) {
        pen.hlen = p.penalty_last_n < history_len ? p.penalty_last_n : history_len;
        if (pen.hlen < 0) pen.hlen = 0;
        pen.hrow += history_len - pen.hlen;   // the window is the TAIL
    }
    const int words = (n_vocab + 31) / 32;
    pen.bits = bits;
    pen.use_bits = pen.hrow != nullptr && pen.hlen > 0 && words > 0;
    if (pen.use_bits) {
        for (int w = threadIdx.x; w < words; w += blockDim.x) bits[w] = 0u;
        __syncthreads();
        for (int i = threadIdx.x; i < pen.hlen; i += blockDim.x)
            if (pen.hrow[i] >= 0 && pen.hrow[i] < n_vocab) atomicOr(&bits[pen.hrow[i] >> 5], 1u << (pen.hrow[i] & 31));
        __syncthreads();
    }
}

// The block's first candidate in the selection order (larger value, then lower id), left in thread 0.
__device__ __forceinline__ void block_first(float& bv, int& bi, int n_vocab, float* sv, int* si) {
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
        const int oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
    if (lane == 0) { sv[warp] = bv; si[warp] = bi; }
    __syncthreads();
    if (warp == 0) {
        const int nw = (int) ((blockDim.x + 31) >> 5);
        float wv = lane < nw ? sv[lane] : __int_as_float(0xff800000);
        int wi = lane < nw ? si[lane] : n_vocab;
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xFFFFFFFFu, wv, off);
            const int oi = __shfl_down_sync(0xFFFFFFFFu, wi, off);
            if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
        }
        bv = wv; bi = wi;
    }
}

__global__ void __launch_bounds__(1024)
greedy_kernel(const float* __restrict__ logits, int n_vocab, const int* __restrict__ history, int history_len, const SamplerParams p,
              int* __restrict__ out) {
    extern __shared__ unsigned int bits[];
    const int t = blockIdx.x;
    const float* l = logits + (size_t) t * n_vocab;
    Penalty pen;
    penalty_setup(pen, bits, history, history_len, t, n_vocab, p);
    float bv = __int_as_float(0xff800000);   // -inf
    int best = n_vocab;                      // "no candidate": loses every comparison
    for (int v = threadIdx.x; v < n_vocab; v += blockDim.x) {
        const float s = apply_penalties(l[v], pen.count(v), p);
        if (s > bv) { bv = s; best = v; }
    }
    __shared__ float sv[32];
    __shared__ int si[32];
    block_first(bv, best, n_vocab, sv, si);
    if (threadIdx.x == 0) out[t] = (best < n_vocab) ? best : 0;
}

// the tail of the sampled chain on one thread: top_p over the top_k list (double), min_p, temperature, one Philox draw
__device__ __forceinline__ void sample_tail(const int* sel_ids, const float* sel_logit, int k, const SamplerParams& p, int t, int* out) {
    // ---- the tail, one thread: top_p over the top_k list (double), min_p, temperature, one Philox draw
    const float inv_t = p.temperature > 0.0f ? 1.0f / p.temperature : 0.0f;
    int n_keep = k;
    float mx = sel_logit[0];
    for (int i = 1; i < k; ++i) mx = fmaxf(mx, sel_logit[i]);
    if (p.top_p < 1.0f) {
        double sum = 0.0;
        for (int i = 0; i < k; ++i) sum += exp((double) sel_logit[i] - (double) mx);
        double cum = 0.0;
        int cut = k;
        for (int i = 0; i < k; ++i) {
            cum += exp((double) sel_logit[i] - (double) mx) / sum;
            if (cum >= (double) p.top_p) { cut = i + 1; break; }
        }
        if (cut < p.min_keep) cut = p.min_keep < k ? p.min_keep : k;
        n_keep = cut;
    }
    if (p.min_p > 0.0f) {   // in logit space: p >= min_p * p_max  <=>  logit >= logit_max + log(min_p)
        const float thresh = sel_logit[0] + logf(p.min_p);
        for (int i = 0; i < n_keep; ++i)
            if (sel_logit[i] < thresh) { n_keep = i; break; }
    }
    float smx = sel_logit[0] * inv_t;
    for (int i = 1; i < n_keep; ++i) smx = fmaxf(smx, sel_logit[i] * inv_t);
    double sum = 0.0;
    for (int i = 0; i < n_keep; ++i) sum += exp((double) (sel_logit[i] * inv_t) - (double) smx);
    int pick = sel_ids[n_keep > 0 ? n_keep - 1 : 0];
    const float u = philox_uniform(p.seed, p.counter + (uint64_t) t);
    double cum = 0.0;
    for (int i = 0; i < n_keep; ++i) {
        cum += exp((double) (sel_logit[i] * inv_t) - (double) smx) / sum;
        if ((double) u < cum) { pick = sel_ids[i]; break; }
    }
    out[t] = pick;
}

__global__ void __launch_bounds__(1024)
sampled_kernel_ref(const float* __restrict__ logits, int n_vocab, const int* __restrict__ history, int history_len, const SamplerParams p,
               int* __restrict__ out) {
    extern __shared__ unsigned int bits[];
    const int t = blockIdx.x;
    const float* l = logits + (size_t) t * n_vocab;
    Penalty pen;
    penalty_setup(pen, bits, history, history_len, t, n_vocab, p);

    int k = (p.top_k > 0 && p.top_k < kSelMax) ? p.top_k : kSelMax;
    if (k > n_vocab) k = n_vocab;
    __shared__ int sel_ids[kSelMax];
    __shared__ float sel_logit[kSelMax];
    __shared__ float sv[32];
    __shared__ int si[32];
    float prev_v = __int_as_float(0x7f800000);   // +inf and id -1: round 0 takes every logit
    int prev_i = -1;
    for (int i = 0; i < k; ++i) {
        // round i: the first logit of the selection order strictly after round i-1's pick
        float bv = __int_as_float(0xff800000);
        int best = n_vocab;
        for (int v = threadIdx.x; v < n_vocab; v += blockDim.x) {
            const float s = apply_penalties(l[v], pen.count(v), p);
            if ((s < prev_v || (s == prev_v && v > prev_i)) && s > bv) { bv = s; best = v; }
        }
        block_first(bv, best, n_vocab, sv, si);
        if (threadIdx.x == 0) { sel_ids[i] = (best < n_vocab) ? best : 0; sel_logit[i] = bv; }   // an empty round leaves (-inf, 0)
        __syncthreads();
        prev_v = sel_logit[i];
        prev_i = sel_ids[i];
    }
    if (threadIdx.x != 0) return;
    sample_tail(sel_ids, sel_logit, k, p, t, out);
}


// ---- the fast sampled path: the same top-k list, found by kNB blocks a row instead of k passes of one block.
// Stage 1: block (t, c) applies the penalties ONCE to its chunk of the row, keeps them in shared memory and takes the chunk's k
// best in the selection order (value descending, lower id first; NaN and -inf never taken). Stage 2: one block a row takes
// the k best of the kNB * k candidates (the global top-k is among them) and runs the tail. The list, hence the token, is
// the reference kernel's (sampled_kernel_ref), bit for bit.
constexpr int kNB = 48;
constexpr int kChunkMax = 6144;   // floats of shared memory a chunk may hold (n_vocab <= kNB * kChunkMax)

__device__ __forceinline__ bool better(float v, int i, float bv, int bi) { return v > bv || (v == bv && i < bi); }

__global__ void __launch_bounds__(512)
topk_stage1(const float* __restrict__ logits, int n_vocab, const int* __restrict__ history, int history_len, const SamplerParams p, int k,
            float* __restrict__ cand_v, int* __restrict__ cand_i) {
    extern __shared__ unsigned int sm[];
    const int t = blockIdx.x, c = blockIdx.y;
    const int chunk = (n_vocab + kNB - 1) / kNB;
    const int v0 = c * chunk, v1 = min(n_vocab, v0 + chunk);
    float* val = (float*) sm;                              // chunk values
    unsigned int* bits = sm + kChunkMax;                   // penalty membership bitmap
    Penalty pen;
    penalty_setup(pen, bits, history, history_len, t, n_vocab, p);
    const float* l = logits + (size_t) t * n_vocab;
    for (int v = v0 + threadIdx.x; v < v1; v += blockDim.x) val[v - v0] = apply_penalties(l[v], pen.count(v), p);
    __syncthreads();
    __shared__ float sv[32];
    __shared__ int si[32];
    float* ov = cand_v + ((size_t) t * kNB + c) * kSelMax;
    int* oi = cand_i + ((size_t) t * kNB + c) * kSelMax;
    for (int r = 0; r < k; ++r) {
        float bv = __int_as_float(0xff800000);
        int best = n_vocab;
        for (int v = v0 + threadIdx.x; v < v1; v += blockDim.x) {
            const float s = val[v - v0];
            if (s > bv) { bv = s; best = v; }   // ascending v per thread: the lower id keeps a tie
        }
        block_first(bv, best, n_vocab, sv, si);
        if (threadIdx.x == 0) { ov[r] = bv; oi[r] = best; if (best < n_vocab) val[best - v0] = __int_as_float(0xff800000); }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(1024)
topk_stage2(int n_vocab, const SamplerParams p, int k, float* __restrict__ cand_v, int* __restrict__ cand_i, int* __restrict__ out) {
    const int t = blockIdx.x;
    float* cv = cand_v + (size_t) t * kNB * kSelMax;
    int* ci = cand_i + (size_t) t * kNB * kSelMax;
    __shared__ int sel_ids[kSelMax];
    __shared__ float sel_logit[kSelMax];
    __shared__ float sv[32];
    __shared__ int si[32];
    for (int r = 0; r < k; ++r) {
        float bv = __int_as_float(0xff800000);
        int best = n_vocab;
        for (int q = threadIdx.x; q < kNB * k; q += blockDim.x) {
            const int cb = q / k, ri = q % k;
            const float s = cv[cb * kSelMax + ri];
            const int id = ci[cb * kSelMax + ri];
            if (id < n_vocab && s > __int_as_float(0xff800000) && (s > bv || (s == bv && id < best))) { bv = s; best = id; }
        }
        block_first(bv, best, n_vocab, sv, si);
        if (threadIdx.x == 0) { sel_ids[r] = (best < n_vocab) ? best : 0; sel_logit[r] = bv; }
        __syncthreads();
        if (sel_logit[r] > __int_as_float(0xff800000))   // taken: the id is unique among the candidates (disjoint chunks)
            for (int q = threadIdx.x; q < kNB * k; q += blockDim.x)
                if (ci[(q / k) * kSelMax + q % k] == sel_ids[r]) ci[(q / k) * kSelMax + q % k] = n_vocab;
        __syncthreads();
    }
    if (threadIdx.x == 0) sample_tail(sel_ids, sel_logit, k, p, t, out);
}

}  // namespace

namespace {
bool g_force_ref = false;
bool use_fast(int n_vocab) {
    static const bool ref = [] { const char* e = std::getenv("KURHAH_SAMPLER_REF"); return e && std::atoi(e) != 0; }();
    return !ref && !g_force_ref && n_vocab <= kNB * kChunkMax && n_vocab >= 64;
}
float* g_cv = nullptr;
int* g_ci = nullptr;
int g_cap = 0;
bool scratch_ready(int n_tokens) { return n_tokens <= g_cap; }
void scratch(int n_tokens, float** cv, int** ci) {   // candidate lists, grown on demand (never freed: process lifetime)
    if (n_tokens > g_cap) {
        if (g_cv) { cudaFree(g_cv); cudaFree(g_ci); }
        g_cap = n_tokens < 8 ? 8 : n_tokens;
        cudaMalloc(&g_cv, (size_t) g_cap * kNB * kSelMax * 4);
        cudaMalloc(&g_ci, (size_t) g_cap * kNB * kSelMax * 4);
    }
    *cv = g_cv; *ci = g_ci;
}
}  // namespace

void sampler_force_reference(bool on) { g_force_ref = on; }

void sample_tokens(const float* logits, int n_tokens, int n_vocab, const int* history, int history_len, const SamplerParams& p,
                   int* out, cudaStream_t stream) {
    if (n_tokens <= 0 || n_vocab <= 0) return;
    if (p.penalty_last_n > 0 && (history == nullptr || history_len <= 0)) {
        std::fprintf(stderr, "ds sample_tokens: penalty_last_n %d needs a history (got %p, len %d)\n", p.penalty_last_n,
                     (const void*) history, history_len);
        std::exit(1);
    }
    const unsigned shmem = (history != nullptr && history_len > 0 && p.penalty_last_n > 0) ? (unsigned) ((n_vocab + 31) / 32) * sizeof(unsigned) : 0;
    if (p.greedy || p.temperature <= 0.0f)
        greedy_kernel<<<(unsigned) n_tokens, 1024, shmem, stream>>>(logits, n_vocab, history, history_len, p, out);
    else if (!use_fast(n_vocab)) {
        sampled_kernel_ref<<<(unsigned) n_tokens, 1024, shmem, stream>>>(logits, n_vocab, history, history_len, p, out);
    } else {
        int k = (p.top_k > 0 && p.top_k < kSelMax) ? p.top_k : kSelMax;
        if (k > n_vocab) k = n_vocab;
        float* cv = nullptr;
        int* ci = nullptr;
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        cudaStreamIsCapturing(stream, &cap);
        if (cap != cudaStreamCaptureStatusNone && !scratch_ready(n_tokens)) {   // no allocation inside a capture
            sampled_kernel_ref<<<(unsigned) n_tokens, 1024, shmem, stream>>>(logits, n_vocab, history, history_len, p, out);
            return;
        }
        scratch(n_tokens, &cv, &ci);
        static uint32_t attr_mask = 0;
        int cur_dev = 0; cudaGetDevice(&cur_dev);
        if (!(attr_mask & (1u << (cur_dev & 31)))) { cudaFuncSetAttribute(topk_stage1, cudaFuncAttributeMaxDynamicSharedMemorySize, 98304); attr_mask |= (1u << (cur_dev & 31)); }
        const size_t sh1 = (size_t) kChunkMax * 4 + (size_t) ((n_vocab + 31) / 32) * 4;
        topk_stage1<<<dim3((unsigned) n_tokens, kNB), 512, sh1, stream>>>(logits, n_vocab, (history && history_len > 0 && p.penalty_last_n > 0) ? history : nullptr, history_len, p, k, cv, ci);
        topk_stage2<<<(unsigned) n_tokens, 1024, 0, stream>>>(n_vocab, p, k, cv, ci, out);
        static const bool verify = std::getenv("KURHAH_SAMPLER_VERIFY") != nullptr;
        if (verify) {   // debugging: the reference kernel beside it; prints a mismatch with the row's best logits
            int* ro = nullptr;
            cudaMalloc(&ro, (size_t) n_tokens * 4);
            sampled_kernel_ref<<<(unsigned) n_tokens, 1024, shmem, stream>>>(logits, n_vocab, history, history_len, p, ro);
            std::vector<int> a((size_t) n_tokens), b((size_t) n_tokens);
            cudaStreamSynchronize(stream);
            cudaMemcpy(a.data(), out, (size_t) n_tokens * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(b.data(), ro, (size_t) n_tokens * 4, cudaMemcpyDeviceToHost);
            for (int t = 0; t < n_tokens; ++t) if (a[(size_t) t] != b[(size_t) t]) {
                std::vector<float> row((size_t) n_vocab);
                cudaMemcpy(row.data(), logits + (size_t) t * n_vocab, (size_t) n_vocab * 4, cudaMemcpyDeviceToHost);
                std::vector<int> ix((size_t) n_vocab);
                for (int q = 0; q < n_vocab; ++q) ix[(size_t) q] = q;
                std::partial_sort(ix.begin(), ix.begin() + 24, ix.end(), [&](int x, int y) { return row[(size_t) x] > row[(size_t) y] || (row[(size_t) x] == row[(size_t) y] && x < y); });
                std::fprintf(stderr, "SAMPLER MISMATCH n=%d row %d counter %llu: fast %d ref %d; raw top:", n_tokens, t, (unsigned long long) p.counter, a[(size_t) t], b[(size_t) t]);
                for (int q = 0; q < 24; ++q) std::fprintf(stderr, " %d:%.4f", ix[(size_t) q], row[(size_t) ix[(size_t) q]]);
                std::fprintf(stderr, "\n");
            }
            cudaFree(ro);
        }
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "ds sample_tokens launch: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace kurhah::ds
