// Kurhah: the DSpark drafter (ds_dspark.h). Plain fp32 kernels of Kurhah's own; the dense projections reuse the window's
// Q8_0 MMVQ (ds_nat.h), the target head's Q6_K MMVQ (ds_mmvq.h), the mHC / router / combine / norm pieces (ds_hc.h,
// ds_router.h, ds_ops.h). The MXFP4 decode below uses ggml's value table and E8M0 half-scale (ggml-common.h kvalues_fp4,
// ggml-impl.h ggml_e8m0_to_fp32_half; llama.cpp PR #30817 tree, MIT, Copyright (c) 2023-2026 The ggml authors,
// third_party/GGML-LICENSE): value = kvalues_fp4[nibble] * 2^(e - 128), low nibbles -> elements 0..15, high -> 16..31.
#include "ds_dspark.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <stdexcept>
#include <thread>
#include <variant>


#include "glm_experts.h"
#include "ds_attn.h"
#include "ds_hc.h"
#include "ds_model.h"
#include "ds_mmvq.h"
#include "ds_mmvq_mc.h"
#include "ds_nat.h"
#include "ds_ops.h"
#include "ds_router.h"
#include "ds_win_ops.h"

namespace kurhah {

namespace {

[[noreturn]] void fail(const std::string& m) { throw std::runtime_error("ds dspark: " + m); }
void ok(cudaError_t e, const std::string& what) {
    if (e != cudaSuccess) fail(what + ": " + cudaGetErrorString(e));
}
void check(const char* what) { ok(cudaGetLastError(), what); }
uint64_t align256(uint64_t b) { return (b + 255) & ~uint64_t(255); }
constexpr int MT = 8;   // rows of any call

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__global__ void hc_mean_strided_kernel(const float* R, float* out, int n, int rows, int64_t stride) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t) n * rows) return;
    const int64_t t = i / n, j = i % n;
    const float* r = R + t * 4 * n + j;
    out[t * stride + j] = (((r[0] + r[n]) + r[2 * n]) + r[3 * n]) * 0.25f;
}

// NORM-pair rope of the last n_rot dims of n_vec vectors of vec_len per row; row t at position pos0 + t; inverse: angle negated
__global__ void rope_kernel(float* x, int n_vec, int vec_len, int n_rot, float theta_scale, int64_t pos0, int pos_step, bool inverse) {
    const int t = blockIdx.y, v = blockIdx.x, i = threadIdx.x;   // i: pair
    if (i >= n_rot / 2) return;
    float* p = x + ((int64_t) t * n_vec + v) * vec_len + (vec_len - n_rot) + 2 * i;
    const float pos = (float) (pos0 + (int64_t) t * pos_step);
    float th = pos * powf(theta_scale, (float) i);
    if (inverse) th = -th;
    float s, c;
    sincosf(th, &s, &c);
    const float x0 = p[0], x1 = p[1];
    p[0] = x0 * c - x1 * s;
    p[1] = x0 * s + x1 * c;
}

// ring[l][(pos0 + t) % W] = k[t]
__global__ void ring_write_kernel(const float* k, float* ring, int D, int W, int64_t pos0) {
    const int t = blockIdx.x;
    float* dst = ring + ((pos0 + t) % W) * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) dst[d] = k[(int64_t) t * D + d];
}

// one block per (head, row): keys = ring positions [lo, hi) of this layer + the T block keys; softmax with the sink;
// o = sum p k (V = K), de-roped at the row's position p + t. D = 512, 128 threads.
template <int D>
__global__ void draft_attn_kernel(const float* q, const float* kb, const float* ring, int W, int64_t lo, int64_t hi, int T,
                                  const float* sinks, int H, float scale, float theta_scale, int n_rot, int64_t pos, float* out) {
    const int h = blockIdx.x, t = blockIdx.y, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    __shared__ float qs[D];
    __shared__ float sc[160];
    __shared__ float os[D];
    __shared__ float red[2];
    const float* qr = q + ((int64_t) t * H + h) * D;
    for (int d = tid; d < D; d += blockDim.x) qs[d] = qr[d];
    __syncthreads();
    const int nr = (int) (hi - lo), nk = nr + T;
    for (int k = warp; k < nk; k += blockDim.x / 32) {
        const float* kp = k < nr ? ring + ((lo + k) % W) * D : kb + (int64_t) (k - nr) * D;
        float s = 0.f;
        for (int d = lane; d < D; d += 32) s += qs[d] * kp[d];
        s = warp_sum(s);
        if (lane == 0) sc[k] = s * scale;
    }
    __syncthreads();
    if (tid == 0) {
        float mx = sinks[h];
        for (int k = 0; k < nk; ++k) mx = fmaxf(mx, sc[k]);
        float sum = expf(sinks[h] - mx);
        for (int k = 0; k < nk; ++k) { sc[k] = expf(sc[k] - mx); sum += sc[k]; }
        red[0] = 1.f / sum;
    }
    __syncthreads();
    const float inv = red[0];
    for (int d = tid; d < D; d += blockDim.x) {
        float acc = 0.f;
        for (int k = 0; k < nk; ++k) {
            const float* kp = k < nr ? ring + ((lo + k) % W) * D : kb + (int64_t) (k - nr) * D;
            acc += sc[k] * kp[d];
        }
        os[d] = acc * inv;
    }
    __syncthreads();
    float* o = out + ((int64_t) t * H + h) * D;
    const int off = D - n_rot;
    for (int d = tid; d < D; d += blockDim.x) {
        if (d < off) { o[d] = os[d]; continue; }
        const int i = (d - off) >> 1;
        const float th = -((float) (pos + t) * powf(theta_scale, (float) i));
        float s, c;
        sincosf(th, &s, &c);
        const float x0 = os[off + 2 * i], x1 = os[off + 2 * i + 1];
        o[d] = ((d - off) & 1) ? x0 * s + x1 * c : x0 * c - x1 * s;
    }
}

__device__ __forceinline__ float e8m0_half(uint8_t x) {
    const uint32_t bits = x < 2 ? (0x00200000u << x) : ((uint32_t) (x - 1) << 23);
    return __uint_as_float(bits);
}
__constant__ int8_t kv_fp4[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

// y[e][r] = sum_i W_e[r][i] x[e / x_div][i], W_e MXFP4 rows of n_in (17-byte blocks of 32). One warp per output row.
__global__ void mxfp4_gemv_kernel(const uint8_t* const* ptrs, int which, const float* x, int x_div, float* y, int n_in, int n_out) {
    const int e = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x * (blockDim.x >> 5) + warp;
    if (r >= n_out) return;
    const int nb = n_in / 32;
    const uint8_t* w = ptrs[e * 3 + which] + (int64_t) r * nb * 17;
    const float* xe = x + (int64_t) (e / x_div) * n_in;
    float s = 0.f;
    for (int b = lane; b < nb; b += 32) {
        const uint8_t* blk = w + b * 17;
        const float d = e8m0_half(blk[0]);
        const float* xb = xe + b * 32;
        float acc = 0.f;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const uint8_t q = blk[1 + j];
            acc += (float) kv_fp4[q & 15] * xb[j] + (float) kv_fp4[q >> 4] * xb[j + 16];
        }
        s += acc * d;
    }
    s = warp_sum(s);
    if (lane == 0) y[(int64_t) e * n_out + r] = s;
}

// The fast form: one block per (entry, 32-row chunk), x of the entry staged in shared memory, each warp's weight row staged with
// 32-bit coalesced loads (rows are 4-byte aligned: 2720 / 1224 bytes), then lane l takes element l of every 32-block (conflict-free
// x reads, the scale byte broadcast). blockIdx.z selects the matrix (which0 + z) and the output (y0 / y1).
constexpr int kMxWarps = 8, kMxRowsPerWarp = 4;
__global__ void __launch_bounds__(32 * kMxWarps) mxfp4_gemv2_kernel(const uint8_t* const* ptrs, int which0, const float* x, int x_div,
                                                                    float* y0, float* y1, int n_in, int n_out) {
    extern __shared__ uint32_t smem[];
    const int e = blockIdx.y, which = which0 + blockIdx.z, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    float* y = blockIdx.z ? y1 : y0;
    const int nb = n_in / 32, row_words = nb * 17 / 4;
    float* xs = reinterpret_cast<float*>(smem);
    uint32_t* wb = smem + n_in + warp * row_words;
    const float* xe = x + (int64_t) (e / x_div) * n_in;
    for (int i = threadIdx.x; i < n_in; i += blockDim.x) xs[i] = xe[i];
    __syncthreads();
    const uint8_t* base = ptrs[e * 3 + which];
    const uint8_t* wbb = reinterpret_cast<const uint8_t*>(wb);
    const int q = lane & 15;
    const bool hi = lane >= 16;
    __shared__ float kvs[16];   // the value table in shared memory: lanes index it divergently (a __constant__ read would serialise)
    if (threadIdx.x < 16) kvs[threadIdx.x] = (float) kv_fp4[threadIdx.x];
    __syncthreads();
    for (int rr = 0; rr < kMxRowsPerWarp; ++rr) {
        const int r = (blockIdx.x * kMxWarps + warp) * kMxRowsPerWarp + rr;
        if (r >= n_out) break;
        const uint32_t* wr = reinterpret_cast<const uint32_t*>(base + (int64_t) r * nb * 17);
        for (int i = lane; i < row_words; i += 32) wb[i] = wr[i];
        __syncwarp();
        float s = 0.f;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = wbb + b * 17;
            const uint8_t qb = blk[1 + q];
            const float v = kvs[hi ? (qb >> 4) : (qb & 15)];
            s += e8m0_half(blk[0]) * (v * xs[b * 32 + lane]);
        }
        s = warp_sum(s);
        if (lane == 0) y[(int64_t) e * n_out + r] = s;
        __syncwarp();
    }
}
void mxfp4_gemv2(const uint8_t* const* ptrs, int which0, int nmat, const float* x, int x_div, float* y0, float* y1, int n_in, int n_out,
                 int entries, cudaStream_t s) {
    const int rows_per_block = kMxWarps * kMxRowsPerWarp;
    const size_t smem = (size_t) n_in * 4 + (size_t) kMxWarps * (n_in / 32 * 17 / 4) * 4;
    mxfp4_gemv2_kernel<<<dim3((n_out + rows_per_block - 1) / rows_per_block, entries, nmat), 32 * kMxWarps, smem, s>>>(
        ptrs, which0, x, x_div, y0, y1, n_in, n_out);
}

// resident_only: entry i takes its expert's slot when resident, else the layer's first slot with a zero weight (slots are zeroed at
// allocation, so the product of a never-filled slot is finite); the ids go to the layer's log for the host's LRU after the draft
__global__ void resolve_resident_kernel(const int32_t* ids, int n, const uint8_t* const* tab, const uint8_t* dummy, uint64_t gate_bytes,
                                        const uint8_t** eptr, float* w, int32_t* log) {
    const int i = threadIdx.x;
    if (i >= n) return;
    const int e = ids[i];
    const uint8_t* p = tab[e];
    if (!p) { p = dummy; w[i] = 0.f; }
    eptr[i * 3 + 0] = p;
    eptr[i * 3 + 1] = p + gate_bytes;
    eptr[i * 3 + 2] = p + 2 * gate_bytes;
    log[i] = e;
}

// glm path: entry i is its own group (blob = eptr[i][0], the gate matrix = blob start), reads row i / K's activation, writes row i
__global__ void glm_plan_kernel(const uint8_t* const* eptr, int n, int K, unsigned long long* ptr, int32_t* ints, int cap) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t* start = ints + 4;
    int32_t* dst = start + cap + 1;
    int32_t* tok = dst + cap;
    if (i == 0) ints[0] = n;
    if (i <= n) start[i] = i;
    if (i < n) { ptr[i] = (unsigned long long) eptr[i * 3]; dst[i] = i; tok[i] = i / K; }
}

__global__ void bf16_row_kernel(const uint16_t* table, const int32_t* idx, int n, float* out) {
    const int64_t row = *idx;
    for (int i = threadIdx.x; i < n; i += blockDim.x) out[i] = __uint_as_float((uint32_t) table[row * n + i] << 16);
}
__global__ void add_kernel(float* y, const float* b, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] += b[i];
}
// c = sigmoid(w[0:n] . h + w[n:n+r] . m), one block of 256
__global__ void conf_kernel(const float* w, const float* h, const float* m, int n, int r, float* out) {
    __shared__ float part[8];
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s += w[i] * h[i];
    for (int i = threadIdx.x; i < r; i += blockDim.x) s += w[n + i] * m[i];
    s = warp_sum(s);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = 0.f;
        for (int i = 0; i < (int) (blockDim.x >> 5); ++i) t += part[i];
        *out = 1.f / (1.f + expf(-t));
    }
}

}  // namespace

void ds_hc_mean_strided(const float* R, float* out, int n_embd, int n_rows, int64_t out_stride, cudaStream_t s) {
    if (n_rows <= 0) return;
    const int64_t n = (int64_t) n_embd * n_rows;
    hc_mean_strided_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, s>>>(R, out, n_embd, n_rows, out_stride);
    check("ds_hc_mean_strided");
}

uint64_t DsDrafter::device_estimate(const std::string& path, const DsDrafterOptions& o) {
    Gguf g(path, true);
    uint64_t dense = 0, blob = 0;
    int64_t ne = 0, nl = g.get_i("dflash.block_count");
    for (const Tensor& t : g.tensors()) {
        if (t.name.find("_exps.") == std::string::npos) dense += align256(t.bytes);
        else if (t.name.rfind("blk.0.", 0) == 0) { blob += t.bytes; ne = (int64_t) t.ne.back(); }
    }
    const uint64_t per = ne > 0 ? align256(blob / (uint64_t) ne) : 0;
    return dense + (uint64_t) std::max(0, o.vram_slots) * nl * per + (96ull << 20);   // + buffers (~70 MiB) and their alignment
}

DsDrafter::DsDrafter(const std::string& path, const DsModel& target, const DsDrafterOptions& o) : m_(target), o_(o) {
    const auto t0 = std::chrono::steady_clock::now();
    {   // the file is mapped only while loading (its page cache is dropped after: it would count in the cgroup the RAM plan reads)
    Gguf g_(path);
    if (g_.arch() != "dflash") fail("not a dflash GGUF: " + g_.arch());
    if (!g_.has("dflash.hyper_connection.single_pass") || !std::get<bool>(g_.meta().at("dflash.hyper_connection.single_pass")))
        fail("only the single-pass (DeepSeek-V4.1) DSpark checkpoint is supported");
    const DsDesc& td = target.desc();
    N_ = g_.get_i("dflash.embedding_length");
    V_ = td.n_vocab;
    if (N_ != td.n_embd) fail("drafter width differs from the target's");
    NL_ = (int) g_.get_i("dflash.block_count");
    H_ = g_.get_i("dflash.attention.head_count");
    D_ = g_.get_i("dflash.attention.key_length");
    Q_ = g_.get_i("dflash.attention.q_lora_rank");
    G_ = g_.get_i("dflash.attention.output_group_count");
    OL_ = g_.get_i("dflash.attention.output_lora_rank");
    NE_ = g_.get_i("dflash.expert_count");
    K_ = g_.get_i("dflash.expert_used_count");
    FF_ = g_.get_i("dflash.expert_feed_forward_length");
    n_rot_ = (int) g_.get_i("dflash.rope.dimension_count");
    window_ = g_.get_i("dflash.attention.sliding_window");
    rope_base_ = (float) g_.get_f("dflash.rope.freq_base");
    eps_ = (float) g_.get_f("dflash.attention.layer_norm_rms_epsilon");
    hc_eps_ = (float) g_.get_f("dflash.hyper_connection.epsilon");
    hc_iters_ = (int) g_.get_i("dflash.hyper_connection.sinkhorn_iterations");
    weights_scale_ = (float) g_.get_f("dflash.expert_weights_scale");
    block_ = (int) g_.get_i("dflash.block_size");
    mask_id_ = (int) g_.get_i("tokenizer.ggml.mask_token_id");
    if (g_.has("dflash.sample_from_anchor") && !std::get<bool>(g_.meta().at("dflash.sample_from_anchor"))) fail("sample_from_anchor = false is not supported");
    for (int64_t v : std::get<std::vector<int64_t>>(g_.meta().at("dflash.target_layers"))) target_layers_.push_back((int) v);
    const auto& clamp = std::get<std::vector<double>>(g_.meta().at("dflash.swiglu_clamp_exp"));
    const auto& clamp_sh = std::get<std::vector<double>>(g_.meta().at("dflash.swiglu_clamp_shexp"));
    if (D_ != 512 || H_ * D_ != 32768 || block_ > MT || NE_ > 512 || K_ > 8 || window_ > 150) fail("unexpected drafter geometry");
    if ((target.embed_type() != 8 && target.embed_type() != 12 && target.embed_type() != 13 && target.embed_type() != 14) ||
        (target.head().type != 14 && !ds::ds_nat_any_supported((int) target.head().type)))
        fail("the target's token_embd must be Q8_0/Q4_K/Q5_K/Q6_K and its head Q6_K or a supported MMVQ type (e.g. Q8_0/Q5_K)");
    for (int l : target_layers_) if (l < 0 || l >= td.n_layers) fail("target layer out of range");
    R_RANK_ = (int64_t) g_.at("markov_w1.weight").ne[0];

    // dense tensors: one device block
    std::vector<const Tensor*> dense;
    for (const Tensor& t : g_.tensors())
        if (t.name.find("_exps.") == std::string::npos) dense.push_back(&t);
    for (const Tensor* t : dense) dev_bytes_ += align256(t->bytes);
    ok(cudaMalloc(&dev_, dev_bytes_), "dense block");
    std::map<std::string, DTensor> by;
    uint64_t at = 0;
    for (const Tensor* t : dense) {
        uint8_t* dst = (uint8_t*) dev_ + at;
        ok(cudaMemcpy(dst, t->data, t->bytes, cudaMemcpyHostToDevice), "upload " + t->name);
        at += align256(t->bytes);
        DTensor d;
        d.data = dst;
        d.type = (int) t->type;
        d.ne0 = (int64_t) t->ne[0];
        d.ne1 = t->ne.size() > 1 ? (int64_t) t->ne[1] : 1;
        by[t->name] = d;
    }
    auto get = [&](const std::string& n, int type = -1) {
        auto it = by.find(n);
        if (it == by.end()) fail("missing tensor " + n);
        if (type >= 0 && it->second.type != type) fail(n + ": unexpected type " + std::to_string(it->second.type));
        return it->second;
    };
    fc_ = get("fc.weight", 8);
    enc_norm_ = get("enc.output_norm.weight", 0);
    out_norm_ = get("output_norm.weight", 0);
    markov_w1_ = get("markov_w1.weight", 30);
    markov_w2_ = get("markov_w2.weight", 30);
    conf_ = get("conf_proj.weight", 0);
    // routed experts: page-locked host memory, one blob [gate | up | down] per expert
    {
        uint64_t bb, be;
        const Tensor& t0g = g_.at("blk.0.ffn_gate_exps.weight");
        const Tensor& t0d = g_.at("blk.0.ffn_down_exps.weight");
        exp_gu_type_ = (int) t0g.type;
        exp_d_type_ = (int) t0d.type;
        if (exp_gu_type_ != 39 || exp_d_type_ != 39) {
            if (!glm::glm_expert_supported(exp_gu_type_, exp_d_type_, N_, FF_))
                fail("routed experts: ggml types " + std::to_string(exp_gu_type_) + "/" + std::to_string(exp_d_type_) +
                     " are neither MXFP4 nor handled by the main model's expert kernels");
        }
        gtype_block((uint32_t) exp_gu_type_, bb, be);
        gate_bytes_ = (uint64_t) FF_ * (N_ / be) * bb;
        gtype_block((uint32_t) exp_d_type_, bb, be);
        down_bytes_ = (uint64_t) N_ * (FF_ / be) * bb;
        blob_ = align256(2 * gate_bytes_ + down_bytes_);
    }
    L_.resize((size_t) NL_);
    for (int l = 0; l < NL_; ++l) {
        Layer& Y = L_[(size_t) l];
        const std::string b = "blk." + std::to_string(l) + ".";
        Y.attn_norm = get(b + "attn_norm.weight", 0);
        Y.sinks = get(b + "attn_sinks.weight", 0);
        Y.q_a = get(b + "attn_q_a.weight", 8);
        Y.q_a_norm = get(b + "attn_q_a_norm.weight", 0);
        Y.q_b = get(b + "attn_q_b.weight", 8);
        Y.kv = get(b + "attn_kv.weight", 8);
        Y.kv_norm = get(b + "attn_kv_a_norm.weight", 0);
        Y.out_a = get(b + "attn_output_a.weight", 8);
        Y.out_b = get(b + "attn_output_b.weight", 8);
        Y.hc_attn_fn = get(b + "hc_attn_fn.weight", 0);
        Y.hc_attn_base = get(b + "hc_attn_base.weight", 0);
        Y.hc_attn_scale = get(b + "hc_attn_scale.weight", 0);
        Y.hc_ffn_fn = get(b + "hc_ffn_fn.weight", 0);
        Y.hc_ffn_base = get(b + "hc_ffn_base.weight", 0);
        Y.hc_ffn_scale = get(b + "hc_ffn_scale.weight", 0);
        Y.ffn_norm = get(b + "ffn_norm.weight", 0);
        Y.router = get(b + "ffn_gate_inp.weight", 0);
        Y.probs_bias = get(b + "exp_probs_b.bias", 0);
        Y.sh_gate = get(b + "ffn_gate_shexp.weight", 8);
        Y.sh_up = get(b + "ffn_up_shexp.weight", 8);
        Y.sh_down = get(b + "ffn_down_shexp.weight", 8);
        Y.clamp = (size_t) l < clamp.size() ? (float) clamp[(size_t) l] : INFINITY;
        Y.clamp_sh = (size_t) l < clamp_sh.size() ? (float) clamp_sh[(size_t) l] : INFINITY;
        const Tensor& tg = g_.at(b + "ffn_gate_exps.weight");
        const Tensor& tu = g_.at(b + "ffn_up_exps.weight");
        const Tensor& tdn = g_.at(b + "ffn_down_exps.weight");
        if ((int) tg.type != exp_gu_type_ || (int) tu.type != exp_gu_type_ || (int) tdn.type != exp_d_type_) fail("routed experts: mixed types across layers");
        if (tg.bytes != gate_bytes_ * NE_ || tdn.bytes != down_bytes_ * NE_) fail("unexpected expert tensor sizes");
        ok(cudaHostAlloc((void**) &Y.host_experts, blob_ * NE_, cudaHostAllocMapped | cudaHostAllocPortable), "host experts");
        host_bytes_ += blob_ * NE_;
        std::vector<std::thread> th;
        for (int w = 0; w < 8; ++w)
            th.emplace_back([&, w] {
                for (int64_t e = w; e < NE_; e += 8) {
                    uint8_t* dst = Y.host_experts + e * blob_;
                    std::memcpy(dst, tg.data + e * gate_bytes_, gate_bytes_);
                    std::memcpy(dst + gate_bytes_, tu.data + e * gate_bytes_, gate_bytes_);
                    std::memcpy(dst + 2 * gate_bytes_, tdn.data + e * down_bytes_, down_bytes_);
                }
            });
        for (auto& t : th) t.join();
    }
    // VRAM expert slots
    const int S = std::max(0, o_.vram_slots);
    if (S > 0) ok(cudaMalloc(&slots_, (size_t) S * NL_ * blob_), "expert slots");
    if (S > 0) ok(cudaMemset(slots_, 0, (size_t) S * NL_ * blob_), "expert slots");
    if (o_.resident_only && S <= 0) fail("--ds-dspark-resident needs VRAM expert slots");
    dev_bytes_ += (uint64_t) S * NL_ * blob_;
    slot_of_.assign((size_t) NL_, std::vector<int>((size_t) NE_, -1));
    slot_owner_.assign((size_t) NL_, std::vector<int>((size_t) S, -1));
    slot_used_.assign((size_t) NL_, std::vector<int64_t>((size_t) S, -1));
    // buffers
    const int64_t N = N_, FW = feature_width();
    std::vector<std::pair<void**, uint64_t>> plan = {
        {(void**) &ring_, (uint64_t) NL_ * window_ * D_ * 4},
        {(void**) &R_, (uint64_t) MT * 4 * N * 4}, {(void**) &x_, (uint64_t) MT * N * 4}, {(void**) &xn_, (uint64_t) MT * N * 4},
        {(void**) &bo_, (uint64_t) MT * N * 4}, {(void**) &h_, (uint64_t) MT * N * 4}, {(void**) &hn_, (uint64_t) MT * N * 4},
        {(void**) &main_x_, (uint64_t) MT * N * 4},
        {(void**) &pre_a_, MT * 4 * 4}, {(void**) &post_a_, MT * 4 * 4}, {(void**) &comb_a_, MT * 16 * 4},
        {(void**) &pre_f_, MT * 4 * 4}, {(void**) &post_f_, MT * 4 * 4}, {(void**) &comb_f_, MT * 16 * 4},
        {(void**) &qa_, (uint64_t) MT * std::max(Q_, D_) * 4}, {(void**) &qr_, (uint64_t) MT * Q_ * 4},
        {(void**) &q_, (uint64_t) MT * H_ * D_ * 4}, {(void**) &att_, (uint64_t) MT * H_ * D_ * 4}, {(void**) &att_split_, (uint64_t) MT * H_ * D_ * 4},
        {(void**) &kb_, (uint64_t) MT * D_ * 4}, {(void**) &kvtmp_, (uint64_t) MT * D_ * 4},
        {(void**) &oa_p_, (uint64_t) MT * G_ * OL_ * 4}, {(void**) &oa_, (uint64_t) MT * G_ * OL_ * 4},
        {(void**) &logits_r_, (uint64_t) MT * NE_ * 4}, {(void**) &w_, (uint64_t) MT * K_ * 4},
        {(void**) &gate_, (uint64_t) MT * K_ * FF_ * 4}, {(void**) &up_, (uint64_t) MT * K_ * FF_ * 4}, {(void**) &down_, (uint64_t) MT * K_ * N * 4},
        {(void**) &shg_, (uint64_t) MT * FF_ * 4}, {(void**) &shu_, (uint64_t) MT * FF_ * 4}, {(void**) &shd_, (uint64_t) MT * N * 4},
        {(void**) &logits_, (uint64_t) MT * V_ * 4}, {(void**) &bias_, (uint64_t) V_ * 4}, {(void**) &w1row_, (uint64_t) R_RANK_ * 4},
        {(void**) &conf_out_, MT * 4}, {(void**) &tok_, MT * 4}, {(void**) &ids_, (uint64_t) MT * K_ * 4}, {(void**) &argmax_, 16 * 4},
        {(void**) &pos_dev_, 16},
        {(void**) &q8_, (uint64_t) ds::ds_nat_q8_1_bytes((int) std::max<int64_t>(FW, H_ * D_), MT)},
        {(void**) &hc_scratch_, (uint64_t) ds::ds_hc_scratch_bytes((int) N, MT)},
        {(void**) &q6_scratch_, std::max((uint64_t) ds::ds_q8_1_bytes((int) N, MT), (uint64_t) ds::ds_nat_q8_1_bytes((int) N, MT))},
        {(void**) &eptr_, (uint64_t) MT * K_ * 3 * 8},
        {(void**) &gx_q8_, exp_gu_type_ == 39 ? 0ull : (uint64_t) ds::ds_nat_q8_1_bytes((int) N, MT)},
        {(void**) &gx_scratch_, exp_gu_type_ == 39 ? 0ull : (uint64_t) glm::glm_expert_scratch_bytes((int64_t) MT * K_, FF_)},
        {(void**) &gx_ptr_, (uint64_t) MT * K_ * 8}, {(void**) &gx_int_, (uint64_t) (4 + 3 * MT * K_ + 1) * 4},
        {(void**) &slot_ptr_dev_, (uint64_t) NL_ * NE_ * 8}, {(void**) &ids_log_, (uint64_t) NL_ * MT * K_ * 4},
    };
    uint64_t total = 0;
    for (auto& p : plan) total += align256(p.second);
    uint8_t* buf = nullptr;
    ok(cudaMalloc((void**) &buf, total), "drafter buffers");
    buf_ = buf;
    dev_bytes_ += total;
    uint64_t off = 0;
    for (auto& p : plan) { *p.first = buf + off; off += align256(p.second); }
    ok(cudaMallocHost((void**) &h_eptr_, (size_t) MT * K_ * 3 * 8), "pinned");
    ok(cudaMallocHost((void**) &h_ids_, (size_t) MT * K_ * 4), "pinned");
    ok(cudaMallocHost((void**) &h_slot_ptr_, (size_t) NL_ * NE_ * 8), "pinned");
    ok(cudaMallocHost((void**) &h_ids_log_, (size_t) NL_ * MT * K_ * 4), "pinned");
    std::memset(h_slot_ptr_, 0, (size_t) NL_ * NE_ * 8);
    ok(cudaMemcpy(slot_ptr_dev_, h_slot_ptr_, (size_t) NL_ * NE_ * 8, cudaMemcpyHostToDevice), "slot table");
    ok(cudaEventCreateWithFlags(&ev_obs_, cudaEventDisableTiming), "event");
    ok(cudaEventCreateWithFlags(&ev_obs2_, cudaEventDisableTiming), "event");
    ok(cudaMallocHost((void**) &h_conf_, MT * 4), "pinned");
    ok(cudaMallocHost((void**) &h_tok_, MT * 4), "pinned");
    ok(cudaMallocHost((void**) &h_argmax_, 16 * 4), "pinned");
    ok(cudaStreamCreateWithFlags(&cs_, cudaStreamNonBlocking), "stream");
    for (auto& e : ev_) ok(cudaEventCreate(&e), "event");
    reset();
    }
    kurhah::plat::file_drop_cache_path(path);
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr,
                 "kurhah dspark: %d blocks, %lld experts top-%lld %s (%.1f MB each), block %d, target layers %d,%d,%d; device %.0f MiB "
                 "(dense + %d VRAM expert slots per layer + buffers), page-locked host %.2f GiB, loaded in %.1f s\n",
                 NL_, (long long) NE_, (long long) K_, exp_gu_type_ == 39 ? "MXFP4" : (std::string("ggml type ") + std::to_string(exp_gu_type_) + "/" + std::to_string(exp_d_type_)).c_str(), blob_ / 1e6, block_, target_layers_[0], target_layers_.size() > 1 ? target_layers_[1] : -1,
                 target_layers_.size() > 2 ? target_layers_[2] : -1, dev_bytes_ / 1048576.0, o_.vram_slots, host_bytes_ / 1073741824.0, s);
}

DsDrafter::~DsDrafter() {
    cudaDeviceSynchronize();
    if (cs_) cudaStreamDestroy(cs_);
    for (auto& e : ev_) if (e) cudaEventDestroy(e);
    for (auto& Y : L_) if (Y.host_experts) cudaFreeHost(Y.host_experts);
    if (ev_obs_) cudaEventDestroy(ev_obs_);
    if (ev_obs2_) cudaEventDestroy(ev_obs2_);
    for (void* p : {(void*) h_slot_ptr_, (void*) h_ids_log_, (void*) h_eptr_, (void*) h_ids_, (void*) h_conf_, (void*) h_tok_, (void*) h_argmax_}) if (p) cudaFreeHost(p);
    if (slots_) cudaFree(slots_);
    if (buf_) cudaFree(buf_);
    if (dev_) cudaFree(dev_);
}

std::string DsDrafter::prof_json() {
    static const char* nm[kPh] = {"embed", "attention", "router_shared", "experts", "head", "markov"};
    std::string s = "{\"drafts\":" + std::to_string(ph_n_);
    char b[64];
    for (int i = 0; i < kPh; ++i) { std::snprintf(b, sizeof b, ",\"%s\":%.3f", nm[i], ph_n_ ? ph_ms_[i] / ph_n_ : 0.0); s += b; ph_ms_[i] = 0; }
    ph_n_ = 0;
    return s + "}";
}

void DsDrafter::reset() {
    ok(cudaMemsetAsync(ring_, 0, (size_t) NL_ * window_ * D_ * 4, cs_), "ring reset");
    ok(cudaStreamSynchronize(cs_), "reset");
    valid_lo_ = 0;
    observed_hi_ = 0;
}

void DsDrafter::mmv(const DTensor& w, const float* x, float* y, int n_in, int n_out, int cols, cudaStream_t s) {
    ds::ds_nat_quantize_q8_1(x, q8_, n_in, cols, s);
    ds::ds_nat_mmvq(w.type, w.data, q8_, y, n_in, n_out, cols, s);
}

void DsDrafter::observe(const float* features, int n, int64_t pos0, cudaStream_t s) {
    if (n <= 0) return;
    if (n > MT) fail("observe: too many rows");
    cudaStream_t cs = cs_;
    if (o_.resident_only) {   // the drafter's stream waits for the features on the GPU, the host does not
        ok(cudaEventRecord(ev_obs_, s), "observe: features");
        ok(cudaStreamWaitEvent(cs, ev_obs_, 0), "observe: features");
    } else {
        ok(cudaStreamSynchronize(s), "observe: features");
    }
    const int N = (int) N_, D = (int) D_;
    mmv(fc_, features, main_x_, (int) feature_width(), N, n, cs);
    if (o_.resident_only) {   // the target's next window must not overwrite the features before this read
        ok(cudaEventRecord(ev_obs2_, cs), "observe: read");
        ok(cudaStreamWaitEvent(s, ev_obs2_, 0), "observe: read");
    }
    ds::ds_rms_norm(main_x_, xn_, N, n, eps_, (const float*) enc_norm_.data, 0, cs);
    const float ts = powf(rope_base_, -2.0f / (float) n_rot_);
    for (int l = 0; l < NL_; ++l) {
        mmv(L_[(size_t) l].kv, xn_, kvtmp_, N, D, n, cs);
        ds::ds_rms_norm(kvtmp_, qa_, D, n, eps_, (const float*) L_[(size_t) l].kv_norm.data, 0, cs);
        rope_kernel<<<dim3(1, n), n_rot_ / 2, 0, cs>>>(qa_, 1, D, n_rot_, ts, pos0, 1, false);
        ring_write_kernel<<<n, 256, 0, cs>>>(qa_, ring_ + (int64_t) l * window_ * D, D, (int) window_, pos0);
    }
    check("observe");
    if (!o_.resident_only) ok(cudaStreamSynchronize(cs), "observe");
    if (pos0 != observed_hi_) valid_lo_ = pos0;   // a gap (prefilled prompt rows): older ring slots are stale
    observed_hi_ = pos0 + n;
}

// The main model's expert kernels (IQ1_S, IQ2_*, Q2_K, ...): quantize the rows to q8_1, one group per entry, gate/up -> clamped SwiGLU ->
// q8_1 -> down; the output rows are unweighted like the MXFP4 path's (ds_moe_combine applies the router weights).
void DsDrafter::experts_glm(int T, int l, float clamp, cudaStream_t cs) {
    (void) l;
    const int n = T * (int) K_, cap = MT * (int) K_;
    ds::ds_quantize_q8_1_rows(xn_, T, N_, gx_q8_, cs);
    glm_plan_kernel<<<1, 64, 0, cs>>>(eptr_, n, (int) K_, gx_ptr_, gx_int_, cap);
    const int32_t* start = gx_int_ + 4;
    const int32_t* dst = start + cap + 1;
    glm::glm_expert_grouped(glm::glm_expert_layout(exp_gu_type_, exp_d_type_, N_, FF_), gx_ptr_, start, gx_int_, dst, dst + cap, n, n, gx_q8_,
                            gx_scratch_, down_, cs, clamp, 0, glm::SwigluExp::Llama, glm::MmvqOrder::Moe, 1, 1);
}

void DsDrafter::experts(int l, int T, cudaStream_t cs) {
    Layer& Y = L_[(size_t) l];
    const int n = T * (int) K_;
    if (o_.resident_only) {
        const int S = (int) slot_owner_[(size_t) l].size();
        resolve_resident_kernel<<<1, 64, 0, cs>>>(ids_, n, slot_ptr_dev_ + (size_t) l * NE_, slots_ + (size_t) l * S * blob_, gate_bytes_,
                                                  eptr_, w_, ids_log_ + (size_t) l * MT * K_);
        const int N = (int) N_, FF = (int) FF_;
        if (exp_gu_type_ != 39) { experts_glm(T, l, Y.clamp, cs); check("drafter experts (resident, glm)"); return; }
        mxfp4_gemv2(eptr_, 0, 2, xn_, (int) K_, gate_, up_, N, FF, n, cs);
        ds::ds_swiglu_clamp(gate_, up_, gate_, FF, n, Y.clamp, cs);
        mxfp4_gemv2(eptr_, 2, 1, gate_, 1, down_, down_, FF, N, n, cs);
        check("drafter experts (resident)");
        return;
    }
    ok(cudaMemcpyAsync(h_ids_, ids_, (size_t) n * 4, cudaMemcpyDeviceToHost, cs), "ids");
    ok(cudaStreamSynchronize(cs), "ids");
    ++tick_;
    const int S = (int) slot_owner_[(size_t) l].size();
    auto& of = slot_of_[(size_t) l];
    auto& owner = slot_owner_[(size_t) l];
    auto& used = slot_used_[(size_t) l];
    for (int i = 0; i < n; ++i) {
        const int e = h_ids_[i];
        if (e < 0 || e >= NE_) fail("router id out of range");
        ++lookups_total;
        const uint8_t* base = nullptr;
        int sl = of[(size_t) e];
        if (sl >= 0) {
            used[(size_t) sl] = tick_;
            base = slots_ + ((size_t) l * S + sl) * blob_;
        } else {
            int victim = -1;
            for (int j = 0; j < S; ++j)
                if (used[(size_t) j] < tick_ && (victim < 0 || used[(size_t) j] < used[(size_t) victim])) victim = j;
            const uint8_t* host = Y.host_experts + (size_t) e * blob_;
            ++misses_total;
            if (victim >= 0) {
                if (owner[(size_t) victim] >= 0) of[(size_t) owner[(size_t) victim]] = -1;
                owner[(size_t) victim] = e;
                of[(size_t) e] = victim;
                used[(size_t) victim] = tick_;
                uint8_t* dst = slots_ + ((size_t) l * S + victim) * blob_;
                ok(cudaMemcpyAsync(dst, host, 2 * gate_bytes_ + down_bytes_, cudaMemcpyHostToDevice, cs), "expert copy");
                base = dst;
            } else {
                void* dp = nullptr;
                ok(cudaHostGetDevicePointer(&dp, (void*) host, 0), "mapped expert");
                base = (const uint8_t*) dp;   // read over the link by the product itself
            }
        }
        h_eptr_[i * 3 + 0] = base;
        h_eptr_[i * 3 + 1] = base + gate_bytes_;
        h_eptr_[i * 3 + 2] = base + 2 * gate_bytes_;
    }
    ok(cudaMemcpyAsync(eptr_, h_eptr_, (size_t) n * 3 * 8, cudaMemcpyHostToDevice, cs), "pointers");
    const int N = (int) N_, FF = (int) FF_;
    if (exp_gu_type_ != 39) { experts_glm(T, l, Y.clamp, cs); check("drafter experts (glm)"); return; }
    mxfp4_gemv2(eptr_, 0, 2, xn_, (int) K_, gate_, up_, N, FF, n, cs);   // gate and up in one launch
    ds::ds_swiglu_clamp(gate_, up_, gate_, FF, n, Y.clamp, cs);
    mxfp4_gemv2(eptr_, 2, 1, gate_, 1, down_, down_, FF, N, n, cs);
    check("drafter experts");
    // keep the pointer table alive until the products ran (the next layer rewrites it after its own id sync)
}

void DsDrafter::layer(int l, int T, cudaStream_t cs) {
    const Layer& Y = L_[(size_t) l];
    const int N = (int) N_, Q = (int) Q_, H = (int) H_, D = (int) D_, G = (int) G_, OL = (int) OL_, GIN = (int) (H_ * D_ / G_);
    ds::DsHcParams hp;
    hp.eps_rms = eps_;
    hp.eps_hc = hc_eps_;
    hp.iters = hc_iters_;
    const float ts = powf(rope_base_, -2.0f / (float) n_rot_);
    // attention half
    ds::DsHcWeights ha{(const float*) Y.hc_attn_fn.data, (const float*) Y.hc_attn_scale.data, (const float*) Y.hc_attn_base.data};
    ds::ds_hc_mixes(R_, ha, hp, N, T, pre_a_, post_a_, comb_a_, hc_scratch_, cs);
    if (l == 0) ds::ds_hc_stream0(R_, x_, N, T, cs);
    else ds::ds_hc_pre(R_, pre_f_, x_, N, T, cs);
    ds::ds_rms_norm(x_, xn_, N, T, eps_, (const float*) Y.attn_norm.data, 0, cs);
    mmv(Y.q_a, xn_, qa_, N, Q, T, cs);
    ds::ds_rms_norm(qa_, qr_, Q, T, eps_, (const float*) Y.q_a_norm.data, 0, cs);
    mmv(Y.q_b, qr_, q_, Q, H * D, T, cs);
    rope_kernel<<<dim3(H, T), n_rot_ / 2, 0, cs>>>(q_, H, D, n_rot_, ts, cur_pos_, 1, false);
    mmv(Y.kv, xn_, kvtmp_, N, D, T, cs);
    ds::ds_rms_norm(kvtmp_, kb_, D, T, eps_, (const float*) Y.kv_norm.data, 0, cs);
    rope_kernel<<<dim3(1, T), n_rot_ / 2, 0, cs>>>(kb_, 1, D, n_rot_, ts, cur_pos_, 1, false);
    draft_attn_kernel<512><<<dim3(H, T), 128, 0, cs>>>(q_, kb_, ring_ + (int64_t) l * window_ * D, (int) window_, cur_lo_, cur_hi_, T,
                                                        (const float*) Y.sinks.data, H, 1.0f / sqrtf((float) D), ts, n_rot_, cur_pos_, att_);
    check("drafter attention");
    ds::ds_group_split(att_, att_split_, G, T, GIN, cs);
    {
        uint64_t bb, be;
        gtype_block((uint32_t) Y.out_a.type, bb, be);
        const uint64_t rb = (uint64_t) GIN / be * bb;
        for (int g = 0; g < G; ++g) {
            DTensor wg = Y.out_a;
            wg.data = (const uint8_t*) Y.out_a.data + (uint64_t) g * OL * rb;
            mmv(wg, att_split_ + (size_t) g * T * GIN, oa_p_ + (size_t) g * T * OL, GIN, OL, T, cs);
        }
    }
    ds::ds_group_merge(oa_p_, oa_, G, T, OL, cs);
    mmv(Y.out_b, oa_, bo_, G * OL, N, T, cs);
    ds::ds_hc_post(bo_, R_, R_, post_a_, comb_a_, N, T, cs);
    cudaEventRecord(ev_[2 + 3 * l], cs);
    // FFN half
    ds::DsHcWeights hf{(const float*) Y.hc_ffn_fn.data, (const float*) Y.hc_ffn_scale.data, (const float*) Y.hc_ffn_base.data};
    ds::ds_hc_mixes(R_, hf, hp, N, T, pre_f_, post_f_, comb_f_, hc_scratch_, cs);
    ds::ds_hc_pre(R_, pre_a_, x_, N, T, cs);
    ds::ds_rms_norm(x_, xn_, N, T, eps_, (const float*) Y.ffn_norm.data, 0, cs);
    ds::ds_gemv_f32((const float*) Y.router.data, xn_, logits_r_, N, (int) NE_, T, cs);
    ds::DsRouterParams rp;
    rp.n_expert = (int) NE_;
    rp.k = (int) K_;
    rp.norm = weights_norm_;
    rp.scale = weights_scale_;
    ds::ds_router(logits_r_, (const float*) Y.probs_bias.data, rp, T, ids_, w_, cs);
    // shared expert
    mmv(Y.sh_gate, xn_, shg_, N, (int) FF_, T, cs);
    mmv(Y.sh_up, xn_, shu_, N, (int) FF_, T, cs);
    ds::ds_swiglu_clamp(shg_, shu_, shg_, (int) FF_, T, Y.clamp_sh, cs);
    mmv(Y.sh_down, shg_, shd_, (int) FF_, N, T, cs);
    cudaEventRecord(ev_[3 + 3 * l], cs);
    experts(l, T, cs);
    ds::ds_moe_combine(down_, w_, shd_, bo_, (int) K_, N, T, cs);
    ds::ds_hc_post(bo_, R_, R_, post_f_, comb_f_, N, T, cs);
    cudaEventRecord(ev_[4 + 3 * l], cs);
}

DsDraft DsDrafter::draft(int32_t golden, int64_t pos) {
    const auto t0 = std::chrono::steady_clock::now();
    const int64_t m0 = misses_total;
    cudaStream_t cs = cs_;
    const int T = o_.block_rows > 0 ? std::min(o_.block_rows, block_) : block_, N = (int) N_, V = (int) V_, RR = (int) R_RANK_;
    cur_pos_ = pos;
    cur_hi_ = std::min(pos, observed_hi_);
    cur_lo_ = std::max<int64_t>({pos - window_, valid_lo_, (int64_t) 0});
    if (cur_lo_ > cur_hi_) cur_lo_ = cur_hi_;
    for (int t = 0; t < T; ++t) h_tok_[t] = t == 0 ? golden : mask_id_;
    ok(cudaMemcpyAsync(tok_, h_tok_, (size_t) T * 4, cudaMemcpyHostToDevice, cs), "block tokens");
    ok(cudaMemcpyAsync(argmax_, h_tok_, 4, cudaMemcpyHostToDevice, cs), "chain");
    cudaEventRecord(ev_[0], cs);
    if (m_.embed_type() == 14) ds::ds_nat_embed_q6_k(m_.embed_table(), tok_, T, N, V, R_, cs);
    else if (m_.embed_type() == 13) ds::ds_nat_embed_q5_k(m_.embed_table(), tok_, T, N, V, R_, cs);   // the window's embedding dispatch
    else if (m_.embed_type() == 12) ds::ds_nat_embed_q4_k(m_.embed_table(), tok_, T, N, V, R_, cs);
    else ds::ds_embed_q8_0(m_.embed_table(), tok_, T, N, V, R_, cs);
    cudaEventRecord(ev_[1], cs);
    for (int l = 0; l < NL_; ++l) layer(l, T, cs);
    // head: collapse with the last FFN pre-mix (non-fused), the drafter's norm, the target's Q6_K output
    ds::ds_hc_pre_head(R_, pre_f_, h_, N, T, cs);
    ds::ds_rms_norm(h_, hn_, N, T, eps_, (const float*) out_norm_.data, 0, cs);
    if (m_.head().type != 14) {
        ds::ds_nat_quantize_q8_1(hn_, q6_scratch_, (int) N, T, cs);
        ds::ds_nat_mmvq_wide((int) m_.head().type, m_.head().data, q6_scratch_, logits_, (int) N, (int) V, T, cs);
    } else {
        ds::ds_q6k_f32_mc(m_.head().data, hn_, q6_scratch_, logits_, N, V, T, cs);
    }
    cudaEventRecord(ev_[1 + 3 * NL_ + 1], cs);
    for (int i = 0; i < T; ++i) {   // Markov chain: prev_0 = golden, prev_{i+1} = argmax(logits_i + markov bias)
        bf16_row_kernel<<<1, 256, 0, cs>>>((const uint16_t*) markov_w1_.data, argmax_ + i, RR, w1row_);
        ds::gemv_bf16((const uint16_t*) markov_w2_.data, w1row_, bias_, RR, V, 1, cs);
        add_kernel<<<(V + 255) / 256, 256, 0, cs>>>(logits_ + (size_t) i * V, bias_, V);
        conf_kernel<<<1, 256, 0, cs>>>((const float*) conf_.data, h_ + (size_t) i * N, w1row_, N, RR, conf_out_ + i);
        ds::ds_argmax(logits_ + (size_t) i * V, V, 1, argmax_ + i + 1, cs);
    }
    check("drafter head");
    cudaEventRecord(ev_[1 + 3 * NL_ + 2], cs);
    ok(cudaMemcpyAsync(h_argmax_, argmax_, (size_t) (T + 1) * 4, cudaMemcpyDeviceToHost, cs), "drafts");
    ok(cudaMemcpyAsync(h_conf_, conf_out_, (size_t) T * 4, cudaMemcpyDeviceToHost, cs), "confidences");
    if (o_.resident_only) ok(cudaMemcpyAsync(h_ids_log_, ids_log_, (size_t) NL_ * MT * K_ * 4, cudaMemcpyDeviceToHost, cs), "ids log");
    ok(cudaStreamSynchronize(cs), "draft");
    if (o_.resident_only) land_after_draft(T);
    {   // phase times: embed | per layer (attention, router + shared, experts) | head | markov
        auto el = [&](int a, int b) { float x = 0; cudaEventElapsedTime(&x, ev_[a], ev_[b]); return (double) x; };
        ph_ms_[0] += el(0, 1);
        for (int l = 0; l < NL_; ++l) {
            const int b = 1 + 3 * l;
            ph_ms_[1] += el(b, b + 1); ph_ms_[2] += el(b + 1, b + 2); ph_ms_[3] += el(b + 2, b + 3);
        }
        ph_ms_[4] += el(1 + 3 * NL_, 1 + 3 * NL_ + 1);
        ph_ms_[5] += el(1 + 3 * NL_ + 1, 1 + 3 * NL_ + 2);
        ++ph_n_;
    }
    DsDraft d;
    d.n = T;
    for (int i = 0; i < T; ++i) { d.tok[i] = h_argmax_[i + 1]; d.conf[i] = h_conf_[i]; }
    d.expert_misses = (int) (misses_total - m0);
    d.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return d;
}

// resident_only: the LRU of the draft just made (ids from its log), then at most o_.land missed experts copied into their victims'
// slots on the drafter's stream (they run during the next verify window) and the device table rewritten behind them
void DsDrafter::land_after_draft(int T) {
    const int n = T * (int) K_;
    ++tick_;
    std::vector<std::pair<int, int>> miss;   // (layer, expert), first seen first
    for (int l = 0; l < NL_; ++l) {
        auto& of = slot_of_[(size_t) l];
        auto& used = slot_used_[(size_t) l];
        for (int i = 0; i < n; ++i) {
            const int e = h_ids_log_[(size_t) l * MT * K_ + i];
            if (e < 0 || e >= NE_) continue;
            ++lookups_total;
            if (of[(size_t) e] >= 0) { used[(size_t) of[(size_t) e]] = tick_; continue; }
            ++misses_total;
            bool dup = false;
            for (auto& m : miss) dup |= m.first == l && m.second == e;
            if (!dup) miss.emplace_back(l, e);
        }
    }
    int landed = 0;
    for (auto& m : miss) {
        if (landed >= o_.land) break;
        const int l = m.first, e = m.second;
        auto& of = slot_of_[(size_t) l];
        auto& owner = slot_owner_[(size_t) l];
        auto& used = slot_used_[(size_t) l];
        const int S = (int) owner.size();
        int victim = -1;
        for (int j = 0; j < S; ++j)
            if (used[(size_t) j] < tick_ && (victim < 0 || used[(size_t) j] < used[(size_t) victim])) victim = j;
        if (victim < 0) continue;
        if (owner[(size_t) victim] >= 0) {
            of[(size_t) owner[(size_t) victim]] = -1;
            h_slot_ptr_[(size_t) l * NE_ + owner[(size_t) victim]] = nullptr;
        }
        owner[(size_t) victim] = e;
        of[(size_t) e] = victim;
        used[(size_t) victim] = tick_;
        uint8_t* dst = slots_ + ((size_t) l * S + victim) * blob_;
        h_slot_ptr_[(size_t) l * NE_ + e] = dst;
        ok(cudaMemcpyAsync(dst, L_[(size_t) l].host_experts + (size_t) e * blob_, 2 * gate_bytes_ + down_bytes_, cudaMemcpyHostToDevice, cs_),
           "expert landing");
        ++landed;
    }
    if (landed) ok(cudaMemcpyAsync(slot_ptr_dev_, h_slot_ptr_, (size_t) NL_ * NE_ * 8, cudaMemcpyHostToDevice, cs_), "slot table");
}

// Self-check of the MXFP4 products (tools/ds_dspark_check.cpp): random blocks, both kernels against a host fp64 dequantisation
// (ggml's dequantize_row_mxfp4 formula). Returns the largest |gpu - ref| / sum |terms| over both kernels.
double ds_mxfp4_selftest(int n_in, int n_out, int entries, uint32_t seed) {
    const int nb = n_in / 32;
    const size_t mat = (size_t) n_out * nb * 17;
    std::vector<uint8_t> w(mat * entries);
    std::vector<float> x((size_t) entries * n_in);
    uint32_t st = seed;
    auto rnd = [&] { st = st * 1664525u + 1013904223u; return st >> 8; };
    for (size_t i = 0; i < w.size(); ++i) w[i] = (uint8_t) rnd();
    for (size_t b = 0; b < w.size() / 17; ++b) w[b * 17] = (uint8_t) (118 + rnd() % 12);   // scales 2^-10 .. 2^1
    for (auto& v : x) v = (float) ((int) (rnd() % 2001) - 1000) / 1000.f;
    static const int kv[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    std::vector<double> ref((size_t) entries * n_out), mag((size_t) entries * n_out);
    for (int e = 0; e < entries; ++e)
        for (int r = 0; r < n_out; ++r) {
            double s = 0, m = 0;
            for (int b = 0; b < nb; ++b) {
                const uint8_t* blk = &w[(size_t) e * mat + ((size_t) r * nb + b) * 17];
                const double d = std::ldexp(1.0, (int) blk[0] - 128);
                for (int j = 0; j < 16; ++j) {
                    const double a = kv[blk[1 + j] & 15] * d * x[(size_t) e * n_in + b * 32 + j];
                    const double c = kv[blk[1 + j] >> 4] * d * x[(size_t) e * n_in + b * 32 + j + 16];
                    s += a + c;
                    m += std::fabs(a) + std::fabs(c);
                }
            }
            ref[(size_t) e * n_out + r] = s;
            mag[(size_t) e * n_out + r] = m;
        }
    uint8_t* dw = nullptr;
    float *dx = nullptr, *dy = nullptr;
    const uint8_t** dp = nullptr;
    ok(cudaMalloc(&dw, w.size()), "selftest");
    ok(cudaMalloc(&dx, x.size() * 4), "selftest");
    ok(cudaMalloc(&dy, ref.size() * 4), "selftest");
    ok(cudaMalloc((void**) &dp, (size_t) entries * 3 * 8), "selftest");
    ok(cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice), "selftest");
    ok(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "selftest");
    std::vector<const uint8_t*> hp((size_t) entries * 3);
    for (int e = 0; e < entries; ++e) hp[(size_t) e * 3] = hp[(size_t) e * 3 + 1] = hp[(size_t) e * 3 + 2] = dw + (size_t) e * mat;
    ok(cudaMemcpy(dp, hp.data(), hp.size() * 8, cudaMemcpyHostToDevice), "selftest");
    double worst = 0;
    std::vector<float> y(ref.size());
    for (int k = 0; k < 2; ++k) {
        ok(cudaMemset(dy, 0, y.size() * 4), "selftest");
        if (k == 0) mxfp4_gemv_kernel<<<dim3((n_out + 7) / 8, entries), 256>>>(dp, 0, dx, 1, dy, n_in, n_out);
        else mxfp4_gemv2(dp, 2, 1, dx, 1, dy, dy, n_in, n_out, entries, nullptr);
        ok(cudaDeviceSynchronize(), "selftest");
        ok(cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost), "selftest");
        for (size_t i = 0; i < y.size(); ++i) worst = std::max(worst, std::fabs(y[i] - ref[i]) / std::max(mag[i], 1e-30));
    }
    if (entries >= 15) {   // timing of the fast kernel at the drafter's per-layer load (15 entries = 5 rows x top-3)
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0);
        cudaEventCreate(&e1);
        cudaEventRecord(e0);
        for (int it = 0; it < 10; ++it) mxfp4_gemv2(dp, 2, 1, dx, 1, dy, dy, n_in, n_out, entries, nullptr);
        cudaEventRecord(e1);
        cudaEventSynchronize(e1);
        float ms = 0;
        cudaEventElapsedTime(&ms, e0, e1);
        std::printf("mxfp4_gemv2 %d -> %d x %d entries: %.3f ms (%.0f GB/s)\n", n_in, n_out, entries, ms / 10, mat * entries / (ms / 10) / 1e6);
    }
    cudaFree(dw);
    cudaFree(dx);
    cudaFree(dy);
    cudaFree(dp);
    return worst;
}

}  // namespace kurhah
