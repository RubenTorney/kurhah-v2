// DeepSeek V4.1 Flash prompt-path experts: see ds_prefill_experts.h. Kurhah's own code (the MMQ kernel it launches is
// llama.cpp's ggml-cuda mmq.cuh, vendored unmodified; ds_pf_mmq.cuh documents the fixed summation order).
// Compiled like ggml-cuda (--extended-lambda -use_fast_math); the SwiGLU intrinsics are spelled out.
#include "ds_prefill_experts.h"

#include <algorithm>
#include <numeric>
#include <cstdlib>
#include <stdexcept>

#include "common.cuh"
#include "ds_pf_mmq.cuh"
#include "quantize.cuh"

namespace kurhah::ds {

// per-type units (ds_pf_mmq_<type>.cu)
#define DS_PF_DECL(NAME)                                                         \
    cudaError_t pf_mmq_##NAME(int J, const PfMmqArgs& a, cudaStream_t s);         \
    size_t pf_mmq_##NAME##_smem(int J);
DS_PF_DECL(iq1_s)
DS_PF_DECL(iq2_xxs)
DS_PF_DECL(iq2_xs)
DS_PF_DECL(iq2_s)
DS_PF_DECL(iq3_xxs)
DS_PF_DECL(q2_k)
#undef DS_PF_DECL

namespace {

[[noreturn]] void fail(const std::string& m) { throw std::runtime_error("ds prefill experts: " + m); }
void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) fail(std::string(what) + ": " + cudaGetErrorString(e));
}
int64_t pad512(int64_t n) { return (n + 511) / 512 * 512; }
size_t al256(size_t n) { return (n + 255) & ~size_t(255); }

size_t blk_bytes(int t) {
    switch (t) {
        case 19: return 50;
        case 16: return 66;
        case 17: return 74;
        case 22: return 82;
        case 18: return 98;
        case 10: return 84;
        case 29: return 56;   // IQ1_M: sizes only; no MMQ unit (see type_ok)
        default: return 0;
    }
}

// The MMQ types. IQ1_M (29) is absent on purpose: llama.cpp's mmq.cuh has no IQ1_M tile loader or config, so the
// prompt path takes the Exact mode for it (glm_expert_grouped, the decode kernels, as for any type without MMQ).
bool type_ok(int t) { return t == 19 || t == 16 || t == 17 || t == 22 || t == 18 || t == 10; }

cudaError_t mmq_launch(int type, int J, const PfMmqArgs& a, cudaStream_t s) {
    switch (type) {
        case 19: return pf_mmq_iq1_s(J, a, s);
        case 16: return pf_mmq_iq2_xxs(J, a, s);
        case 17: return pf_mmq_iq2_xs(J, a, s);
        case 22: return pf_mmq_iq2_s(J, a, s);
        case 18: return pf_mmq_iq3_xxs(J, a, s);
        case 10: return pf_mmq_q2_k(J, a, s);
        default: return cudaErrorInvalidValue;
    }
}
size_t mmq_smem(int type, int J) {
    switch (type) {
        case 19: return pf_mmq_iq1_s_smem(J);
        case 16: return pf_mmq_iq2_xxs_smem(J);
        case 17: return pf_mmq_iq2_xs_smem(J);
        case 22: return pf_mmq_iq2_s_smem(J);
        case 18: return pf_mmq_iq3_xxs_smem(J);
        case 10: return pf_mmq_q2_k_smem(J);
        default: return 0;
    }
}

// llama.cpp's tile choice (mul_mat_q_switch_J) restricted to the instantiated widths: the first J with the fewest tiles
// along the activation direction among those whose shared memory fits. The choice only changes speed, never a bit.
int pick_j(int type, int64_t max_rows, int forced) {
    if (forced > 0) {
        if (mmq_smem(type, forced) == 0) fail("tile width " + std::to_string(forced) + " does not exist or does not fit for type " + std::to_string(type));
        return forced;
    }
    int best = 0;
    int64_t best_tiles = INT64_MAX;
    for (int i = 0; i < kPfNJ; ++i) {
        const int J = kPfJ[i];
        if (mmq_smem(type, J) == 0) continue;
        const int64_t t = (max_rows + J - 1) / J;
        if (t < best_tiles) {
            best = J;
            best_tiles = t;
        }
    }
    if (best == 0) fail("no MMQ tile fits the device for type " + std::to_string(type));
    return best;
}

// h = silu(min(g, L)) * clamp(u, -L, L) over gu rows [gate (n_ff) | up (n_ff)]; llama.cpp CUDA's formulas
// (ggml_cuda_op_swiglu_clamp_single: silu = x / (1 + expf(-x)) under -use_fast_math, the product rounded on its own).
__global__ void swiglu_clamp_kernel(const float* __restrict__ gu, float* __restrict__ h, long long total, int n_ff, float lim) {
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (long long) gridDim.x * blockDim.x) {
        const long long r = i / n_ff, k = i % n_ff;
        float g = gu[r * 2 * (long long) n_ff + k], u = gu[r * 2 * (long long) n_ff + n_ff + k];
        g = lim < g ? lim : g;
        u = u < -lim ? -lim : (lim < u ? lim : u);
        const float s = __fdividef(g, 1.0f + __expf(-g));
        h[i] = __fmul_rn(s, u);
    }
}

__global__ void iota_kernel(int32_t* d, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) d[i] = (int32_t) i;
}

__global__ void group_table_kernel(unsigned long long* ptr, int32_t* n_groups, unsigned long long base, unsigned long long stride, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) ptr[i] = base + stride * (unsigned long long) i;
    if (i == 0) *n_groups = n;
}

void launch_swiglu(const float* gu, float* h, int64_t rows, int n_ff, float lim, cudaStream_t s) {
    const long long total = (long long) rows * n_ff;
    if (total <= 0) return;
    const long long blocks = (total + 255) / 256;
    swiglu_clamp_kernel<<<(unsigned) std::min<long long>(blocks, 65535ll * 16), 256, 0, s>>>(gu, h, total, n_ff, lim);
    ck(cudaGetLastError(), "swiglu_clamp");
}

// activations of `rows` entries (row r = x[ids[r]]) rounded to q8_1_mmq for weights of `type`
void quantize_mmq(const float* x, const int32_t* ids, void* xq, int type, int64_t cols, int64_t ld, int64_t rows, cudaStream_t s) {
    if (rows <= 0) return;
    quantize_mmq_q8_1_cuda(x, ids, xq, (ggml_type) type, cols, ld, rows * ld, rows * ld, pad512(cols), rows, 1, 1, s);
    ck(cudaGetLastError(), "quantize_mmq_q8_1");
}

size_t q8_mmq_bytes(int64_t rows, int64_t cols) {
    return (size_t) rows * (size_t) pad512(cols) * sizeof(block_q8_1_mmq) / (4 * QK8_1) + 128 * sizeof(block_q8_1_mmq);
}

}  // namespace

bool pf_mmq_supported(int gu_type, int d_type, int64_t n_embd, int64_t n_ff) noexcept {
    return type_ok(gu_type) && type_ok(d_type) && n_embd > 0 && n_ff > 0 && n_embd % 256 == 0 && n_ff % 256 == 0 &&
           (2 * n_ff) % 128 == 0 && n_embd % 128 == 0 && glm::glm_expert_supported(gu_type, d_type, n_embd, n_ff);
}

size_t pf_workspace_bytes(const PfConfig& c) {
    const GlmExpertLayout& L = c.L;
    const int64_t R = std::max<int64_t>(c.cap_rows, 1);
    if (c.mode == PfMode::Exact)
        return al256(glm::glm_expert_scratch_bytes(R, L.n_ff)) + al256((size_t) std::max(c.cap_slots, 1) * 8) + 256;
    return al256(q8_mmq_bytes(R, L.n_embd)) + al256((size_t) R * 2 * L.n_ff * 4) + al256((size_t) R * L.n_ff * 4) +
           al256(q8_mmq_bytes(R, L.n_ff)) + al256((size_t) R * 4);
}

size_t pf_q8_1_bytes(int64_t tokens, int64_t n_embd) { return (size_t) tokens * (size_t) (n_embd / QK8_1) * sizeof(block_q8_1); }

void pf_quantize_q8_1(const float* x, int64_t tokens, int64_t n_embd, void* xq, cudaStream_t s) {
    if (tokens <= 0) return;
    if (n_embd % QK8_1 != 0) fail("pf_quantize_q8_1: n_embd must be a multiple of 32");
    // ne0 = n_embd: the kernel's output pitch, so the rows are contiguous (llama.cpp pads to 512; the decode kernels read
    // token t at block t * n_embd / 32)
    quantize_row_q8_1_cuda(x, nullptr, xq, GGML_TYPE_F32, n_embd, n_embd, n_embd * tokens, n_embd * tokens, n_embd, tokens, 1, 1, s);
    ck(cudaGetLastError(), "quantize_row_q8_1");
}

size_t pf_slot_stride(const GlmExpertLayout& L) {
    const size_t a = blk_bytes(L.gu_type), b = blk_bytes(L.d_type);
    size_t m = a ? a : 1;
    for (size_t f : {b ? b : size_t(1), size_t(16)}) m = m / std::gcd(m, f) * f;
    return (L.bytes + m - 1) / m * m;
}

std::vector<PfSlotRun> pf_split_runs(const std::vector<const uint8_t*>& blobs, const GlmExpertLayout& L, int max_slots) {
    // the MMQ kernel indexes slot e at x + e * stride_blocks blocks of the matrix' own type: the stride must be a multiple
    // of the gate/up block size AND of the down block size (one stride serves both products)
    const size_t a = blk_bytes(L.gu_type), b = blk_bytes(L.d_type);
    std::vector<PfSlotRun> runs;
    size_t i = 0;
    while (i < blobs.size()) {
        PfSlotRun r;
        r.first = (int) i;
        r.n = 1;
        if (i + 1 < blobs.size() && blobs[i + 1] > blobs[i]) {
            const size_t st = (size_t) (blobs[i + 1] - blobs[i]);
            if (a && b && st % a == 0 && st % b == 0) {
                size_t j = i + 1;
                while (j < blobs.size() && (int) (j - i) < max_slots && blobs[j] == blobs[i] + (j - i) * st) ++j;
                r.n = (int) (j - i);
                r.stride = st;
            }
        }
        if (r.n == 1) r.stride = L.bytes;
        runs.push_back(r);
        i += (size_t) r.n;
    }
    return runs;
}

PfExperts::PfExperts(const PfConfig& c, void* workspace, size_t workspace_bytes) : c_(c) {
    const GlmExpertLayout& L = c_.L;
    if (c_.cap_rows <= 0) fail("cap_rows must be positive");
    if (c_.mode == PfMode::Mmq && !pf_mmq_supported(L.gu_type, L.d_type, L.n_embd, L.n_ff))
        fail("type pair / dimensions not covered by the MMQ mode");
    if (c_.mode == PfMode::Exact && !glm::glm_expert_supported(L.gu_type, L.d_type, L.n_embd, L.n_ff))
        fail("type pair / dimensions not covered by the decode kernels");
    if (workspace_bytes < pf_workspace_bytes(c_)) fail("workspace too small");
    if ((uintptr_t) workspace % 256 != 0) fail("workspace must be 256-byte aligned");
    ws_ = (uint8_t*) workspace;
    const int64_t R = c_.cap_rows;
    size_t off = 0;
    auto take = [&](size_t n) {
        void* p = ws_ + off;
        off += al256(n);
        return p;
    };
    if (c_.mode == PfMode::Exact) {
        scratch_ = take(glm::glm_expert_scratch_bytes(R, L.n_ff));
        grp_ptr_ = (unsigned long long*) take((size_t) std::max(c_.cap_slots, 1) * 8);
        n_groups_ = (int32_t*) take(4);
    } else {
        xq_ = take(q8_mmq_bytes(R, L.n_embd));
        gu_ = (float*) take((size_t) R * 2 * L.n_ff * 4);
        h_ = (float*) take((size_t) R * L.n_ff * 4);
        hq_ = take(q8_mmq_bytes(R, L.n_ff));
        iota_ = (int32_t*) take((size_t) R * 4);
        iota_kernel<<<(unsigned) ((R + 255) / 256), 256>>>(iota_, R);
        ck(cudaGetLastError(), "iota");
        ck(cudaStreamSynchronize(nullptr), "iota sync");
    }
}

PfExperts::~PfExperts() = default;

void PfExperts::run(const PfRun& r, cudaStream_t s) {
    const GlmExpertLayout& L = c_.L;
    if (r.rows <= 0 || r.n_slots <= 0) return;
    if (r.rows > c_.cap_rows) fail("run carries more rows than cap_rows");
    if (r.n_slots > std::max(c_.cap_slots, 1) && c_.mode == PfMode::Exact) fail("run carries more slots than cap_slots");
    if (!r.base || !r.bounds || !r.row_tok || !r.row_dst || !r.out) fail("incomplete run");

    if (c_.mode == PfMode::Exact) {
        if (!r.x_q8_1) fail("Exact mode needs x_q8_1");
        group_table_kernel<<<(unsigned) ((r.n_slots + 127) / 128), 128, 0, s>>>(grp_ptr_, n_groups_, (unsigned long long) r.base,
                                                                              (unsigned long long) r.stride, r.n_slots);
        ck(cudaGetLastError(), "group table");
        glm::glm_expert_grouped(L, grp_ptr_, r.bounds, n_groups_, r.row_dst, r.row_tok, r.n_slots, r.rows, r.x_q8_1, scratch_, r.out, s,
                                c_.clamp, 0, glm::SwigluExp::Llama, glm::MmvqOrder::Moe);
        return;
    }

    if (!r.x) fail("Mmq mode needs x");
    if (r.stride % (size_t) 2 != 0) fail("slot stride must be even");
    const int J = pick_j(L.gu_type, std::max<int64_t>(r.max_rows, 1), c_.tile_j);
    const int Jd = pick_j(L.d_type, std::max<int64_t>(r.max_rows, 1), c_.tile_j);
    last_j_ = J;

    // gate | up: one product over the 2 n_ff rows [gate rows | up rows] of each blob (same type, contiguous in the blob)
    quantize_mmq(r.x, r.row_tok, xq_, L.gu_type, L.n_embd, L.n_embd, r.rows, s);
    PfMmqArgs a;
    a.x = (const char*) r.base;
    a.y = (const int*) xq_;
    a.ids_dst = iota_;
    a.bounds = r.bounds;
    a.dst = gu_;
    a.ncols_x = L.n_embd;
    a.nrows_x = 2 * L.n_ff;
    a.total_rows = r.rows;
    a.stride_row_x = L.n_embd / 256;   // blocks per row (qk = 256 for every type here)
    a.nrows_dst = 2 * L.n_ff;
    a.n_exp = r.n_slots;
    a.stride_expert_blocks = 0;
    a.max_rows = std::max<int64_t>(r.max_rows, 1);
    const size_t tg = blk_bytes(L.gu_type);
    if (r.n_slots > 1 && r.stride % tg != 0) fail("slot stride is not a multiple of the gate/up block size");
    a.stride_expert_blocks = (int64_t) (r.stride / tg);
    ck(mmq_launch(L.gu_type, J, a, s), "gate/up MMQ");
    if (r.stage_limit == 1) return;

    launch_swiglu(gu_, h_, r.rows, (int) L.n_ff, c_.clamp, s);
    if (r.stage_limit == 2) return;

    quantize_mmq(h_, nullptr, hq_, L.d_type, L.n_ff, L.n_ff, r.rows, s);
    if (r.stage_limit == 3) return;
    PfMmqArgs d = a;
    d.x = (const char*) (r.base + L.down_off);
    d.y = (const int*) hq_;
    d.ids_dst = r.row_dst;
    d.dst = r.out;
    d.ncols_x = L.n_ff;
    d.nrows_x = L.n_embd;
    d.stride_row_x = L.n_ff / 256;
    d.nrows_dst = L.n_embd;
    const size_t td = blk_bytes(L.d_type);
    if (r.n_slots > 1 && r.stride % td != 0) fail("slot stride is not a multiple of the down block size");
    d.stride_expert_blocks = (int64_t) (r.stride / td);
    ck(mmq_launch(L.d_type, Jd, d, s), "down MMQ");
}

}  // namespace kurhah::ds
