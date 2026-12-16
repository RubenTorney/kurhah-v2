// BATCH INVARIANCE (architecture rule, docs/INVARIANCE-BATCH.fr.md): a kernel that processes T rows (T = 1..8, the speculative
// window) must give, for every row, exactly the bits it gives on that row alone (T = 1). The per-row reduction order is fixed and
// independent of T: no split-K whose slice count or order depends on T, no float atomics, no block / warp count or tile chosen from
// T that changes a row's reduction tree, no cuBLAS/CUTLASS algorithm selection, no fused/unfused switch between T = 1 and T > 1.
// T may only change how many independent accumulators run side by side. Exempt: prefill fast paths and Turbo-only code (marked
// "NOT exact"). Any change to this file: run tools/gpu_run.sh build/kurhah-batch-invariance-check (every kernel x type x T = 1..8).
// DeepSeek-V4.1 / Ornith dense projections in Q8_0 / Q5_K / Q4_K: see ds_nat.h. Kurhah's own code, transcribed from llama.cpp's
// ggml-cuda (MIT, Copyright (c) 2023-2026 The ggml authors; commit 1cbfdd014): quantize.cu quantize_q8_1, vecdotq.cuh
// vec_dot_q8_0_q8_1, vec_dot_q5_K_q8_1_impl_vmmq and vec_dot_q4_K_q8_1_impl_vmmq (with k_scale_min), mmvq.cu mul_mat_vec_q (VDR = 2, 4 warps of 32 threads; a thread walks the weight blocks of its
// row with the stride vdr * nwarps * warp_size / qi, the warps' partial sums are added in warp order into warp 0 and reduced
// with an xor butterfly). The kernels run every column through the same per-row sequence of operations (the one-token
// arithmetic); the expressions that rounding depends on (the order of the scale products, the fp32 sums) are those of the
// engine's previous kernels, and tools/ds_*_check compare the engine's outputs bit for bit. Compiled with -use_fast_math.
#include "ds_nat.h"
#include "gq_mmvq.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "cc_emulate.h"

namespace kurhah::ds {

namespace {

constexpr int QK = 256;    // values of a K-quant block
constexpr int Q8K = 32;    // values of a q8_1 block
constexpr int WARP = 32;
constexpr int WARPS = 4;
constexpr int VDR = 2;
constexpr int MAX_COLS = 8;
constexpr int QUANT_THREADS = 256;

struct Q81Block {
    half2 ds;
    int8_t qs[32];
};
struct Q80Block {
    half d;
    int8_t qs[32];
};
struct Q5KBlock {
    half2 dm;
    uint8_t scales[12];
    uint8_t qh[32];
    uint8_t qs[128];
};
struct Q4KBlock {
    half2 dm;
    uint8_t scales[12];
    uint8_t qs[128];
};
static_assert(sizeof(Q81Block) == 36 && alignof(Q81Block) == 4 && offsetof(Q81Block, qs) == 4);
static_assert(sizeof(Q80Block) == 34 && alignof(Q80Block) == 2 && offsetof(Q80Block, qs) == 2);
static_assert(sizeof(Q5KBlock) == 176 && alignof(Q5KBlock) == 4 && offsetof(Q5KBlock, scales) == 4 && offsetof(Q5KBlock, qh) == 16 &&
              offsetof(Q5KBlock, qs) == 48);
static_assert(sizeof(Q4KBlock) == 144 && alignof(Q4KBlock) == 4 && offsetof(Q4KBlock, scales) == 4 && offsetof(Q4KBlock, qs) == 16);

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int offset = WARP / 2; offset > 0; offset >>= 1) x += __shfl_xor_sync(0xffffffff, x, offset, WARP);
    return x;
}
__device__ __forceinline__ float warp_max(float x) {
#pragma unroll
    for (int offset = WARP / 2; offset > 0; offset >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffff, x, offset, WARP));
    return x;
}

// the scale and the sum of a q8_1 block are stored as fp16: clamp to the finite fp16 range first
__device__ __forceinline__ float q8_1_finite(const float v) { return fabsf(v) > 65504.0f ? copysignf(65504.0f, v) : v; }

// quantize.cu quantize_q8_1: one thread a value, one warp a block
__launch_bounds__(QUANT_THREADS, 1)
__global__ void quantize_q8_1_kernel(const float* __restrict__ x, Q81Block* __restrict__ y, int n) {
    const int i = int(blockIdx.x) * QUANT_THREADS + int(threadIdx.x);
    if (i >= n) return;   // n is a multiple of 32: only whole warps return
    const float xi = x[i];
    const float amax = warp_max(fabsf(xi));
    const float sum = warp_sum(xi);
    const float d = q8_1_finite(amax / 127.0f);
    int8_t q = 0;
    if (amax != 0.0f) {
        const float r = roundf(xi / d);
        q = (int8_t) (r > 127.0f ? 127.0f : r < -127.0f ? -127.0f : r);
    }
    y[i / Q8K].qs[i % Q8K] = q;
    if (i % Q8K == 0) y[i / Q8K].ds = make_half2(__float2half(q8_1_finite(d)), __float2half(q8_1_finite(sum)));
}

// two 16-bit loads combined (Q8_0 blocks are 34 bytes: only 2-byte aligned) = ggml get_int_b2
__device__ __forceinline__ int load_int_b2(const void* ptr, int i32) {
    const auto* x = static_cast<const uint16_t*>(ptr);
    int value = x[2 * i32] << 0;
    value |= x[2 * i32 + 1] << 16;
    return value;
}

// vec_dot_q5_K_q8_1_impl_vmmq
__device__ __forceinline__ float q5_q8_dot_impl(const int* __restrict__ vl, const int* __restrict__ vh, const int* __restrict__ u,
                                                const uint8_t* __restrict__ sc, const uint8_t* __restrict__ m, const half2& dm5,
                                                const float* __restrict__ d8) {
    float sumf_d = 0.0f;
    float sumf_m = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int vl0i = (vl[0] >> (4 * i)) & 0x0f0f0f0f;
        const int vl1i = (vl[1] >> (4 * i)) & 0x0f0f0f0f;
        const int vh0i = ((vh[0] >> i) << 4) & 0x10101010;
        const int vh1i = ((vh[1] >> i) << 4) & 0x10101010;
        const int v0i = vl0i | vh0i;
        const int v1i = vl1i | vh1i;
        const int dot1 = __dp4a(v0i, u[2 * i], __dp4a(v1i, u[2 * i + 1], 0));
        const int dot2 = __dp4a(0x01010101, u[2 * i], __dp4a(0x01010101, u[2 * i + 1], 0));
        sumf_d += d8[i] * (dot1 * sc[i]);
        sumf_m += d8[i] * (dot2 * m[i]);
    }
    const float2 dm5f = __half22float2(dm5);
    return dm5f.x * sumf_d - dm5f.y * sumf_m;
}

// vec_dot_q4_K_q8_1_impl_vmmq (commit 1cbfdd014): the 4-bit nibbles only, dm = (d, dmin) as in the Q4_K block
__device__ __forceinline__ float q4_q8_dot_impl(const int* __restrict__ v, const int* __restrict__ u, const uint8_t* __restrict__ sc,
                                                const uint8_t* __restrict__ m, const half2& dm4, const float* __restrict__ d8) {
    float sumf_d = 0.0f;
    float sumf_m = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int v0i = (v[0] >> (4 * i)) & 0x0F0F0F0F;
        const int v1i = (v[1] >> (4 * i)) & 0x0F0F0F0F;
        const int dot1 = __dp4a(v1i, u[2 * i + 1], __dp4a(v0i, u[2 * i + 0], 0));
        const int dot2 = __dp4a(0x01010101, u[2 * i + 1], __dp4a(0x01010101, u[2 * i + 0], 0));
        sumf_d += d8[i] * (dot1 * sc[i]);
        sumf_m += d8[i] * (dot2 * m[i]);   // the min times the sum of the QUANTIZED activations
    }
    const float2 dm4f = __half22float2(dm4);
    return dm4f.x * sumf_d - dm4f.y * sumf_m;
}

// Per-format iteration traits: the thread-to-block mapping (T threads share a weight block), the weight half of a dot (`load`:
// everything that depends on the weight block only) and the activation half (`apply`).
struct Q5KTraits {
    using Block = Q5KBlock;
    static constexpr int DIV = QK, T = 32 / VDR, KBY = QK / Q8K, BPI = VDR * WARPS * WARP / 32;
    __device__ static int kqs(int tid) { return VDR * (tid % (32 / VDR)); }
    struct W { int vl[2], vh[2]; uint16_t aux[2]; half2 dm; int bq8_offset; };
    __device__ static W load(const Block* __restrict__ bq5, int iqs) {
        W r;
        r.bq8_offset = 2 * ((iqs / 2) / 4);
        const int* ql = reinterpret_cast<const int*>(bq5->qs + 16 * r.bq8_offset + 4 * ((iqs / 2) % 4));
        const int* qh = reinterpret_cast<const int*>(bq5->qh + 4 * ((iqs / 2) % 4));
        r.vl[0] = ql[0];
        r.vl[1] = ql[4];
        r.vh[0] = qh[0] >> r.bq8_offset;
        r.vh[1] = qh[4] >> r.bq8_offset;
        // get_scale_min_k4 for the two sub-blocks of this thread, packed as vec_dot_q5_K_q8_1 does
        const uint16_t* scales = reinterpret_cast<const uint16_t*>(bq5->scales);
        const int j = r.bq8_offset / 2;
        const int jm = j & 1;
        const uint32_t s0 = scales[jm];
        const uint32_t s2 = scales[jm + 2];
        const uint32_t s4 = scales[jm + 4];
        const uint32_t hi = uint32_t(-int32_t(j >= 2));
        r.aux[0] = uint16_t(((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
        r.aux[1] = uint16_t(((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
        r.dm = bq5->dm;
        return r;
    }
    __device__ static float apply(const W& r, const Q81Block* __restrict__ bq8, int iqs) {
        int u[4];
        float d8[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const Q81Block* bq8i = bq8 + r.bq8_offset + i;
            d8[i] = __low2float(bq8i->ds);
            const int* q8 = reinterpret_cast<const int*>(bq8i->qs) + ((iqs / 2) % 4);
            u[2 * i] = q8[0];
            u[2 * i + 1] = q8[4];
        }
        const uint8_t* sc = reinterpret_cast<const uint8_t*>(r.aux);
        return q5_q8_dot_impl(r.vl, r.vh, u, sc, sc + 2, r.dm, d8);
    }
};

// Q4_K: the same thread-to-block mapping as Q5_K (QI4_K = QI5_K = 32); k_scale_min as in vec_dot_q4_K_q8_1
struct Q4KTraits {
    using Block = Q4KBlock;
    static constexpr int DIV = QK, T = 32 / VDR, KBY = QK / Q8K, BPI = VDR * WARPS * WARP / 32;
    __device__ static int kqs(int tid) { return VDR * (tid % (32 / VDR)); }
    struct W { int v[2]; uint16_t aux[2]; half2 dm; int bq8_offset; };
    __device__ static W load(const Block* __restrict__ bq4, int iqs) {
        W r;
        r.bq8_offset = 2 * ((iqs / 2) / 4);
        const int* q4 = reinterpret_cast<const int*>(bq4->qs + 16 * r.bq8_offset + 4 * ((iqs / 2) % 4));
        r.v[0] = q4[0];
        r.v[1] = q4[4];
        const uint16_t* scales = reinterpret_cast<const uint16_t*>(bq4->scales);
        const int j = r.bq8_offset / 2;
        const int jm = j & 1;
        const uint32_t s0 = scales[jm];
        const uint32_t s2 = scales[jm + 2];
        const uint32_t s4 = scales[jm + 4];
        const uint32_t hi = uint32_t(-int32_t(j >= 2));
        r.aux[0] = uint16_t(((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
        r.aux[1] = uint16_t(((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
        r.dm = bq4->dm;
        return r;
    }
    __device__ static float apply(const W& r, const Q81Block* __restrict__ bq8, int iqs) {
        int u[4];
        float d8[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const Q81Block* bq8i = bq8 + r.bq8_offset + i;
            d8[i] = __low2float(bq8i->ds);
            const int* q8 = reinterpret_cast<const int*>(bq8i->qs) + ((iqs / 2) % 4);
            u[2 * i] = q8[0];
            u[2 * i + 1] = q8[4];
        }
        const uint8_t* sc = reinterpret_cast<const uint8_t*>(r.aux);
        return q4_q8_dot_impl(r.v, u, sc, sc + 2, r.dm, d8);
    }
};

// Q8_0: QI8_0 = 8
struct Q80Traits {
    using Block = Q80Block;
    static constexpr int DIV = 32, T = 4, KBY = 1, BPI = 2 * WARPS * WARP / 8;
    __device__ static int kqs(int tid) { return 2 * (tid % 4); }
    struct W { int v[2]; float d0; };
    __device__ static W load(const Block* __restrict__ w, int iqs) {
        W r;
#pragma unroll
        for (int i = 0; i < 2; ++i) r.v[i] = load_int_b2(w->qs, iqs + i);
        r.d0 = w->d;
        return r;
    }
    __device__ static float apply(const W& r, const Q81Block* __restrict__ x, int iqs) {
        int sumi = 0;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int u = reinterpret_cast<const int*>(x->qs)[iqs + i];
            sumi = __dp4a(r.v[i], u, sumi);
        }
        const float d1 = __low2float(x->ds);
        return r.d0 * d1 * float(sumi);
    }
};

// mul_mat_vec_q for NCOLS columns, ROWS rows per block (each row keeps its own partial sums and reduction, so a row's result
// does not depend on ROWS), 4 warps. Column j reads the activation blocks x + j * (n_in / 32) and writes y + j * n_out.
template <typename F, int NCOLS, int ROWS>
__launch_bounds__(WARPS * WARP, (ROWS <= 2 ? 4 : 1))
__global__ void mmvq_kernel(const typename F::Block* __restrict__ w, const Q81Block* __restrict__ x, float* __restrict__ y, int n_in,
                            int n_out) {
    constexpr int BPI = F::BPI;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    const int blocks_per_row = n_in / F::DIV;
    const int x_stride = n_in / Q8K;   // q8_1 blocks per activation column
    float tmp[NCOLS][ROWS] = {};
    for (int kbx = tid / F::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * F::KBY;
        const int kqs = F::kqs(tid);
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename F::W wv = F::load(w + block, kqs);   // once per (row, block)
#pragma unroll
                for (int j = 0; j < NCOLS; ++j) tmp[j][i] += F::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[WARPS - 1][NCOLS][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < NCOLS; ++j)
#pragma unroll
            for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < NCOLS; ++j) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
#pragma unroll
            for (int l = 0; l < WARPS - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

bool is_sm86() {
    static const bool on = [] {
        int dev = 0, major = 0, minor = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) return false;
        const bool ok = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess;
        (void) cudaGetLastError();
        return ok && kurhah::cc_major_of(major) == 8 && kurhah::cc_minor_of(minor) == 6;   // KURHAH_EMULATE_CC
    }();
    return on;
}

template <typename F, int NCOLS>
void launch_n(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, cudaStream_t s) {
    const auto* w = static_cast<const typename F::Block*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const dim3 threads(WARP, WARPS);
    // rows per block: results do not depend on it. One column: 4 rows for a short K, else 1; several columns: 2, or 1 for the
    // Q8_0 projections on sm_86 (wide enough to fill the card with one row a block).
    int rows;
    if (NCOLS == 1) rows = (n_in / F::DIV < F::BPI) ? 4 : 1;
    else rows = (std::is_same_v<F, Q80Traits> && is_sm86() && n_out >= 2048 && n_in / F::DIV >= F::BPI) ? 1 : 2;
    const unsigned blocks = unsigned((std::size_t(n_out) + rows - 1) / rows);
    if constexpr (NCOLS == 1) {
        if (rows == 4) mmvq_kernel<F, 1, 4><<<blocks, threads, 0, s>>>(w, x, y, n_in, n_out);
        else mmvq_kernel<F, 1, 1><<<blocks, threads, 0, s>>>(w, x, y, n_in, n_out);
    } else {
        if (rows == 1) mmvq_kernel<F, NCOLS, 1><<<blocks, threads, 0, s>>>(w, x, y, n_in, n_out);
        else mmvq_kernel<F, NCOLS, 2><<<blocks, threads, 0, s>>>(w, x, y, n_in, n_out);
    }
}

template <typename F>
void launch(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, cudaStream_t s) {
    switch (ncols) {
        case 1: launch_n<F, 1>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 2: launch_n<F, 2>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 3: launch_n<F, 3>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 4: launch_n<F, 4>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 5: launch_n<F, 5>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 6: launch_n<F, 6>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 7: launch_n<F, 7>(weights, x_q8_1, y, n_in, n_out, s); break;
        default: launch_n<F, 8>(weights, x_q8_1, y, n_in, n_out, s); break;
    }
}

void check_shape(int n_in, int ncols, int block_elems) {
    if (n_in <= 0 || n_in % block_elems != 0) throw std::invalid_argument("ds_nat: n_in must be a positive multiple of the block size");
    if (ncols < 1 || ncols > MAX_COLS) throw std::invalid_argument("ds_nat: 1 <= n_cols <= 8");
}
void check_launch(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

// ---- Several matrices in one launch (one column): mmvq_seg_kernel -------------------------------------------------------
// The decode calls ds_nat_mmvq on small matrices (an attention group of attn_output_a: 1024 rows, 2.9 MB; attn_kv: 1.8 MB),
// where a launch costs about 3 us beyond its DRAM time (ramp-up, the last wave, the launch gap). mmvq_seg_kernel runs the
// rows of up to kDenseMaxSegs matrices of the same type and width (each with its own activation and output) in one grid:
// block b finds its segment in the cumulative block table, then runs exactly mmvq_kernel<F, 1, ROWS>'s body on that
// segment's rows. A row's operations are those of the separate launch, so each output is bitwise the separate call's.
constexpr int kDenseMaxSegs = 8;
constexpr int kDenseMcMaxCols = 4;
struct DenseSeg {
    const void* w;
    const Q81Block* x;
    float* y;
    int n_out;
    int block_end;   // cumulative blocks: blocks [previous block_end, block_end) are this segment's
};
struct DenseArgs {
    DenseSeg seg[kDenseMaxSegs];
    int n_seg;
};

// NW = 3 (a short K, n_in / F::DIV <= 6): the old block's warp 3 has no weight block (its threads' kbx = tid / 16 >= 6), so
// its partial sums are 0.0f; the block runs warps 0..2 only and adds `zero` (a launch argument, 0.0f, so the compiler
// cannot fold the add: x + 0.0f is not x for x = -0.0f) in place of warp 3's partial.
// NCOLS > 1 (a window of T = 2..4 rows): each weight block is loaded once and applied to the NCOLS activation columns
// (x + j * n_in / 32, y + j * n_out), each column with its own partial sums, the same sequence of additions and the same
// reduction as the one-column kernel: column j's output is bitwise the one-column call on column j (mmvq_kernel's scheme).
template <typename F, int NCOLS, int ROWS, int NW = WARPS>
__launch_bounds__(NW * WARP, (NCOLS * ROWS <= 2 ? 4 : 1))
__global__ void mmvq_seg_kernel(const DenseArgs a, int n_in, float zero) {
    int s = 0;
    while (s + 1 < a.n_seg && a.seg[s].block_end <= int(blockIdx.x)) ++s;
    const int blk = int(blockIdx.x) - (s ? a.seg[s - 1].block_end : 0);
    const auto* __restrict__ w = static_cast<const typename F::Block*>(a.seg[s].w);
    const Q81Block* __restrict__ x = a.seg[s].x;
    float* __restrict__ y = a.seg[s].y;
    const int n_out = a.seg[s].n_out;
    // mmvq_kernel<F, NCOLS, ROWS> with blockIdx.x -> blk
    constexpr int BPI = F::BPI;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * blk;
    const int blocks_per_row = n_in / F::DIV;
    const int x_stride = n_in / Q8K;
    float tmp[NCOLS][ROWS] = {};
    for (int kbx = tid / F::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * F::KBY;
        const int kqs = F::kqs(tid);
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename F::W wv = F::load(w + block, kqs);
#pragma unroll
                for (int j = 0; j < NCOLS; ++j) tmp[j][i] += F::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[WARPS - 1][NCOLS][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < NCOLS; ++j)
#pragma unroll
            for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < NCOLS; ++j) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
#pragma unroll
            for (int l = 0; l < WARPS - 1; ++l) tmp[j][i] += l < NW - 1 ? partial[l][j][i][threadIdx.x] : zero;
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

// KURHAH_DENSE_ROWS_SMALLK / _LARGEK (tuning only): rows per block for n_in / block < BPI and otherwise (1, 2, 4 or 8)
int dense_rows_env(const char* name, int def) {
    const char* e = std::getenv(name);
    const int v = e ? std::atoi(e) : 0;
    return (v == 1 || v == 2 || v == 4 || v == 8) ? v : def;
}

template <typename F, int NCOLS, int NW>
void seg_launch_rows(const DenseArgs& a, int n_in, int rows, int blocks, cudaStream_t s) {
    const dim3 threads(WARP, NW);
    switch (rows) {
        case 8:
            if constexpr (NCOLS == 1) {
                mmvq_seg_kernel<F, NCOLS, 8, NW><<<unsigned(blocks), threads, 0, s>>>(a, n_in, 0.0f);
                break;
            }
            [[fallthrough]];
        case 4: mmvq_seg_kernel<F, NCOLS, 4, NW><<<unsigned(blocks), threads, 0, s>>>(a, n_in, 0.0f); break;
        case 2: mmvq_seg_kernel<F, NCOLS, 2, NW><<<unsigned(blocks), threads, 0, s>>>(a, n_in, 0.0f); break;
        default: mmvq_seg_kernel<F, NCOLS, 1, NW><<<unsigned(blocks), threads, 0, s>>>(a, n_in, 0.0f); break;
    }
}

// rows per block: results do not depend on it. One column: KURHAH_DENSE_ROWS_SMALLK (2) / _LARGEK (1); 2..4 columns:
// KURHAH_DENSE_ROWS_MC_SMALLK / _MC_LARGEK (tuning only; 1, 2 or 4)
template <typename F>
void seg_launch(DenseArgs& a, int n_in, int ncols, cudaStream_t s) {
    static const int r_small = dense_rows_env("KURHAH_DENSE_ROWS_SMALLK", 2), r_large = dense_rows_env("KURHAH_DENSE_ROWS_LARGEK", 1);
    static const int m_small = std::min(4, dense_rows_env("KURHAH_DENSE_ROWS_MC_SMALLK", 2)),
                     m_large = std::min(4, dense_rows_env("KURHAH_DENSE_ROWS_MC_LARGEK", 1));
    const bool small = n_in / F::DIV < F::BPI;
    // launch_n: 4 and 1; 2 for a short K measured 3 % faster on q_b
    const int rows = ncols == 1 ? (small ? r_small : r_large) : (small ? m_small : m_large);
    int blocks = 0;
    for (int i = 0; i < a.n_seg; ++i) {
        blocks += (a.seg[i].n_out + rows - 1) / rows;
        a.seg[i].block_end = blocks;
    }
    static const int w_small = dense_rows_env("KURHAH_DENSE_SMALLK_WARPS", 2) == 4 ? 4 : 3;   // tuning only: 3 (default) or 4 warps
    const bool nw3 = !std::is_same_v<F, Q80Traits> && n_in / F::DIV <= 6 && w_small == 3;
    switch (ncols) {
#define DS_SEG(NC)                                                    \
    case NC:                                                          \
        if (nw3) seg_launch_rows<F, NC, 3>(a, n_in, rows, blocks, s); \
        else seg_launch_rows<F, NC, WARPS>(a, n_in, rows, blocks, s); \
        break;
        DS_SEG(1) DS_SEG(2) DS_SEG(3) DS_SEG(4)
#undef DS_SEG
        default: throw std::invalid_argument("ds_nat: seg_launch takes 1..4 columns");
    }
}

// KURHAH_DENSE_MC=0: a window of 2..4 rows takes the earlier calls (mmvq_kernel, one launch per matrix); default: the fused
// launches of the one-column path with 2..4 columns per weight read. The same bits either way.
bool dense_mc_on(int n_cols) {
    static const bool on = [] { const char* e = std::getenv("KURHAH_DENSE_MC"); return !(e && std::atoi(e) == 0); }();
    return on && n_cols >= 2 && n_cols <= kDenseMcMaxCols;
}

// Token embedding in Q5_K or Q4_K: one block of 256 threads per token; each value is the reference's dequantize_row_q5_K / _q4_K value (fp16 d and
// dmin read as two bytes each, like the Q8_0 lookup in ds_hc.cu), written to the 4 hyper-connection streams.
constexpr int kHcStreams = 4;
constexpr int kEmbedThreads = 256;
template <typename B>
__device__ __forceinline__ float embed_value(const uint8_t* b, float d, float dmin, int i);
template <>
__device__ __forceinline__ float embed_value<Q5KBlock>(const uint8_t* b, float d, float dmin, int i) { return ds_nat_q5k_value(b, d, dmin, i); }
template <>
__device__ __forceinline__ float embed_value<Q4KBlock>(const uint8_t* b, float d, float dmin, int i) { return ds_nat_q4k_value(b, d, dmin, i); }

template <typename B>
__global__ void __launch_bounds__(kEmbedThreads) embed_k_kernel(const uint8_t* __restrict__ table, const int32_t* __restrict__ tokens,
                                                                int n_embd, int n_vocab, float* __restrict__ out) {
    const int t = blockIdx.x;
    const int tok = tokens[t];
    const bool ok = tok >= 0 && tok < n_vocab;
    const uint8_t* row = table + std::size_t(ok ? tok : 0) * std::size_t(n_embd / QK) * sizeof(B);
    for (int i = threadIdx.x; i < n_embd; i += kEmbedThreads) {
        float v = 0.0f;
        if (ok) {
            const uint8_t* b = row + std::size_t(i / QK) * sizeof(B);
            __half_raw hd, hm;
            hd.x = (unsigned short) (b[0] | (b[1] << 8));
            hm.x = (unsigned short) (b[2] | (b[3] << 8));
            v = embed_value<B>(b, __half2float(__half(hd)), __half2float(__half(hm)), i % QK);
        }
        for (int s = 0; s < kHcStreams; ++s) out[(std::size_t(t) * kHcStreams + s) * n_embd + i] = v;
    }
}

// Token embedding in Q6_K (the UD-IQ1_S v3.1 file's): ggml's dequantize_row_q6_K value, d * sc * q in that order (float, left to right);
// block_q6_K = ql[128], qh[64], scales[16] (int8), d (fp16 at byte 208).
__device__ __forceinline__ float embed_q6k_value(const uint8_t* b, int i) {
    const int half = i >> 7, r = i & 127, l = r & 31, quad = r >> 5;
    const uint8_t* ql = b + half * 64;
    const uint8_t* qh = b + 128 + half * 32;
    const int8_t* sc = (const int8_t*) (b + 192) + half * 8;
    __half_raw hd;
    hd.x = (unsigned short) (b[208] | (b[209] << 8));
    const float d = __half2float(__half(hd));
    const int lo = ql[l + (quad & 1) * 32];
    const int q = ((quad < 2 ? (lo & 0xF) : (lo >> 4)) | (((qh[l] >> (quad * 2)) & 3) << 4)) - 32;
    return (d * (float) sc[(l >> 4) + quad * 2]) * (float) q;
}

__global__ void __launch_bounds__(kEmbedThreads) embed_q6k_kernel(const uint8_t* __restrict__ table, const int32_t* __restrict__ tokens,
                                                                  int n_embd, int n_vocab, float* __restrict__ out) {
    const int t = blockIdx.x;
    const int tok = tokens[t];
    const bool ok = tok >= 0 && tok < n_vocab;
    const uint8_t* row = table + std::size_t(ok ? tok : 0) * std::size_t(n_embd / QK) * 210;
    for (int i = threadIdx.x; i < n_embd; i += kEmbedThreads) {
        const float v = ok ? embed_q6k_value(row + std::size_t(i / QK) * 210, i % QK) : 0.0f;
        for (int s = 0; s < kHcStreams; ++s) out[(std::size_t(t) * kHcStreams + s) * n_embd + i] = v;
    }
}

}  // namespace

void ds_nat_embed_q5_k(const void* table, const int32_t* tokens, int n_tok, int n_embd, int n_vocab, float* R, cudaStream_t s) {
    if (n_tok <= 0) return;
    if (n_embd <= 0 || n_embd % QK != 0) throw std::invalid_argument("ds_nat_embed_q5_k: n_embd must be a multiple of 256");
    embed_k_kernel<Q5KBlock><<<n_tok, kEmbedThreads, 0, s>>>(static_cast<const uint8_t*>(table), tokens, n_embd, n_vocab, R);
    check_launch("ds_nat_embed_q5_k");
}

void ds_nat_embed_q4_k(const void* table, const int32_t* tokens, int n_tok, int n_embd, int n_vocab, float* R, cudaStream_t s) {
    if (n_tok <= 0) return;
    if (n_embd <= 0 || n_embd % QK != 0) throw std::invalid_argument("ds_nat_embed_q4_k: n_embd must be a multiple of 256");
    embed_k_kernel<Q4KBlock><<<n_tok, kEmbedThreads, 0, s>>>(static_cast<const uint8_t*>(table), tokens, n_embd, n_vocab, R);
    check_launch("ds_nat_embed_q4_k");
}

void ds_nat_embed_q6_k(const void* table, const int32_t* tokens, int n_tok, int n_embd, int n_vocab, float* R, cudaStream_t s) {
    if (n_tok <= 0) return;
    if (n_embd <= 0 || n_embd % QK != 0) throw std::invalid_argument("ds_nat_embed_q6_k: n_embd must be a multiple of 256");
    embed_q6k_kernel<<<n_tok, kEmbedThreads, 0, s>>>(static_cast<const uint8_t*>(table), tokens, n_embd, n_vocab, R);
    check_launch("ds_nat_embed_q6_k");
}

std::size_t ds_nat_q8_1_bytes(int n_in, int n_cols) {
    // a size, column-agnostic like the quantizer (the wide product and the prompt path take more than 8 columns)
    if (n_in <= 0 || n_in % Q8K != 0 || n_cols < 1) throw std::invalid_argument("ds_nat_q8_1_bytes: n_in % 32 == 0, n_cols >= 1");
    return std::size_t(n_cols) * std::size_t(n_in / Q8K) * sizeof(Q81Block);
}

void ds_nat_quantize_q8_1(const float* x, void* q8, int n_in, int n_cols, cudaStream_t s) {
    // the quantizer is column-agnostic (any n_cols; the prompt path quantizes 8 or more columns at once)
    if (n_in <= 0 || n_in % Q8K != 0 || n_cols < 1) throw std::invalid_argument("ds_nat_quantize_q8_1: n_in % 32 == 0, n_cols >= 1");
    const int n_total = n_in * n_cols;
    const unsigned blocks = unsigned((std::size_t(n_total) + QUANT_THREADS - 1) / QUANT_THREADS);
    quantize_q8_1_kernel<<<blocks, QUANT_THREADS, 0, s>>>(x, static_cast<Q81Block*>(q8), n_total);
    check_launch("ds_nat_quantize_q8_1");
}

namespace {
int g_dense_mode = -1;
bool dense_env_new() {
    static const bool on = [] {
        const char* e = std::getenv("KURHAH_DENSE_GEMV");
        return !(e && std::string(e) == "old");
    }();
    return on;
}
}  // namespace

void ds_dense_gemv_set_mode(int mode) { g_dense_mode = mode; }
bool ds_dense_gemv_new() { return g_dense_mode < 0 ? dense_env_new() : g_dense_mode == 1; }
bool ds_dense_mc_on(int n_cols) { return dense_mc_on(n_cols); }

bool ds_nat_mmvq_supported(int ggml_type) { return ggml_type == 8 || ggml_type == 12 || ggml_type == 13; }

// Every other type of the generic tier (src/gq_mmvq.h: Q4_0 .. IQ1_M, MXFP4) goes through llama.cpp's own MMVQ arithmetic (gq_mmvq),
// reading the same q8_1 activations: the Q81Block is block_q8_1, and a column starts every n_in / 32 blocks, the stride gq_mmvq
// expects whenever n_in is a multiple of 512 (it pads each column to 512 values); the other widths run one column per call.
static bool gq_fallback(int t) { return t != 8 && t != 12 && t != 13 && gq::gq_mmvq_supported(t); }
bool ds_nat_any_supported(int ggml_type) { return ds_nat_mmvq_supported(ggml_type) || gq_fallback(ggml_type); }

static void gq_dense(int t, const void* w, const void* q8, float* y, int n_in, int n_out, int n_cols, bool wide, cudaStream_t s) {
    if (n_in <= 0 || n_out <= 0 || n_cols <= 0) throw std::invalid_argument("ds_nat (generic tier): bad shape");
    if (n_in % 512 == 0) {
        if (wide) gq::gq_mmvq_wide(t, w, q8, y, n_in, n_out, n_cols, nullptr, s);
        else gq::gq_mmvq(t, w, q8, y, n_in, n_out, n_cols, nullptr, s);
        return;
    }
    const std::size_t col_bytes = std::size_t(n_in / Q8K) * sizeof(Q81Block);
    for (int c = 0; c < n_cols; ++c)
        gq::gq_mmvq(t, w, static_cast<const char*>(q8) + c * col_bytes, y + std::size_t(c) * n_out, n_in, n_out, 1, nullptr, s);
}

std::size_t ds_nat_weight_bytes(int ggml_type, int n_in, int n_out) {
    if (gq_fallback(ggml_type)) return gq::gq_weight_bytes(ggml_type, n_in, n_out);
    int elems, bytes;
    if (ggml_type == 8) { elems = 32; bytes = 34; }
    else if (ggml_type == 12) { elems = 256; bytes = 144; }
    else if (ggml_type == 13) { elems = 256; bytes = 176; }
    else throw std::invalid_argument("ds_nat: unsupported GGML type " + std::to_string(ggml_type) + " (Q8_0, Q5_K and Q4_K only)");
    check_shape(n_in, 1, elems);
    if (n_out <= 0) throw std::invalid_argument("ds_nat: n_out must be positive");
    return std::size_t(n_in / elems) * bytes * std::size_t(n_out);
}

void ds_nat_mmvq(int ggml_type, const void* weights, const void* q8, float* y, int n_in, int n_out, int n_cols, cudaStream_t s) {
    if (n_out <= 0) throw std::invalid_argument("ds_nat: n_out must be positive");
    if (gq_fallback(ggml_type)) {
        gq_dense(ggml_type, weights, q8, y, n_in, n_out, n_cols, false, s);
        check_launch("ds_nat_mmvq (generic tier)");
        return;
    }
    if (ggml_type == 8) {
        check_shape(n_in, n_cols, 32);
        launch<Q80Traits>(weights, q8, y, n_in, n_out, n_cols, s);
    } else if ((ggml_type == 12 || ggml_type == 13) && n_cols == 1 && n_in > 0 && n_in % QK == 0 && n_in / QK < Q4KTraits::BPI &&
               ds_dense_gemv_new()) {   // a short K (q_b, the indexer's q_b: 1280): 2 rows per block (seg_launch), not 4
        check_shape(n_in, n_cols, QK);
        DenseArgs a{};
        a.seg[0] = DenseSeg{weights, static_cast<const Q81Block*>(q8), y, n_out, 0};
        a.n_seg = 1;
        if (ggml_type == 12) seg_launch<Q4KTraits>(a, n_in, 1, s);
        else seg_launch<Q5KTraits>(a, n_in, 1, s);
    } else if (ds_nat_mmvq_supported(ggml_type) && ds_dense_gemv_new() && dense_mc_on(n_cols)) {   // 2..4 columns: one weight read
        check_shape(n_in, n_cols, ggml_type == 8 ? 32 : QK);
        DenseArgs a{};
        a.seg[0] = DenseSeg{weights, static_cast<const Q81Block*>(q8), y, n_out, 0};
        a.n_seg = 1;
        if (ggml_type == 8) seg_launch<Q80Traits>(a, n_in, n_cols, s);
        else if (ggml_type == 12) seg_launch<Q4KTraits>(a, n_in, n_cols, s);
        else seg_launch<Q5KTraits>(a, n_in, n_cols, s);
    } else if (ggml_type == 12) {
        check_shape(n_in, n_cols, QK);
        launch<Q4KTraits>(weights, q8, y, n_in, n_out, n_cols, s);
    } else if (ggml_type == 13) {
        check_shape(n_in, n_cols, QK);
        launch<Q5KTraits>(weights, q8, y, n_in, n_out, n_cols, s);
    } else {
        throw std::invalid_argument("ds_nat: unsupported GGML type " + std::to_string(ggml_type) + " (Q8_0, Q5_K and Q4_K only)");
    }
    check_launch("ds_nat_mmvq");
}

void ds_nat_mmvq_multi(int ggml_type, int n_in, const DsNatSeg* segs, int n_seg, int n_cols, cudaStream_t s) {
    if (n_seg <= 0) return;
    if ((n_cols == 1 || dense_mc_on(n_cols)) && n_seg > 1 && n_seg <= kDenseMaxSegs && ds_dense_gemv_new() &&
        ds_nat_mmvq_supported(ggml_type)) {
        check_shape(n_in, n_cols, ggml_type == 8 ? 32 : QK);
        DenseArgs a{};
        for (int i = 0; i < n_seg; ++i) {
            if (segs[i].n_out <= 0) throw std::invalid_argument("ds_nat_mmvq_multi: n_out must be positive");
            a.seg[i] = DenseSeg{segs[i].w, static_cast<const Q81Block*>(segs[i].q8), segs[i].y, segs[i].n_out, 0};
        }
        a.n_seg = n_seg;
        if (ggml_type == 8) seg_launch<Q80Traits>(a, n_in, n_cols, s);
        else if (ggml_type == 12) seg_launch<Q4KTraits>(a, n_in, n_cols, s);
        else seg_launch<Q5KTraits>(a, n_in, n_cols, s);
        check_launch("ds_nat_mmvq_multi");
        return;
    }
    for (int i = 0; i < n_seg; ++i) ds_nat_mmvq(ggml_type, segs[i].w, segs[i].q8, segs[i].y, n_in, segs[i].n_out, n_cols, s);
}

// The prompt path's wide form: 32 columns per weight pass (each column's operations unchanged: bitwise ds_nat_mmvq), the
// remainder through the 1..8 column launches. Any n_cols.
void ds_nat_mmvq_wide(int ggml_type, const void* weights, const void* q8, float* y, int n_in, int n_out, int n_cols, cudaStream_t s) {
    if (n_out <= 0 || n_cols <= 0) throw std::invalid_argument("ds_nat_mmvq_wide: bad shape");
    if (gq_fallback(ggml_type)) {
        gq_dense(ggml_type, weights, q8, y, n_in, n_out, n_cols, true, s);
        check_launch("ds_nat_mmvq_wide (generic tier)");
        return;
    }
    if (ggml_type != 8 && ggml_type != 12 && ggml_type != 13) throw std::invalid_argument("ds_nat_mmvq_wide: Q8_0, Q5_K and Q4_K only");
    const int div = ggml_type == 8 ? 32 : QK;
    if (n_in <= 0 || n_in % div != 0) throw std::invalid_argument("ds_nat_mmvq_wide: n_in");
    const std::size_t col_blocks = std::size_t(n_in / Q8K);
    const auto* x = static_cast<const Q81Block*>(q8);
    const dim3 threads(WARP, WARPS);
    int c = 0;
    for (; c + 32 <= n_cols; c += 32) {
        if (ggml_type == 8)
            mmvq_kernel<Q80Traits, 32, 1><<<unsigned(n_out), threads, 0, s>>>(static_cast<const Q80Block*>(weights), x + c * col_blocks,
                                                                               y + std::size_t(c) * n_out, n_in, n_out);
        else if (ggml_type == 12)
            mmvq_kernel<Q4KTraits, 32, 1><<<unsigned(n_out), threads, 0, s>>>(static_cast<const Q4KBlock*>(weights), x + c * col_blocks,
                                                                               y + std::size_t(c) * n_out, n_in, n_out);
        else
            mmvq_kernel<Q5KTraits, 32, 1><<<unsigned(n_out), threads, 0, s>>>(static_cast<const Q5KBlock*>(weights), x + c * col_blocks,
                                                                               y + std::size_t(c) * n_out, n_in, n_out);
    }
    for (; c < n_cols; c += MAX_COLS) {
        const int n = std::min(MAX_COLS, n_cols - c);
        if (ggml_type == 8) launch<Q80Traits>(weights, x + c * col_blocks, y + std::size_t(c) * n_out, n_in, n_out, n, s);
        else if (ggml_type == 12) launch<Q4KTraits>(weights, x + c * col_blocks, y + std::size_t(c) * n_out, n_in, n_out, n, s);
        else launch<Q5KTraits>(weights, x + c * col_blocks, y + std::size_t(c) * n_out, n_in, n_out, n, s);
    }
    check_launch("ds_nat_mmvq_wide");
}

}  // namespace kurhah::ds
