// BATCH INVARIANCE (architecture rule, docs/INVARIANCE-BATCH.fr.md): a kernel that processes T rows (T = 1..8, the speculative
// window) must give, for every row, exactly the bits it gives on that row alone (T = 1). The per-row reduction order is fixed and
// independent of T: no split-K whose slice count or order depends on T, no float atomics, no block / warp count or tile chosen from
// T that changes a row's reduction tree, no cuBLAS/CUTLASS algorithm selection, no fused/unfused switch between T = 1 and T > 1.
// T may only change how many independent accumulators run side by side. Exempt: prefill fast paths and Turbo-only code (marked
// "NOT exact"). Any change to this file: run tools/gpu_run.sh build/kurhah-batch-invariance-check (every kernel x type x T = 1..8).
// Generic quant kernels, P1 (see gq_mmvq.h). Compiled with -use_fast_math, as the reference ggml-cuda (CMakeLists.txt).
// Transcribed from llama.cpp tree 1cbfdd014 (MIT, Copyright (c) 2023-2026 The ggml authors): ggml-cuda/quantize.cu
// quantize_q8_1 (one column per blockIdx.y, rows padded to MATRIX_ROW_PADDING = 512), ggml-cuda/mmvq.cu mul_mat_vec_q for
// ncols_dst = 1 on sm_86 (MMVQ_PARAMETERS_GENERIC: nwarps 4; rows per block 4 for a short K (should_use_small_k, the
// iq3 exclusion of the Turing+ rule), else 2 for Q2_K / Q3_K / IQ1_S / IQ1_M, else 1; the dot products are the vendored
// vecdotq.cuh through gq_vecdot.cuh), and ggml-cuda/common.cuh warp_reduce_sum / warp_reduce_max.
//
// Arithmetic of one row (identical for every knob setting): thread tid = 32 * warp + lane of the row's 4-warp group walks
// the blocks kbx = tid / (qi / vdr) + k * blocks_per_iter with kqs = vdr * (tid % (qi / vdr)) and accumulates vec_dot;
// the four warps' partial sums are added into warp 0 in warp order (((t0 + t1) + t2) + t3), then an xor butterfly over the
// 32 lanes gives the row. A CTA holds rows_per_block such groups, each with its own shared memory slots: rows do not
// interact, so the row count of a CTA never changes a bit. Columns share the weight decode, each with its own accumulator.
#include "gq_mmvq.h"

#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "gq_vecdot.cuh"

namespace kurhah::gq {

namespace {

constexpr int MATRIX_ROW_PADDING = 512;
constexpr int QUANT_BLOCK = 256;   // CUDA_QUANTIZE_BLOCK_SIZE
constexpr int WARP = 32;
constexpr int NW = 4;              // nwarps of mul_mat_vec_q (ncols_dst 1, sm_86)

// the table of the supported types, one place: with_type(type, f) calls f(std::integral_constant<int, type>)
template <class F>
decltype(auto) with_type(int type, F&& f) {
    switch (type) {
        case 2: return f(std::integral_constant<int, 2>{});
        case 3: return f(std::integral_constant<int, 3>{});
        case 6: return f(std::integral_constant<int, 6>{});
        case 7: return f(std::integral_constant<int, 7>{});
        case 8: return f(std::integral_constant<int, 8>{});
        case 10: return f(std::integral_constant<int, 10>{});
        case 11: return f(std::integral_constant<int, 11>{});
        case 12: return f(std::integral_constant<int, 12>{});
        case 13: return f(std::integral_constant<int, 13>{});
        case 14: return f(std::integral_constant<int, 14>{});
        case 16: return f(std::integral_constant<int, 16>{});
        case 17: return f(std::integral_constant<int, 17>{});
        case 18: return f(std::integral_constant<int, 18>{});
        case 19: return f(std::integral_constant<int, 19>{});
        case 20: return f(std::integral_constant<int, 20>{});
        case 21: return f(std::integral_constant<int, 21>{});
        case 22: return f(std::integral_constant<int, 22>{});
        case 23: return f(std::integral_constant<int, 23>{});
        case 29: return f(std::integral_constant<int, 29>{});
        case 39: return f(std::integral_constant<int, 39>{});
        default: throw std::invalid_argument("gq: unsupported GGML type " + std::to_string(type));
    }
}

inline int padded(int n_in) { return (n_in + MATRIX_ROW_PADDING - 1) / MATRIX_ROW_PADDING * MATRIX_ROW_PADDING; }

void check_shape(int type, int n_in, int n_out) {
    if (n_in <= 0 || n_out <= 0) throw std::invalid_argument("gq: n_in and n_out must be positive");
    const int qk = with_type(type, [](auto tag) { return Type<decltype(tag)::value>::qk; });
    if (n_in % qk != 0) throw std::invalid_argument("gq: n_in must be a multiple of the block size");
}

void check_launch(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

// quantize.cu quantize_q8_1: one thread a value, the 32 values of a q8_1 block are one warp's lanes
__launch_bounds__(QUANT_BLOCK, 1)
__global__ void quantize_q8_1_kernel(const float* __restrict__ x, block_q8_1* __restrict__ y, const int64_t ne00, const int64_t s01,
                                     const int64_t ne0) {
    const int64_t i0 = (int64_t) blockDim.x * blockIdx.x + threadIdx.x;
    if (i0 >= ne0) return;   // ne0 is a multiple of 32: whole warps leave together
    const int64_t i1 = blockIdx.y;
    const int64_t i_cont = i1 * ne0 + i0;
    const int64_t ib = i_cont / QK8_1;
    const int64_t iqs = i_cont % QK8_1;
    const float xi = i0 < ne00 ? x[i1 * s01 + i0] : 0.0f;
    float amax = fabsf(xi);
    float sum = xi;
#pragma unroll
    for (int offset = QK8_1 / 2; offset > 0; offset >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, offset, QK8_1));
#pragma unroll
    for (int offset = QK8_1 / 2; offset > 0; offset >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, offset, QK8_1);
    const float d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);
    y[ib].qs[iqs] = q;
    if (iqs > 0) return;
    y[ib].ds = make_half2(d, sum);
}

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int offset = WARP / 2; offset > 0; offset >>= 1) x += __shfl_xor_sync(0xffffffff, x, offset, WARP);
    return x;
}

__device__ __forceinline__ void prefetch_l2(const void* p) { asm volatile("prefetch.global.L2 [%0];" ::"l"(p)); }

// ggml-cuda's MMVQ contracts `acc += scale * sumi` into an fma. Returning the product and adding it
// rounds one ULP differently at long K. These specializations fma the unrounded product into acc.
template <int T>
__device__ __forceinline__ float acc_dot(float acc, const void* w, const block_q8_1* y, int kbx, int kqs) {
    return acc + Type<T>::dot(w, y, kbx, kqs);
}

template <>
__device__ __forceinline__ float acc_dot<8>(float acc, const void* vbq, const block_q8_1* bq8_1, int kbx, int kqs) {
    const block_q8_0* bq = (const block_q8_0*) vbq + kbx;
    constexpr int vdr = VDR_Q8_0_Q8_1_MMVQ;
    int v[vdr], u[vdr], sumi = 0;
#pragma unroll
    for (int i = 0; i < vdr; ++i) {
        v[i] = get_int_b2(bq->qs, kqs + i);
        u[i] = get_int_b4(bq8_1->qs, kqs + i);
        sumi = ggml_cuda_dp4a(v[i], u[i], sumi);
    }
    return __fmaf_rn(__half2float(bq->d) * __low2float(bq8_1->ds), (float) sumi, acc);
}

template <>
__device__ __forceinline__ float acc_dot<2>(float acc, const void* vbq, const block_q8_1* bq8_1, int kbx, int kqs) {
    const block_q4_0* bq = (const block_q4_0*) vbq + kbx;
    constexpr int vdr = VDR_Q4_0_Q8_1_MMVQ;
    int v[vdr], u[2 * vdr], sumi = 0;
#pragma unroll
    for (int i = 0; i < vdr; ++i) {
        v[i] = get_int_b2(bq->qs, kqs + i);
        u[2 * i + 0] = get_int_b4(bq8_1->qs, kqs + i);
        u[2 * i + 1] = get_int_b4(bq8_1->qs, kqs + i + QI4_0);
        const int vi0 = (v[i] >> 0) & 0x0F0F0F0F;
        const int vi1 = (v[i] >> 4) & 0x0F0F0F0F;
        sumi = ggml_cuda_dp4a(vi0, u[2 * i + 0], sumi);
        sumi = ggml_cuda_dp4a(vi1, u[2 * i + 1], sumi);
    }
    const float2 ds8f = __half22float2(bq8_1->ds);
    const float inner = sumi * ds8f.x - (8 * vdr / QI4_0) * ds8f.y;
    return __fmaf_rn(__half2float(bq->d), inner, acc);
}

template <>
__device__ __forceinline__ float acc_dot<6>(float acc, const void* w, const block_q8_1* y, int kbx, int kqs) {
    return vec_dot_q5_0_q8_1(w, y, kbx, kqs, acc, 1);
}
template <>
__device__ __forceinline__ float acc_dot<11>(float acc, const void* w, const block_q8_1* y, int kbx, int kqs) {
    return vec_dot_q3_K_q8_1(w, y, kbx, kqs, acc, 1);
}
template <>
__device__ __forceinline__ float acc_dot<14>(float acc, const void* w, const block_q8_1* y, int kbx, int kqs) {
    return vec_dot_q6_K_q8_1(w, y, kbx, kqs, acc, 1);
}
template <>
__device__ __forceinline__ float acc_dot<18>(float acc, const void* w, const block_q8_1* y, int kbx, int kqs) {
    return vec_dot_iq3_xxs_q8_1(w, y, kbx, kqs, acc, 1);
}
template <>
__device__ __forceinline__ float acc_dot<20>(float acc, const void* w, const block_q8_1* y, int kbx, int kqs) {
    return vec_dot_iq4_nl_q8_1(w, y, kbx, kqs, acc, 1);
}
template <>
__device__ __forceinline__ float acc_dot<21>(float acc, const void* w, const block_q8_1* y, int kbx, int kqs) {
    return vec_dot_iq3_s_q8_1(w, y, kbx, kqs, acc, 1);
}
template <>
__device__ __forceinline__ float acc_dot<22>(float acc, const void* w, const block_q8_1* y, int kbx, int kqs) {
    return vec_dot_iq2_s_q8_1(w, y, kbx, kqs, acc, 1);
}
template <>
__device__ __forceinline__ float acc_dot<23>(float acc, const void* w, const block_q8_1* y, int kbx, int kqs) {
    return vec_dot_iq4_xs_q8_1(w, y, kbx, kqs, acc, 1);
}

// mul_mat_vec_q<type, NCOLS, rows per block RPB> with the ggml ncols-1 per-row arithmetic (see the header comment).
// vec_load 4: the vendored dot products read the weights in place (ggml's loads). vec_load 8 / 16: the block is first copied
// into a local buffer with 8- / 16-byte loads and the same dot product runs on the copy (values unchanged).
template <int T, int NCOLS, int RPB>
__global__ void __launch_bounds__(WARP* NW* RPB, 1)
mmvq_kernel(const void* __restrict__ vx, const block_q8_1* __restrict__ y, float* __restrict__ dst, const int blocks_per_row,
            const int n_out, const int col_stride, const int vec_load, const int l2_prefetch) {
    using Q = Type<T>;
    constexpr int qi = Q::qi;
    constexpr int vdr = Q::vdr;
    constexpr int blocks_per_iter = vdr * NW * WARP / qi;
    const int lane = threadIdx.x;
    const int warp = threadIdx.y % NW;
    const int grp = threadIdx.y / NW;
    const int tid = WARP * warp + lane;
    const int row = RPB * int(blockIdx.x) + grp;
    const bool active = row < n_out;
    const char* wrow = static_cast<const char*>(vx) + (active ? std::size_t(row) * blocks_per_row * Q::bytes : 0);

    float tmp[NCOLS] = {};
    if (active) {
        for (int kbx = tid / (qi / vdr); kbx < blocks_per_row; kbx += blocks_per_iter) {
            const int kby = kbx * (Q::qk / QK8_1);
            const int kqs = vdr * (tid % (qi / vdr));
            if (l2_prefetch) {
                const int kpf = kbx + blocks_per_iter;
                if (kpf < blocks_per_row) prefetch_l2(wrow + std::size_t(kpf) * Q::bytes);
            }
            if (vec_load == 4) {
#pragma unroll
                for (int j = 0; j < NCOLS; ++j) tmp[j] = acc_dot<T>(tmp[j], wrow, &y[j * col_stride + kby], kbx, kqs);
            } else {
                alignas(16) unsigned char buf[Q::bytes];
                const char* src = wrow + std::size_t(kbx) * Q::bytes;
                if (vec_load == 16) {
#pragma unroll
                    for (int k = 0; k < Q::bytes / 16; ++k) reinterpret_cast<uint4*>(buf)[k] = reinterpret_cast<const uint4*>(src)[k];
                } else {
#pragma unroll
                    for (int k = 0; k < Q::bytes / 8; ++k) reinterpret_cast<uint2*>(buf)[k] = reinterpret_cast<const uint2*>(src)[k];
                }
#pragma unroll
                for (int j = 0; j < NCOLS; ++j) tmp[j] = acc_dot<T>(tmp[j], buf, &y[j * col_stride + kby], 0, kqs);
            }
        }
    }

    __shared__ float partial[RPB][NW - 1][NCOLS][WARP];
    if (warp > 0) {
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) partial[grp][warp - 1][j][lane] = tmp[j];
    }
    __syncthreads();
    if (warp > 0 || !active) return;
#pragma unroll
    for (int j = 0; j < NCOLS; ++j) {
        float s = tmp[j];
#pragma unroll
        for (int l = 0; l < NW - 1; ++l) s += partial[grp][l][j][lane];
        s = warp_sum(s);
        if (lane == 0) dst[std::size_t(j) * n_out + row] = s;
    }
}

template <int T, int NCOLS, int RPB>
void launch_one(const void* W, const block_q8_1* q8, float* y, int n_in, int n_out, int vl, int pf, cudaStream_t s) {
    using Q = Type<T>;
    const int blocks_per_row = n_in / Q::qk;
    const int col_stride = padded(n_in) / QK8_1;
    const dim3 grid(unsigned((n_out + RPB - 1) / RPB));
    const dim3 block(WARP, NW * RPB);
    mmvq_kernel<T, NCOLS, RPB><<<grid, block, 0, s>>>(W, q8, y, blocks_per_row, n_out, col_stride, vl, pf);
}

template <int T, int NCOLS>
void launch_rows(int rpb, const void* W, const block_q8_1* q8, float* y, int n_in, int n_out, int vl, int pf, cudaStream_t s) {
    switch (rpb) {
        case 1: launch_one<T, NCOLS, 1>(W, q8, y, n_in, n_out, vl, pf, s); break;
        case 2: launch_one<T, NCOLS, 2>(W, q8, y, n_in, n_out, vl, pf, s); break;
        default: launch_one<T, NCOLS, 4>(W, q8, y, n_in, n_out, vl, pf, s); break;
    }
}

template <int T>
void launch_cols(int ncols, int rpb, const void* W, const block_q8_1* q8, float* y, int n_in, int n_out, int vl, int pf,
                 cudaStream_t s) {
    switch (ncols) {
        case 1: launch_rows<T, 1>(rpb, W, q8, y, n_in, n_out, vl, pf, s); break;
        case 2: launch_rows<T, 2>(rpb, W, q8, y, n_in, n_out, vl, pf, s); break;
        case 3: launch_rows<T, 3>(rpb, W, q8, y, n_in, n_out, vl, pf, s); break;
        case 4: launch_rows<T, 4>(rpb, W, q8, y, n_in, n_out, vl, pf, s); break;
        case 5: launch_rows<T, 5>(rpb, W, q8, y, n_in, n_out, vl, pf, s); break;
        case 6: launch_rows<T, 6>(rpb, W, q8, y, n_in, n_out, vl, pf, s); break;
        case 7: launch_rows<T, 7>(rpb, W, q8, y, n_in, n_out, vl, pf, s); break;
        default: launch_rows<T, 8>(rpb, W, q8, y, n_in, n_out, vl, pf, s); break;
    }
}

// the wide form: 32 columns per pass, rows per block as above
template <int T>
void launch_wide(int rpb, const void* W, const block_q8_1* q8, float* y, int n_in, int n_out, int vl, int pf, cudaStream_t s) {
    launch_rows<T, 32>(rpb, W, q8, y, n_in, n_out, vl, pf, s);
}

// ggml's calc_rows_per_block for ncols_dst = 1 on sm_86 (see the header comment)
int default_rows(int type, int n_in) {
    return with_type(type, [&](auto tag) {
        using Q = Type<decltype(tag)::value>;
        constexpr int blocks_per_iter_1warp = Q::vdr * WARP / Q::qi;   // the 1-warp count of mmvq.cu
        const int blocks_per_row = n_in / Q::qk;
        // should_use_small_k: nwarps > 1 and K short; excluded on Turing+ for IQ3_XXS / IQ3_S at ncols 1
        const bool excluded = decltype(tag)::value == 18 || decltype(tag)::value == 21;
        const bool small_k = !excluded && blocks_per_row < NW * blocks_per_iter_1warp;
        if (small_k) return NW;
        const bool two_rows = decltype(tag)::value == 10 || decltype(tag)::value == 11 || decltype(tag)::value == 19 ||
                              decltype(tag)::value == 29;
        return two_rows ? 2 : 1;
    });
}

// the geometry actually run: 0 fields take the default
struct Resolved {
    int rpb, cpl, vl, pf;
};

Resolved resolve(int type, int n_in, int n_out, int n_cols, const Geometry* g) {
    const Geometry d = gq_default_geometry(type, n_in, n_out, n_cols);
    const Geometry e = g ? *g : Geometry{};
    Resolved r;
    r.rpb = e.rows_per_block ? e.rows_per_block : d.rows_per_block;
    r.cpl = e.cols_per_launch ? e.cols_per_launch : d.cols_per_launch;
    r.vl = e.vec_load ? e.vec_load : d.vec_load;
    r.pf = e.l2_prefetch;
    return r;
}

}  // namespace

bool gq_mmvq_supported(int ggml_type) {
    switch (ggml_type) {
        case 2: case 3: case 6: case 7: case 8: case 10: case 11: case 12: case 13: case 14:
        case 16: case 17: case 18: case 19: case 20: case 21: case 22: case 23: case 29: case 39:
            return true;
        default:
            return false;
    }
}

std::size_t gq_weight_bytes(int ggml_type, int n_in, int n_out) {
    if (!gq_mmvq_supported(ggml_type)) throw std::invalid_argument("gq_weight_bytes: unsupported GGML type " + std::to_string(ggml_type));
    check_shape(ggml_type, n_in, n_out);
    return with_type(ggml_type, [&](auto tag) {
        using Q = Type<decltype(tag)::value>;
        return std::size_t(n_out) * std::size_t(n_in / Q::qk) * std::size_t(Q::bytes);
    });
}

std::size_t gq_q8_1_bytes(int n_in, int n_cols) {
    if (n_in <= 0 || n_cols <= 0) throw std::invalid_argument("gq_q8_1_bytes: bad shape");
    return std::size_t(n_cols) * std::size_t(padded(n_in) / QK8_1) * sizeof(block_q8_1);
}

void gq_quantize_q8_1(const float* x, void* q8, int n_in, int n_cols, cudaStream_t stream) {
    if (n_in <= 0 || n_cols <= 0) throw std::invalid_argument("gq_quantize_q8_1: bad shape");
    const int ne0 = padded(n_in);
    const dim3 grid(unsigned((ne0 + QUANT_BLOCK - 1) / QUANT_BLOCK), unsigned(n_cols), 1);
    quantize_q8_1_kernel<<<grid, QUANT_BLOCK, 0, stream>>>(x, static_cast<block_q8_1*>(q8), n_in, n_in, ne0);
    check_launch("gq_quantize_q8_1");
}

Geometry gq_default_geometry(int ggml_type, int n_in, int n_out, int n_cols) {
    (void) n_out;
    Geometry g;
    if (!gq_mmvq_supported(ggml_type)) return g;
    g.rows_per_block = default_rows(ggml_type, n_in);
    g.cols_per_launch = n_cols < 1 ? 1 : (n_cols > 8 ? 8 : n_cols);
    g.vec_load = 4;
    g.l2_prefetch = 0;
    g.ctas_per_expert = 1;
    return g;
}

bool gq_geometry_valid(int ggml_type, int n_in, int n_out, int n_cols, const Geometry& g) {
    if (!gq_mmvq_supported(ggml_type) || n_in <= 0 || n_out <= 0 || n_cols <= 0) return false;
    if (n_in % with_type(ggml_type, [](auto tag) { return Type<decltype(tag)::value>::qk; }) != 0) return false;
    if (g.rows_per_block != 0 && g.rows_per_block != 1 && g.rows_per_block != 2 && g.rows_per_block != 4) return false;
    if (g.cols_per_launch < 0 || g.cols_per_launch > 8) return false;
    if (g.l2_prefetch != 0 && g.l2_prefetch != 1) return false;
    if (g.ctas_per_expert != 1) return false;
    if (g.vec_load == 0 || g.vec_load == 4) return true;
    if (g.vec_load != 8 && g.vec_load != 16) return false;
    return with_type(ggml_type, [&](auto tag) { return Type<decltype(tag)::value>::bytes % g.vec_load == 0; });
}

void gq_mmvq(int ggml_type, const void* W, const void* q8, float* y, int n_in, int n_out, int n_cols, const Geometry* g,
             cudaStream_t stream) {
    check_shape(ggml_type, n_in, n_out);
    if (n_cols < 1 || n_cols > 8) throw std::invalid_argument("gq_mmvq: 1 <= n_cols <= 8 (use gq_mmvq_wide)");
    const Resolved r = resolve(ggml_type, n_in, n_out, n_cols, g);
    const Geometry gg = g ? *g : gq_default_geometry(ggml_type, n_in, n_out, n_cols);
    if (!gq_geometry_valid(ggml_type, n_in, n_out, n_cols, gg)) throw std::invalid_argument("gq_mmvq: invalid geometry");
    if (r.rpb != 1 && r.rpb != 2 && r.rpb != 4) throw std::invalid_argument("gq_mmvq: rows_per_block must be 1, 2 or 4");
    if (r.vl != 4 && (reinterpret_cast<std::uintptr_t>(W) % std::size_t(r.vl) != 0))
        throw std::invalid_argument("gq_mmvq: weights not aligned for vec_load");
    const auto* qa = static_cast<const char*>(q8);
    const std::size_t col_bytes = std::size_t(padded(n_in) / QK8_1) * sizeof(block_q8_1);
    for (int c0 = 0; c0 < n_cols; c0 += r.cpl) {
        const int n = n_cols - c0 < r.cpl ? n_cols - c0 : r.cpl;
        const auto* q = reinterpret_cast<const block_q8_1*>(qa + std::size_t(c0) * col_bytes);
        float* out = y + std::size_t(c0) * n_out;
        with_type(ggml_type, [&](auto tag) {
            launch_cols<decltype(tag)::value>(n, r.rpb, W, q, out, n_in, n_out, r.vl, r.pf, stream);
        });
    }
    check_launch("gq_mmvq");
}

void gq_mmvq_wide(int ggml_type, const void* W, const void* q8, float* y, int n_in, int n_out, int n_cols, const Geometry* g,
                  cudaStream_t stream) {
    check_shape(ggml_type, n_in, n_out);
    if (n_cols < 1) throw std::invalid_argument("gq_mmvq_wide: n_cols must be positive");
    const Resolved r = resolve(ggml_type, n_in, n_out, 32, g);
    const Geometry gg = g ? *g : gq_default_geometry(ggml_type, n_in, n_out, 32);
    if (!gq_geometry_valid(ggml_type, n_in, n_out, n_cols, gg)) throw std::invalid_argument("gq_mmvq_wide: invalid geometry");
    if (r.rpb != 1 && r.rpb != 2 && r.rpb != 4) throw std::invalid_argument("gq_mmvq_wide: rows_per_block must be 1, 2 or 4");
    if (r.vl != 4 && (reinterpret_cast<std::uintptr_t>(W) % std::size_t(r.vl) != 0))
        throw std::invalid_argument("gq_mmvq_wide: weights not aligned for vec_load");
    const auto* qa = static_cast<const char*>(q8);
    const std::size_t col_bytes = std::size_t(padded(n_in) / QK8_1) * sizeof(block_q8_1);
    int c = 0;
    for (; c + 32 <= n_cols; c += 32) {
        const auto* q = reinterpret_cast<const block_q8_1*>(qa + std::size_t(c) * col_bytes);
        float* out = y + std::size_t(c) * n_out;
        with_type(ggml_type, [&](auto tag) { launch_wide<decltype(tag)::value>(r.rpb, W, q, out, n_in, n_out, r.vl, r.pf, stream); });
    }
    for (; c < n_cols; c += 8) {
        const int n = n_cols - c < 8 ? n_cols - c : 8;
        const auto* q = reinterpret_cast<const block_q8_1*>(qa + std::size_t(c) * col_bytes);
        float* out = y + std::size_t(c) * n_out;
        with_type(ggml_type, [&](auto tag) { launch_cols<decltype(tag)::value>(n, r.rpb, W, q, out, n_in, n_out, r.vl, r.pf, stream); });
    }
    check_launch("gq_mmvq_wide");
}

}  // namespace kurhah::gq
