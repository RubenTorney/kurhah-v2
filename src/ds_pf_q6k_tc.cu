// The DeepSeek-V4.1 prompt path's dense Q6_K products on int8 tensor cores, bitwise ds_q6k_mmvq (ds_pf_q6k_tc.h).
// Transcribed arithmetic (MIT, Copyright (c) 2023-2026 The ggml authors): llama.cpp tree 1cbfdd014 vecdotq.cuh
// vec_dot_q6_K_q8_1 / vec_dot_q6_K_q8_1_impl_mmvq (VDR 2) and mmvq.cu mul_mat_vec_q's thread split and reduction, as in
// ds_mmvq.cu. Compiled with -use_fast_math like ds_mmvq.cu (the same half -> float conversions); the float operations are
// explicit PTX (fma.rn.ftz.f32 / add.rn.ftz.f32), the window kernel's FFMA.FTZ / FADD.FTZ.
#include "ds_pf_q6k_tc.h"

#include <cuda_fp16.h>

#include "ds_mmvq_mc.h"
#include "sm75_paths.h"

#include <cstdint>
#include <stdexcept>
#include <string>

namespace kurhah::ds {
namespace {

constexpr int QK8_1 = 32, QK_K = 256, kRowPad = 512;
constexpr int kRows = 64, kCols = 32, kNT = kCols / 8;
constexpr int kWords = 6;   // per column and call: group 0 ints (2), ds0, group 1 ints (2), ds1

struct block_q8_1 {
    half2 ds;
    int8_t qs[QK8_1];
};
static_assert(sizeof(block_q8_1) == 36, "block_q8_1");
struct block_q6_K {
    uint8_t ql[QK_K / 2];
    uint8_t qh[QK_K / 4];
    int8_t scales[QK_K / 16];
    half d;
};
static_assert(sizeof(block_q6_K) == 210, "block_q6_K");

__device__ __forceinline__ float fma_ftz(float a, float b, float c) {
    float d;
    asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(d) : "f"(a), "f"(b), "f"(c));
    return d;
}
__device__ __forceinline__ float add_ftz(float a, float b) {
    float d;
    asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
    return d;
}
// int -> float for |x| < 2^22 without the quarter-rate I2F: 1.5 * 2^23 + x is exact in float, minus 1.5 * 2^23 gives x exactly
// (the same float the conversion gives; |S * sc| <= 8 * 32 * 127 * 128 < 2^22)
__device__ __forceinline__ float i2f_exact(int x) {
    float d;
    asm("sub.rn.ftz.f32 %0, %1, %2;" : "=f"(d) : "f"(__int_as_float(x + 0x4B400000)), "f"(12582912.0f));
    return d;
}
__device__ __forceinline__ int get_int_b2(const void* x, const int& i32) {
    const uint16_t* x16 = (const uint16_t*) x;
    int x32 = x16[2 * i32 + 0] << 0;
    x32 |= x16[2 * i32 + 1] << 16;
    return x32;
}
// sm_80+ instructions. Below sm_80 the kernel is never launched (ds_q6k_tc takes the window kernel there): the bodies only have
// to compile, and the copies are plain.
__device__ __forceinline__ void cp_async4(int* smem, const int* gmem) {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"((unsigned) __cvta_generic_to_shared(smem)), "l"(gmem));
#else
    *smem = *gmem;
#endif
}
__device__ __forceinline__ void cp_async_commit() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}
template <int N>
__device__ __forceinline__ void cp_async_wait() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
#endif
}
__device__ __forceinline__ void mma_k16(int a0, int a1, int b0, int (&c)[4]) {
#if __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%7,%7,%7};\n"
                 : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
                 : "r"(a0), "r"(a1), "r"(b0), "r"(0));
#else
    __trap();   // not reachable: sm_75 never launches this kernel (ds_q6k_tc)
#endif
}

// one row's raw words of call (kbx, kqs) for the thread's (group i = q / 2, int j = q % 2)
struct Raw {
    int vl, vh;
    int sc0, sc1;
    half d;
};
__device__ __forceinline__ void load_raw(const block_q6_K* row, int kbx, int kqs, int j, Raw& r) {
    const block_q6_K* b = row + kbx;
    const int vh_shift = 2 * ((kqs % 16) / 8);
    const int scale_offset = 8 * (kqs / 16) + (kqs % 16) / 4;
    r.vl = get_int_b2(b->ql, kqs + j);
    r.vh = get_int_b2(b->qh, 8 * (kqs / 16) + kqs % 8 + j) >> vh_shift;
    r.sc0 = b->scales[scale_offset];
    r.sc1 = b->scales[scale_offset + 4];
    r.d = b->d;
}
// the 4 weights (q - 32) of int j, group i
__device__ __forceinline__ int weights(const Raw& r, int i) {
    const int vil = (r.vl >> (4 * i)) & 0x0F0F0F0F;
    const int vih = ((r.vh >> (4 * i)) << 4) & 0x30303030;
    return __vsubss4(vil | vih, 0x20202020);
}

// One block: 64 rows (4 warps x 16) x 32 columns. A leaf (the window's lane L, in the xor tree's order) is staged whole into shared
// memory (its calls kbx = L / 16 + 2 m, kqs = 2 (L % 16): every m, 32 columns x 6 words) while the previous leaf computes; the leaf's
// four warp chains (m = w, w + 4, ...) then run from shared memory, ((t_0 + t_1) + t_2) + t_3, and the leaf joins the tree.
__host__ __device__ constexpr int leaves_per_stage(int) { return 1; }   // several leaves per stage spilled registers: slower (2026-10-20)

__global__ void __launch_bounds__(128, 3) q6k_tc_kernel(const block_q6_K* __restrict__ W, const block_q8_1* __restrict__ X, float* __restrict__ Y,
                                                        int n_in, int n_out, int n_cols, int ycb) {
    extern __shared__ int sdyn[];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, q = lane & 3;
    const int gi = q >> 1, j = q & 1;   // the thread's group and int of a call
    const int nb = n_in / QK_K;
    const int cpl = (nb + 1) / 2;       // calls of a leaf at most
    const int row0 = blockIdx.x * kRows + warp * 16;
    const int col0 = blockIdx.y * kCols;
    const int cnt = min(kCols, n_cols - col0);
    const bool live = row0 < n_out;
    const block_q6_K* w0 = W + (size_t) min(row0 + g, n_out - 1) * nb;
    const block_q6_K* w1 = W + (size_t) min(row0 + g + 8, n_out - 1) * nb;
    const int lps = leaves_per_stage(cpl);   // leaves staged together (short rows: several, fewer barriers)
    const int per_leaf = cpl * kCols * kWords, per_buf = lps * per_leaf;
    auto stage = [&](int li0, int buf) {
        for (int sl = 0; sl < lps; ++sl) {
            const int li = li0 + sl;
            const int L = (int) (__brev((unsigned) li) >> 27), h = L / 16, kqs = 2 * (L % 16);
            const int nm = (nb - h + 1) / 2;   // m with h + 2 m < nb
            const int total = nm * kCols * kWords;
            for (int x = threadIdx.x; x < total; x += blockDim.x) {
                const int m = x / (kCols * kWords), rem = x % (kCols * kWords), c = min(rem / kWords, cnt - 1), wi = rem % kWords;
                const int grp = wi / 3, part = wi % 3;
                const int bq8 = (h + 2 * m) * 8 + 4 * (kqs / 16) + (kqs % 16) / 8 + 2 * grp;
                const int* src = (const int*) (X + (size_t) (col0 + c) * ycb + bq8) + (part < 2 ? 1 + kqs % 8 + part : 0);
                cp_async4(sdyn + buf * per_buf + sl * per_leaf + x, src);
            }
        }
        cp_async_commit();
    };
    float lv[5][kNT][4];
#pragma unroll
    for (int a = 0; a < kNT; ++a)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int b = 0; b < 5; ++b) lv[b][a][i] = 0.0f;
        }
    stage(0, 0);
    Raw r0, r1;   // the next call's raw words, loaded one call ahead across chains and leaves
    if (live) {
        load_raw(w0, 0, 0, j, r0);   // leaf 0 (lane 0): kbx 0, kqs 0
        load_raw(w1, 0, 0, j, r1);
    }
#pragma unroll 1
    for (int li = 0; li < 32; ++li) {
        const int grpi = li / lps;
        if (li % lps == 0) {
            if (li + lps < 32) {
                stage(li + lps, (grpi + 1) & 1);
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            __syncthreads();
        }
        const int L = (int) (__brev((unsigned) li) >> 27), h = L / 16, kqs = 2 * (L % 16);
        const int* buf = sdyn + (grpi & 1) * per_buf + (li % lps) * per_leaf;
        float leaf[kNT][4];
        if (live) {
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                float t[kNT][4];
#pragma unroll
                for (int a = 0; a < kNT; ++a)
#pragma unroll
                    for (int i = 0; i < 4; ++i) t[a][i] = 0.0f;
#pragma unroll 1
                for (int m = w; h + 2 * m < nb; m += 4) {
                    // the next call's raw words (this chain, else the next chain of the leaf with a call, else the next leaf's first)
                    Raw n0, n1;
                    int nk = -1, nq = kqs;
                    if (h + 2 * (m + 4) < nb) nk = h + 2 * (m + 4);
                    else {
                        for (int w2 = w + 1; w2 < 4 && nk < 0; ++w2)
                            if (h + 2 * w2 < nb) nk = h + 2 * w2;
                        for (int l2 = li + 1; l2 < 32 && nk < 0; ++l2) {   // the next leaf with a call (nb = 1: every other one)
                            const int L2 = (int) (__brev((unsigned) l2) >> 27);
                            nq = 2 * (L2 % 16);
                            for (int w2 = 0; w2 < 4 && nk < 0; ++w2)
                                if (L2 / 16 + 2 * w2 < nb) nk = L2 / 16 + 2 * w2;
                        }
                    }
                    const bool more = nk >= 0;
                    if (more) {
                        load_raw(w0, nk, nq, j, n0);
                        load_raw(w1, nk, nq, j, n1);
                    }
                    const int a0 = weights(r0, gi), a1 = weights(r1, gi);
                    const float d0 = __half2float(r0.d), d1 = __half2float(r1.d);
                    const int* act = buf + m * kCols * kWords;
#pragma unroll
                    for (int a = 0; a < kNT; ++a) {
                        if (8 * a >= cnt) break;   // warp-uniform
                        const int bv = act[(8 * a + g) * kWords + 3 * gi + j];
                        int c0[4], c1[4];
                        mma_k16(gi == 0 ? a0 : 0, gi == 0 ? a1 : 0, gi == 0 ? bv : 0, c0);   // group 0: k 0..7
                        mma_k16(gi == 1 ? a0 : 0, gi == 1 ? a1 : 0, gi == 1 ? bv : 0, c1);   // group 1: k 8..15
                        const int* e0 = act + (8 * a + 2 * q) * kWords;
                        const int* e1 = e0 + kWords;
                        const float e00 = __low2float(*(const half2*) &e0[2]), e01 = __low2float(*(const half2*) &e0[5]);
                        const float e10 = __low2float(*(const half2*) &e1[2]), e11 = __low2float(*(const half2*) &e1[5]);
                        // c[0]: (row g, col 2q), c[1]: (g, 2q + 1), c[2]: (g + 8, 2q), c[3]: (g + 8, 2q + 1)
                        t[a][0] = fma_ftz(d0, fma_ftz(e01, i2f_exact(c1[0] * r0.sc1), fma_ftz(e00, i2f_exact(c0[0] * r0.sc0), 0.0f)), t[a][0]);
                        t[a][1] = fma_ftz(d0, fma_ftz(e11, i2f_exact(c1[1] * r0.sc1), fma_ftz(e10, i2f_exact(c0[1] * r0.sc0), 0.0f)), t[a][1]);
                        t[a][2] = fma_ftz(d1, fma_ftz(e01, i2f_exact(c1[2] * r1.sc1), fma_ftz(e00, i2f_exact(c0[2] * r1.sc0), 0.0f)), t[a][2]);
                        t[a][3] = fma_ftz(d1, fma_ftz(e11, i2f_exact(c1[3] * r1.sc1), fma_ftz(e10, i2f_exact(c0[3] * r1.sc0), 0.0f)), t[a][3]);
                    }
                    if (more) {
                        r0 = n0;
                        r1 = n1;
                    }
                }
#pragma unroll
                for (int a = 0; a < kNT; ++a)
#pragma unroll
                    for (int i = 0; i < 4; ++i) leaf[a][i] = w == 0 ? t[a][i] : add_ftz(leaf[a][i], t[a][i]);
            }
            // the lane into the xor tree (binary counter over the leaf order)
            const int tt = __ffs(~li) - 1;
#pragma unroll
            for (int a = 0; a < kNT; ++a)
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float v = leaf[a][i];
#pragma unroll
                    for (int b = 0; b < 5; ++b)
                        if (b < tt) v = add_ftz(lv[b][a][i], v);
#pragma unroll
                    for (int b = 0; b < 5; ++b)
                        if (b == tt) lv[b][a][i] = v;
                    if (tt == 5) {   // the last leaf: the output
                        const int c = 8 * a + 2 * q + (i & 1);
                        const int r = row0 + g + (i >> 1) * 8;
                        if (c < cnt && r < n_out) Y[(size_t) (col0 + c) * n_out + r] = v;
                    }
                }
        }
        if (li % lps == lps - 1) __syncthreads();   // this group's buffer takes the group after next
    }
}

}  // namespace

void ds_q6k_tc(const void* W, const void* q8, float* y, int n_in, int n_out, int n_cols, cudaStream_t s) {
    if (n_in % QK_K != 0 || n_out <= 0 || n_cols <= 0) throw std::runtime_error("ds_q6k_tc: bad shape");
    if (sm75_paths()) {   // no int8 mma below sm_80: the window kernel, bitwise the same per column
        ds_q6k_mmvq_mc_wide(W, q8, y, n_in, n_out, n_cols, s);
        return;
    }
    const int ycb = (n_in + kRowPad - 1) / kRowPad * kRowPad / QK8_1;
    const dim3 grid((unsigned) ((n_out + kRows - 1) / kRows), (unsigned) ((n_cols + kCols - 1) / kCols));
    const int cpl = (n_in / QK_K + 1) / 2;
    const size_t smem = (size_t) 2 * leaves_per_stage(cpl) * cpl * kCols * kWords * sizeof(int);
    if (smem > 48 * 1024) throw std::runtime_error("ds_q6k_tc: n_in too large for the leaf staging");
    q6k_tc_kernel<<<grid, 128, smem, s>>>((const block_q6_K*) W, (const block_q8_1*) q8, y, n_in, n_out, n_cols, ycb);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("ds_q6k_tc: ") + cudaGetErrorString(e));
}

}  // namespace kurhah::ds
