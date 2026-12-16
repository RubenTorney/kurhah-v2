// Kurhah: the DeepSeek-V4.1 prompt path's dense Q6_K products on int8 tensor cores, BITWISE the window's ds_q6k_mmvq /
// ds_q6k_mmvq_mc (llama.cpp mul_mat_vec_q<Q6_K, ncols_dst = 1>, tree 1cbfdd014, compiled with -use_fast_math).
//
// Why it is exact. In that kernel every output (row, column) is a fixed tree over 128 virtual threads (4 warps x 32 lanes):
// thread tid accumulates its calls kbx = tid / 16 + 8 it (kqs = 2 (tid % 16)) in order, t = fma(d, sumf, t), where a call's
// sumf = fma(d8_1, (float) (S_1 * sc_1), fma(d8_0, (float) (S_0 * sc_0), 0)) and S_i is the INTEGER dot product of 8 consecutive
// weights (q - 32) with 8 activation values (the two dp4a pairs of vec_dot_q6_K_q8_1_impl_mmvq); then lane L of warp 0 adds the
// warps: ((t_0L + t_1L) + t_2L) + t_3L, and the xor tree 16..1 adds the lanes. Integer addition is associative: each S_i may come
// from an int8 mma.sync (m16n8k16, the other 8 k positions zeroed). Everything else is reproduced operation for operation with the
// window kernel's roundings (fma.rn.ftz / add.rn.ftz: its SASS is FFMA.FTZ / FADD.FTZ; the int -> float conversion of S_i * sc_i,
// |.| < 2^22, is exact either way). One thread owns an output for the whole tree: the lanes in the tree's leaf order (bit-reversed),
// the warps of a lane in order. tools/ds_multicol_check.cpp (--tc) memcmp's it against ds_q6k_mmvq.
#pragma once
#include <cuda_runtime.h>

namespace kurhah::ds {

// y [n_cols][n_out] = W (Q6_K rows of n_in, n_in % 256 == 0) x q8 (ds_quantize_q8_1 of n_cols columns): any n_cols >= 1.
void ds_q6k_tc(const void* W, const void* q8, float* y, int n_in, int n_out, int n_cols, cudaStream_t s);

}  // namespace kurhah::ds
