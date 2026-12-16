// DeepSeek-V4.1 decode window: fused forms of back-to-back small kernels (2026-10-27). Each fused kernel runs the per-element
// arithmetic of the kernels it replaces, with their reduction trees, in a translation unit compiled with the same flags
// (-use_fast_math, like ds_ops.cu, ds_hc.cu and ds_nat.cu), so the outputs are the same bits:
//   - ds_fused_rms_q8: [hc_pre or hc_stream0 ->] ds_rms_norm (attn_norm / ffn_norm / q_a_norm) -> ds_nat_quantize_q8_1 of the
//     normalized rows (the native MMVQ's q8_1). One block per row, as rms_norm_f32; the normalized row also goes through
//     shared memory to the quantizer's warps (one warp a q8_1 block, the quantizer's warp max / warp sum trees).
//   - ds_fused_gather_q8: ds_group_split / ds_group_merge (pure copies) -> ds_nat_quantize_q8_1: the quantizer reads its
//     input through the copy's index map.
// KURHAH_DS_FUSE=0 keeps the separate kernels (the same bits).
#pragma once
#include <cuda_runtime.h>

#include <cstdint>

namespace kurhah::ds {

bool ds_fuse_on();   // KURHAH_DS_FUSE (default 1)

// pre_mode: 0 = x is the input rows (no mHC step), 1 = x = hc_pre(R, pre) (ds_hc_pre), 2 = x = stream 0 of R (ds_hc_stream0).
// R [nrows][4][ncols]; x_out [nrows][ncols] receives the mHC rows (modes 1, 2; the input otherwise); y = rms_norm(x) * mul;
// q8 = native q8_1 of y (ds_nat_quantize_q8_1 layout, column r at r * ncols / 32 blocks), or nothing when q8 is null.
// mul broadcast (row stride 0).
void ds_fused_rms_q8(int pre_mode, const float* R, const float* pre, float* x_out, float* y, int ncols, int nrows, float eps,
                     const float* mul, void* q8, cudaStream_t s);

// q8 = ds_nat_quantize_q8_1 of the G x T x L rows that ds_group_split (split = true: src [T][G][L] -> [G][T][L]) or
// ds_group_merge (split = false: src [G][T][L] -> [T][G][L]) would have written; n_in of the quantization is L for the split
// (G * T columns) and G * L for the merge (T columns): the bytes depend only on the contiguous value order.
void ds_fused_gather_q8(bool split, const float* src, int G, int T, int L, void* q8, cudaStream_t s);

}  // namespace kurhah::ds
