// Generic quant kernels, P1: type-generic exact GPU matrix-vector products (see gq_mmvq.cu).
// The arithmetic of every output element is llama.cpp's ggml-cuda mul_mat_vec_q<type, ncols_dst = 1> on sm_86 (4 warps per
// row, the vec_dot of the type with its VDR, the warps' partial sums added in warp order and reduced with an xor butterfly,
// q8_1 activations from quantize_q8_1), bit for bit. Several columns: each column keeps that single-column arithmetic.
// The Geometry knobs never change a bit of the result: they select row groups per CTA, the columns per launch, the width
// of the weight loads and an L2 prefetch.
#pragma once
#include <cuda_runtime.h>

#include <cstddef>

namespace kurhah::gq {

// true for the ggml types with a kernel here (ggml numbering: 2,3,6,7,8,10..14,16..23,29,39)
bool gq_mmvq_supported(int ggml_type);
// bytes of n_out rows of n_in values of the type (n_in a multiple of the block size; rows contiguous)
std::size_t gq_weight_bytes(int ggml_type, int n_in, int n_out);
// bytes of the q8_1 activations of n_cols columns of n_in values (each column padded to 512 values, as ggml)
std::size_t gq_q8_1_bytes(int n_in, int n_cols);
// x [n_cols][n_in] fp32 -> q8_1 (ggml quantize_q8_1 arithmetic, one column after the other in q8)
void gq_quantize_q8_1(const float* x, void* q8, int n_in, int n_cols, cudaStream_t stream);

// Runtime knobs, selected per (type, shape). 0 means the default of gq_default_geometry.
struct Geometry {
    int rows_per_block = 0;   // independent row groups per CTA (1, 2 or 4); each group keeps the 4-warp order of a row
    int cols_per_launch = 0;  // columns per launch of gq_mmvq (1..8); each column keeps the single-column arithmetic
                              // (gq_mmvq_wide uses its own 32-column passes and ignores this field)
    int vec_load = 0;         // width in bytes of the weight loads: 4 (ggml's own loads), 8 or 16 (staged wide loads; the
                              // block size must be a multiple of it)
    int l2_prefetch = 0;      // 1: prefetch.global.L2 of the next block of each row
    int ctas_per_expert = 1;  // reserved for the MoE launch: only 1 is valid here
};

// the geometry ggml's own launch would use for this shape (rows per block of mul_mat_vec_q, ncols 1 rule), 4 bytes loads
Geometry gq_default_geometry(int ggml_type, int n_in, int n_out, int n_cols);
// false if the type, the shape or a knob is not one this kernel set provides
bool gq_geometry_valid(int ggml_type, int n_in, int n_out, int n_cols, const Geometry& g);

// y [n_cols][n_out] = W x q8 (q8 from gq_quantize_q8_1), 1 <= n_cols <= 8. g == nullptr: the default geometry.
void gq_mmvq(int ggml_type, const void* W, const void* q8, float* y, int n_in, int n_out, int n_cols, const Geometry* g,
             cudaStream_t stream);
// the prompt-path form: any n_cols, 32 columns per weight pass (bitwise gq_mmvq column by column)
void gq_mmvq_wide(int ggml_type, const void* W, const void* q8, float* y, int n_in, int n_out, int n_cols, const Geometry* g,
                  cudaStream_t stream);

}  // namespace kurhah::gq
