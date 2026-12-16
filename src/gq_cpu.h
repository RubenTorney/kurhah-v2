// Type-generic exact CPU dot-product tier (generic quant kernels, piece P4).
//
// Every number this tier produces is ggml's own: the dot products are ggml's CPU vec_dot functions for the x86 AVX2
// build (kurhah/third_party/ggml_ref_cpu, llama.cpp 1cbfdd014, vendored unmodified apart from the symbol prefix), and the
// activation quantizers are ggml's from_float of the activation type the CPU traits name. Types use ggml's numbering.
// Nothing here relaxes exactness: gq_cpu_dot_row and gq_cpu_gemv return the bits ggml_vec_dot returns for the same inputs
// (tools/gq_cpu_check.cpp checks it against the real libggml-cpu.so, memcmp, no tolerance).
#pragma once

#include <cstddef>
#include <cstdint>

namespace kurhah::gq {

// ggml type ids used by this tier (ggml.h GGML_TYPE_*).
enum GqType : int {
    GQ_F32 = 0, GQ_F16 = 1, GQ_Q4_0 = 2, GQ_Q4_1 = 3, GQ_Q5_0 = 6, GQ_Q5_1 = 7, GQ_Q8_0 = 8, GQ_Q8_1 = 9,
    GQ_Q2_K = 10, GQ_Q3_K = 11, GQ_Q4_K = 12, GQ_Q5_K = 13, GQ_Q6_K = 14, GQ_Q8_K = 15,
    GQ_IQ2_XXS = 16, GQ_IQ2_XS = 17, GQ_IQ3_XXS = 18, GQ_IQ1_S = 19, GQ_IQ4_NL = 20, GQ_IQ3_S = 21,
    GQ_IQ2_S = 22, GQ_IQ4_XS = 23, GQ_BF16 = 30, GQ_IQ1_M = 29, GQ_MXFP4 = 39,
};

// True for the weight types this tier computes (see the list above).
bool gq_cpu_supported(int type);

// The activation type ggml's CPU traits pair with a weight type (ggml type_traits_cpu[type].vec_dot_type).
int gq_cpu_act_type(int type);

// Bytes of a weight row of n elements (n a multiple of the type's block size).
size_t gq_cpu_row_bytes(int type, int n);

// Bytes of an activation vector of n elements in gq_cpu_act_type(type).
size_t gq_cpu_act_bytes(int type, int n);

// ggml's from_float of the activation type: x has n floats, out has gq_cpu_act_bytes(type, n) bytes.
void gq_cpu_quantize_act(int type, const float * x, void * out, int n);

// Exactly one ggml vec_dot call (nrc = 1): wrow is one weight row of the type, act comes from gq_cpu_quantize_act.
float gq_cpu_dot_row(int type, const void * wrow, const void * act, int n);

// y[r] = dot(row r of W, act) for r < n_out; W holds n_out contiguous rows of gq_cpu_row_bytes(type, n_in) bytes.
// One dot per row, in row order, the same bits as ggml_compute_forward_mul_mat with one column.
void gq_cpu_gemv(int type, const void * W, const void * act, float * y, int n_in, int n_out);

}  // namespace kurhah::gq
