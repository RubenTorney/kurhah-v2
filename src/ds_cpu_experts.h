// DeepSeek V4.1 Flash routed experts on the CPU (AVX2): the host's share of missed experts for the UD-IQ1_S / UD-IQ1_M /
// UD-IQ2_XXS files (docs/DEEPSEEK-V41-PLAN.fr.md section 1.2, step 4).
//
// Expert types: IQ1_M 29, IQ1_S 19, IQ2_XXS 16, IQ2_XS 17, IQ2_S 22, IQ3_XXS 18, Q2_K 10, on gate/up and on down, in any pair.
// The pipeline: Q8_K activations (ds_cpu_quant, ggml quantize_row_q8_K), gate and up rows, swiglu_clamp (ds_cpu_swiglu_clamp,
// ggml-cpu's formula), Q8_K of h, down rows. The expert descriptor (GlmCpuExpert) and the token count (kGlmMaxTokens) are
// shared with the GLM expert path (glm_cpu_experts.h).
//
// Bit contract (tools/ds_cpu_check.cpp): every row is bit for bit ggml's x86 AVX2 ggml_vec_dot_<type>_q8_K (llama.cpp
// ggml-cpu/arch/x86/quants.c, what llama.cpp's CPU backend runs on this machine, including gcc's contraction of IQ1_S's
// scalar accumulator into an fma), whatever the token count.
// The GLM path's IQ3_XXS rows are not reused for these types: their last bit differs from ggml x86 on part of the rows.
#pragma once

#include <cstddef>
#include <cstdint>

#include "glm_cpu_experts.h"

namespace kurhah {

enum : int { kDsQ2K = 10, kDsIQ2XXS = 16, kDsIQ2XS = 17, kDsIQ3XXS = 18, kDsIQ1S = 19, kDsIQ2S = 22, kDsIQ1M = 29, kDsMXFP4 = 39 };

constexpr int kDsQ8KBlockBytes = 292;   // sizeof(block_q8_K): float d, int8 qs[256], int16 bsums[16]
/// Bytes of the Q8_K activation of n values (n a multiple of 256).
inline size_t ds_cpu_q8k_bytes(int n) noexcept { return (size_t) (n / 256) * kDsQ8KBlockBytes; }
/// x[n] -> Q8_K blocks: ggml quantize_row_q8_K_ref (ggml-quants.c, MIT): the first value of the largest magnitude sets
/// iscale = -127 / max, q = min(127, nearest_int(iscale * x)), d = 1 / iscale, bsums = sums of 16 q.
void ds_cpu_quant(const float* x, void* q8k, int n);
/// h[i] = swiglu_clamp(g[i], u[i]) for n values: ggml_compute_forward_swiglu_clamp_f32 (ggml-cpu/ops.cpp), scalar.
void ds_cpu_swiglu_clamp(const float* g, const float* u, float* h, int n, float clamp);

bool ds_cpu_type_supported(int ggml_type) noexcept;
bool ds_cpu_supported(int gu_type, int d_type) noexcept;
/// Bytes of one row of n values of the type (n a multiple of 256); 0 for an unsupported type.
size_t ds_cpu_row_bytes(int ggml_type, int n) noexcept;

/// out[t][r] = w_r . act[t] (Q8_K activations of n values), rows [r0, r1), nt tokens; each block's weights are decoded
/// once for all tokens (in groups of kGlmMaxTokens), each token keeping ggml's own accumulators.
void ds_cpu_dot_rows(int ggml_type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
                     float* const* out, int r0, int r1);

/// A whole expert on the calling thread (GlmCpuExpert with DeepSeek types): out = down(swiglu_clamp(gate . x, up . x)),
/// unweighted. ds_cpu_expert_rows(e, x, out) == the multi-token call with nt = 1.
void ds_cpu_expert_rows_multi(const GlmCpuExpert& e, const float* const* x, int nt, float* const* out);
void ds_cpu_expert_rows(const GlmCpuExpert& e, const float* x, float* out);

}  // namespace kurhah
