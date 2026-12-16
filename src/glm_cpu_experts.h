// GLM-5.3-Flash routed experts on the CPU (AVX2), the host's share of missed experts (PLAN-GLM53 §1.3, §2.3, bloc F).
//
// One expert is  y = down( swiglu_clamp(gate . x, up . x) ),  swiglu_clamp(g, u) = (g' / (1 + expf(-g'))) * u',
// g' = min(g, L), u' = clamp(u, -L, L), L = 10 (llama.cpp ggml_compute_forward_swiglu_clamp_f32, ggml-cpu/ops.cpp, fp32,
// glibc expf, no fast-math). Activations are quantized to Q8_K (ggml block_q8_K, 256 values per block) before every
// matrix: x (n_embd values) for gate and up, h (n_ff values) for down.
//
// Served (gu_type, d_type) pairs - GGML types 18 IQ3_XXS, 21 IQ3_S, 23 IQ4_XS, 11 Q3_K, 12 Q4_K, 14 Q6_K:
//   (IQ3_XXS, IQ4_XS)  39 of 42 GLM trunk layers      IQ3_XXS rows, IQ4_XS rows
//   (IQ4_XS,  Q6_K)    GLM layer 11                   IQ4_XS rows, Q6_K rows
//   (IQ3_XXS, Q6_K)    GLM layers 12 and 44           IQ3_XXS rows, Q6_K rows
//   (Q3_K,    Q4_K)    GLM layer 45 (MTP)             Q3_K rows, Q4_K rows
//   (IQ3_XXS, IQ3_S)   Ornith-1.5-122B trunk          IQ3_XXS rows, IQ3_S rows (n_embd 3072, n_ff 1024)
//   (Q4_K,    Q4_K)    the pair plumbing check        Q4_K rows
// glm_cpu_supported() answers per pair; the window excludes layers that answer false from cpu_pick.
//
// Ornith-1.5-122B (qwen35moe) trunk: (IQ4_XS, Q4_K) and (IQ3_XXS, IQ3_S), n_embd 3072, n_ff 1024, clamp = +inf (plain SwiGLU).
//
// Bit contract (tools/glm_cpu_check.cpp, tools/q35_cpu_check.cpp): the Q3_K / Q4_K / Q6_K / IQ3_XXS / IQ3_S / IQ4_XS rows are
// bit for bit ggml's x86 AVX2 ggml_vec_dot_*_q8_K (what llama.cpp's CPU backend runs). Strata's iq256_rows are not used:
// they differed from ggml x86 in 38 % of the IQ4_XS dots (tools/q35_cpu_check.cpp) and on part of the IQ3_XXS rows.
// Whatever the token count, every token's row equals the one-token call's.
#pragma once

#include <cstddef>
#include <cstdint>

namespace kurhah {

enum : int { kGlmQ3K = 11, kGlmQ4K = 12, kGlmQ6K = 14, kGlmIQ3XXS = 18, kGlmIQ3S = 21, kGlmIQ4XS = 23 };

/// One expert's three matrices: row-major, rows of `*_row` bytes, 16-byte aligned or not (loads are unaligned).
/// gate, up: n_ff rows of n_embd values; down: n_embd rows of n_ff values. n_embd and n_ff are multiples of 256.
/// The three may live in one blob or in three disk-ring areas (gate < up < down): only the pointers are used.
struct GlmCpuExpert {
    int gu_type = kGlmIQ3XXS, d_type = kGlmIQ4XS;
    const uint8_t* gate = nullptr;
    const uint8_t* up = nullptr;
    const uint8_t* down = nullptr;
    size_t gate_row = 0, up_row = 0, down_row = 0;   // bytes per row; glm_cpu_row_bytes() unless the layout pads
    int n_embd = 4096, n_ff = 2048;
    float clamp = 10.0f;
};

constexpr int kQ8KBlockBytes = 292;   // sizeof(block_q8_K): float d, int8 qs[256], int16 bsums[16]
constexpr int kGlmMaxTokens = 8;      // the window's rows

bool glm_cpu_supported(int gu_type, int d_type) noexcept;
bool glm_cpu_type_supported(int ggml_type) noexcept;
/// Bytes of one row of n values of the type (n a multiple of 256); 0 for an unsupported type.
size_t glm_cpu_row_bytes(int ggml_type, int n) noexcept;
/// Bytes of the Q8_K activation of n values.
inline size_t glm_cpu_q8k_bytes(int n) noexcept { return (size_t) (n / 256) * kQ8KBlockBytes; }

/// x[n] -> Q8_K (ggml quantize_row_q8_K, byte-identical; Strata's AVX2 version).
void glm_cpu_quant(const float* x, void* q8k, int n);

/// One matrix's dot products against nt Q8_K activations, rows [r0, r1): out[t][r] = w_r . act[t] (absolute r, so a
/// pool task passes its own row range with the same pointers). Streams each row once for all nt tokens.
void glm_cpu_dot_rows(int ggml_type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
                      float* const* out, int r0, int r1);

/// h[i] = swiglu_clamp(g[i], u[i]) for n values (see above).
void glm_cpu_swiglu_clamp(const float* g, const float* u, float* h, int n, float clamp);

/// A whole expert on the calling thread. x: nt rows of n_embd floats; out: nt rows of n_embd floats (the expert's
/// down output, unweighted). scratch is unused by the caller: buffers are on the stack (nt <= kGlmMaxTokens).
void glm_cpu_expert_rows_multi(const GlmCpuExpert& e, const float* const* x, int nt, float* const* out);
/// One token: glm_cpu_expert_rows(e, x, out) == glm_cpu_expert_rows_multi with nt = 1.
void glm_cpu_expert_rows(const GlmCpuExpert& e, const float* x, float* out);

}  // namespace kurhah
