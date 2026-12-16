// GLM-5.3-Flash routed experts on the GPU: Kurhah's own grouped expert kernels (gate/up -> clamped SwiGLU -> q8_1 -> down).
//
// Same calling convention and group/entry semantics as Strata's native_expert_grouped (iq_kernels.hpp), so plan_split /
// stage_misses / the window's plan buffers are reused unchanged: group g's blob is at device address grp_ptr[g]; its
// entries [grp_start[g], grp_start[g+1]) read token ent_tok[e]'s q8_1 activation (n_embd/32 blocks per token) and write
// row ent_dst[e] of `out` (n_embd floats, NOT weighted: the router weights are applied by the combine).
//
// Blob = [gate rows | up rows | down rows], raw GGUF blocks (the layout of GlmExpertLayout, identical to Strata's
// NativeExpertLayout for the same types). Types: gate/up in {IQ3_XXS 18, IQ4_XS 23, Q3_K 11}, down in {IQ4_XS 23, Q6_K 14,
// Q4_K 12, IQ3_S 21}; Q4_K 12 and Q5_K 13 on either side (Ornith-1.5-122B NextN layer; AD-IQ3_S-IQ3_XXS file: trunk IQ3_XXS/IQ3_XXS/IQ3_S,
// NextN Q4_K x3; trunk IQ4_XS/IQ4_XS/Q4_K, n_embd 3072, n_ff 1024, clamp = +inf); n_embd and n_ff multiples of 256. DeepSeek V4.1 Flash (docs/DEEPSEEK-V41-PLAN.fr.md section 1.2; n_embd 5120,
// n_ff 2304): any of {Q2_K 10, IQ2_XXS 16, IQ2_XS 17, IQ3_XXS 18, IQ1_S 19, IQ1_M 29, IQ2_S 22} for gate/up and for down (their dot
// products are ggml's vecdotq.cuh functions, transcribed; tools/ds_experts_check.cu). GLM real model sizes (n_embd 4096, n_ff 2048):
//   IQ3_XXS/IQ3_XXS/IQ4_XS 10 878 976 B; IQ3_XXS/IQ3_XXS/Q6_K 13 303 808 B; IQ4_XS/IQ4_XS/Q6_K 15 794 176 B;
//   Q3_K/Q3_K/Q4_K 11 927 552 B (the MTP layer).
//
// Every other format of the generic tier is taken on either side too, since the quant-compat work: Q6_K and IQ3_S as gate/up, Q3_K
// as down (the same kernels), and Q4_0 Q4_1 Q5_0 Q5_1 Q8_0 IQ4_NL MXFP4 through glm_experts_gq.cu (llama.cpp's vec_dot_*_q8_1, the plain
// row kernels, both reduction orders). tools/quant_check.cu checks every type against an fp64 oracle on the GPU.
//
// Staging layout and slot size (plan D-G2): the kernels only dereference grp_ptr[g]; they never assume a slot stride. A
// window that stages missed experts as `stage_misses` does (group g at staging + g * slot_bytes) may use slot_bytes =
// layout.bytes of the layer (variable per layer: D-G2 option A) or the maximum over layers (option B); both work. A slot
// must be 16-byte aligned (blocks are read as 2-byte words, the IQ/K scale words are 4-byte aligned inside each block
// only when the blob start is 4-byte aligned; 256-byte alignment recommended, as the arena does).
//
// Numerics (never relaxed): the three stages are the vendored kernels' arithmetic, transcribed (glm_experts.cu names the
// functions). The SwiGLU's exp / division come in three flavours (SwigluExp):
//   Llama    (default) __fdividef(g, 1 + __expf(-g)) * u: what llama.cpp's CUDA backend (b9acf138) computes, bit for bit
//            on every h value of the tiny-model traces (187 392 of 187 392); the GLM reference;
//   Strata   g / (1 + __expf(-g)) * u with the IEEE division: Strata's native_expert_grouped; with clamp = +inf the outputs
//            are bit-identical to it for the pairs it has (18/23, 23/23) and for Q6_K down against its -DSTRATA_Q6K_EXPERTS
//            build (tools/glm_experts_check.cpp);
//   Accurate expf and IEEE division (ggml's CPU backend formula).
#pragma once
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace kurhah::glm {

constexpr float kGlmSwigluClamp = 10.0f;   // swiglu_clamp_exp of every GLM-5.3-Flash layer (read from the GGUF in the loader)

struct GlmExpertLayout {
    int gu_type = -1, d_type = -1;      // ggml_type of gate/up and of down
    int64_t n_embd = 0, n_ff = 0;
    size_t gu_row = 0, d_row = 0;       // bytes per row
    size_t up_off = 0, down_off = 0;    // byte offsets inside the blob
    size_t bytes = 0;                   // the whole blob
};
GlmExpertLayout glm_expert_layout(int gu_type, int d_type, int64_t n_embd, int64_t n_ff);
bool glm_expert_supported(int gu_type, int d_type, int64_t n_embd, int64_t n_ff) noexcept;

// Bytes of scratch glm_expert_grouped needs for `cap_entries` entries (gate and up as fp32, then the q8_1 blocks of h).
size_t glm_expert_scratch_bytes(int64_t cap_entries, int64_t n_ff);

// grid_groups (1 .. cap_groups; 0 = cap_groups): blocks of rows stride over the groups; the results do not depend on it.
// exp_mode: see above (Strata only for the bit-for-bit comparison with the vendored kernel).
enum class SwigluExp { Llama = 0, Strata = 1, Accurate = 2 };
// order: the reduction partition of every row dot (gate, up and down), both llama.cpp ggml-cuda MMVQ kernels:
//   Moe  (default; GLM)   one warp per row, call k = lane + 32 j, xor tree 16..1: mul_mat_vec_q_moe, what MUL_MAT_ID runs
//                         for 2 or more tokens (and Strata's row_dot);
//   Col1                  four warps per row, call k = tid + 128 j, warp 0 adds warps 1..3 then the xor tree:
//                         mul_mat_vec_q<ncols_dst = 1> (sm_80+ table), what MUL_MAT_ID runs for one token.
// The two orders generally give different bits (they agree only on rows of few calls). Either way every entry's
// result depends only on its own row and activation (grid, groups and entry count never change a bit).
enum class MmvqOrder { Moe = 0, Col1 = 1 };
void glm_expert_grouped(const GlmExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start,
                        const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_tok, int64_t cap_groups,
                        int64_t cap_entries, const void* x_q8_1, void* scratch, float* out, cudaStream_t stream,
                        float clamp, int64_t grid_groups = 0, SwigluExp exp_mode = SwigluExp::Llama,
                        MmvqOrder order = MmvqOrder::Moe,
                        int tile = 1);   // Moe, prompt path (IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S; same bits as 1):
                                         // 4 / 8 / 16 entries per weight decode (dp4a), or -1 / -2 / -4: the integer
                                         // sums on int8 tensor cores (8 / 16 / 32 entries per warp pass). IQ1_M has no
                                         // tensor-core form: -1 / -2 / -4 run its row kernel (same bits)
// ne_hint (fast kernels, tile 0 / 1): entries staged per pass (1, 2 or 4); 0 = derived from cap_entries / cap_groups. A group
// of several entries then reads its weights once per pass instead of once per entry; the bits do not change (each entry's
// sum keeps its own order).
void glm_expert_grouped(const GlmExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start,
                        const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_tok, int64_t cap_groups,
                        int64_t cap_entries, const void* x_q8_1, void* scratch, float* out, cudaStream_t stream,
                        float clamp, int64_t grid_groups, SwigluExp exp_mode, MmvqOrder order, int tile, int ne_hint);

// Residual combine of the routed parts with the shared expert, llama.cpp's arithmetic (build_moe_ffn + build_ffn):
//   out[t] = ((p0*w0) + (p1*w1) + ... + (p_{k-1}*w_{k-1})) + shared[t]
// each product rounded to fp32 on its own, the sum left to right in top-k order, no fused multiply-add. Waits for the
// host's flag like kurhah::combine_cpu when the layer has CPU entries (cpu_list[0] = count, then entry numbers
// token * k + slot, whose parts are read from `rows`); skip_mask: zero parts. `parts` = [n_tok * k][n_embd] fp32.
void glm_moe_combine(const uint32_t* flag, uint32_t value, const int32_t* cpu_list, const float* rows, const float* parts,
                     const float* weights, const float* shared, float* output, int64_t n_embd, int k, int n_tok,
                     cudaStream_t stream, const uint32_t* skip_mask = nullptr);

}  // namespace kurhah::glm
