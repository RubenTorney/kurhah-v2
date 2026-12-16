// Routed-expert stages for the formats that glm_experts.cu does not carry: Q4_0 2, Q4_1 3, Q5_0 6, Q5_1 7, Q8_0 8, IQ4_NL 20, MXFP4 39
// (community quants of the MoE families: legacy Q4_0/Q5_0 files, Q8_0, IQ4_NL mixes, unsloth/noctrex MXFP4_MOE).
// The row dot products are llama.cpp's own vec_dot_<type>_q8_1 (third_party/ggml_ref/vecdotq.cuh, via gq_vecdot.cuh: the generic
// quant tier's type table), with the same two reduction partitions as glm_experts.cu (Moe: a warp per row; Col1: four warps per
// row), so a row's value is what ggml-cuda's mul_mat_vec_q gives for the type. Only the plain row kernels exist here (no
// tensor-core, decode-once or shared-memory forms): correct first, fast later.
#pragma once
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "glm_experts.h"



namespace kurhah::glm {

bool glm_gq_expert_type(int ggml_type) noexcept;                   // 2 3 6 7 8 20 39
size_t glm_gq_row_bytes(int ggml_type, int64_t n) noexcept;        // 0 for the other types

// Stage 1 (gate and up rows of every group's entries) and stage 3 (down rows), the signatures of glm_experts.cu's glm_gu_kernel and
// glm_down_kernel; `xq` / `hq` point at block_q8_1 arrays. Return false if the type is not one of glm_gq_expert_type.
bool glm_gq_gu(int type, bool col1, dim3 grid, cudaStream_t s, const unsigned long long* grp_ptr, const int32_t* grp_start,
               const int32_t* n_groups, const int32_t* ent_tok, const void* xq, const GlmExpertLayout& L, float* gate, float* up);
bool glm_gq_down(int type, bool col1, dim3 grid, cudaStream_t s, const unsigned long long* grp_ptr, const int32_t* grp_start,
                 const int32_t* n_groups, const int32_t* ent_dst, const void* hq, const GlmExpertLayout& L, float* out);

}  // namespace kurhah::glm
