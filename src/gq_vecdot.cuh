// Generic quant kernels, P1: the per-type block dot products of llama.cpp's ggml-cuda, as a type table.
// The dot products themselves are the vendored third_party/ggml_ref/vecdotq.cuh (llama.cpp tree 1cbfdd014, MIT,
// Copyright (c) 2023-2026 The ggml authors), not transcribed: vec_dot_<type>_q8_1 is the reference function. This header
// adds only the per-type constants of mmvq.cu (get_vdr_mmvq: VDR of the table, 1 for the types it does not list) and the
// ggml_cuda_type_traits qk / qi of common.cuh, so that the kernels of gq_mmvq.cu index a block exactly as ggml does.
#pragma once
#include "../third_party/ggml_ref/vecdotq.cuh"   // block structs (ggml-common.h), QK/QI, VDR_*_MMVQ, vec_dot_*_q8_1 (needs the shim include dir: CMake)

namespace kurhah::gq {

// ggml_type -> block type, qk, qi, vdr and the reference dot product; only the listed types exist
template <int T>
struct Type;

#define KURHAH_GQ_TYPE(T_, BLOCK_, QK_, QI_, VDR_, FN_)                                                      \
    template <>                                                                                              \
    struct Type<T_> {                                                                                        \
        using block = BLOCK_;                                                                                \
        static constexpr int qk = QK_;                                                                       \
        static constexpr int qi = QI_;                                                                       \
        static constexpr int vdr = VDR_;                                                                     \
        static constexpr int bytes = sizeof(BLOCK_);                                                         \
        static __device__ __forceinline__ float dot(const void* vbq, const block_q8_1* bq8_1, int kbx, int iqs) { \
            return FN_(vbq, bq8_1, kbx, iqs);                                                                \
        }                                                                                                    \
    };

KURHAH_GQ_TYPE(2, block_q4_0, QK4_0, QI4_0, VDR_Q4_0_Q8_1_MMVQ, vec_dot_q4_0_q8_1)
KURHAH_GQ_TYPE(3, block_q4_1, QK4_1, QI4_1, VDR_Q4_1_Q8_1_MMVQ, vec_dot_q4_1_q8_1)
KURHAH_GQ_TYPE(6, block_q5_0, QK5_0, QI5_0, VDR_Q5_0_Q8_1_MMVQ, vec_dot_q5_0_q8_1)
KURHAH_GQ_TYPE(7, block_q5_1, QK5_1, QI5_1, VDR_Q5_1_Q8_1_MMVQ, vec_dot_q5_1_q8_1)
KURHAH_GQ_TYPE(8, block_q8_0, QK8_0, QI8_0, VDR_Q8_0_Q8_1_MMVQ, vec_dot_q8_0_q8_1)
KURHAH_GQ_TYPE(10, block_q2_K, QK_K, QI2_K, VDR_Q2_K_Q8_1_MMVQ, vec_dot_q2_K_q8_1)
KURHAH_GQ_TYPE(11, block_q3_K, QK_K, QI3_K, VDR_Q3_K_Q8_1_MMVQ, vec_dot_q3_K_q8_1)
KURHAH_GQ_TYPE(12, block_q4_K, QK_K, QI4_K, VDR_Q4_K_Q8_1_MMVQ, vec_dot_q4_K_q8_1)
KURHAH_GQ_TYPE(13, block_q5_K, QK_K, QI5_K, VDR_Q5_K_Q8_1_MMVQ, vec_dot_q5_K_q8_1)
KURHAH_GQ_TYPE(14, block_q6_K, QK_K, QI6_K, VDR_Q6_K_Q8_1_MMVQ, vec_dot_q6_K_q8_1)
KURHAH_GQ_TYPE(16, block_iq2_xxs, QK_K, QI2_XXS, VDR_IQ2_XXS_Q8_1_MMVQ, vec_dot_iq2_xxs_q8_1)
KURHAH_GQ_TYPE(17, block_iq2_xs, QK_K, QI2_XS, VDR_IQ2_XS_Q8_1_MMVQ, vec_dot_iq2_xs_q8_1)
KURHAH_GQ_TYPE(18, block_iq3_xxs, QK_K, QI3_XXS, VDR_IQ3_XXS_Q8_1_MMVQ, vec_dot_iq3_xxs_q8_1)
KURHAH_GQ_TYPE(19, block_iq1_s, QK_K, QI1_S, 1, vec_dot_iq1_s_q8_1)   // mmvq.cu get_vdr_mmvq: not listed, 1
KURHAH_GQ_TYPE(20, block_iq4_nl, QK4_NL, QI4_NL, VDR_IQ4_NL_Q8_1_MMVQ, vec_dot_iq4_nl_q8_1)
KURHAH_GQ_TYPE(21, block_iq3_s, QK_K, QI3_S, VDR_IQ3_S_Q8_1_MMVQ, vec_dot_iq3_s_q8_1)
KURHAH_GQ_TYPE(22, block_iq2_s, QK_K, QI2_S, VDR_IQ2_S_Q8_1_MMVQ, vec_dot_iq2_s_q8_1)
KURHAH_GQ_TYPE(23, block_iq4_xs, QK_K, QI4_XS, VDR_IQ4_XS_Q8_1_MMVQ, vec_dot_iq4_xs_q8_1)
KURHAH_GQ_TYPE(29, block_iq1_m, QK_K, QI1_M, 1, vec_dot_iq1_m_q8_1)   // not listed in get_vdr_mmvq: 1
KURHAH_GQ_TYPE(39, block_mxfp4, QK_MXFP4, QI_MXFP4, VDR_MXFP4_Q8_1_MMVQ, vec_dot_mxfp4_q8_1)

#undef KURHAH_GQ_TYPE

}  // namespace kurhah::gq
