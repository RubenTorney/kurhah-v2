// The four ggml-base functions the vendored MMQ units call (ggml_cuda_host.cu, quantize.cu, mmq.cuh): Kurhah links no
// ggml library. Block sizes and byte sizes come from the vendored ggml-common.h's own block structs, so they cannot
// drift from the kernels that read those blocks. Types the prompt path never sees report 0 (and the MMQ dispatch
// refuses them before any size is used).
#include <cstdarg>
#include <cstdio>
#include <cstdlib>

#include "ggml.h"
#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"

namespace {
struct Traits {
    const char* name;
    int64_t blck;
    size_t size;
};

Traits traits(enum ggml_type t) {
    switch (t) {
        case GGML_TYPE_F32: return {"f32", 1, 4};
        case GGML_TYPE_F16: return {"f16", 1, 2};
        case GGML_TYPE_BF16: return {"bf16", 1, 2};
        case GGML_TYPE_Q4_0: return {"q4_0", QK4_0, sizeof(block_q4_0)};
        case GGML_TYPE_Q4_1: return {"q4_1", QK4_1, sizeof(block_q4_1)};
        case GGML_TYPE_Q5_0: return {"q5_0", QK5_0, sizeof(block_q5_0)};
        case GGML_TYPE_Q5_1: return {"q5_1", QK5_1, sizeof(block_q5_1)};
        case GGML_TYPE_Q8_0: return {"q8_0", QK8_0, sizeof(block_q8_0)};
        case GGML_TYPE_Q8_1: return {"q8_1", QK8_1, sizeof(block_q8_1)};
        case GGML_TYPE_Q2_K: return {"q2_K", QK_K, sizeof(block_q2_K)};
        case GGML_TYPE_Q3_K: return {"q3_K", QK_K, sizeof(block_q3_K)};
        case GGML_TYPE_Q4_K: return {"q4_K", QK_K, sizeof(block_q4_K)};
        case GGML_TYPE_Q5_K: return {"q5_K", QK_K, sizeof(block_q5_K)};
        case GGML_TYPE_Q6_K: return {"q6_K", QK_K, sizeof(block_q6_K)};
        case GGML_TYPE_Q8_K: return {"q8_K", QK_K, sizeof(block_q8_K)};
        case GGML_TYPE_IQ2_XXS: return {"iq2_xxs", QK_K, sizeof(block_iq2_xxs)};
        case GGML_TYPE_IQ2_XS: return {"iq2_xs", QK_K, sizeof(block_iq2_xs)};
        case GGML_TYPE_IQ2_S: return {"iq2_s", QK_K, sizeof(block_iq2_s)};
        case GGML_TYPE_IQ3_XXS: return {"iq3_xxs", QK_K, sizeof(block_iq3_xxs)};
        case GGML_TYPE_IQ3_S: return {"iq3_s", QK_K, sizeof(block_iq3_s)};
        case GGML_TYPE_IQ1_S: return {"iq1_s", QK_K, sizeof(block_iq1_s)};
        case GGML_TYPE_IQ1_M: return {"iq1_m", QK_K, sizeof(block_iq1_m)};
        case GGML_TYPE_IQ4_NL: return {"iq4_nl", QK4_NL, sizeof(block_iq4_nl)};
        case GGML_TYPE_IQ4_XS: return {"iq4_xs", QK_K, sizeof(block_iq4_xs)};
        case GGML_TYPE_MXFP4: return {"mxfp4", QK_MXFP4, sizeof(block_mxfp4)};
        case GGML_TYPE_NVFP4: return {"nvfp4", QK_NVFP4, sizeof(block_nvfp4)};
        case GGML_TYPE_Q1_0: return {"q1_0", QK1_0, sizeof(block_q1_0)};
        case GGML_TYPE_Q2_0: return {"q2_0", QK2_0, sizeof(block_q2_0)};
        default: return {"unknown", 0, 0};
    }
}
}  // namespace

extern "C" {
int64_t ggml_blck_size(enum ggml_type type) { return traits(type).blck; }
size_t ggml_type_size(enum ggml_type type) { return traits(type).size; }
const char* ggml_type_name(enum ggml_type type) { return traits(type).name; }
// the vendored ggml-quants.c (kurhah_gq_cpu, quantizers) calls it; weak so a tool that brings its own (ds_dense_types_check, quant_synth.h) wins
__attribute__((weak)) size_t ggml_row_size(enum ggml_type type, int64_t ne) { return traits(type).size * (size_t) ne / (size_t) traits(type).blck; }
void ggml_abort(const char* file, int line, const char* fmt, ...) {
    std::fprintf(stderr, "%s:%d: ", file, line);
    va_list ap;
    va_start(ap, fmt);
    std::vfprintf(stderr, fmt, ap);
    va_end(ap);
    std::fputc('\n', stderr);
    std::abort();
}
}
