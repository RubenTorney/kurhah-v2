// DeepSeek-V4.1-Flash head: no hc_head, the 4 streams collapse with the last FFN's pre-mix through the graph's NON-fused
// hc_pre (il = -1), then result_norm = rms_norm(x) * output_norm (fused RMS_NORM + MUL), logits = output (Q6_K
// [n_vocab][n_embd] in the UD quants: output.weight Q6_K, token_embd Q8_0, both read from the GGUF headers) x result_norm,
// greedy argmax. The Q6_K product is ds_mmvq.h (the reference's MMVQ arithmetic). Reference: deepseek41.cpp graph() tail (PR #30817 b72050d).
#pragma once
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace kurhah::ds {

struct DsHeadW {
    const float* output_norm = nullptr;   // [n_embd]
    const void* output = nullptr;          // Q6_K rows of n_embd, n_vocab rows
    uint32_t output_type = 14;             // ggml type: 14 (Q6_K, the reference MMVQ), 13 (Q5_K) or 8 (Q8_0): the ds_nat MMVQ
};

std::size_t ds_head_scratch_bytes(int n_embd, int n_rows);

// R [T][4][n_embd], pre_last [T][4] -> x_out (optional, [T][n_embd] result_norm), logits [T][n_vocab], argmax (optional) [T].
void ds_head(const float* R, const float* pre_last, const DsHeadW& w, int n_embd, int n_vocab, int n_rows, float eps, float* logits,
             int32_t* argmax, void* scratch, cudaStream_t s, float* x_out = nullptr, float* hc_out = nullptr,
             bool multicol = false);   // multicol: one weight pass for all columns (ds_mmvq_mc.h), bitwise equal

}  // namespace kurhah::ds
