// DeepSeek-V4.1 sampler (Kurhah's own code). The chain is llama.cpp's default order,
//     penalties -> top_k -> top_p -> min_p -> temperature -> pick,
// with llama.cpp's penalty arithmetic (llama_sampler_penalties_apply: the repeat penalty multiplies a non-positive logit and
// divides a positive one; the presence penalty is applied once when the token occurs) and a counter-based Philox-4x32-10
// generator (Salmon et al., "Parallel random numbers: as easy as 1, 2, 3", SC11), so a draw is a function of (seed, position):
// the uniform of row t is philox(seed, counter + t), 24 bits of mantissa. The selection order is a strict total order (value
// descending, ties to the lower token id); NaN and -inf are never picked; top_p's cut and the final draw run in double
// arithmetic over the top_k list. temperature <= 0 (or greedy) is the plain argmax of the penalised logits, lowest id on a tie.
#pragma once
#include <cuda_runtime.h>

#include <cstdint>

namespace kurhah::ds {

struct SamplerParams {
    int top_k = 20;              // 1..64 as given; 0 (off) or more than 64 keep the widest list, 64
    float top_p = 0.95f;         // 1.0 disables the filter
    float min_p = 0.0f;          // 0 disables; keeps tokens with p >= min_p * p_max (a prefix of the top_k list)
    float temperature = 1.0f;    // <= 0 means greedy
    int min_keep = 1;            // top_p keeps at least this many
    int penalty_last_n = 0;      // 0 disables; the window over `history` to count occurrences in
    float penalty_repeat = 1.0f;
    float penalty_freq = 0.0f;
    float penalty_present = 0.0f;
    uint64_t seed = 0;           // Philox key
    uint64_t counter = 0;        // absolute draw index of row 0
    bool greedy = false;
};

// logits (n_tokens, n_vocab), device memory -> one token id per row in `out` (device memory). `history` is (n_tokens,
// history_len) int32, one row per token row, the most recent tokens last (-1 in unused slots); only the last
// `penalty_last_n` of each row are counted, ids outside [0, n_vocab) are ignored. nullptr / 0 when no penalty applies.
void sample_tokens(const float* logits, int n_tokens, int n_vocab, const int* history, int history_len, const SamplerParams& p,
                   int* out, cudaStream_t stream);

// tests: true runs the one-block reference kernel (the multi-block top-k is bit-identical to it; tools/sampler_check.cpp)
void sampler_force_reference(bool on);

}  // namespace kurhah::ds
