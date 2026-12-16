// DeepSeek-V4.1-Flash router (expert_gating_func 4 = sqrt-softplus) and the routed + shared combine.
//
// Reference: llama.cpp PR #30817 b72050d + unsloth#292, deepseek41.cpp graph() and llama-graph.cpp build_moe_ffn for
// LLM_ARCH_DEEPSEEK41, on CUDA (D-DS4). With 384 experts the fused topk-moe kernel does not apply
// (ggml_cuda_should_use_topk_moe: n_expert must be a power of two <= 512, 288 or 576), so the reference runs the op chain:
//   logits  = mul_mat(ffn_gate_inp F32 [384][n_embd], ffn_norm out) at GGML_PREC_F32  -> ds_gemv_f32 (mmvf)
//   probs   = sqrt(softplus(logits)); softplus(x) = x > 20 ? x : log1pf(expf(x))      (PR fix: log1p, not log(1 + e^x))
//   sel     = probs + exp_probs_b                                                   (selection only)
//   ids     = argsort(sel, DESC)[0..5]                                              (CUDA bitonic network, 512 lanes)
//   w       = probs[ids]; s = sum_rows(w) (512-thread block tree); s = 1 * s + 1e-20 (model.py: w / (sum + 1e-20));
//   w       = w / s;  w = 1.5 * w + 0                                                (expert_weights_scale)
// Discrete decision: for distinct selection scores the bitonic DESC order is the unique sorted order, so the 6 picks by
// six argmax rounds (lowest index first) are the reference's. When the row has an exact tie that could matter (between
// any of the first 7 ranks), a NaN, or a signed zero pair, the kernel runs the reference's bitonic network itself
// (argsort.cu k_argsort_f32_i32 with bitonic_step, ncols_pad = 512) so that even ties resolve as the reference does.
// Weights are the unbiased probs in that order; the order is also the combine order.
//
// Combine (build_moe_ffn after the down projection: experts = mul(down_out [T][6][n_embd], w [T][6]), the 6 views, the
// add chain; then deepseek41.cpp ffn_out = moe_out + shexp). Two arithmetics, both exact transcriptions:
//   Fused (default; the reference on CUDA): ggml-cuda matches mul + views + add chain to its moe_weighted_reduction_f32
//     kernel (ggml-cuda.cu ggml_cuda_match_moe_weighted_reduction): sum = (e0 * 1) * w0; sum += (ek * 1) * wk, i.e. one
//     rounded product then an FMA chain fma(ek, wk, sum); then a rounded + shexp.
//   Unfused (the op graph run op by op, e.g. ggml-cpu): every product rounded, sequential rounded adds, + shexp.
// tools/ds_ggml_oracle.cpp proves the Fused form against ggml-cuda bit for bit.
#pragma once
#include <cuda_runtime.h>

#include <cstdint>

namespace kurhah::ds {

constexpr int kRouterExperts = 384;
constexpr int kRouterTopK = 6;

struct DsRouterParams {
    int n_expert = kRouterExperts;   // <= 512
    int k = kRouterTopK;             // <= 8
    bool norm = true;                // expert_weights_norm (and k > 1)
    float scale = 1.5f;              // expert_weights_scale
    float sum_eps = 1e-20f;          // model.py Gate.forward
};

// Optional top-N record (the routing trace, format v2): the N best selection scores of each row, in the order of the picks
// (ranks 0..N-1; the first k are the routed experts). Device arrays [T][n]: ids (int32), sel (sel = probs + bias, the
// selection score) and prob (the unbiased sqrt(softplus(logit)) of the same expert). n <= kMaxTopN. Ranks >= k come from
// the same argmax rounds; the bitonic network runs for a row only when the first k + 1 ranks need it, as without it, so
// the routed ids and weights are the same with or without this record.
constexpr int kMaxTopN = 16;
struct DsRouterTopN {
    int n = 0;
    int32_t* ids = nullptr;
    float* sel = nullptr;
    float* prob = nullptr;
};

// logits [T][n_expert] (already computed, e.g. by ds_gemv_f32 on ffn_gate_inp) -> ids [T][k], w [T][k]. bias: exp_probs_b
// [n_expert] (or exp_probs_b_vl for embedding input). probs_out (optional) [T][n_expert]: sqrt(softplus(logits)).
// n_fallback (optional device int): incremented once per row that took the bitonic path (diagnostics).
void ds_router(const float* logits, const float* bias, const DsRouterParams& p, int n_rows, int32_t* ids, float* w,
               cudaStream_t s, float* probs_out = nullptr, int* n_fallback = nullptr, const DsRouterTopN* top = nullptr);

// out[t] = (sum_k down[t][k] * w[t][k] in index order) + shexp[t]; down [T][k][n_embd], shexp [T][n_embd] (may be null:
// no shared term), out [T][n_embd].
enum class DsCombine { Fused, Unfused };
void ds_moe_combine(const float* down, const float* w, const float* shexp, float* out, int k, int n_embd, int n_rows,
                    cudaStream_t s, DsCombine mode = DsCombine::Fused);

}  // namespace kurhah::ds
