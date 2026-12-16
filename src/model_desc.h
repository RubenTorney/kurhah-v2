// Kurhah: the description of a model, read from the GGUF metadata only (never from tensors), and the table of the
// tensors each architecture must carry. Nothing here allocates device memory or touches tensor bytes.
//
//   ModelDesc::from(gguf)         the geometry, the per-layer kinds, the routing and SwiGLU constants, the tokenizer ids;
//                                 refuses an unknown architecture and names any missing key.
//   tensor_name(arch, role, l)    the GGUF name of a tensor family at a layer.
//   expected_tensors(desc)        every tensor the file must carry (name, ggml dims, allowed types), derived from the
//                                 description. check_tensors() compares it with the file BEFORE any allocation.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "gguf.h"

namespace kurhah {

enum class ArchId { Qwen4Exp, Glm5Next, Qwen35Moe, Qwen35 };   // Qwen35: the dense qwen35 series (Qwen3.8-27B)
const char* arch_name(ArchId a);   // the value of general.architecture

enum class LayerKind { Gdn, Qsa, Kda, Mla, Attn };   // Gdn/Qsa: Qwen4Exp; Kda/Mla: Glm5Next; Gdn/Attn: Qwen35Moe (plain gated GQA)
const char* layer_kind_name(LayerKind k);
enum class FfnKind { Dense, Moe };
enum class Gating { Softmax, Sigmoid };

struct ModelDesc {
    ArchId arch = ArchId::Qwen4Exp;
    // trunk
    int64_t n_layers = 0;         // block_count (the NextN layers included)
    int64_t n_layers_main = 0;    // block_count - nextn_predict_layers
    int64_t nextn = 0;            // nextn_predict_layers
    int64_t n_embd = 0, n_vocab = 0;
    int64_t n_ff = 0;             // dense FFN width (0: no dense layer)
    int64_t leading_dense = 0;    // the first layers use the dense FFN
    // routing
    int64_t n_expert = 0, k = 0, n_shared = 0, n_ff_exp = 0, n_ff_shexp = 0;
    Gating gating = Gating::Softmax;
    bool weights_norm = false;    // GLM: from the file; Qwen: not described by the metadata (false here)
    float weights_scale = 1.0f;
    // SwiGLU clamps per layer; +infinity = none
    std::vector<float> swiglu_clamp_exp, swiglu_clamp_shexp;
    std::vector<LayerKind> kind;  // per layer
    std::vector<FfnKind> ffn;     // per layer
    // attention
    int64_t n_head = 0, n_head_kv = 0, head_dim = 0, n_rot = 0;   // Qwen: GQA heads; GLM: n_head, per-layer kv from `kind`
    // KDA (GLM)
    struct { int64_t head_dim = 0, n_head = 0, conv = 0; float gate_lower_bound = 0; } kda;
    // MLA (GLM): latent width, q/kv low ranks, nope head dims
    struct { int64_t q_lora = 0, kv_lora = 0, k_mla = 0, v_mla = 0, n_rot = 0, k_latent = 0, v_latent = 0; } mla;
    // indexer: Qwen has heads/dim/top_k and a fixed block of 4 (not in the metadata); GLM adds kpool and share_mtp
    struct { int64_t heads = 0, dim = 0, top_k = 0, kpool = 0; bool share_mtp = false; } idx;
    // Qwen GDN
    struct { int64_t state = 0, k_heads = 0, v_heads = 0, conv = 0, inner = 0, full_attn_interval = 0; } ssm;
    // Qwen35Moe: RoPE base and the multi-section split (IMRoPE; text positions use the same id in every section)
    double rope_base = 0;
    std::vector<int64_t> rope_sections;
    // hyper-connections
    struct { int64_t count = 0, low_rank = 0, sinkhorn_iters = 0; float eps = 0; } hc;   // low_rank: Qwen; sinkhorn: GLM
    // Qwen PLE (the per-layer embedding)
    struct { int64_t dim = 0; std::vector<int64_t> layers; } ple;
    float eps_rms = 1e-6f, eps_ln = 0.0f;
    int64_t eos = -1, bos = -1, eot = -1;
    int64_t context_length = 0;

    // The description; throws std::runtime_error ("model_desc: ...") on an unknown architecture or a missing key.
    static ModelDesc from(const Gguf& g);

    bool is_mtp_layer(int64_t l) const { return l >= n_layers_main; }
    bool is_moe(int64_t l) const { return ffn[(size_t) l] == FfnKind::Moe; }
    // Expert-arena layer index of a MoE layer: the MoE layers in order (-1 for a dense layer). The NextN layers come last.
    int64_t moe_index(int64_t l) const { return l < leading_dense ? -1 : l - leading_dense; }
    int64_t n_moe_layers() const { return n_layers - leading_dense; }
    int64_t n_kind(LayerKind k) const { int64_t n = 0; for (auto x : kind) n += x == k; return n; }
    std::string text() const;   // multi-line, for kurhah-inspect
};

// One entry per family of tensors of the two architectures.
enum class TRole {
    // global
    TokenEmbd, OutputNorm, Output, OutputHcNorm, OutputHcDown, OutputHcUp, PerLayerTokenEmbd,
    // every layer (GLM)
    AttnNorm, FfnNorm,
    // hyper-connection mixers: Qwen (norm/down/up/inject per half), GLM (fn/base/scale per half)
    HcAttnNorm, HcAttnDown, HcAttnUp, HcAttnInject, HcFfnNorm, HcFfnDown, HcFfnUp, HcFfnInject,
    HcAttnFn, HcAttnBase, HcAttnScale, HcFfnFn, HcFfnBase, HcFfnScale,
    // Qwen GDN
    AttnQkv, AttnGate, SsmOut, SsmAlpha, SsmConv1d,
    // shared by Qwen GDN and GLM KDA
    SsmBeta, SsmNorm, SsmDt, SsmA,
    // Qwen QSA and GLM KDA (attn_q/k/v/output are the same names)
    AttnQ, AttnK, AttnV, AttnOutput,
    // Qwen QSA
    AttnQNorm, AttnKNorm, IdxKProj, IdxQProj, IdxQNorm, IdxKNorm,
    // GLM KDA
    SsmConv1dQ, SsmConv1dK, SsmConv1dV, SsmFA, SsmFB, SsmGA, SsmGB,
    // GLM MLA and its indexer
    AttnQA, AttnQANorm, AttnQB, AttnKvAMqa, AttnKvANorm, AttnKB, AttnVB,
    IdxAttnQB, IdxAttnK, IdxKNormW, IdxKNormB, IdxProj, IdxCompApe, IdxCompGate,
    // dense FFN (GLM layers < leading_dense)
    FfnGate, FfnUp, FfnDown,
    // MoE
    Router, ProbsBias, ShexpGateInp, ShexpGate, ShexpUp, ShexpDown, ExpsGate, ExpsUp, ExpsDown,
    // GLM NextN layer
    NextnEhProj, NextnEnorm, NextnHnorm, NextnSharedHeadNorm,
    // Qwen PLE (one layer)
    PleKey, PleValue, PleNormKey, PleNormQuery, PleNormConv, PleConv1d,
    // Qwen35Moe: the post-attention RMS norm (the FFN half's input norm)
    PostAttnNorm,
    Count_
};
const char* trole_name(TRole r);
bool is_global_role(TRole r);
// The GGUF name of a family at a layer ("blk.<layer>.<name>" for the per-layer ones, `layer` ignored for the global
// ones). Throws std::invalid_argument when the architecture has no such family.
std::string tensor_name(ArchId a, TRole r, int layer);
bool role_exists(ArchId a, TRole r);

struct TensorSpec {
    TRole role = TRole::TokenEmbd;
    int layer = -1;                      // -1: global
    std::string name;
    std::vector<uint64_t> ne;            // ggml order; a 0 entry matches any extent (PLE table rows)
    std::vector<uint32_t> types;         // allowed ggml types; empty: any type the reader sizes
    bool required = true;
    bool mtp = false;                    // belongs to a NextN layer (checked always, uploaded on request)
};
std::vector<TensorSpec> expected_tensors(const ModelDesc& d);

struct TensorIssue { std::string name; std::string what; };
// Compares the table with the file: one issue per missing tensor, wrong shape or type not allowed. Extra tensors in the
// file are not issues. Pure function of the headers.
std::vector<TensorIssue> check_tensors(const Gguf& g, const std::vector<TensorSpec>& specs);
// check_tensors, printed one line per issue to stderr, then throws std::runtime_error("<who>: N tensors missing or wrong")
void require_tensors(const Gguf& g, const ModelDesc& d, const char* who);
// The table as JSON (kurhah-inspect --tensor-table): the description's header, then one object per expected tensor.
std::string tensor_table_json(const ModelDesc& d);

}  // namespace kurhah
