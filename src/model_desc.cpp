#include "model_desc.h"

#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>

namespace kurhah {

namespace {

[[noreturn]] void fail(const std::string& m) { throw std::runtime_error("model_desc: " + m); }

constexpr float kNoClamp = std::numeric_limits<float>::infinity();

// ggml type ids (gguf.h GType)
constexpr uint32_t F32 = 0, Q3_K = 11, Q4_K = 12, Q5_K = 13, Q6_K = 14, Q8_0 = 8, IQ3_XXS = 18, IQ3_S = 21, IQ4_XS = 23;
constexpr uint32_t F16 = 1, IQ1_M = 29, BF16 = 30, MXFP4 = 39;
constexpr uint32_t Q4_0 = 2, Q4_1 = 3, Q5_0 = 6, Q5_1 = 7, Q2_K = 10, IQ2_XXS = 16, IQ2_XS = 17, IQ1_S = 19, IQ4_NL = 20, IQ2_S = 22;

struct Reader {
    const Gguf& g;
    std::string p;   // "<arch>."
    int64_t req(const std::string& k) const {
        const std::string key = p + k;
        if (!g.has(key)) fail("missing key " + key);
        return g.get_i(key);
    }
    int64_t opt(const std::string& k, int64_t d) const { return g.has(p + k) ? g.get_i(p + k) : d; }
    double reqf(const std::string& k) const {
        const std::string key = p + k;
        if (!g.has(key)) fail("missing key " + key);
        return g.get_f(key);
    }
    double optf(const std::string& k, double d) const { return g.has(p + k) ? g.get_f(p + k) : d; }
    bool reqb(const std::string& k) const { return req(k) != 0; }
    const std::vector<int64_t>& ints(const std::string& k) const {
        const std::string key = p + k;
        auto it = g.meta().find(key);
        if (it == g.meta().end()) fail("missing key " + key);
        if (auto* v = std::get_if<std::vector<int64_t>>(&it->second)) return *v;
        fail("key " + key + " is not an integer array");
    }
    std::vector<float> floats(const std::string& k, size_t n) const {
        const std::string key = p + k;
        auto it = g.meta().find(key);
        if (it == g.meta().end()) fail("missing key " + key);
        std::vector<float> r;
        if (auto* v = std::get_if<std::vector<double>>(&it->second)) {
            for (double x : *v) r.push_back((float) x);
        } else if (auto* w = std::get_if<std::vector<int64_t>>(&it->second)) {
            for (int64_t x : *w) r.push_back((float) x);
        } else fail("key " + key + " is not a number array");
        if (r.size() != n) fail("key " + key + " has " + std::to_string(r.size()) + " entries, block_count is " + std::to_string(n));
        return r;
    }
};

int64_t tok_id(const Gguf& g, const char* k) { return g.has(k) ? g.get_i(k) : -1; }

ModelDesc from_qwen(const Gguf& g) {
    ModelDesc d;
    d.arch = ArchId::Qwen4Exp;
    Reader r{g, "qwen4exp."};
    d.n_embd = r.req("embedding_length");
    d.n_layers = r.req("block_count");
    d.hc.count = r.req("hyper_connection.count");
    d.hc.low_rank = r.req("hyper_connection.low_rank");
    d.n_expert = r.req("expert_count");
    d.k = r.req("expert_used_count");
    d.n_ff_exp = r.req("expert_feed_forward_length");
    d.ssm.state = r.req("ssm.state_size");
    d.ssm.k_heads = r.req("ssm.group_count");
    d.ssm.v_heads = r.req("ssm.time_step_rank");
    d.ssm.inner = r.req("ssm.inner_size");
    d.n_head = r.req("attention.head_count");
    d.n_head_kv = r.req("attention.head_count_kv");
    d.head_dim = r.req("attention.key_length");
    d.n_rot = r.req("rope.dimension_count");
    d.idx.heads = r.req("attention.indexer.head_count");
    d.idx.dim = r.req("attention.indexer.key_length");
    d.idx.top_k = r.req("attention.indexer.top_k");
    d.ssm.full_attn_interval = r.req("full_attention_interval");
    if (d.ssm.full_attn_interval <= 0) fail("qwen4exp.full_attention_interval must be positive");
    d.ssm.conv = r.opt("ssm.conv_kernel", 4);
    d.n_shared = g.has("qwen4exp.expert_shared_feed_forward_length") ? 1 : 0;
    d.n_ff_shexp = r.opt("expert_shared_feed_forward_length", 0);
    d.gating = Gating::Softmax;
    d.ple.dim = r.opt("embedding_length_per_layer_input", 0);
    if (g.has("qwen4exp.ple.layers")) d.ple.layers = r.ints("ple.layers");
    d.eps_rms = (float) r.optf("attention.layer_norm_rms_epsilon", 1e-6);
    d.context_length = r.opt("context_length", 0);
    d.nextn = 0;
    d.n_layers_main = d.n_layers;
    d.leading_dense = 0;
    for (int64_t l = 0; l < d.n_layers; ++l) {
        d.kind.push_back((l + 1) % d.ssm.full_attn_interval == 0 ? LayerKind::Qsa : LayerKind::Gdn);
        d.ffn.push_back(FfnKind::Moe);
    }
    d.swiglu_clamp_exp.assign((size_t) d.n_layers, kNoClamp);
    d.swiglu_clamp_shexp.assign((size_t) d.n_layers, kNoClamp);
    if (auto it = g.meta().find("tokenizer.ggml.tokens"); it != g.meta().end())
        if (auto* v = std::get_if<std::vector<std::string>>(&it->second)) d.n_vocab = (int64_t) v->size();
    d.eos = tok_id(g, "tokenizer.ggml.eos_token_id");
    d.bos = tok_id(g, "tokenizer.ggml.bos_token_id");
    d.eot = tok_id(g, "tokenizer.ggml.eot_token_id");
    return d;
}

ModelDesc from_glm(const Gguf& g) {
    ModelDesc d;
    d.arch = ArchId::Glm5Next;
    Reader r{g, "glm5-next."};
    d.n_layers = r.req("block_count");
    d.nextn = r.req("nextn_predict_layers");
    if (d.nextn < 0 || d.nextn >= d.n_layers) fail("glm5-next.nextn_predict_layers out of range");
    d.n_layers_main = d.n_layers - d.nextn;
    d.n_embd = r.req("embedding_length");
    d.n_vocab = r.req("vocab_size");
    d.n_ff = r.req("feed_forward_length");
    d.leading_dense = r.req("leading_dense_block_count");
    if (d.leading_dense < 0 || d.leading_dense > d.n_layers_main) fail("glm5-next.leading_dense_block_count out of range");
    d.n_expert = r.req("expert_count");
    d.k = r.req("expert_used_count");
    d.n_shared = r.req("expert_shared_count");
    d.n_ff_exp = r.req("expert_feed_forward_length");
    d.n_ff_shexp = r.req("expert_shared_feed_forward_length");
    if (r.opt("expert_group_count", 1) != 1) fail("glm5-next.expert_group_count != 1 is not supported");
    const int64_t gf = r.req("expert_gating_func");   // llama.cpp: 1 softmax, 2 sigmoid
    if (gf == 1) d.gating = Gating::Softmax;
    else if (gf == 2) d.gating = Gating::Sigmoid;
    else fail("glm5-next.expert_gating_func " + std::to_string(gf) + " (1 softmax and 2 sigmoid only)");
    d.weights_norm = r.reqb("expert_weights_norm");
    d.weights_scale = (float) r.reqf("expert_weights_scale");
    // llama.cpp applies a clamp only when the limit is positive; here a non-positive entry means none
    d.swiglu_clamp_exp = r.floats("swiglu_clamp_exp", (size_t) d.n_layers);
    d.swiglu_clamp_shexp = r.floats("swiglu_clamp_shexp", (size_t) d.n_layers);
    for (auto* v : {&d.swiglu_clamp_exp, &d.swiglu_clamp_shexp})
        for (float& x : *v) if (!(x > 0.0f)) x = kNoClamp;
    // per-layer kind: head_count_kv[l] 0 = KDA, 1 = MLA
    const std::vector<int64_t>& kv = r.ints("attention.head_count_kv");
    if ((int64_t) kv.size() != d.n_layers)
        fail("glm5-next.attention.head_count_kv has " + std::to_string(kv.size()) + " entries, block_count is " + std::to_string(d.n_layers));
    for (int64_t l = 0; l < d.n_layers; ++l) {
        if (kv[(size_t) l] == 0) d.kind.push_back(LayerKind::Kda);
        else if (kv[(size_t) l] == 1) d.kind.push_back(LayerKind::Mla);
        else fail("glm5-next.attention.head_count_kv[" + std::to_string(l) + "] = " + std::to_string(kv[(size_t) l]) + " (0 KDA or 1 MLA)");
        d.ffn.push_back(l < d.leading_dense ? FfnKind::Dense : FfnKind::Moe);
    }
    d.n_head = r.req("attention.head_count");
    d.n_head_kv = 0;
    d.kda.n_head = d.n_head;
    d.kda.head_dim = r.req("kda.head_dim");
    d.kda.conv = r.req("ssm.conv_kernel");
    d.kda.gate_lower_bound = (float) r.reqf("kda.gate_lower_bound");
    d.mla.q_lora = r.req("attention.q_lora_rank");
    d.mla.kv_lora = r.req("attention.kv_lora_rank");
    d.mla.k_latent = r.req("attention.key_length");
    d.mla.v_latent = r.req("attention.value_length");
    d.mla.k_mla = r.req("attention.key_length_mla");
    d.mla.v_mla = r.req("attention.value_length_mla");
    d.mla.n_rot = r.req("rope.dimension_count");
    d.n_rot = d.mla.n_rot;
    d.head_dim = d.mla.k_mla;
    d.idx.heads = r.req("attention.indexer.head_count");
    d.idx.dim = r.req("attention.indexer.key_length");
    d.idx.top_k = r.req("attention.indexer.top_k");
    d.idx.kpool = r.req("attention.indexer.kpool");
    d.idx.share_mtp = r.opt("attention.indexer.index_share_mtp", 0) != 0;
    d.hc.count = r.req("hyper_connection.count");
    d.hc.sinkhorn_iters = r.req("hyper_connection.sinkhorn_iterations");
    d.hc.eps = (float) r.reqf("hyper_connection.epsilon");
    d.eps_rms = (float) r.reqf("attention.layer_norm_rms_epsilon");
    d.eps_ln = (float) r.reqf("attention.layer_norm_epsilon");
    d.context_length = r.opt("context_length", 0);
    d.eos = tok_id(g, "tokenizer.ggml.eos_token_id");
    d.bos = tok_id(g, "tokenizer.ggml.bos_token_id");
    d.eot = tok_id(g, "tokenizer.ggml.eot_token_id");
    for (int64_t v : {d.n_embd, d.n_vocab, d.n_ff, d.n_expert, d.k, d.n_ff_exp, d.n_head, d.kda.head_dim, d.kda.conv, d.mla.q_lora,
                      d.mla.kv_lora, d.mla.k_mla, d.mla.v_mla, d.idx.heads, d.idx.dim, d.idx.top_k, d.idx.kpool, d.hc.count})
        if (v <= 0) fail("a geometry key is not positive");
    if (d.k > d.n_expert) fail("expert_used_count exceeds expert_count");
    return d;
}

// qwen35moe (Qwen3.5/3.6-MoE family: Ornith-1.5-122B). Keys and layer pattern as llama.cpp's
// src/models/qwen35moe.cpp load_arch_hparams (tree 1cbfdd014, lines 4-34): the recurrent (GDN) layers come from
// attention.recurrent_layers when present, else (i + 1) % full_attention_interval != 0 for the trunk; the NextN layers
// (the last nextn_predict_layers blocks) are full-attention MoE blocks.
// qwen35 (the dense Qwen3.5/3.8 series, Qwen3.8-27B): the same keys and layer pattern under the "qwen35." prefix (llama.cpp
// src/models/qwen35.cpp load_arch_hparams), a dense SwiGLU FFN of feed_forward_length in every block (the NextN block's too)
// instead of the routed experts.
ModelDesc from_q35(const Gguf& g, bool dense) {
    ModelDesc d;
    d.arch = dense ? ArchId::Qwen35 : ArchId::Qwen35Moe;
    Reader r{g, dense ? "qwen35." : "qwen35moe."};
    d.n_layers = r.req("block_count");
    d.nextn = r.opt("nextn_predict_layers", 0);
    if (d.nextn < 0 || d.nextn >= d.n_layers) fail("qwen35moe.nextn_predict_layers out of range");
    d.n_layers_main = d.n_layers - d.nextn;
    d.n_embd = r.req("embedding_length");
    if (dense) {
        d.n_ff = r.req("feed_forward_length");
        d.leading_dense = d.n_layers;   // every block dense (moe_index() -1 everywhere, no arena layer)
    } else {
        d.n_expert = r.req("expert_count");
        d.k = r.req("expert_used_count");
        d.n_ff_exp = r.req("expert_feed_forward_length");
        d.n_ff_shexp = r.opt("expert_shared_feed_forward_length", 0);
        d.n_shared = d.n_ff_shexp > 0 ? 1 : 0;
        d.gating = Gating::Softmax;   // LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX, weights normalised (build_layer_ffn: norm_w = true)
        d.weights_norm = true;
        d.weights_scale = (float) r.optf("expert_weights_scale", 0.0);   // 0: build_moe_ffn applies no scale
    }
    d.n_head = r.req("attention.head_count");
    d.n_head_kv = r.req("attention.head_count_kv");
    d.head_dim = r.req("attention.key_length");
    if (r.opt("attention.value_length", d.head_dim) != d.head_dim) fail("qwen35moe: key_length != value_length");
    d.n_rot = r.req("rope.dimension_count");
    d.rope_base = r.reqf("rope.freq_base");
    if (auto it = g.meta().find(r.p + "rope.dimension_sections"); it != g.meta().end())
        if (auto* v = std::get_if<std::vector<int64_t>>(&it->second)) d.rope_sections = *v;
    d.ssm.conv = r.req("ssm.conv_kernel");
    d.ssm.state = r.req("ssm.state_size");
    d.ssm.k_heads = r.req("ssm.group_count");
    d.ssm.v_heads = r.req("ssm.time_step_rank");
    d.ssm.inner = r.req("ssm.inner_size");
    d.ssm.full_attn_interval = r.opt("full_attention_interval", 4);
    if (d.ssm.full_attn_interval <= 0) fail("qwen35moe.full_attention_interval must be positive");
    if (d.ssm.inner != d.ssm.state * d.ssm.v_heads) fail("qwen35moe: ssm.inner_size != state_size x time_step_rank (head_v_dim must be the state size)");
    if (d.ssm.k_heads <= 0 || d.ssm.v_heads % d.ssm.k_heads != 0) fail("qwen35moe: time_step_rank is not a multiple of group_count");
    d.eps_rms = (float) r.reqf("attention.layer_norm_rms_epsilon");
    d.context_length = r.opt("context_length", 0);
    std::vector<bool> recr((size_t) d.n_layers, false);
    if (auto it = g.meta().find(r.p + "attention.recurrent_layers"); it != g.meta().end()) {
        const std::vector<int64_t>* v = std::get_if<std::vector<int64_t>>(&it->second);
        if (!v || (int64_t) v->size() != d.n_layers) fail("qwen35moe.attention.recurrent_layers must have block_count entries");
        for (int64_t l = 0; l < d.n_layers; ++l) recr[(size_t) l] = (*v)[(size_t) l] != 0;
    } else {
        for (int64_t l = 0; l < d.n_layers; ++l) recr[(size_t) l] = l < d.n_layers_main && (l + 1) % d.ssm.full_attn_interval != 0;
    }
    for (int64_t l = 0; l < d.n_layers; ++l) {
        if (l >= d.n_layers_main && recr[(size_t) l]) fail("qwen35moe: a NextN layer is marked recurrent");
        d.kind.push_back(recr[(size_t) l] ? LayerKind::Gdn : LayerKind::Attn);
        d.ffn.push_back(dense ? FfnKind::Dense : FfnKind::Moe);
    }
    d.swiglu_clamp_exp.assign((size_t) d.n_layers, kNoClamp);
    d.swiglu_clamp_shexp.assign((size_t) d.n_layers, kNoClamp);
    if (auto it = g.meta().find("tokenizer.ggml.tokens"); it != g.meta().end())
        if (auto* v = std::get_if<std::vector<std::string>>(&it->second)) d.n_vocab = (int64_t) v->size();
    if (d.n_vocab == 0)
        if (const Tensor* t = g.find("token_embd.weight"); t && t->ne.size() == 2) d.n_vocab = (int64_t) t->ne[1];
    d.eos = tok_id(g, "tokenizer.ggml.eos_token_id");
    d.bos = tok_id(g, "tokenizer.ggml.bos_token_id");
    d.eot = tok_id(g, "tokenizer.ggml.eot_token_id");
    for (int64_t v : {d.n_embd, d.n_vocab, dense ? d.n_ff : d.n_expert, dense ? d.n_ff : d.k, dense ? d.n_ff : d.n_ff_exp, d.n_head,
                      d.n_head_kv, d.head_dim, d.n_rot, d.ssm.conv, d.ssm.state, d.ssm.k_heads, d.ssm.v_heads})
        if (v <= 0) fail("a qwen35moe geometry key is not positive");
    if (d.k > d.n_expert) fail("expert_used_count exceeds expert_count");
    if (d.n_head % d.n_head_kv != 0) fail("qwen35moe: head_count is not a multiple of head_count_kv");
    return d;
}

}  // namespace

const char* arch_name(ArchId a) {
    return a == ArchId::Qwen4Exp ? "qwen4exp" : a == ArchId::Glm5Next ? "glm5-next" : a == ArchId::Qwen35 ? "qwen35" : "qwen35moe";
}

const char* layer_kind_name(LayerKind k) {
    switch (k) {
    case LayerKind::Gdn: return "GDN";
    case LayerKind::Qsa: return "QSA";
    case LayerKind::Kda: return "KDA";
    case LayerKind::Mla: return "MLA";
    case LayerKind::Attn: return "ATTN";
    }
    return "?";
}

ModelDesc ModelDesc::from(const Gguf& g) {
    if (!g.has("general.architecture")) fail("missing key general.architecture");
    const std::string a = g.arch();
    if (a == "qwen4exp") return from_qwen(g);
    if (a == "glm5-next") return from_glm(g);
    if (a == "qwen35moe") return from_q35(g, false);
    if (a == "qwen35") return from_q35(g, true);
    fail("unknown architecture '" + a + "' (qwen4exp, glm5-next, qwen35moe and qwen35 only)");
}

std::string ModelDesc::text() const {
    std::string s;
    char b[768];
#define line(...) do { std::snprintf(b, sizeof b, __VA_ARGS__); s += b; s += '\n'; } while (0)
    line("architecture      %s", arch_name(arch));
    line("layers            %lld (%lld main + %lld NextN), embd %lld, vocab %lld, context %lld", (long long) n_layers,
         (long long) n_layers_main, (long long) nextn, (long long) n_embd, (long long) n_vocab, (long long) context_length);
    line("routing           %lld experts, top-%lld, %lld shared, expert ffn %lld, shared ffn %lld, gating %s%s, weights scale %g",
         (long long) n_expert, (long long) k, (long long) n_shared, (long long) n_ff_exp, (long long) n_ff_shexp,
         gating == Gating::Sigmoid ? "sigmoid" : "softmax", weights_norm ? " + normalised" : "", (double) weights_scale);
    if (n_ff) line("dense ffn         %lld wide in the first %lld layers", (long long) n_ff, (long long) leading_dense);
    if (arch == ArchId::Glm5Next) {
        line("KDA               %lld layers, %lld heads x %lld, conv %lld, gate lower bound %g", (long long) n_kind(LayerKind::Kda),
             (long long) kda.n_head, (long long) kda.head_dim, (long long) kda.conv, (double) kda.gate_lower_bound);
        line("MLA               %lld layers, q_lora %lld, kv_lora %lld, head %lld/%lld (nope), latent %lld/%lld, n_rot %lld",
             (long long) n_kind(LayerKind::Mla), (long long) mla.q_lora, (long long) mla.kv_lora, (long long) mla.k_mla,
             (long long) mla.v_mla, (long long) mla.k_latent, (long long) mla.v_latent, (long long) mla.n_rot);
        line("indexer           %lld heads x %lld, top-%lld, kpool %lld, shared with MTP %s", (long long) idx.heads, (long long) idx.dim,
             (long long) idx.top_k, (long long) idx.kpool, idx.share_mtp ? "yes" : "no");
        line("hyper-connections %lld streams, %lld Sinkhorn iterations, eps %g", (long long) hc.count, (long long) hc.sinkhorn_iters,
             (double) hc.eps);
        line("eps               rms %g, layer norm %g", (double) eps_rms, (double) eps_ln);
    } else if (arch == ArchId::Qwen35Moe || arch == ArchId::Qwen35) {
        line("GDN/ATTN          %lld GDN + %lld gated-attention layers (every %lld-th), state %lld, k-heads %lld, v-heads %lld, inner %lld, conv %lld",
             (long long) n_kind(LayerKind::Gdn), (long long) n_kind(LayerKind::Attn), (long long) ssm.full_attn_interval,
             (long long) ssm.state, (long long) ssm.k_heads, (long long) ssm.v_heads, (long long) ssm.inner, (long long) ssm.conv);
        std::string sec;
        for (int64_t x : rope_sections) sec += (sec.empty() ? "" : ",") + std::to_string(x);
        line("attention         %lld heads, %lld kv heads, head %lld, n_rot %lld, rope base %g, sections [%s]", (long long) n_head,
             (long long) n_head_kv, (long long) head_dim, (long long) n_rot, rope_base, sec.c_str());
        line("eps               rms %g", (double) eps_rms);
    } else {
        line("GDN/QSA           %lld GDN + %lld QSA layers (every %lld-th), state %lld, k-heads %lld, v-heads %lld, inner %lld, conv %lld",
             (long long) n_kind(LayerKind::Gdn), (long long) n_kind(LayerKind::Qsa), (long long) ssm.full_attn_interval,
             (long long) ssm.state, (long long) ssm.k_heads, (long long) ssm.v_heads, (long long) ssm.inner, (long long) ssm.conv);
        line("attention         %lld heads, %lld kv heads, head %lld, n_rot %lld; indexer %lld heads x %lld, top-%lld", (long long) n_head,
             (long long) n_head_kv, (long long) head_dim, (long long) n_rot, (long long) idx.heads, (long long) idx.dim,
             (long long) idx.top_k);
        line("hyper-connections %lld streams, low rank %lld; PLE dim %lld", (long long) hc.count, (long long) hc.low_rank, (long long) ple.dim);
        line("eps               rms %g", (double) eps_rms);
    }
    float cmin = kNoClamp, cmax = 0;
    bool any = false;
    for (float c : swiglu_clamp_exp) if (std::isfinite(c)) { any = true; cmin = std::fmin(cmin, c); cmax = std::fmax(cmax, c); }
    if (any) line("swiglu clamp      experts %g..%g, shared %g (infinity = none)", (double) cmin, (double) cmax, (double) swiglu_clamp_shexp[0]);
    else line("swiglu clamp      none");
    line("token ids         eos %lld, bos %lld, eot %lld", (long long) eos, (long long) bos, (long long) eot);
    // the layer pattern, one character per layer: K/M/G/Q for the kind, lower case for a dense ffn, '|' before the NextN layers
#undef line
    s += "layer kinds       ";
    for (int64_t l = 0; l < n_layers; ++l) {
        if (l == n_layers_main) s += '|';
        char c = "GQKMA"[(int) kind[(size_t) l]];
        if (ffn[(size_t) l] == FfnKind::Dense) c = (char) (c - 'A' + 'a');
        s += c;
    }
    s += '\n';
    return s;
}

// ---------------------------------------------------------------------------------------------------- names

namespace {

struct RoleInfo { const char* name; const char* qwen; const char* glm; };   // GGUF suffix per architecture; nullptr: none

const RoleInfo kRoles[] = {
    /* TokenEmbd */ {"TokenEmbd", "token_embd.weight", "token_embd.weight"},
    /* OutputNorm */ {"OutputNorm", nullptr, "output_norm.weight"},
    /* Output */ {"Output", "output.weight", "output.weight"},
    /* OutputHcNorm */ {"OutputHcNorm", "output_hc_norm.weight", nullptr},
    /* OutputHcDown */ {"OutputHcDown", "output_hc_down.weight", nullptr},
    /* OutputHcUp */ {"OutputHcUp", "output_hc_up.weight", nullptr},
    /* PerLayerTokenEmbd */ {"PerLayerTokenEmbd", "per_layer_token_embd.weight", nullptr},
    /* AttnNorm */ {"AttnNorm", nullptr, "attn_norm.weight"},
    /* FfnNorm */ {"FfnNorm", nullptr, "ffn_norm.weight"},
    /* HcAttnNorm */ {"HcAttnNorm", "hc_attn_norm.weight", nullptr},
    /* HcAttnDown */ {"HcAttnDown", "hc_attn_down.weight", nullptr},
    /* HcAttnUp */ {"HcAttnUp", "hc_attn_up.weight", nullptr},
    /* HcAttnInject */ {"HcAttnInject", "hc_attn_inject.weight", nullptr},
    /* HcFfnNorm */ {"HcFfnNorm", "hc_ffn_norm.weight", nullptr},
    /* HcFfnDown */ {"HcFfnDown", "hc_ffn_down.weight", nullptr},
    /* HcFfnUp */ {"HcFfnUp", "hc_ffn_up.weight", nullptr},
    /* HcFfnInject */ {"HcFfnInject", "hc_ffn_inject.weight", nullptr},
    /* HcAttnFn */ {"HcAttnFn", nullptr, "hc_attn_fn.weight"},
    /* HcAttnBase */ {"HcAttnBase", nullptr, "hc_attn_base.weight"},
    /* HcAttnScale */ {"HcAttnScale", nullptr, "hc_attn_scale.weight"},
    /* HcFfnFn */ {"HcFfnFn", nullptr, "hc_ffn_fn.weight"},
    /* HcFfnBase */ {"HcFfnBase", nullptr, "hc_ffn_base.weight"},
    /* HcFfnScale */ {"HcFfnScale", nullptr, "hc_ffn_scale.weight"},
    /* AttnQkv */ {"AttnQkv", "attn_qkv.weight", nullptr},
    /* AttnGate */ {"AttnGate", "attn_gate.weight", nullptr},
    /* SsmOut */ {"SsmOut", "ssm_out.weight", nullptr},
    /* SsmAlpha */ {"SsmAlpha", "ssm_alpha.weight", nullptr},
    /* SsmConv1d */ {"SsmConv1d", "ssm_conv1d.weight", nullptr},
    /* SsmBeta */ {"SsmBeta", "ssm_beta.weight", "ssm_beta.weight"},
    /* SsmNorm */ {"SsmNorm", "ssm_norm.weight", "ssm_norm.weight"},
    /* SsmDt */ {"SsmDt", "ssm_dt.bias", "ssm_dt.bias"},
    /* SsmA */ {"SsmA", "ssm_a", "ssm_a"},
    /* AttnQ */ {"AttnQ", "attn_q.weight", "attn_q.weight"},
    /* AttnK */ {"AttnK", "attn_k.weight", "attn_k.weight"},
    /* AttnV */ {"AttnV", "attn_v.weight", "attn_v.weight"},
    /* AttnOutput */ {"AttnOutput", "attn_output.weight", "attn_output.weight"},
    /* AttnQNorm */ {"AttnQNorm", "attn_q_norm.weight", nullptr},
    /* AttnKNorm */ {"AttnKNorm", "attn_k_norm.weight", nullptr},
    /* IdxKProj */ {"IdxKProj", "indexer.k_proj.weight", nullptr},
    /* IdxQProj */ {"IdxQProj", "indexer.q_proj.weight", nullptr},
    /* IdxQNorm */ {"IdxQNorm", "indexer.q_norm.weight", nullptr},
    /* IdxKNorm */ {"IdxKNorm", "indexer.k_norm.weight", nullptr},
    /* SsmConv1dQ */ {"SsmConv1dQ", nullptr, "ssm_conv1d_q.weight"},
    /* SsmConv1dK */ {"SsmConv1dK", nullptr, "ssm_conv1d_k.weight"},
    /* SsmConv1dV */ {"SsmConv1dV", nullptr, "ssm_conv1d_v.weight"},
    /* SsmFA */ {"SsmFA", nullptr, "ssm_f_a.weight"},
    /* SsmFB */ {"SsmFB", nullptr, "ssm_f_b.weight"},
    /* SsmGA */ {"SsmGA", nullptr, "ssm_g_a.weight"},
    /* SsmGB */ {"SsmGB", nullptr, "ssm_g_b.weight"},
    /* AttnQA */ {"AttnQA", nullptr, "attn_q_a.weight"},
    /* AttnQANorm */ {"AttnQANorm", nullptr, "attn_q_a_norm.weight"},
    /* AttnQB */ {"AttnQB", nullptr, "attn_q_b.weight"},
    /* AttnKvAMqa */ {"AttnKvAMqa", nullptr, "attn_kv_a_mqa.weight"},
    /* AttnKvANorm */ {"AttnKvANorm", nullptr, "attn_kv_a_norm.weight"},
    /* AttnKB */ {"AttnKB", nullptr, "attn_k_b.weight"},
    /* AttnVB */ {"AttnVB", nullptr, "attn_v_b.weight"},
    /* IdxAttnQB */ {"IdxAttnQB", nullptr, "indexer.attn_q_b.weight"},
    /* IdxAttnK */ {"IdxAttnK", nullptr, "indexer.attn_k.weight"},
    /* IdxKNormW */ {"IdxKNormW", nullptr, "indexer.k_norm.weight"},
    /* IdxKNormB */ {"IdxKNormB", nullptr, "indexer.k_norm.bias"},
    /* IdxProj */ {"IdxProj", nullptr, "indexer.proj.weight"},
    /* IdxCompApe */ {"IdxCompApe", nullptr, "indexer_compressor_ape.weight"},
    /* IdxCompGate */ {"IdxCompGate", nullptr, "indexer_compressor_gate.weight"},
    /* FfnGate */ {"FfnGate", nullptr, "ffn_gate.weight"},
    /* FfnUp */ {"FfnUp", nullptr, "ffn_up.weight"},
    /* FfnDown */ {"FfnDown", nullptr, "ffn_down.weight"},
    /* Router */ {"Router", "ffn_gate_inp.weight", "ffn_gate_inp.weight"},
    /* ProbsBias */ {"ProbsBias", nullptr, "exp_probs_b.bias"},
    /* ShexpGateInp */ {"ShexpGateInp", "ffn_gate_inp_shexp.weight", nullptr},
    /* ShexpGate */ {"ShexpGate", "ffn_gate_shexp.weight", "ffn_gate_shexp.weight"},
    /* ShexpUp */ {"ShexpUp", "ffn_up_shexp.weight", "ffn_up_shexp.weight"},
    /* ShexpDown */ {"ShexpDown", "ffn_down_shexp.weight", "ffn_down_shexp.weight"},
    /* ExpsGate */ {"ExpsGate", "ffn_gate_exps.weight", "ffn_gate_exps.weight"},
    /* ExpsUp */ {"ExpsUp", "ffn_up_exps.weight", "ffn_up_exps.weight"},
    /* ExpsDown */ {"ExpsDown", "ffn_down_exps.weight", "ffn_down_exps.weight"},
    /* NextnEhProj */ {"NextnEhProj", nullptr, "nextn.eh_proj.weight"},
    /* NextnEnorm */ {"NextnEnorm", nullptr, "nextn.enorm.weight"},
    /* NextnHnorm */ {"NextnHnorm", nullptr, "nextn.hnorm.weight"},
    /* NextnSharedHeadNorm */ {"NextnSharedHeadNorm", nullptr, "nextn.shared_head_norm.weight"},
    /* PleKey */ {"PleKey", "ple_key.weight", nullptr},
    /* PleValue */ {"PleValue", "ple_value.weight", nullptr},
    /* PleNormKey */ {"PleNormKey", "ple_norm_key.weight", nullptr},
    /* PleNormQuery */ {"PleNormQuery", "ple_norm_query.weight", nullptr},
    /* PleNormConv */ {"PleNormConv", "ple_norm_conv.weight", nullptr},
    /* PleConv1d */ {"PleConv1d", "ple_conv1d.weight", nullptr},
    /* PostAttnNorm */ {"PostAttnNorm", nullptr, nullptr},
};
static_assert(sizeof(kRoles) / sizeof(kRoles[0]) == (size_t) TRole::Count_, "one RoleInfo per TRole, in enum order");

const RoleInfo& info(TRole r) { return kRoles[(size_t) r]; }
// qwen35moe names (llama.cpp llama-arch.cpp LLM_TENSOR_* of LLM_ARCH_QWEN35MOE)
const char* q35_suffix(TRole r) {
    switch (r) {
    case TRole::TokenEmbd: return "token_embd.weight";
    case TRole::OutputNorm: return "output_norm.weight";
    case TRole::Output: return "output.weight";
    case TRole::AttnNorm: return "attn_norm.weight";
    case TRole::PostAttnNorm: return "post_attention_norm.weight";
    case TRole::AttnQkv: return "attn_qkv.weight";
    case TRole::AttnGate: return "attn_gate.weight";
    case TRole::SsmOut: return "ssm_out.weight";
    case TRole::SsmAlpha: return "ssm_alpha.weight";
    case TRole::SsmBeta: return "ssm_beta.weight";
    case TRole::SsmConv1d: return "ssm_conv1d.weight";
    case TRole::SsmNorm: return "ssm_norm.weight";
    case TRole::SsmDt: return "ssm_dt.bias";
    case TRole::SsmA: return "ssm_a";
    case TRole::AttnQ: return "attn_q.weight";
    case TRole::AttnK: return "attn_k.weight";
    case TRole::AttnV: return "attn_v.weight";
    case TRole::AttnOutput: return "attn_output.weight";
    case TRole::AttnQNorm: return "attn_q_norm.weight";
    case TRole::AttnKNorm: return "attn_k_norm.weight";
    case TRole::Router: return "ffn_gate_inp.weight";
    case TRole::ShexpGateInp: return "ffn_gate_inp_shexp.weight";
    case TRole::ShexpGate: return "ffn_gate_shexp.weight";
    case TRole::ShexpUp: return "ffn_up_shexp.weight";
    case TRole::ShexpDown: return "ffn_down_shexp.weight";
    case TRole::ExpsGate: return "ffn_gate_exps.weight";
    case TRole::ExpsUp: return "ffn_up_exps.weight";
    case TRole::ExpsDown: return "ffn_down_exps.weight";
    case TRole::FfnGate: return "ffn_gate.weight";
    case TRole::FfnUp: return "ffn_up.weight";
    case TRole::FfnDown: return "ffn_down.weight";
    case TRole::NextnEhProj: return "nextn.eh_proj.weight";
    case TRole::NextnEnorm: return "nextn.enorm.weight";
    case TRole::NextnHnorm: return "nextn.hnorm.weight";
    case TRole::NextnSharedHeadNorm: return "nextn.shared_head_norm.weight";
    default: return nullptr;
    }
}
const char* suffix(ArchId a, TRole r) {
    if (a == ArchId::Qwen35Moe || a == ArchId::Qwen35) return q35_suffix(r);
    return a == ArchId::Qwen4Exp ? info(r).qwen : info(r).glm;
}

}  // namespace

const char* trole_name(TRole r) { return info(r).name; }

bool is_global_role(TRole r) {
    switch (r) {
    case TRole::TokenEmbd: case TRole::OutputNorm: case TRole::Output: case TRole::OutputHcNorm: case TRole::OutputHcDown:
    case TRole::OutputHcUp: case TRole::PerLayerTokenEmbd: return true;
    default: return false;
    }
}

bool role_exists(ArchId a, TRole r) { return suffix(a, r) != nullptr; }

std::string tensor_name(ArchId a, TRole r, int layer) {
    const char* s = suffix(a, r);
    if (!s) throw std::invalid_argument(std::string("tensor_name: ") + arch_name(a) + " has no tensor family " + trole_name(r));
    return is_global_role(r) ? std::string(s) : "blk." + std::to_string(layer) + "." + s;
}

// ---------------------------------------------------------------------------------------------------- table

std::vector<TensorSpec> expected_tensors(const ModelDesc& d) {
    std::vector<TensorSpec> v;
    const ArchId A = d.arch;
    auto u = [](int64_t x) { return (uint64_t) x; };
    // types: {} any; the sets below are the ones the engine's kernels are built for
    const std::vector<uint32_t> any, f32{F32};
    const std::vector<uint32_t> mat{Q8_0, Q6_K, Q4_K, Q3_K, IQ4_XS};                  // MMVQ dense matrices (native_mmvq)
    const std::vector<uint32_t> exps{IQ3_XXS, IQ4_XS, Q3_K, Q4_K, Q6_K};              // routed experts, either side
    // qwen4exp (Strata's kernels): the grouped expert kernels take is_iq() (iq_kernels.cu), the embedding embed_type_supported(); the
    // other tensors keep `any` (the window refuses what native_mmvq cannot run, with its own message)
    const std::vector<uint32_t> q4e_exps{IQ2_XXS, IQ2_XS, IQ3_XXS, IQ4_NL, IQ3_S, IQ2_S, IQ4_XS, IQ1_M, 42, Q3_K, Q4_K, Q5_K, Q5_1, Q5_0, Q4_0, Q4_1, Q8_0, 40};
    const std::vector<uint32_t> q4e_embd{IQ2_XXS, IQ2_XS, IQ3_XXS, IQ4_NL, IQ3_S, IQ2_S, IQ4_XS, IQ1_M, 42, Q3_K, Q4_K, Q5_K, Q5_1, Q5_0, Q4_0, Q4_1, Q8_0, 40, BF16};
    auto add = [&](TRole r, int layer, std::vector<uint64_t> ne, const std::vector<uint32_t>& types, bool mtp = false) {
        TensorSpec t;
        t.role = r;
        t.layer = layer;
        t.name = tensor_name(A, r, layer);
        t.ne = std::move(ne);
        t.types = types;
        t.mtp = mtp;
        v.push_back(std::move(t));
    };
    if (A == ArchId::Qwen35Moe || A == ArchId::Qwen35) {
        // the kernels' types (q35 window): dense MMVQ Q8_0 / Q5_K (the NextN block is Q5_K in the AD files), routed
        // experts IQ4_XS / Q4_K (trunk) and Q5_K (NextN); norms, router, shared-expert gate and GDN vectors F32.
        // qwen35 (dense, q35d window): every matrix through the type-generic MMVQ (gq_mmvq.h), the embedding row decoded in F32
        // (q35d_ops.h), the head any MMVQ type.
        const bool dn = A == ArchId::Qwen35;
        // every type of the generic tier (gq_mmvq.h through ds_nat for qwen35moe, directly for qwen35): Q4_0 .. IQ1_M, MXFP4
        const std::vector<uint32_t> gqm{Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ2_XXS, IQ2_XS, IQ3_XXS, IQ1_S, IQ4_NL, IQ3_S, IQ2_S, IQ4_XS, IQ1_M, MXFP4};
        // the token embedding rows (q35d_ops.h embed_rows, src/quant_dq.h)
        const std::vector<uint32_t> embd{F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_NL, IQ3_XXS, IQ3_S, IQ4_XS};
        // routed experts, either side (glm_experts.cu + glm_experts_gq.cu: glm_expert_supported)
        const std::vector<uint32_t> qexp{Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ2_XXS, IQ2_XS, IQ3_XXS, IQ1_S, IQ4_NL, IQ3_S, IQ2_S, IQ4_XS, IQ1_M, MXFP4};
        const std::vector<uint32_t>& qmat = gqm;
        const int64_t chan = 2 * d.ssm.k_heads * d.ssm.state + d.ssm.inner;
        add(TRole::TokenEmbd, -1, {u(d.n_embd), u(d.n_vocab)}, embd);
        add(TRole::OutputNorm, -1, {u(d.n_embd)}, f32);
        add(TRole::Output, -1, {u(d.n_embd), u(d.n_vocab)}, gqm);
        for (int64_t li = 0; li < d.n_layers; ++li) {
            const int l = (int) li;
            const bool mtp = d.is_mtp_layer(li);
            add(TRole::AttnNorm, l, {u(d.n_embd)}, f32, mtp);
            add(TRole::PostAttnNorm, l, {u(d.n_embd)}, f32, mtp);
            if (d.kind[(size_t) li] == LayerKind::Gdn) {
                add(TRole::AttnQkv, l, {u(d.n_embd), u(chan)}, qmat);
                add(TRole::AttnGate, l, {u(d.n_embd), u(d.ssm.inner)}, qmat);
                add(TRole::SsmConv1d, l, {u(d.ssm.conv), u(chan)}, f32);
                add(TRole::SsmDt, l, {u(d.ssm.v_heads)}, f32);
                add(TRole::SsmA, l, {u(d.ssm.v_heads)}, f32);
                add(TRole::SsmBeta, l, {u(d.n_embd), u(d.ssm.v_heads)}, qmat);
                add(TRole::SsmAlpha, l, {u(d.n_embd), u(d.ssm.v_heads)}, qmat);
                add(TRole::SsmNorm, l, {u(d.ssm.state)}, f32);
                add(TRole::SsmOut, l, {u(d.ssm.inner), u(d.n_embd)}, qmat);
            } else {
                add(TRole::AttnQ, l, {u(d.n_embd), u(d.n_head * d.head_dim * 2)}, qmat, mtp);   // query and its output gate, interleaved per head
                add(TRole::AttnK, l, {u(d.n_embd), u(d.n_head_kv * d.head_dim)}, qmat, mtp);
                add(TRole::AttnV, l, {u(d.n_embd), u(d.n_head_kv * d.head_dim)}, qmat, mtp);
                add(TRole::AttnOutput, l, {u(d.n_head * d.head_dim), u(d.n_embd)}, qmat, mtp);
                add(TRole::AttnQNorm, l, {u(d.head_dim)}, f32, mtp);
                add(TRole::AttnKNorm, l, {u(d.head_dim)}, f32, mtp);
            }
            if (dn) {
                add(TRole::FfnGate, l, {u(d.n_embd), u(d.n_ff)}, qmat, mtp);
                add(TRole::FfnUp, l, {u(d.n_embd), u(d.n_ff)}, qmat, mtp);
                add(TRole::FfnDown, l, {u(d.n_ff), u(d.n_embd)}, qmat, mtp);
            } else {
            add(TRole::Router, l, {u(d.n_embd), u(d.n_expert)}, f32, mtp);
            add(TRole::ExpsGate, l, {u(d.n_embd), u(d.n_ff_exp), u(d.n_expert)}, qexp, mtp);
            add(TRole::ExpsUp, l, {u(d.n_embd), u(d.n_ff_exp), u(d.n_expert)}, qexp, mtp);
            add(TRole::ExpsDown, l, {u(d.n_ff_exp), u(d.n_embd), u(d.n_expert)}, qexp, mtp);
            if (d.n_shared) {
                add(TRole::ShexpGateInp, l, {u(d.n_embd)}, f32, mtp);
                add(TRole::ShexpGate, l, {u(d.n_embd), u(d.n_ff_shexp)}, qmat, mtp);
                add(TRole::ShexpUp, l, {u(d.n_embd), u(d.n_ff_shexp)}, qmat, mtp);
                add(TRole::ShexpDown, l, {u(d.n_ff_shexp), u(d.n_embd)}, qmat, mtp);
            }
            }
            if (mtp) {
                add(TRole::NextnEhProj, l, {u(2 * d.n_embd), u(d.n_embd)}, qmat, true);
                add(TRole::NextnEnorm, l, {u(d.n_embd)}, f32, true);
                add(TRole::NextnHnorm, l, {u(d.n_embd)}, f32, true);
                add(TRole::NextnSharedHeadNorm, l, {u(d.n_embd)}, f32, true);
                v.back().required = false;   // llama.cpp falls back to output_norm (qwen35moe.cpp graph_mtp)
            }
        }
        return v;
    }
    const bool glm = A == ArchId::Glm5Next;
    const int64_t hcw = d.hc.count * d.n_embd;
    // global
    add(TRole::TokenEmbd, -1, {u(d.n_embd), u(d.n_vocab)}, glm ? std::vector<uint32_t>{Q8_0} : q4e_embd);
    if (glm) {
        add(TRole::OutputNorm, -1, {u(d.n_embd)}, f32);
        add(TRole::Output, -1, {u(d.n_embd), u(d.n_vocab)}, mat);
    } else {
        add(TRole::Output, -1, {u(d.n_embd), u(d.n_vocab)}, any);
        add(TRole::OutputHcNorm, -1, {u(hcw)}, any);
        add(TRole::OutputHcDown, -1, {u(hcw), u(d.hc.low_rank)}, any);
        add(TRole::OutputHcUp, -1, {u(d.hc.low_rank), u(hcw)}, any);
        add(TRole::PerLayerTokenEmbd, -1, {u(d.ple.dim), 0}, any);
    }
    for (int64_t li = 0; li < d.n_layers; ++li) {
        const int l = (int) li;
        const LayerKind kind = d.kind[(size_t) li];
        const bool mtp = d.is_mtp_layer(li);
        if (!glm) {
            const TRole half[2][4] = {{TRole::HcAttnNorm, TRole::HcAttnDown, TRole::HcAttnUp, TRole::HcAttnInject},
                                      {TRole::HcFfnNorm, TRole::HcFfnDown, TRole::HcFfnUp, TRole::HcFfnInject}};
            for (auto& h : half) {
                add(h[0], l, {u(hcw)}, any);
                add(h[1], l, {u(hcw), u(d.hc.low_rank)}, any);
                add(h[2], l, {u(d.hc.low_rank), u(hcw)}, any);
                add(h[3], l, {u(hcw), u(d.hc.count)}, any);
            }
            if (kind == LayerKind::Gdn) {
                const int64_t chan = 2 * d.ssm.k_heads * d.ssm.state + d.ssm.inner;
                add(TRole::AttnQkv, l, {u(d.n_embd), u(chan)}, any);
                add(TRole::AttnGate, l, {u(d.n_embd), u(d.ssm.inner)}, any);
                add(TRole::SsmOut, l, {u(d.ssm.inner), u(d.n_embd)}, any);
                add(TRole::SsmAlpha, l, {u(d.n_embd), u(d.ssm.v_heads)}, any);
                add(TRole::SsmBeta, l, {u(d.n_embd), u(d.ssm.v_heads)}, any);
                add(TRole::SsmConv1d, l, {u(d.ssm.conv), u(chan)}, any);
                add(TRole::SsmNorm, l, {u(d.ssm.state)}, any);
                add(TRole::SsmDt, l, {u(d.ssm.v_heads)}, any);
                add(TRole::SsmA, l, {u(d.ssm.v_heads)}, any);
            } else {
                add(TRole::AttnQ, l, {u(d.n_embd), u(d.n_head * d.head_dim * 2)}, any);   // query and its output gate
                add(TRole::AttnK, l, {u(d.n_embd), u(d.n_head_kv * d.head_dim)}, any);
                add(TRole::AttnV, l, {u(d.n_embd), u(d.n_head_kv * d.head_dim)}, any);
                add(TRole::AttnOutput, l, {u(d.n_head * d.head_dim), u(d.n_embd)}, any);
                add(TRole::AttnQNorm, l, {u(d.head_dim)}, any);
                add(TRole::AttnKNorm, l, {u(d.head_dim)}, any);
                add(TRole::IdxKProj, l, {u(d.n_embd), u(d.idx.dim)}, any);
                add(TRole::IdxQProj, l, {u(d.n_embd), u(d.idx.heads * d.idx.dim)}, any);
                add(TRole::IdxQNorm, l, {u(d.idx.dim)}, any);
                add(TRole::IdxKNorm, l, {u(d.idx.dim)}, any);
            }
            for (int64_t pl : d.ple.layers)
                if (pl == li) {
                    add(TRole::PleKey, l, {u(d.n_embd), u(hcw)}, any);
                    add(TRole::PleValue, l, {u(d.n_embd), u(d.n_embd)}, any);
                    add(TRole::PleNormKey, l, {u(hcw)}, any);
                    add(TRole::PleNormQuery, l, {u(hcw)}, any);
                    add(TRole::PleNormConv, l, {u(hcw)}, any);
                    add(TRole::PleConv1d, l, {u(d.ssm.conv), u(hcw)}, any);
                }
            add(TRole::Router, l, {u(d.n_embd), u(d.n_expert)}, any);
            add(TRole::ShexpGateInp, l, {u(d.n_embd)}, any);
            add(TRole::ShexpGate, l, {u(d.n_embd), u(d.n_ff_exp)}, any);
            add(TRole::ShexpUp, l, {u(d.n_embd), u(d.n_ff_exp)}, any);
            add(TRole::ShexpDown, l, {u(d.n_ff_exp), u(d.n_embd)}, any);
            add(TRole::ExpsGate, l, {u(d.n_embd), u(d.n_ff_exp), u(d.n_expert)}, q4e_exps);
            add(TRole::ExpsUp, l, {u(d.n_embd), u(d.n_ff_exp), u(d.n_expert)}, q4e_exps);
            add(TRole::ExpsDown, l, {u(d.n_ff_exp), u(d.n_embd), u(d.n_expert)}, q4e_exps);
            continue;
        }
        // ---- glm5-next
        add(TRole::AttnNorm, l, {u(d.n_embd)}, f32, mtp);
        add(TRole::FfnNorm, l, {u(d.n_embd)}, f32, mtp);
        if (!mtp) {   // the NextN layer has no hyper-connection mixers
            const int64_t nmix = d.hc.count * d.hc.count + 2 * d.hc.count;
            add(TRole::HcAttnFn, l, {u(hcw), u(nmix)}, mat);
            add(TRole::HcAttnBase, l, {u(nmix)}, f32);
            add(TRole::HcAttnScale, l, {3}, f32);
            add(TRole::HcFfnFn, l, {u(hcw), u(nmix)}, mat);
            add(TRole::HcFfnBase, l, {u(nmix)}, f32);
            add(TRole::HcFfnScale, l, {3}, f32);
        }
        if (kind == LayerKind::Kda) {
            const int64_t kd = d.kda.n_head * d.kda.head_dim;
            add(TRole::AttnQ, l, {u(d.n_embd), u(kd)}, mat, mtp);
            add(TRole::AttnK, l, {u(d.n_embd), u(kd)}, mat, mtp);
            add(TRole::AttnV, l, {u(d.n_embd), u(kd)}, mat, mtp);
            add(TRole::SsmConv1dQ, l, {u(d.kda.conv), 1, u(kd)}, f32, mtp);
            add(TRole::SsmConv1dK, l, {u(d.kda.conv), 1, u(kd)}, f32, mtp);
            add(TRole::SsmConv1dV, l, {u(d.kda.conv), 1, u(kd)}, f32, mtp);
            add(TRole::SsmFA, l, {u(d.n_embd), u(d.kda.head_dim)}, mat, mtp);
            add(TRole::SsmFB, l, {u(d.kda.head_dim), u(kd)}, mat, mtp);
            add(TRole::SsmGA, l, {u(d.n_embd), u(d.kda.head_dim)}, mat, mtp);
            add(TRole::SsmGB, l, {u(d.kda.head_dim), u(kd)}, mat, mtp);
            add(TRole::SsmBeta, l, {u(d.n_embd), u(d.kda.n_head)}, mat, mtp);
            add(TRole::SsmDt, l, {u(kd)}, f32, mtp);
            add(TRole::SsmA, l, {u(d.kda.n_head)}, f32, mtp);
            add(TRole::SsmNorm, l, {u(d.kda.head_dim)}, f32, mtp);
            add(TRole::AttnOutput, l, {u(kd), u(d.n_embd)}, mat, mtp);
        } else {
            add(TRole::AttnQA, l, {u(d.n_embd), u(d.mla.q_lora)}, mat, mtp);
            add(TRole::AttnQANorm, l, {u(d.mla.q_lora)}, f32, mtp);
            add(TRole::AttnQB, l, {u(d.mla.q_lora), u(d.n_head * d.mla.k_mla)}, mat, mtp);
            add(TRole::AttnKvAMqa, l, {u(d.n_embd), u(d.mla.kv_lora)}, mat, mtp);
            add(TRole::AttnKvANorm, l, {u(d.mla.kv_lora)}, f32, mtp);
            add(TRole::AttnKB, l, {u(d.mla.k_mla), u(d.mla.kv_lora), u(d.n_head)}, mat, mtp);
            add(TRole::AttnVB, l, {u(d.mla.kv_lora), u(d.mla.v_mla), u(d.n_head)}, mat, mtp);
            add(TRole::AttnOutput, l, {u(d.n_head * d.mla.v_mla), u(d.n_embd)}, mat, mtp);
            add(TRole::IdxAttnQB, l, {u(d.mla.q_lora), u(d.idx.heads * d.idx.dim)}, mat, mtp);
            add(TRole::IdxAttnK, l, {u(d.n_embd), u(d.idx.dim)}, mat, mtp);
            add(TRole::IdxKNormW, l, {u(d.idx.dim)}, f32, mtp);
            add(TRole::IdxKNormB, l, {u(d.idx.dim)}, f32, mtp);
            add(TRole::IdxProj, l, {u(d.n_embd), u(d.idx.heads)}, f32, mtp);
            add(TRole::IdxCompApe, l, {u(d.idx.dim), u(d.idx.kpool)}, f32, mtp);
            add(TRole::IdxCompGate, l, {u(d.n_embd), u(d.idx.dim)}, mat, mtp);
        }
        if (d.ffn[(size_t) li] == FfnKind::Dense) {
            add(TRole::FfnGate, l, {u(d.n_embd), u(d.n_ff)}, mat);
            add(TRole::FfnUp, l, {u(d.n_embd), u(d.n_ff)}, mat);
            add(TRole::FfnDown, l, {u(d.n_ff), u(d.n_embd)}, mat);
        } else {
            add(TRole::Router, l, {u(d.n_embd), u(d.n_expert)}, f32, mtp);
            add(TRole::ProbsBias, l, {u(d.n_expert)}, f32, mtp);
            add(TRole::ShexpGate, l, {u(d.n_embd), u(d.n_ff_shexp)}, mat, mtp);
            add(TRole::ShexpUp, l, {u(d.n_embd), u(d.n_ff_shexp)}, mat, mtp);
            add(TRole::ShexpDown, l, {u(d.n_ff_shexp), u(d.n_embd)}, mat, mtp);
            add(TRole::ExpsGate, l, {u(d.n_embd), u(d.n_ff_exp), u(d.n_expert)}, exps, mtp);
            add(TRole::ExpsUp, l, {u(d.n_embd), u(d.n_ff_exp), u(d.n_expert)}, exps, mtp);
            add(TRole::ExpsDown, l, {u(d.n_ff_exp), u(d.n_embd), u(d.n_expert)}, exps, mtp);
        }
        if (mtp) {
            add(TRole::NextnEhProj, l, {u(2 * d.n_embd), u(d.n_embd)}, mat, true);
            add(TRole::NextnEnorm, l, {u(d.n_embd)}, f32, true);
            add(TRole::NextnHnorm, l, {u(d.n_embd)}, f32, true);
            add(TRole::NextnSharedHeadNorm, l, {u(d.n_embd)}, f32, true);
        }
    }
    return v;
}

namespace {
std::vector<uint64_t> trimmed(std::vector<uint64_t> v) {
    while (v.size() > 1 && v.back() == 1) v.pop_back();
    return v;
}
std::string dims_text(const std::vector<uint64_t>& ne) {
    std::string s = "[";
    for (size_t i = 0; i < ne.size(); ++i) s += (i ? "," : "") + std::to_string(ne[i]);
    return s + "]";
}
}  // namespace

std::vector<TensorIssue> check_tensors(const Gguf& g, const std::vector<TensorSpec>& specs) {
    std::vector<TensorIssue> out;
    for (const auto& s : specs) {
        const Tensor* t = g.find(s.name);
        if (!t) {
            if (s.required) out.push_back({s.name, "missing"});
            continue;
        }
        const std::vector<uint64_t> have = trimmed(t->ne), want = trimmed(s.ne);
        bool ok = have.size() == want.size();
        for (size_t i = 0; ok && i < have.size(); ++i) ok = want[i] == 0 || have[i] == want[i];
        if (!ok) out.push_back({s.name, "shape " + dims_text(t->ne) + ", expected " + dims_text(s.ne)});
        if (!s.types.empty()) {
            bool tok = false;
            for (uint32_t ty : s.types) tok |= ty == t->type;
            if (!tok) {
                std::string al;
                for (uint32_t ty : s.types) al += std::string(al.empty() ? "" : "/") + gtype_name(ty);
                out.push_back({s.name, std::string("type ") + gtype_name(t->type) + ", allowed " + al});
            }
        }
    }
    return out;
}

void require_tensors(const Gguf& g, const ModelDesc& d, const char* who) {
    const auto issues = check_tensors(g, expected_tensors(d));
    if (issues.empty()) return;
    for (const auto& i : issues) std::fprintf(stderr, "%s: tensor %s: %s\n", who, i.name.c_str(), i.what.c_str());
    throw std::runtime_error(std::string(who) + ": " + std::to_string(issues.size()) + " tensors missing or wrong");
}

std::string tensor_table_json(const ModelDesc& d) {
    std::string s = "{\"arch\":\"" + std::string(arch_name(d.arch)) + "\",\"n_layers\":" + std::to_string(d.n_layers) +
                    ",\"n_layers_main\":" + std::to_string(d.n_layers_main) + ",\"tensors\":[\n";
    const auto t = expected_tensors(d);
    for (size_t i = 0; i < t.size(); ++i) {
        s += "{\"name\":\"" + t[i].name + "\",\"role\":\"" + trole_name(t[i].role) + "\",\"layer\":" + std::to_string(t[i].layer) + ",\"ne\":[";
        for (size_t k = 0; k < t[i].ne.size(); ++k) s += (k ? "," : "") + std::to_string(t[i].ne[k]);
        s += "],\"types\":[";
        for (size_t k = 0; k < t[i].types.size(); ++k) s += std::string(k ? "," : "") + "\"" + gtype_name(t[i].types[k]) + "\"";
        s += std::string("],\"required\":") + (t[i].required ? "true" : "false") + ",\"mtp\":" + (t[i].mtp ? "true" : "false") + "}";
        s += i + 1 < t.size() ? ",\n" : "\n";
    }
    return s + "]}\n";
}

}  // namespace kurhah
