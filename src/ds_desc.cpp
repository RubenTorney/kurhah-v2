// Kurhah: the deepseek41 description, the tensor table of the description and the Engram row ids (see ds_desc.h). CPU only.
// The description is transcribed from llama.cpp PR #30817 b72050d (load_arch_hparams), the Engram hash from its engram_hash
// (MIT, Copyright (c) 2023-2026 The ggml authors); the GSQ conventions are read as ds_engram_layout.h describes.
#include "ds_desc.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>

#include "ds_f16.h"
#include "platform/platform.h"
#include "quant_dq.h"

namespace kurhah {

namespace {

[[noreturn]] void fail(const std::string& m) { throw std::runtime_error("ds model: " + m); }
constexpr float kNoClamp = std::numeric_limits<float>::infinity();

// ggml type ids (gguf.h GType)
constexpr uint32_t F32 = 0, F16 = 1, Q8_0 = 8, Q2_K = 10, Q4_K = 12, Q5_K = 13, Q6_K = 14, IQ2_XXS = 16, IQ2_XS = 17, IQ3_XXS = 18,
                   IQ1_S = 19, IQ4_NL = 20, IQ2_S = 22, IQ1_M = 29, BF16 = 30;
constexpr uint32_t Q4_0 = 2, Q4_1 = 3, Q5_0 = 6, Q5_1 = 7, Q3_K = 11, IQ3_S = 21, IQ4_XS = 23, MXFP4 = 39;

struct Reader {
    const Gguf& g;
    std::string p = "deepseek41.";
    bool has(const std::string& k) const { return g.has(p + k); }
    // The key under its first name present: the Unsloth GGUF (llama.cpp PR #30817) and ISTA-DASLab's GSQ-RCO GGUF spell
    // a few attention keys differently, with the same values; a missing key keeps the first name for the error message.
    std::string either(const std::string& a, const std::string& b) const { return has(a) || !has(b) ? a : b; }
    int64_t req(const std::string& k) const {
        if (!has(k)) fail("missing key " + p + k);
        return g.get_i(p + k);
    }
    int64_t opt(const std::string& k, int64_t d) const { return has(k) ? g.get_i(p + k) : d; }
    double reqf(const std::string& k) const {
        if (!has(k)) fail("missing key " + p + k);
        return g.get_f(p + k);
    }
    double optf(const std::string& k, double d) const { return has(k) ? g.get_f(p + k) : d; }
    std::vector<int64_t> ints(const std::string& k, bool required = true) const {
        auto it = g.meta().find(p + k);
        if (it == g.meta().end()) {
            if (required) fail("missing key " + p + k);
            return {};
        }
        if (auto* v = std::get_if<std::vector<int64_t>>(&it->second)) return *v;
        fail("key " + p + k + " is not an integer array");
    }
    std::vector<float> floats(const std::string& k, size_t n) const {
        auto it = g.meta().find(p + k);
        if (it == g.meta().end()) fail("missing key " + p + k);
        std::vector<float> r;
        if (auto* v = std::get_if<std::vector<double>>(&it->second))
            for (double x : *v) r.push_back((float) x);
        else if (auto* w = std::get_if<std::vector<int64_t>>(&it->second))
            for (int64_t x : *w) r.push_back((float) x);
        else fail("key " + p + k + " is not a number array");
        if (r.size() != n) fail("key " + p + k + " has " + std::to_string(r.size()) + " entries, block_count is " + std::to_string(n));
        return r;
    }
};

bool contains(const std::vector<int64_t>& v, int64_t x) { return std::find(v.begin(), v.end(), x) != v.end(); }

}  // namespace

DsDesc DsDesc::from(const Gguf& g) {
    if (!g.has("general.architecture")) fail("missing key general.architecture");
    if (g.arch() != "deepseek41") fail("architecture '" + g.arch() + "': DsModel loads deepseek41 only");
    Reader r{g};
    DsDesc d;
    d.n_layers = r.req("block_count");
    d.n_embd = r.req("embedding_length");
    d.context_length = r.opt("context_length", 0);
    if (auto it = g.meta().find("tokenizer.ggml.tokens"); it != g.meta().end())
        if (auto* v = std::get_if<std::vector<std::string>>(&it->second)) d.n_vocab = (int64_t) v->size();
    if (d.n_vocab == 0)
        if (const Tensor* t = g.find("token_embd.weight"); t && t->ne.size() == 2) d.n_vocab = (int64_t) t->ne[1];
    d.n_head = r.req("attention.head_count");
    d.n_head_kv = r.req("attention.head_count_kv");
    if (d.n_head_kv != 1) fail("attention.head_count_kv " + std::to_string(d.n_head_kv) + " (the latent MQA has one KV head)");
    d.head_dim = r.req("attention.key_length");
    d.value_dim = r.req("attention.value_length");
    if (d.value_dim != d.head_dim) fail("key_length != value_length (K and V are the same latent)");
    d.n_rot = r.req("rope.dimension_count");
    d.q_lora = r.req("attention.q_lora_rank");
    d.o_groups = r.req("attention.output_group_count");
    d.o_lora = r.req("attention.output_lora_rank");
    d.window = r.req("attention.sliding_window");
    d.rope_base = r.reqf("rope.freq_base");
    d.rope_factor = r.optf("rope.scaling.factor", 1.0);
    d.rope_orig_ctx = r.optf("rope.scaling.original_context_length", 0);
    d.yarn_beta_fast = r.optf("rope.scaling.yarn_beta_fast", 32.0);
    d.yarn_beta_slow = r.optf("rope.scaling.yarn_beta_slow", 1.0);
    d.compress_rope_base = r.reqf("attention.compress_rope_freq_base");
    d.n_expert = r.req("expert_count");
    d.k = r.req("expert_used_count");
    d.n_shared = r.req("expert_shared_count");
    d.n_ff_exp = r.req("expert_feed_forward_length");
    d.gating_func = r.req("expert_gating_func");
    if (d.gating_func != 4) fail("expert_gating_func " + std::to_string(d.gating_func) + " (4 = sqrt-softplus only)");
    d.weights_norm = r.req("expert_weights_norm") != 0;
    d.weights_scale = (float) r.reqf("expert_weights_scale");
    d.clamp_exp = r.floats("swiglu_clamp_exp", (size_t) d.n_layers);
    d.clamp_shexp = r.floats("swiglu_clamp_shexp", (size_t) d.n_layers);
    for (auto* v : {&d.clamp_exp, &d.clamp_shexp})
        for (float& x : *v) if (!(x > 0.0f)) x = kNoClamp;   // llama.cpp clamps only with a positive limit
    d.idx_heads = r.req("attention.indexer.head_count");
    d.idx_dim = r.req("attention.indexer.key_length");
    d.idx_top_k = r.req("attention.indexer.top_k");
    if (d.idx_top_k <= 0) fail("indexer top_k must be > 0");
    d.hc_count = r.req("hyper_connection.count");
    d.hc_sinkhorn = r.req("hyper_connection.sinkhorn_iterations");
    d.hc_eps = (float) r.reqf("hyper_connection.epsilon");
    // GSQ-RCO has no embedding_length_out: the hyper-connection width is hc_count x n_embd by definition
    d.n_embd_hc = r.has("embedding_length_out") ? r.req("embedding_length_out") : d.hc_count * d.n_embd;
    if (d.n_embd_hc != d.hc_count * d.n_embd) fail("embedding_length_out != hyper_connection.count x embedding_length");
    d.eps_rms = (float) r.reqf("attention.layer_norm_rms_epsilon");
    for (int64_t v : {d.n_layers, d.n_embd, d.n_vocab, d.n_head, d.head_dim, d.n_rot, d.q_lora, d.o_groups, d.o_lora, d.window,
                      d.n_expert, d.k, d.n_ff_exp, d.idx_heads, d.idx_dim, d.hc_count})
        if (v <= 0) fail("a geometry key is not positive");
    if (d.k > d.n_expert) fail("expert_used_count exceeds expert_count");
    if ((d.n_head * d.head_dim) % d.o_groups) fail("output groups do not divide the attention width");

    // ---- CSA roles: each compressed layer reads the KV / top-k of the latest source layer at or before it (the reference
    // loader's rule and checks, llama.cpp #30817 b72050d llama_model_deepseek41::load_arch_hparams)
    d.compress_ratios = r.ints("attention.compress_ratios");
    if ((int64_t) d.compress_ratios.size() < d.n_layers) fail("attention.compress_ratios shorter than block_count");
    d.kv_source_layers = r.ints(r.either("attention.kv_source_layers", "kv_source_layer_ids"));
    d.idx_source_layers = r.ints(r.either("attention.indexer.source_layers", "index_source_layer_ids"));
    for (const auto* v : {&d.kv_source_layers, &d.idx_source_layers})
        for (int64_t l : *v) if (l < 0 || l >= d.n_layers) fail("kv/index source layer out of range");
    d.layer.assign((size_t) d.n_layers, DsLayer{});
    int last_kv = -1, last_idx = -1;
    for (int64_t l = 0; l < d.n_layers; ++l) {
        DsLayer& L = d.layer[(size_t) l];
        L.ratio = (int) d.compress_ratios[(size_t) l];
        const bool is_kv = contains(d.kv_source_layers, l), is_idx = contains(d.idx_source_layers, l);
        if ((is_kv || is_idx) && L.ratio == 0) fail("source layer " + std::to_string(l) + " has compress ratio 0");
        if (is_kv) last_kv = (int) l;
        if (is_idx) last_idx = (int) l;
        if (L.ratio == 0) continue;
        if (L.ratio < 0 || L.ratio > 2 || last_kv < 0 || last_idx < last_kv || d.compress_ratios[(size_t) last_kv] != L.ratio ||
            d.compress_ratios[(size_t) last_idx] != L.ratio)
            fail("layer " + std::to_string(l) + ": ratio " + std::to_string(L.ratio) + " without a matching kv/index source");
        L.kv_src = last_kv;
        L.topk_src = last_idx;
        L.kv_owner = last_kv == (int) l;
        L.idx_owner = last_idx == (int) l;
    }
    d.cand_src = r.opt(r.either("attention.indexer.candidate_source_layer", "attention.candidate_source_layer_id"), -1);
    if (d.cand_src >= 0) {
        d.cand_blocks = r.req(r.either("attention.indexer.candidate_top_k_blocks", "attention.candidate_topk_blocks"));
        d.cand_block = r.req(r.either("attention.indexer.candidate_block_size", "attention.candidate_block_size"));
        if (d.cand_src >= d.n_layers || d.layer[(size_t) d.cand_src].topk_src != d.cand_src || d.cand_blocks <= 0 || d.cand_block <= 0)
            fail("invalid candidate selection (the source must be an index source, block size and top-k blocks > 0)");
        for (int64_t l = d.cand_src + 1; l < d.n_layers; ++l)
            if (d.layer[(size_t) l].topk_src == l && d.layer[(size_t) l].ratio != d.layer[(size_t) d.cand_src].ratio)
                fail("candidate consumers must share the source's compress ratio");
        d.layer[(size_t) d.cand_src].candidate = true;
    }

    // ---- Engram (either convention, ds_engram_layout.h): the layers of the description carry their Engram index
    ds_read_engram(g, d.n_layers, d.engram);
    for (size_t i = 0; i < d.engram.layers.size(); ++i) d.layer[(size_t) d.engram.layers[i]].engram = (int) i;

    // ---- DSpark keys (the draft's tensors are a separate GGUF)
    d.dspark.block = r.opt("dspark.block_size", 0);
    d.dspark.n_expert = r.opt("dspark.expert_count", 0);
    d.dspark.k = r.opt("dspark.expert_used_count", 0);
    d.dspark.markov_rank = r.opt("dspark.markov_rank", 0);
    d.dspark.target_layers = r.ints(r.either("dspark.target_layers", "dspark_target_layer_ids"), false);
    d.bos = g.has("tokenizer.ggml.bos_token_id") ? g.get_i("tokenizer.ggml.bos_token_id") : -1;
    d.eos = g.has("tokenizer.ggml.eos_token_id") ? g.get_i("tokenizer.ggml.eos_token_id") : -1;
    d.pad = g.has("tokenizer.ggml.padding_token_id") ? g.get_i("tokenizer.ggml.padding_token_id") : -1;
    return d;
}

std::string DsDesc::text() const {
    std::string s;
    char b[768];
#define line(...) do { std::snprintf(b, sizeof b, __VA_ARGS__); s += b; s += '\n'; } while (0)
    line("architecture      deepseek41");
    line("layers            %lld (all MoE), embd %lld (x %lld HC streams = %lld), vocab %lld, context %lld", (long long) n_layers,
         (long long) n_embd, (long long) hc_count, (long long) n_embd_hc, (long long) n_vocab, (long long) context_length);
    line("attention         MQA %lld heads x %lld (1 latent KV head, K = V), n_rot %lld, q_lora %lld, output %lld groups x lora %lld, window %lld + sinks",
         (long long) n_head, (long long) head_dim, (long long) n_rot, (long long) q_lora, (long long) o_groups, (long long) o_lora, (long long) window);
    line("rope              base %g, yarn x%g (original %g, beta %g/%g); compressed rows base %g", rope_base, rope_factor, rope_orig_ctx,
         yarn_beta_fast, yarn_beta_slow, compress_rope_base);
    line("routing           %lld experts, top-%lld, %lld shared, expert ffn %lld, gating sqrt-softplus + bias%s, scale %g",
         (long long) n_expert, (long long) k, (long long) n_shared, (long long) n_ff_exp, weights_norm ? ", normalised" : "", (double) weights_scale);
    line("indexer           %lld heads x %lld, top-%lld; candidate source layer %lld, %lld blocks of %lld", (long long) idx_heads,
         (long long) idx_dim, (long long) idx_top_k, (long long) cand_src, (long long) cand_blocks, (long long) cand_block);
    line("hyper-connections %lld streams, %lld Sinkhorn iterations, eps %g; rms eps %g", (long long) hc_count, (long long) hc_sinkhorn,
         (double) hc_eps, (double) eps_rms);
    if (!engram.layers.empty()) {
        std::string ls;
        for (int64_t l : engram.layers) ls += (ls.empty() ? "" : ",") + std::to_string(l);
        line("engram            layers %s (%s); n-grams 2..%lld x %lld heads = %lld rows per token and layer, row %lld wide; token map %zu -> %lld ids, pad %lld",
             ls.c_str(), engram.separate_file ? ("tables in " + engram.file).c_str() : engram.layer_tables ? "one table per layer, in sibling files" : "one table", (long long) engram.ngram,
             (long long) engram.heads, (long long) engram.cols(), (long long) engram.head_dim, engram.token_map.size(),
             (long long) engram.compressed_vocab, (long long) engram.pad_id);
    }
    {
        std::string ts;
        for (int64_t l : dspark.target_layers) ts += (ts.empty() ? "" : ",") + std::to_string(l);
        line("dspark            block %lld, %lld experts top-%lld, targets %s: separate file, no tensor here", (long long) dspark.block,
             (long long) dspark.n_expert, (long long) dspark.k, ts.empty() ? "-" : ts.c_str());
    }
    float cmin = kNoClamp, cmax = 0;
    for (float c : clamp_exp) if (std::isfinite(c)) { cmin = std::fmin(cmin, c); cmax = std::fmax(cmax, c); }
    line("swiglu clamp      experts %g..%g, shared %g", (double) cmin, (double) cmax, (double) clamp_shexp.empty() ? 0.0 : (double) clamp_shexp[0]);
    line("token ids         bos %lld, eos %lld, pad %lld", (long long) bos, (long long) eos, (long long) pad);
#undef line
    // one character per layer: w window only, c CSA (ratio 2), h HCA (ratio 1); upper case = KV owner (compressor);
    // then the index owners (I), the candidate layer (C) and the Engram layers (E)
    s += "layer ratios      ";
    for (const DsLayer& L : layer) {
        char c = L.ratio == 0 ? 'w' : L.ratio == 2 ? 'c' : 'h';
        if (L.kv_owner) c = (char) (c - 'a' + 'A');
        s += c;
    }
    s += "\nindex / extras    ";
    for (const DsLayer& L : layer) s += L.candidate ? 'C' : L.idx_owner ? 'I' : L.engram >= 0 ? 'E' : '.';
    s += "\n";
    return s;
}

const char* ds_group_name(DsGroup g) {
    switch (g) {
    case DsGroup::Attention: return "attention + norms";
    case DsGroup::Csa: return "CSA compressors + indexer";
    case DsGroup::Hc: return "hyper-connection mixers (F32)";
    case DsGroup::Router: return "router + bias (F32)";
    case DsGroup::Shared: return "shared expert";
    case DsGroup::Engram: return "Engram projection + gate";
    case DsGroup::Head: return "output head + norm";
    case DsGroup::Embed: return "token embedding (host, pinned)";
    case DsGroup::EngramTable: return "Engram table (NVMe)";
    case DsGroup::Experts: return "routed experts";
    case DsGroup::NotLoaded: return "not loaded (vision bias)";
    default: return "?";
    }
}

// ------------------------------------------------------------------------------------------------ tensor table

std::vector<DsTensorSpec> ds_expected_tensors(const DsDesc& d, bool external_experts) {
    std::vector<DsTensorSpec> v;
    auto u = [](int64_t x) { return (uint64_t) x; };
    // F16: the tiny reference models (scratchpad ds41-tiny) keep their dense matrices, embedding and table in F16.
    // Q5_K / Q8_0 / BF16 / IQ1_M: the GSQ RCO allocation (embedding Q8_0, output Q6_K or Q5_K, routed experts IQ1_M or
    // IQ2_XXS, router BF16, attention Q8_0 / Q5_K). Accepted here and sized by the loader; their kernels belong to the
    // expert, embedding and output paths.
    const std::vector<uint32_t> f32{F32}, bf16{BF16}, embd{Q8_0, Q6_K, Q5_K, Q4_K, F16};
    // dense matrices: Q8_0 Q6_K Q5_K Q4_K F16 as before, and every other type of the generic tier (ds_nat_mmvq's fallback to gq_mmvq)
    const std::vector<uint32_t> mat{Q8_0, Q6_K, Q5_K, Q4_K, F16, Q4_0, Q4_1, Q5_0, Q5_1, Q2_K, Q3_K, IQ2_XXS, IQ2_XS, IQ3_XXS, IQ1_S, IQ4_NL, IQ3_S, IQ2_S, IQ4_XS, IQ1_M, MXFP4};
    const std::vector<uint32_t> router{F32, BF16};                                         // GSQ BF16: converted to F32 at load
    // routed experts (PLAN §1.2), either side: the DeepSeek IQ/Q2_K set and every type glm_expert_supported takes (glm_experts.cu,
    // glm_experts_gq.cu); the MMQ prompt path covers the first six only (ds_prefill_experts.cu), the others use the exact path
    const std::vector<uint32_t> exps{IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ3_S, IQ4_XS,
                                     Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, IQ4_NL, MXFP4};
    const std::vector<uint32_t> table{IQ4_NL, Q5_K, Q6_K, F16};                            // the Engram table variants Kurhah sizes
    // the compressor and the indexer query: BF16 as DeepSeek ships them; orcarouter's Mix-128G quantizes them to Q4_K
    const std::vector<uint32_t> csa_proj{BF16, Q8_0, Q6_K, Q5_K, Q4_K};
    const std::vector<uint32_t> kv_proj{Q6_K, Q5_K, Q8_0};                                 // Unsloth engram_kv Q6_K, GSQ engram_wkv Q5_K, Maya-XS engram_kv Q8_0 (ds_engram_kv_type_ok)
    auto add = [&](DsGroup grp, int layer, const std::string& name, std::vector<uint64_t> ne, const std::vector<uint32_t>& types, bool required = true) {
        DsTensorSpec t;
        t.group = grp;
        t.layer = layer;
        t.spec.layer = layer;
        t.spec.name = layer < 0 ? name : "blk." + std::to_string(layer) + "." + name;
        t.spec.ne = std::move(ne);
        t.spec.types = types;
        t.spec.required = required;
        v.push_back(std::move(t));
    };
    add(DsGroup::Embed, -1, "token_embd.weight", {u(d.n_embd), u(d.n_vocab)}, embd);
    add(DsGroup::Head, -1, "output_norm.weight", {u(d.n_embd)}, f32);
    add(DsGroup::Head, -1, "output.weight", {u(d.n_embd), u(d.n_vocab)}, mat);
    if (d.engram.separate_file || d.engram.layer_tables) {   // GSQ (engram file) and Maya-XS (sibling files): one table per Engram layer
        for (size_t e = 0; e < d.engram.layers.size(); ++e) {
            add(DsGroup::EngramTable, (int) d.engram.layers[e], "engram_embd.weight", {u(d.engram.head_dim), u(d.engram.layer_rows(e))}, table);
            v.back().in_table_file = true;
        }
    } else if (!d.engram.layers.empty()) {
        add(DsGroup::EngramTable, -1, "per_layer_token_embd.weight", {u(d.engram.head_dim), 0}, table);
    }
    const int64_t hcw = d.n_embd_hc, nmix = (2 + d.hc_count) * d.hc_count;
    for (int l = 0; l < (int) d.n_layers; ++l) {
        const DsLayer& L = d.layer[(size_t) l];
        add(DsGroup::Attention, l, "attn_norm.weight", {u(d.n_embd)}, f32);
        add(DsGroup::Attention, l, "attn_sinks.weight", {u(d.n_head)}, f32);
        add(DsGroup::Attention, l, "attn_q_a.weight", {u(d.n_embd), u(d.q_lora)}, mat);
        add(DsGroup::Attention, l, "attn_q_a_norm.weight", {u(d.q_lora)}, f32);
        add(DsGroup::Attention, l, "attn_q_b.weight", {u(d.q_lora), u(d.n_head * d.head_dim)}, mat);
        add(DsGroup::Attention, l, "attn_kv.weight", {u(d.n_embd), u(d.head_dim)}, mat);
        add(DsGroup::Attention, l, "attn_kv_a_norm.weight", {u(d.head_dim)}, f32);
        // GSQ stores this as [n_head * head_dim / o_groups, o_lora, o_groups]: the same rows (ds_check_tensors accepts it)
        add(DsGroup::Attention, l, "attn_output_a.weight", {u(d.n_head * d.head_dim / d.o_groups), u(d.o_groups * d.o_lora)}, mat);
        add(DsGroup::Attention, l, "attn_output_b.weight", {u(d.o_groups * d.o_lora), u(d.n_embd)}, mat);
        add(DsGroup::Attention, l, "ffn_norm.weight", {u(d.n_embd)}, f32);
        add(DsGroup::Hc, l, "hc_attn_fn.weight", {u(hcw), u(nmix)}, f32);
        add(DsGroup::Hc, l, "hc_attn_base.weight", {u(nmix)}, f32);
        add(DsGroup::Hc, l, "hc_attn_scale.weight", {3}, f32);
        add(DsGroup::Hc, l, "hc_ffn_fn.weight", {u(hcw), u(nmix)}, f32);
        add(DsGroup::Hc, l, "hc_ffn_base.weight", {u(nmix)}, f32);
        add(DsGroup::Hc, l, "hc_ffn_scale.weight", {3}, f32);
        if (L.kv_owner) {
            add(DsGroup::Csa, l, "attn_compressor_kv.weight", {u(d.n_embd), u(d.head_dim)}, csa_proj);
            add(DsGroup::Csa, l, "attn_compressor_norm.weight", {u(d.head_dim)}, f32);
            if (L.ratio > 1) add(DsGroup::Csa, l, "attn_compressor_gate.weight", {u(d.n_embd), u(d.head_dim)}, csa_proj);
            add(DsGroup::Csa, l, "indexer.attn_k.weight", {u(d.head_dim), u(d.idx_dim)}, bf16);
            add(DsGroup::Csa, l, "indexer.k_norm.weight", {u(d.idx_dim)}, f32);
        }
        if (L.idx_owner) {
            add(DsGroup::Csa, l, "indexer.attn_q_b.weight", {u(d.q_lora), u(d.idx_heads * d.idx_dim)}, csa_proj);
            add(DsGroup::Csa, l, "indexer.proj.weight", {u(d.n_embd), u(d.idx_heads)}, bf16);
        }
        if (L.engram >= 0) {
            const uint64_t kv_cols = u(d.engram.cols() * d.engram.head_dim), kv_rows = u(d.n_embd * (d.hc_count + 1));
            if (d.engram.separate_file) {   // GSQ: the q and k factors (their product is the gate, computed at load); wkv = kv
                add(DsGroup::Engram, l, "engram_q.weight", {u(d.n_embd), u(d.hc_count)}, bf16);
                add(DsGroup::Engram, l, "engram_k.weight", {u(d.n_embd), u(d.hc_count)}, bf16);
                add(DsGroup::Engram, l, "engram_wkv.weight", {kv_cols, kv_rows}, kv_proj);
            } else {
                add(DsGroup::Engram, l, "engram_kv.weight", {kv_cols, kv_rows}, kv_proj);
                add(DsGroup::Engram, l, "engram_gate.weight", {u(d.n_embd), u(d.hc_count)}, f32);
            }
        }
        add(DsGroup::Router, l, "ffn_gate_inp.weight", {u(d.n_embd), u(d.n_expert)}, router);
        add(DsGroup::Router, l, "exp_probs_b.bias", {u(d.n_expert)}, f32);
        add(DsGroup::NotLoaded, l, "exp_probs_b_vl.bias", {u(d.n_expert)}, f32, false);   // Unsloth only: text inference does not read it
        add(DsGroup::Shared, l, "ffn_gate_shexp.weight", {u(d.n_embd), u(d.n_ff_exp * d.n_shared)}, mat);
        add(DsGroup::Shared, l, "ffn_up_shexp.weight", {u(d.n_embd), u(d.n_ff_exp * d.n_shared)}, mat);
        add(DsGroup::Shared, l, "ffn_down_shexp.weight", {u(d.n_ff_exp * d.n_shared), u(d.n_embd)}, mat);
        add(DsGroup::Experts, l, "ffn_gate_exps.weight", {u(d.n_embd), u(d.n_ff_exp), u(d.n_expert)}, exps, !external_experts);
        add(DsGroup::Experts, l, "ffn_up_exps.weight", {u(d.n_embd), u(d.n_ff_exp), u(d.n_expert)}, exps, !external_experts);
        add(DsGroup::Experts, l, "ffn_down_exps.weight", {u(d.n_ff_exp), u(d.n_embd), u(d.n_expert)}, exps, !external_experts);
    }
    return v;
}

std::vector<TensorIssue> ds_check_tensors(const Gguf& g, const DsDesc& d, const Gguf* table_file, bool external_experts) {
    std::vector<TensorSpec> main, tables;
    for (const auto& t : ds_expected_tensors(d, external_experts)) {
        TensorSpec s = t.spec;
        if (t.in_table_file) {
            tables.push_back(s);
            continue;
        }
        // [a, b, c] against the expected [a, b * c]: the same rows, the 3-D view of the GSQ allocation
        if (const Tensor* f = g.find(s.name); f && f->ne.size() == 3 && s.ne.size() == 2 && f->ne[0] == s.ne[0] && f->ne[1] * f->ne[2] == s.ne[1])
            s.ne = f->ne;
        main.push_back(s);
    }
    std::vector<TensorIssue> out = check_tensors(g, main);
    if (!tables.empty() && d.engram.layer_tables) {   // Maya-XS: each table in the sibling files, else in the shard set itself
        for (const TensorSpec& ts : tables) {
            const Gguf* src = table_file && table_file->find(ts.name) ? table_file : &g;
            if (!src->find(ts.name)) {
                out.push_back({ts.name, table_file ? "missing: not in the shard set nor in the Engram sibling files"
                                                   : "missing: not in the shard set, and no Engram sibling file is open (ds_open_engram_siblings)"});
                continue;
            }
            for (auto& i : check_tensors(*src, {ts})) out.push_back(i);
        }
    } else if (!tables.empty()) {
        if (!table_file) out.push_back({d.engram.file, "the Engram file is not open (ds_check_tensors needs table_file)"});
        else for (auto& i : check_tensors(*table_file, tables)) out.push_back(i);
    }
    for (int64_t l = 0; l < d.n_layers; ++l) {   // gate and up of a layer share a type (the arena's layout)
        const std::string p = "blk." + std::to_string(l) + ".";
        const Tensor *gt = g.find(p + "ffn_gate_exps.weight"), *ut = g.find(p + "ffn_up_exps.weight");
        if (gt && ut && gt->type != ut->type) out.push_back({p + "ffn_up_exps.weight", "type differs from ffn_gate_exps"});
    }
    if (!d.engram.layers.empty() && !d.engram.separate_file && !d.engram.layer_tables)
        if (const Tensor* t = g.find("per_layer_token_embd.weight"); t && t->ne.size() == 2 && (int64_t) t->ne[1] < d.engram.rows_needed())
            out.push_back({t->name, "has " + std::to_string(t->ne[1]) + " rows, the Engram heads need " + std::to_string(d.engram.rows_needed())});
    return out;
}

void ds_require_tensors(const Gguf& g, const DsDesc& d, const Gguf* table_file, const char* who, bool external_experts) {
    const auto issues = ds_check_tensors(g, d, table_file, external_experts);
    if (issues.empty()) return;
    for (const auto& i : issues) std::fprintf(stderr, "%s: tensor %s: %s\n", who, i.name.c_str(), i.what.c_str());
    throw std::runtime_error(std::string(who) + ": " + std::to_string(issues.size()) + " tensors missing or wrong (nothing was allocated)");
}

// ------------------------------------------------------------------------------------------------ Engram sibling files

namespace {
// the cheap look at a candidate file: GGUF magic, version 3 and at most `max_tensors` tensors in its first 24 bytes (the shards of a
// model carry hundreds of tensors and a vocabulary: not worth a parse)
bool small_gguf(const std::string& path, uint64_t max_tensors) {
    std::ifstream f(path, std::ios::binary);
    unsigned char h[24];
    if (!f.read(reinterpret_cast<char*>(h), sizeof h)) return false;
    uint32_t ver;
    uint64_t nt;
    std::memcpy(&ver, h + 4, 4);
    std::memcpy(&nt, h + 8, 8);
    return std::memcmp(h, "GGUF", 4) == 0 && ver == 3 && nt <= max_tensors;
}
std::string join(const std::vector<std::string>& v) {
    std::string s;
    for (const auto& x : v) s += (s.empty() ? "" : ", ") + x;
    return s;
}
}  // namespace

std::vector<std::string> ds_find_engram_files(const std::string& dir, const std::vector<std::string>& skip, const std::vector<std::string>& tables,
                                              std::vector<std::string>* notes) {
    namespace fs = std::filesystem;
    std::error_code ec;
    std::vector<std::string> names;
    for (const auto& e : fs::directory_iterator(dir.empty() ? fs::path(".") : fs::path(dir), ec)) {
        std::error_code ec2;
        if (!e.is_regular_file(ec2)) continue;
        const std::string n = e.path().filename().string();
        if (n.size() < 6 || n.compare(n.size() - 5, 5, ".gguf") != 0) continue;
        if (std::find(skip.begin(), skip.end(), n) != skip.end()) continue;
        names.push_back(n);
    }
    std::sort(names.begin(), names.end());
    std::vector<std::string> found;
    std::vector<std::pair<std::string, std::string>> owner;   // (table, file): a table must be in one file only
    for (const std::string& n : names) {
        const std::string path = (fs::path(dir.empty() ? "." : dir) / n).string();
        if (!small_gguf(path, kEngramSiblingMaxTensors)) continue;
        std::vector<std::string> carried;   // the tables this file carries
        try {
            const Gguf f(std::vector<std::string>{path}, true);
            for (const std::string& t : tables)
                if (f.find(t)) carried.push_back(t);
            if (!carried.empty() && f.has("general.architecture") && f.arch() == "deepseek41-engram") {
                // the GSQ builds' Engram file (architecture deepseek41-engram) carries these tensor names too, with the same shapes: not this model's
                if (notes) notes->push_back(path + ": left out, a GSQ Engram file (general.architecture deepseek41-engram)");
                continue;
            }
        } catch (const std::exception& e) {
            // it looked like a table shard (GGUF magic, a handful of tensors) and does not open: said, not skipped silently
            if (notes) notes->push_back(path + ": " + e.what());
            continue;
        }
        for (const std::string& t : carried) {
            for (const auto& o : owner)
                if (o.first == t) fail("the Engram table " + t + " is in both " + o.second + " and " + n + " (give the files with --engram-file)");
            owner.emplace_back(t, n);
        }
        if (!carried.empty()) found.push_back(path);
    }
    return found;
}

std::unique_ptr<Gguf> ds_open_engram_siblings(const std::string& first_shard, const Gguf& g, const DsDesc& d, const std::vector<std::string>& files,
                                              bool header_only) {
    if (!d.engram.layer_tables) return nullptr;
    std::vector<std::string> tables;
    for (int64_t l : d.engram.layers) tables.push_back("blk." + std::to_string(l) + ".engram_embd.weight");
    bool in_set = true;
    for (const std::string& t : tables) in_set = in_set && g.find(t);
    if (in_set && files.empty()) return nullptr;   // a shard set opened whole (every shard of the split): the tables are in it
    std::vector<std::string> use = files;
    std::string where = "the files given";
    if (use.empty()) {
        namespace fs = std::filesystem;
        const std::string dir = fs::path(first_shard).parent_path().empty() ? std::string(".") : fs::path(first_shard).parent_path().string();
        std::vector<std::string> skip;
        for (size_t i = 0; i < g.n_shards(); ++i) skip.push_back(fs::path(g.shard_path(i)).filename().string());
        std::vector<std::string> notes;
        use = ds_find_engram_files(dir, skip, tables, &notes);
        where = "the files found in " + dir;
        std::string set_aside;
        for (const std::string& n : notes) set_aside += (set_aside.empty() ? "" : "; ") + n;
        if (use.empty())
            fail("the Engram tables (" + join(tables) + ") are not in the shard set and no GGUF file in " + dir +
                 " carries them: put the model's Engram files beside the first shard, or give them with --engram-file" +
                 (set_aside.empty() ? std::string() : " (set aside: " + set_aside + ")"));
        if (!set_aside.empty()) where += " (set aside: " + set_aside + ")";
    }
    std::unique_ptr<Gguf> sib;
    try {
        sib = std::make_unique<Gguf>(use, header_only);
    } catch (const std::exception& e) {
        fail(std::string("the Engram sibling files: ") + e.what());
    }
    std::vector<std::string> missing;
    for (const std::string& t : tables)
        if (!sib->find(t) && !g.find(t)) missing.push_back(t);
    if (!missing.empty()) fail("the Engram tables " + join(missing) + " are in none of " + where + " (" + join(use) + ")");
    return sib;
}

std::vector<std::string> ds_engram_sibling_report(const Gguf& siblings, bool explicit_files) {
    std::vector<std::string> out;
    for (const Tensor& t : siblings.tensors()) {
        const uint64_t rows = t.ne.size() == 2 ? t.ne[1] : 0;
        out.push_back("ds model: Engram table " + t.name + ": " + gtype_name(t.type) + ", " + std::to_string(rows) + " rows of " +
                      std::to_string(rows ? t.bytes / rows : 0) + " bytes, from " + siblings.shard_path((size_t) t.shard) +
                      (explicit_files ? " (given with --engram-file)" : " (found beside the first shard)"));
    }
    return out;
}

// ------------------------------------------------------------------------------------------------ Engram rows

DsEngram::DsEngram(const Gguf& g, const DsDesc& d, const Gguf* table_file) : d_(&d) {
    if (d.engram.layers.empty()) return;
    cols_ = d.engram.cols();
    head_dim_ = d.engram.head_dim;
    segs_ = ds_engram_segments(d.engram, g, table_file);
    row_bytes_ = segs_[0].row_bytes;
    type_ = segs_[0].type;
    for (const auto& s : segs_)
        if (s.row_bytes != row_bytes_ || s.type != type_) fail("the Engram tables differ in type or row size");
    n_rows_ = segs_.back().first + segs_.back().rows;
}

const uint8_t* DsEngram::row_ptr(int64_t row) const {
    for (const auto& s : segs_)
        if (row >= s.first && row < s.first + s.rows) {
            if (!s.data) fail("engram: the table is not mapped (header-only file)");
            return s.data + (uint64_t) (row - s.first) * row_bytes_;
        }
    fail("engram row out of range");
}

// The n-gram hash: transcribed from llama.cpp PR #30817 (b72050d03ae1, MIT, danielhanchen), src/models/deepseek41.cpp
// llama_model_deepseek41::engram_hash (itself engram.py NgramHashState.forward of the DeepSeek checkpoint). Shift 0 is the
// token; once a shift is blocked (before position 0, or a token outside the map) every longer shift is too and takes the
// pad id's compressed id. Per order o = 1..n-1 the rolling value XORs toks[o] * mult[o]; head h of that order takes
// rolling % prime + offset. The arithmetic is unchanged (uint64 wrap-around products).
void DsEngram::rows(int e, int32_t token, int64_t pos, const int32_t* prev, int32_t* out) const {
    const DsEngramDesc& E = d_->engram;
    const int64_t n_gram = E.ngram, n_prev = n_gram - 1, n_head = E.heads;
    const uint64_t* mult = E.mult.data() + (size_t) e * (size_t) n_gram;
    const uint64_t* primes = E.primes.data() + (size_t) e * (size_t) cols_;
    const uint64_t* offs = E.offsets.data() + (size_t) e * (size_t) cols_;
    const int64_t pad = E.token_map[(size_t) E.pad_id];
    auto cid = [&](int64_t t) -> int64_t { return t < 0 || t >= (int64_t) E.token_map.size() ? -1 : E.token_map[(size_t) t]; };
    uint64_t toks[16];
    if (n_gram > 16) fail("engram n-gram above 16");
    int64_t c = cid(token);
    bool blocked = c < 0;
    toks[0] = (uint64_t) (blocked ? pad : c);
    for (int64_t s = 1; s < n_gram; ++s) {
        c = pos - s < 0 ? -1 : cid(prev[n_prev - s]);
        blocked = blocked || c < 0;
        toks[s] = (uint64_t) (blocked ? pad : c);
    }
    uint64_t rolling = toks[0] * mult[0];
    for (int64_t o = 1; o < n_gram; ++o) {
        rolling ^= toks[o] * mult[o];
        for (int64_t h = 0; h < n_head; ++h) {
            const int64_t col = (o - 1) * n_head + h;
            out[col] = (int32_t) (rolling % primes[col] + offs[col]);
        }
    }
}

void DsEngram::prefetch(const int32_t* rows, int64_t n) const {
    if (segs_.empty() || !segs_[0].data) return;
    for (int64_t i = 0; i < n; ++i) plat::will_need(row_ptr(rows[i]), row_bytes_);
}

void DsEngram::gather_raw(const int32_t* rows, int64_t n, uint8_t* dst) const {
    for (int64_t i = 0; i < n; ++i) std::memcpy(dst + (uint64_t) i * row_bytes_, row_ptr(rows[i]), row_bytes_);
}

void DsEngram::gather_f32(const int32_t* rows, int64_t n, float* dst) const {
    if (type_ != IQ4_NL && type_ != F16 && type_ != Q6_K)
        fail(std::string("engram: dequantization of ") + gtype_name(type_) + " rows is not implemented (IQ4_NL, Q6_K, F16)");
    if (type_ == Q6_K) {   // Maya-XS: ggml dequantize_row_q6_K, the 32-value sub-blocks of quant_dq.h (bit-checked against ggml by kurhah-quant-cpu-check)
        if (head_dim_ % 256) fail("engram: Q6_K rows need a head_dim that is a multiple of 256");
        for (int64_t i = 0; i < n; ++i) {
            const uint8_t* row = row_ptr(rows[i]);
            for (int64_t sb = 0; sb < head_dim_ / 32; ++sb) qdq::subblock((int) Q6_K, row, (int) sb, dst + i * head_dim_ + sb * 32);
        }
        return;
    }
    if (type_ == F16) {
        for (int64_t i = 0; i < n; ++i) {
            const uint8_t* row = row_ptr(rows[i]);
            for (int64_t j = 0; j < head_dim_; ++j) {
                uint16_t h;
                std::memcpy(&h, row + 2 * j, 2);
                dst[i * head_dim_ + j] = ds::f32_from_f16(h);
            }
        }
        return;
    }
    // ggml dequantize_row_iq4_nl (ggml-quants.c, MIT): blocks of 32, fp16 scale, qs[j] holds elements j and j + 16
    static const int8_t kv[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
    for (int64_t i = 0; i < n; ++i) {
        const uint8_t* row = row_ptr(rows[i]);
        float* o = dst + i * head_dim_;
        for (int64_t blk = 0; blk < head_dim_ / 32; ++blk) {
            const uint8_t* q = row + blk * 18;
            uint16_t dbits;
            std::memcpy(&dbits, q, 2);
            const float dd = ds::f32_from_f16(dbits);
            for (int j = 0; j < 16; ++j) {
                o[blk * 32 + j] = dd * (float) kv[q[2 + j] & 0x0F];
                o[blk * 32 + j + 16] = dd * (float) kv[q[2 + j] >> 4];
            }
        }
    }
}

}  // namespace kurhah
