// Kurhah: the deepseek41 description, from the GGUF metadata and headers only (CPU, no CUDA). Split out of ds_model.h so
// that the checks of tools/ds_desc_check.cpp build without the GPU runtime. The Engram layout: ds_engram_layout.h.
//
//   DsDesc::from(gguf)        the description: geometry, routing, CSA roles, the Engram layout (ds_engram_layout.h).
//   ds_expected_tensors       every tensor the files must carry for that description (names, ggml dims, allowed types).
//   ds_check_tensors          the same compared with the headers (one issue per mismatch), before any allocation.
//   DsEngram                  the Engram row ids of a token and the table rows, over the table segments.
//
// Two Engram conventions, detected from the metadata, one layout after parsing (DsEngramDesc, ds_engram_layout.h):
//   Unsloth (llama.cpp PR #30817 b72050d): deepseek41.ple.* keys, ONE table per_layer_token_embd [head_dim, rows] (the
//     layers concatenated in order), absolute head offsets into it.
//   GSQ (ISTA-DASLab): deepseek41.engram.layer_ids / engram.num_embeddings / engram.file, the tables are blk.N.engram_embd
//     of the engram file (architecture deepseek41-engram, same directory as the first shard), per-layer head offsets
//     (from 0 in each layer), the primes / offsets / multipliers / token map as tensors (engram_*.weight).
//   Maya-XS (Project Maya): the Unsloth keys, but the tables are per-layer tensors blk.N.engram_embd.weight (Q6_K) in two sibling
//     files of the set that the shard pattern does not name (DsEngramDesc::layer_tables, ds_open_engram_siblings below).
// The description always holds GLOBAL offsets (per-layer offset + the rows of the earlier layers): layer e's table is the
// rows [offsets[e][0], offsets[e][0] + sum of its primes) of the concatenation.
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "ds_engram_layout.h"
#include "gguf.h"
#include "model_desc.h"   // TensorSpec, TensorIssue, check_tensors

namespace kurhah {

struct DsLayer {
    int ratio = 0;            // compress ratio: 0 sliding window only, 2 (CSA), 1 (HCA)
    int kv_src = -1;          // the layer whose compressed KV this one reads (the latest KV source at or before it; -1: none)
    int topk_src = -1;        // the layer whose top-k selection this one reuses (latest index source at or before it)
    bool kv_owner = false;    // kv_src == self: carries the compressor (kv, norm, gate when ratio > 1) and the index keys
    bool idx_owner = false;   // topk_src == self: carries the indexer query (attn_q_b, proj)
    bool candidate = false;   // the two-level candidate selection's source layer
    int engram = -1;          // index in DsDesc::engram.layers (-1: no Engram here)
};

struct DsDesc {
    int64_t n_layers = 0, n_embd = 0, n_vocab = 0, context_length = 0;
    // attention: MQA, one latent KV head of head_dim shared by K and V, q low rank, grouped low-rank output
    int64_t n_head = 0, n_head_kv = 0, head_dim = 0, value_dim = 0, n_rot = 0, q_lora = 0, o_groups = 0, o_lora = 0, window = 0;
    double rope_base = 0, rope_factor = 1, rope_orig_ctx = 0, yarn_beta_fast = 0, yarn_beta_slow = 0, compress_rope_base = 0;
    // routing (every layer is MoE)
    int64_t n_expert = 0, k = 0, n_shared = 0, n_ff_exp = 0;
    int64_t gating_func = 0;  // 4: sqrt-softplus with the exp_probs_b bias
    bool weights_norm = false;
    float weights_scale = 1;
    std::vector<float> clamp_exp, clamp_shexp;   // per layer; +infinity: none
    // indexer and the candidate selection
    int64_t idx_heads = 0, idx_dim = 0, idx_top_k = 0, cand_src = -1, cand_blocks = 0, cand_block = 0;
    // hyper-connections
    int64_t hc_count = 0, hc_sinkhorn = 0, n_embd_hc = 0;
    float hc_eps = 0, eps_rms = 0;
    std::vector<int64_t> compress_ratios;        // as stored (main layers, then the DSpark stages)
    std::vector<int64_t> kv_source_layers, idx_source_layers;
    // Engram: one table row per (Engram layer, n-gram order 2..ngram, head), both conventions (ds_engram_layout.h)
    DsEngramDesc engram;
    // DSpark (the draft): keys only, its tensors are a separate GGUF
    struct { int64_t block = 0, n_expert = 0, k = 0, markov_rank = 0; std::vector<int64_t> target_layers; } dspark;
    int64_t bos = -1, eos = -1, pad = -1;
    std::vector<DsLayer> layer;

    // Throws std::runtime_error ("ds model: ...") on another architecture, a missing key or inconsistent metadata (the
    // reference loader's checks: source layers in range and with a ratio, ratios <= 2, matching sources, Engram sizes).
    static DsDesc from(const Gguf& g);
    std::string text() const;
};

enum class DsGroup { Attention, Csa, Hc, Router, Shared, Engram, Head, Embed, EngramTable, Experts, NotLoaded, Count_ };
const char* ds_group_name(DsGroup g);

struct DsTensorSpec {
    TensorSpec spec;          // name, ne, allowed types, required (check_tensors)
    DsGroup group = DsGroup::Attention;
    int layer = -1;
    bool in_table_file = false;   // GSQ: the Engram tables, in the engram file (ds_check_tensors's table_file)
};
// The tensors of the description, in upload order (globals first, then layer by layer).
std::vector<DsTensorSpec> ds_expected_tensors(const DsDesc& d, bool external_experts = false);
// table_file: the GSQ engram file (nullptr for Unsloth, whose table is in g)
std::vector<TensorIssue> ds_check_tensors(const Gguf& g, const DsDesc& d, const Gguf* table_file = nullptr, bool external_experts = false);
// ds_check_tensors, one stderr line per issue, then throws (nothing allocated)
void ds_require_tensors(const Gguf& g, const DsDesc& d, const Gguf* table_file, const char* who, bool external_experts = false);

// The Engram sibling files of a shard set whose tables are per-layer tensors outside it (DsEngramDesc::layer_tables: Maya-XS, where
// blk.1 and blk.14.engram_embd.weight are shards 3 and 4 of a five-file split that the shard pattern of the first shard does not name):
// the files that carry them, opened as ONE Gguf of members (gguf.h). nullptr when the description needs none (Unsloth's one table,
// GSQ's engram file) or when the shard set carries the tables itself. `files`: these paths as they are (--engram-file); empty: the
// directory of `first_shard` is scanned (ds_find_engram_files). Throws std::runtime_error ("ds model: ...") that names the missing
// tables when no file carries them. header_only as for Gguf (tools).
std::unique_ptr<Gguf> ds_open_engram_siblings(const std::string& first_shard, const Gguf& g, const DsDesc& d,
                                              const std::vector<std::string>& files = {}, bool header_only = false);
// The scan behind it: the files of `dir` that are GGUF files with at most kEngramSiblingMaxTensors tensors (a table shard carries one
// or two, the shards of a model hundreds: those are not even parsed), whose name is not in `skip` (file names: the shard set itself) and
// that carry at least one of the tensors `tables`; sorted by name. A file whose general.architecture is deepseek41-engram is the GSQ
// builds' own Engram file, another model's tables under the same tensor names: it is left out. Throws when a table is in two files.
// Reads headers only. `notes` (optional) receives what the scan set aside, for the failure messages: a file that looked like a table
// shard but could not be read ("<path>: <error>", never swallowed), and a GSQ Engram file left out.
constexpr uint64_t kEngramSiblingMaxTensors = 16;
std::vector<std::string> ds_find_engram_files(const std::string& dir, const std::vector<std::string>& skip, const std::vector<std::string>& tables,
                                              std::vector<std::string>* notes = nullptr);
// The load log of the sibling files: one line per table they provide ("ds model: Engram table blk.1.engram_embd.weight: Q6_K, 384006168 rows
// of 210 bytes, from <path> (found beside the first shard | given with --engram-file)"), so that a run says which file gave the tables
// and in which type.
std::vector<std::string> ds_engram_sibling_report(const Gguf& siblings, bool explicit_files);

// The Engram row ids and rows of a description, over the table segments (no device memory).
class DsEngram {
public:
    DsEngram() = default;
    DsEngram(const Gguf& g, const DsDesc& d, const Gguf* table_file = nullptr);
    bool present() const { return cols_ > 0; }
    int64_t cols() const { return cols_; }            // rows per token and Engram layer
    uint64_t row_bytes() const { return row_bytes_; }
    uint32_t type() const { return type_; }
    int64_t n_rows() const { return n_rows_; }        // rows of all the tables (global numbering)
    const std::vector<DsEngramSegment>& segments() const { return segs_; }
    // The table rows of Engram layer `e` for `token` at position `pos`, `prev` its n-gram - 1 predecessors oldest first
    // (positions pos - (n - 1) .. pos - 1; entries below position 0 are ignored). out: cols() row ids (global).
    void rows(int e, int32_t token, int64_t pos, const int32_t* prev, int32_t* out) const;
    // madvise(WILLNEED) on the pages of these rows
    void prefetch(const int32_t* rows, int64_t n) const;
    // the raw rows, row_bytes() each, into dst
    void gather_raw(const int32_t* rows, int64_t n, uint8_t* dst) const;
    // IQ4_NL, Q6_K (Maya-XS) or F16 (tiny models) rows dequantized to float (head_dim each); throws for another table type
    void gather_f32(const int32_t* rows, int64_t n, float* dst) const;

private:
    const uint8_t* row_ptr(int64_t row) const;        // mapped row (throws out of range or unmapped)
    const DsDesc* d_ = nullptr;
    int64_t cols_ = 0, head_dim_ = 0, n_rows_ = 0;
    uint64_t row_bytes_ = 0;
    uint32_t type_ = 0;
    std::vector<DsEngramSegment> segs_;
};

}  // namespace kurhah
