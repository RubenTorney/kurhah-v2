// Kurhah: the Engram layout of deepseek41, read from the GGUF metadata and headers (CPU, header-only: shared by the loader
// (ds_desc.h), the row reader (ds_engram.cpp) and the CPU checks, without linking anything).
//
// Two conventions, detected from the metadata, one layout after parsing (DsEngramDesc, global offsets):
//   Unsloth (llama.cpp PR #30817 b72050d): deepseek41.ple.* keys; ONE table per_layer_token_embd [head_dim, rows] with the
//     layers concatenated in order; ple.head_offsets are absolute rows of that table.
//   GSQ (ISTA-DASLab DeepSeek-V4.1-Flash-1017-GSQ-RCO): deepseek41.engram.layer_ids, engram.num_embeddings (rows of each
//     layer's table), engram.file (the tables are blk.N.engram_embd.weight of that file, architecture deepseek41-engram);
//     the primes / offsets / multipliers / token map are tensors (engram_primes, engram_offsets, engram_multipliers,
//     engram_token_map). GSQ offsets start at row 0 in each layer; they are rebased here to the concatenation.
//   Maya-XS (Project Maya): the Unsloth keys (ple.*, absolute head offsets) but no per_layer_token_embd.weight in the shard set: one
//     tensor blk.N.engram_embd.weight per Engram layer ([head_dim, rows of that layer], Q6_K there), each in a sibling file of the
//     set (shards 3 and 4 of a five-file split whose first three files are not this model's: Gguf(member_files), ds_open_engram_siblings
//     in ds_desc.h). The rows and offsets are the Unsloth ones, so layer e's table is the same rows as in the concatenation.
//     Detected from the tensors: Unsloth keys and no per_layer_token_embd.weight in the shard set (DsEngramDesc::layer_tables).
// Layer e's table = the global rows [layer_base(e), layer_base(e) + layer_rows(e)). The row ids of the hash are global.
// Reference: the converter pr-deepseek41.py (engram_primes: never reused across layers; cumulative offsets; the sums of the
// primes of a layer are its num_embeddings).
#pragma once
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

#include "gguf.h"

namespace kurhah {

struct DsEngramDesc {
    std::vector<int64_t> layers;
    int64_t ngram = 0, heads = 0, head_dim = 0, pad_id = 0, vocab = 0, compressed_vocab = 0;
    bool separate_file = false;               // GSQ: the tables live in `file` (deepseek41.engram.file)
    bool layer_tables = false;                // Maya-XS: Unsloth keys, per-layer blk.N.engram_embd.weight tables in sibling files (see above)
    std::string file;
    std::vector<uint64_t> mult;               // layers x ngram
    std::vector<uint64_t> offsets, primes;    // layers x cols: GLOBAL first row and bucket count of each head
    std::vector<int64_t> token_map;           // token -> compressed id
    int64_t cols() const { return (ngram - 1) * heads; }   // rows per token and Engram layer
    int64_t rows_needed() const {                          // max(offset + prime)
        uint64_t n = 0;
        for (size_t c = 0; c < offsets.size(); ++c) n = n > offsets[c] + primes[c] ? n : offsets[c] + primes[c];
        return (int64_t)n;
    }
    // the rows of layer e's table: the sum of its primes; its first global row is the first offset of the layer
    int64_t layer_rows(size_t e) const {
        uint64_t n = 0;
        for (int64_t c = 0; c < cols(); ++c) n += primes[e * (size_t)cols() + (size_t)c];
        return (int64_t)n;
    }
    int64_t layer_base(size_t e) const { return (int64_t)offsets[e * (size_t)cols()]; }
};

// The table rows of one Engram layer as they sit in their file: the global rows [first, first + rows) start at `offset`
// (absolute, in `path`), row_bytes each; `data` points to row `first` (nullptr with a header-only Gguf).
struct DsEngramSegment {
    int64_t first = 0, rows = 0;
    uint64_t offset = 0;
    int shard = 0;
    std::string path;
    const uint8_t* data = nullptr;
    uint32_t type = 0;
    uint64_t row_bytes = 0;
};

// The ggml types the Engram takes (ggml ids, gguf.h GType). The table rows are dequantized on the host (ds_engram_dequant_row,
// DsEngram::gather_f32): IQ4_NL (Unsloth, GSQ) and Q6_K (Maya-XS). engram_kv is a GPU matrix: Q6_K (the reference's MMVQ), Q5_K (GSQ's
// engram_wkv) and Q8_0 (Maya-XS), the last two through ds_nat's MMVQ (ds_engram_apply).
inline bool ds_engram_table_type_ok(uint32_t t) { return t == 20 || t == 14; }
inline bool ds_engram_kv_type_ok(uint32_t t) { return t == 14 || t == 13 || t == 8; }

namespace engram_detail {

[[noreturn]] inline void fail(const std::string& m) { throw std::runtime_error("ds model: " + m); }

inline std::vector<int64_t> ints_meta(const Gguf& g, const std::string& key) {
    const auto it = g.meta().find(key);
    if (it == g.meta().end()) fail("missing key " + key);
    if (const auto* v = std::get_if<std::vector<int64_t>>(&it->second)) return *v;
    fail("key " + key + " is not an integer array");
}

// an integer tensor (I64 or I32) read into int64: its data must be present (not a header-only file)
inline std::vector<int64_t> int_tensor(const Gguf& g, const std::string& name, uint32_t type, int64_t elems) {
    const Tensor* t = g.find(name);
    if (!t) fail("missing tensor " + name);
    if (t->type != type) fail("tensor " + name + " has type " + std::to_string(t->type) + ", expected " + std::to_string(type));
    if ((int64_t)t->elems() != elems) fail("tensor " + name + " has " + std::to_string(t->elems()) + " elements, expected " + std::to_string(elems));
    if (!t->data) fail("tensor " + name + " has no data (a header-only file cannot give the Engram layout)");
    std::vector<int64_t> v((size_t)elems);
    for (int64_t i = 0; i < elems; ++i) {
        if (type == 27) std::memcpy(&v[(size_t)i], t->data + 8 * i, 8);
        else { int32_t x; std::memcpy(&x, t->data + 4 * i, 4); v[(size_t)i] = x; }
    }
    return v;
}

}  // namespace engram_detail

// The Engram keys of either convention (see above), normalised into `e`. n_layers: block_count. Throws on inconsistency.
// A model without Engram layers leaves `e` empty.
inline void ds_read_engram(const Gguf& g, int64_t n_layers, DsEngramDesc& e) {
    using namespace engram_detail;
    e = DsEngramDesc{};
    const bool gsq = g.has("deepseek41.engram.layer_ids");
    if (!gsq && !g.has("deepseek41.ple.layers")) return;
    if (gsq) {
        e.layers = ints_meta(g, "deepseek41.engram.layer_ids");
        e.ngram = g.get_i("deepseek41.engram_max_ngram_size");
        e.heads = g.get_i("deepseek41.engram_n_heads");
        e.head_dim = g.get_i("deepseek41.engram_head_dim");
        e.vocab = g.get_i("deepseek41.engram_vocab_size");
        e.compressed_vocab = g.get_i("deepseek41.engram_compressed_vocab_size");
        e.pad_id = g.get_i("deepseek41.engram_pad_token_id");
        e.separate_file = true;
        e.file = g.get_s("deepseek41.engram.file");
        const std::vector<int64_t> rows_per_layer = ints_meta(g, "deepseek41.engram.num_embeddings");
        const size_t n_e = e.layers.size();
        if (rows_per_layer.size() != n_e) fail("engram.num_embeddings has " + std::to_string(rows_per_layer.size()) + " entries, layer_ids " + std::to_string(n_e));
        if (e.ngram < 2 || e.ngram > 16 || e.heads <= 0) fail("engram n-gram / head counts are not supported");
        const int64_t cols = e.cols();
        const std::vector<int64_t> mult = int_tensor(g, "engram_multipliers.weight", 27, (int64_t)n_e * e.ngram);
        const std::vector<int64_t> primes = int_tensor(g, "engram_primes.weight", 27, (int64_t)n_e * cols);
        const std::vector<int64_t> local = int_tensor(g, "engram_offsets.weight", 27, (int64_t)n_e * cols);
        const Tensor* tm = g.find("engram_token_map.weight");
        if (!tm) fail("missing tensor engram_token_map.weight");
        e.token_map = int_tensor(g, "engram_token_map.weight", 26, (int64_t)tm->elems());
        for (int64_t v : mult) e.mult.push_back((uint64_t)v);
        int64_t base = 0;
        for (size_t l = 0; l < n_e; ++l) {
            int64_t run = 0;   // the offsets of a layer are the cumulative primes of that layer (from row 0)
            for (int64_t c = 0; c < cols; ++c) {
                const size_t i = l * (size_t)cols + (size_t)c;
                if (local[i] != run) fail("engram_offsets of layer " + std::to_string(e.layers[l]) + " are not the cumulative primes");
                e.offsets.push_back((uint64_t)(base + local[i]));
                e.primes.push_back((uint64_t)primes[i]);
                run += primes[i];
            }
            if (run != rows_per_layer[l]) fail("engram layer " + std::to_string(e.layers[l]) + ": primes sum " + std::to_string(run) + " != num_embeddings " + std::to_string(rows_per_layer[l]));
            base += rows_per_layer[l];
        }
    } else {
        e.layers = ints_meta(g, "deepseek41.ple.layers");
        e.ngram = g.get_i("deepseek41.ple.ngram_size");
        e.heads = g.get_i("deepseek41.ple.heads_per_ngram");
        e.head_dim = g.get_i("deepseek41.embedding_length_per_layer_input");
        for (int64_t v : ints_meta(g, "deepseek41.ple.layer_multipliers")) e.mult.push_back((uint64_t)v);
        for (int64_t v : ints_meta(g, "deepseek41.ple.head_offsets")) e.offsets.push_back((uint64_t)v);
        for (int64_t v : ints_meta(g, "deepseek41.ple.head_vocab_sizes")) e.primes.push_back((uint64_t)v);
        e.pad_id = g.get_i("deepseek41.engram.pad_token_id");
        e.vocab = g.has("deepseek41.engram.vocab_size") ? g.get_i("deepseek41.engram.vocab_size") : 0;
        e.compressed_vocab = g.has("deepseek41.engram.compressed_vocab_size") ? g.get_i("deepseek41.engram.compressed_vocab_size") : 0;
        e.token_map = ints_meta(g, "deepseek41.engram.token_map");
        e.layer_tables = !g.find("per_layer_token_embd.weight");   // Maya-XS: the tables are per-layer tensors of sibling files
    }
    const size_t ne = e.layers.size();
    if (e.ngram < 2 || e.ngram > 16 || e.heads <= 0 || e.head_dim <= 0 || e.mult.size() != ne * (size_t)e.ngram ||
        e.primes.size() != ne * (size_t)e.cols() || e.offsets.size() != ne * (size_t)e.cols() || e.pad_id < 0 ||
        e.pad_id >= (int64_t)e.token_map.size())
        fail("engram metadata is inconsistent");
    for (int64_t l : e.layers)
        if (l < 0 || l >= n_layers) fail("engram layer out of range");
    for (size_t c = 0; c < e.primes.size(); ++c)   // a bucket count of 0 traps in the hash; row ids are int32
        if (e.primes[c] < 2 || e.offsets[c] + e.primes[c] > (uint64_t)INT32_MAX) fail("engram head " + std::to_string(c) + ": bucket range");
    for (int64_t t : e.token_map)
        if (t < 0) fail("engram.token_map has a negative id");
    if (e.layer_tables) {
        // Per-layer tables are read at (row - layer base) of their own file: the head offsets of a layer must be the cumulative primes from
        // the layer's base, and the layers must follow each other (as GSQ's, checked above for that convention). A single table (Unsloth) is
        // indexed by the absolute row and never needed this.
        const size_t cols = (size_t) e.cols();
        for (size_t l = 0; l < ne; ++l) {
            uint64_t run = 0;
            const uint64_t base = e.offsets[l * cols];
            for (size_t c = 0; c < cols; ++c) {
                if (e.offsets[l * cols + c] != base + run)
                    fail("engram layer " + std::to_string(e.layers[l]) + ": ple.head_offsets are not the cumulative head_vocab_sizes (per-layer tables need them)");
                run += e.primes[l * cols + c];
            }
            if (l + 1 < ne && e.offsets[(l + 1) * cols] != base + run)
                fail("engram layer " + std::to_string(e.layers[l + 1]) + " does not start where layer " + std::to_string(e.layers[l]) + "'s rows end");
        }
    }
}

// The segments of the Engram tables of a description, one per Engram layer (see DsEngramSegment).
inline std::vector<DsEngramSegment> ds_engram_segments(const DsEngramDesc& e, const Gguf& g, const Gguf* table_file) {
    using namespace engram_detail;
    std::vector<DsEngramSegment> out;
    for (size_t l = 0; l < e.layers.size(); ++l) {
        DsEngramSegment s;
        s.first = e.layer_base(l);
        s.rows = e.layer_rows(l);
        const Tensor* t = nullptr;
        if (e.separate_file || e.layer_tables) {
            // GSQ: blk.N.engram_embd.weight in the engram file. Maya-XS: the same tensors in the sibling files (table_file), or in the
            // shard set itself when it carries them (a set opened whole).
            const Gguf* src = table_file;
            if (e.separate_file && !src) fail("the engram file " + e.file + " is not open");
            const std::string name = "blk." + std::to_string(e.layers[l]) + ".engram_embd.weight";
            if (e.separate_file) {
                t = src->find(name);
                if (!t) fail("missing tensor " + name + " in " + e.file);
            } else {
                t = src ? src->find(name) : nullptr;
                if (!t) {
                    src = &g;
                    t = g.find(name);
                }
                if (!t)
                    fail("missing tensor " + name + ": not in the shard set (no per_layer_token_embd.weight either) and " +
                         (table_file ? "not in the Engram sibling files" : "no Engram sibling file is open"));
            }
            if (t->ne.size() != 2 || (int64_t)t->ne[0] != e.head_dim || (int64_t)t->ne[1] != s.rows)
                fail(name + " must be [" + std::to_string(e.head_dim) + ", " + std::to_string(s.rows) + "]");
            s.offset = t->offset;
            s.data = t->data;
            s.path = src->shard_path((size_t)t->shard);
            s.shard = t->shard;
        } else {
            t = g.find("per_layer_token_embd.weight");
            if (!t) fail("missing tensor per_layer_token_embd.weight");
            if (t->ne.size() != 2 || (int64_t)t->ne[0] != e.head_dim) fail("per_layer_token_embd: rows are not head_dim wide");
            if ((int64_t)t->ne[1] < s.first + s.rows) fail("per_layer_token_embd has too few rows for the Engram heads");
            s.offset = t->offset + (uint64_t)s.first * (t->bytes / t->ne[1]);
            s.data = t->data ? t->data + (uint64_t)s.first * (t->bytes / t->ne[1]) : nullptr;
            s.path = g.shard_path((size_t)t->shard);
            s.shard = t->shard;
        }
        s.type = t->type;
        s.row_bytes = t->bytes / t->ne[1];
        out.push_back(s);
    }
    return out;
}

// bf16 -> fp32 (exact: the upper half of the float)
inline float bf16_to_f32(uint16_t b) {
    const uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// The Engram gate of a layer from its two BF16 factors: the converter's engram_gate = q_weight.float() * k_weight.float()
// (a product of two 8-bit significands: exact in fp32). q, k: n BF16 values each (2 bytes, little-endian).
inline void ds_engram_gate_from_qk(const uint8_t* q, const uint8_t* k, int64_t n, float* gate) {
    for (int64_t i = 0; i < n; ++i) {
        uint16_t qb, kb;
        std::memcpy(&qb, q + 2 * i, 2);
        std::memcpy(&kb, k + 2 * i, 2);
        gate[i] = bf16_to_f32(qb) * bf16_to_f32(kb);
    }
}

}  // namespace kurhah
