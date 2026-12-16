// Kurhah's routing trace (format version 1: docs/cartographie/README.fr.md; the reader is tools/expert_map/expert_map.py).
// An append-only binary file with one token record per token the DeepSeek engine processed (a prompt token or a generated
// one, at its input position): its phase, request, label and window, and for every layer the top-K routed experts with
// their class (VRAM hit, CPU lane, fetched), normalized router weight and output norm (before the weighted sum).
// Written by the engine's host thread: after each decode or verify window (DsWindow::traced_*, committed rows only) and
// for each prefill chunk (DsPrefill). Nothing here touches the GPU.
#pragma once
#include <cstdint>
#include <cstdio>
#include <map>
#include <string>
#include <vector>

namespace kurhah {

class RoutingTrace {
public:
    static constexpr uint32_t kFormatVersion = 1;      // no top-N record
    static constexpr uint32_t kFormatVersionTopN = 2;  // top-N record per layer: header flags = N (1..16)
    enum Phase : uint8_t { kPrompt = 0, kGenerated = 1 };

    struct Meta {
        std::string model_id;                // GGUF general.name (else the file's name); at most 63 bytes are kept
        std::string quant;                   // the expert types, e.g. "IQ1_S/IQ2_XXS"; at most 31 bytes are kept
        int n_layers = 0, n_experts = 0, top_k = 0;
        std::vector<uint64_t> blob_bytes;    // per layer: the bytes one expert copy moves over the link
        int topn = 0;                        // 0: format 1; 1..16: format 2, the router's top-N record per layer
    };

    // Opens `path` for appending. A new (or empty) file gets the header. An existing file must carry the same header
    // (model, quant, layout, blob sizes) and its numbering (requests, windows, labels) continues from its records; a
    // partial record at its end (a crash mid-write) is cut off. Throws std::runtime_error on any other mismatch.
    RoutingTrace(const std::string& path, const Meta& meta);
    ~RoutingTrace();
    RoutingTrace(const RoutingTrace&) = delete;
    RoutingTrace& operator=(const RoutingTrace&) = delete;

    // The request the following tokens belong to: its label ("" for none). A label's LABEL record is written the first
    // time the file sees it.
    void begin_request(const std::string& label);
    // A new engine window (a decode or verify window, or a prefill chunk): the id its tokens carry (1, 2, ...).
    uint32_t next_window() { return ++window_; }
    // One token. ids, cls, w and norm are layer-major arrays of n_layers * top_k entries: element [l * top_k + k] is
    // layer l's rank-k entry. Expert ids must lie in [0, n_experts). With meta.topn > 0 the top-N arrays (layer-major,
    // n_layers * topn each: ids, selection score, probability) are written; null ones are written as absent (id 0xFFFF,
    // NaN scores), e.g. for prompt tokens.
    void add_token(Phase phase, uint32_t window, uint32_t pos, int32_t token, const int32_t* ids, const uint8_t* cls,
                   const float* w, const float* norm, const int32_t* tids = nullptr, const float* tsel = nullptr,
                   const float* tprob = nullptr);
    void flush();

    const std::string& path() const { return path_; }
    uint64_t tokens() const { return tokens_; }      // token records written by this object
    bool ok() const { return ok_; }                  // false after a write failure: the trace stopped (the engine runs on)

private:
    void write(const void* p, size_t n);
    long scan(FILE* f, long size);   // an existing file: its header, its records; returns the end of the last whole record

    std::string path_;
    Meta meta_;
    FILE* f_ = nullptr;
    bool ok_ = true;
    size_t layer_bytes_ = 0, token_bytes_ = 0;
    uint32_t version_ = kFormatVersion;
    uint32_t request_ = 0, window_ = 0, label_id_ = 0, next_label_ = 1;
    std::map<std::string, uint32_t> labels_;
    uint64_t tokens_ = 0;
    std::vector<uint8_t> buf_;
};

}  // namespace kurhah
