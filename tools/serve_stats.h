// kurhah-serve: the per-request counters of the "done" event (docs/API.md, "Per-request engine counters"). Host side only:
// the numbers are the ones each generated window already produced (its wall time, the CPU lane's and the link's expert bytes,
// the router hits), summed with plain integers on the engine's one request thread. Nothing here touches the GPU, adds a
// synchronization, or allocates in the hot path (the per-token times are a vector reserved at the request's start).
//
// Scope: the GENERATED windows of the request (the prompt's windows and the layer-major prefill are not in it), so the
// figures per token are bytes per generated token. Bytes are the experts' blobs (gate + up + down), as the token events'
// "pcie" / "ram" are: ram_cpu = distinct expert blobs the CPU lane read from RAM; ram_h2d = distinct non-resident blobs the
// GPU read over PCIe (staged misses and the cache's swaps). A cold expert (disk tier) is read from the SSD into the pinned
// ring once, then read from that RAM by the CPU lane or the GPU, so it is counted in disk_bytes AND in the RAM figures.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "../src/disk_tier.h"

namespace kurhah {

class ServeStats {
public:
    static constexpr int kMaxT = 32;   // rows a window holds (the dense engine's kMaxWindow)

    // The start of a request's generation. disk: the engine's disk tier (null: none); cold_total: the window object's
    // cold_experts_total (0 where there is none); active_bytes: bytes of the experts one token routes (sum over layers of
    // k * blob_bytes; 0 for a dense model).
    void begin(const DiskTier* disk, int64_t cold_total, uint64_t active_bytes, size_t reserve_tokens) {
        disk_ = disk;
        disk0_ = disk ? disk->stats().window_bytes : 0;
        reads0_ = disk ? disk->stats().reads : 0;
        cold0_ = cold_total;
        active_ = active_bytes;
        cpu_ = h2d_ = 0;
        hits_ = entries_ = 0;
        sample_ = 0;
        for (int t = 0; t <= kMaxT; ++t) win_n_[t] = keep_n_[t] = 0, win_ms_[t] = 0;
        tok_ms_.clear();
        tok_ms_.reserve(std::min<size_t>(reserve_tokens, 1u << 20));
    }
    // One generated window of T rows (T - 1 drafts), `keep` of them committed, `ms` wall time (the same figure the token
    // events spread over the kept rows); cpu / h2d: the window's bytes; hits / entries: the kept rows' router hits.
    void window(int T, int keep, double ms, uint64_t cpu, uint64_t h2d, int64_t hits, int64_t entries) {
        T = std::max(1, std::min(T, kMaxT));
        keep = std::max(1, std::min(keep, kMaxT));
        ++win_n_[T];
        ++keep_n_[keep];
        win_ms_[T] += ms;
        cpu_ += cpu;
        h2d_ += h2d;
        hits_ += hits;
        entries_ += entries;
        const float per = (float) (ms / keep);
        for (int i = 0; i < keep; ++i) tok_ms_.push_back(per);
    }
    // The sampler's share of the generated windows' time, timed by the engine around its sample call (the window's own
    // ms, given to window(), includes it). A clock read per window: the tokens do not depend on it.
    void sample(double ms) { sample_ += ms; }
    // The end of the generation: the "done" event's extra fields, each led by a comma.
    std::string json(int64_t cold_total) {
        // the cost of a T-row window over a one-row pass: drafting windows (T > 1) against the T = 1 windows of this
        // request, else against the T = 1 windows of the earlier requests (a run that always drafts has none: null)
        double sum1 = win_ms_[1];
        int64_t n1 = win_n_[1];
        double sumd = 0;
        int64_t nd = 0;
        for (int t = 2; t <= kMaxT; ++t) sumd += win_ms_[t], nd += win_n_[t];
        if (n1 == 0 && ref_n_ > 0) sum1 = ref_sum_, n1 = ref_n_;
        ref_sum_ += win_ms_[1];
        ref_n_ += win_n_[1];
        char b[96];
        std::string s;
        auto put = [&](const char* k, unsigned long long v) { std::snprintf(b, sizeof b, ",\"%s\":%llu", k, v); s += b; };
        put("ram_cpu_bytes", cpu_);
        put("ram_h2d_bytes", h2d_);
        put("ram_bytes", cpu_ + h2d_);
        put("active_expert_bytes", active_);
        put("router_hits", (unsigned long long) hits_);
        put("router_entries", (unsigned long long) entries_);
        put("disk_bytes", disk_ ? disk_->stats().window_bytes - disk0_ : 0);
        put("disk_reads", disk_ ? disk_->stats().reads - reads0_ : 0);
        put("cold_experts", (unsigned long long) std::max<int64_t>(0, cold_total - cold0_));
        std::snprintf(b, sizeof b, ",\"sample_ms\":%.3f", sample_);
        s += b;
        std::snprintf(b, sizeof b, ",\"tok_ms_p50\":%.3f,\"tok_ms_p99\":%.3f", pct(0.50), pct(0.99));
        s += b;
        auto arr = [&](const char* k, auto get, const char* fmt) {
            s += std::string(",\"") + k + "\":[";
            for (int t = 1; t <= kMaxT; ++t) { std::snprintf(b, sizeof b, fmt, get(t)); s += b; if (t < kMaxT) s += ","; }
            s += "]";
        };
        arr("win_hist", [&](int t) { return (unsigned long long) win_n_[t]; }, "%llu");
        arr("keep_hist", [&](int t) { return (unsigned long long) keep_n_[t]; }, "%llu");
        arr("win_ms_mean", [&](int t) { return win_n_[t] ? win_ms_[t] / (double) win_n_[t] : 0.0; }, "%.3f");
        if (n1 > 0 && nd > 0 && sum1 > 0) std::snprintf(b, sizeof b, ",\"win_cost_ratio\":%.4f", (sumd / (double) nd) / (sum1 / (double) n1));
        else std::snprintf(b, sizeof b, ",\"win_cost_ratio\":null");
        s += b;
        return s;
    }

private:
    // nearest-rank percentile of the per-token times (the vector is reordered in place: it is not needed after the report)
    double pct(double p) {
        if (tok_ms_.empty()) return 0.0;
        const size_t k = std::min(tok_ms_.size() - 1, (size_t) std::max(0.0, std::ceil(p * (double) tok_ms_.size()) - 1.0));
        std::nth_element(tok_ms_.begin(), tok_ms_.begin() + (std::ptrdiff_t) k, tok_ms_.end());
        return tok_ms_[k];
    }

    const DiskTier* disk_ = nullptr;
    uint64_t disk0_ = 0, reads0_ = 0, active_ = 0, cpu_ = 0, h2d_ = 0;
    int64_t cold0_ = 0, hits_ = 0, entries_ = 0;
    double sample_ = 0;
    int64_t win_n_[kMaxT + 1] = {}, keep_n_[kMaxT + 1] = {};
    double win_ms_[kMaxT + 1] = {};
    std::vector<float> tok_ms_;
    double ref_sum_ = 0;   // the T = 1 windows of the earlier requests (the reference when a request has none)
    int64_t ref_n_ = 0;
};

}  // namespace kurhah
