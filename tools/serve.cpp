// kurhah-serve <model-00001-of-N.gguf> [--max-cells N]: the engine behind a line protocol, for front ends.
//
// stdout, one JSON object per line:
//   {"event":"ready", ...}                         once, after loading
//   {"event":"token","phase":"prompt"|"gen","pos":P,"in":ID,"out":ID,"ms":T,"pcie":BYTES,"ram":BYTES,"ids":[48 x 10]}
//   {"event":"prompt_ids","pos":P0,"n":N,"ms":T,"ins":[ids]}   the N prompt tokens a chunked prefill read, in one line
//   (pcie / ram: the row's share of its window's bytes over the link / read by the CPU experts from RAM)
//   {"event":"done","reason":"stop"|"length"|"context","tokens":N}
//   {"event":"error","message":"..."}
// stdin, one request per line: {"ids":[...],"max_new":N,"stop":[...],"reset":true|false,"tail_skip":R}
// optional "kv_save":"PATH" / "kv_load":"PATH" (also alone on a line): the conversation state in a file (KvSession below)
// optional images (qwen35 / qwen35moe started with --vision 1): "vis_spans":[start,n,nx,ny,...] and "vision_file":"PATH" (float32 rows,
// n_embd per image token, the images in span order; made by kurhah-vision on the CPU): the ids [start, start+n) of the request stand
// on image tokens, whose embeddings the rows replace (src/vision.h), with 2-D rotary positions. An image needs the prompt path.
// tail_skip (default --tail-skip, 0): opt-in, NOT exact - in the generated windows, a missed expert that every row
// routes only at rank >= R is skipped (Strata's STRATA_ROUTE_TAIL_SKIP, 7 there); the prompt stays exact.
// The prompt ids run as one-token windows (each emits a "prompt" token event), then generation runs greedily.
#include <cuda_runtime.h>

#include <filesystem>

#include <algorithm>
#include <chrono>
#include <memory>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <iostream>
#include <mutex>
#include <thread>
#include <set>
#include <string>
#include <vector>

#include "../src/ds_dspark.h"
#include "../src/ds_dspark_budget.h"
#include "../src/scoped_device.h"
#include "../src/tarkh_hazard_budget.h"
#include "../src/tarkh_sam_drafter.h"
#include "../src/ds_model.h"
#include "../src/ds_prefill.h"
#include "../src/ds_window.h"
#include "../src/routing_trace.h"
#include "serve_stats.h"
#include "../src/gguf.h"
#include "../src/lookup_draft.h"
#include "../src/vram_budget.h"
#include "kv_file.h"
#include "serve_args.h"
#include "serve_proto.h"


namespace kurhah {
struct WindowOptions : public DsWindowOptions {
    bool precapture_graphs = false;
    bool overlap_fetch = false;
    int peer_graphs = 0;
    int64_t kv_init_cells = 0;
    int cpu_split_count = 0;
};
struct Model {};
struct Window {};
struct PrefillOptions { int64_t chunk = 0; int ring = 0; };
struct Prefill {
    struct Stats { uint64_t bytes_streamed = 0; };
    template<class... A> Prefill(A&&...) {}
    template<class... A> void run(A&&...) {}
    Stats stats() const { return {}; }
};
struct MtpOptions { int max_drafts = 0; float min_p = 0; float min_cum = 0; int eager_drafts = 0; int64_t window = 0; int64_t max_cells = 0; bool lazy_kv = false; };
struct Mtp {
    template<class... A> Mtp(A&&...) {}
    static int graphs_planned(int) { return 0; }
    template<class F> void set_room(F&&) {}
    void set_policy(int, float, float, int) {}
    void save_state(StatePart&) {}
    void load_state(const StatePart&) {}
    void reset() {}
    void draft_begin() {}
    int64_t draft_end(int32_t*) { return 0; }
    template<class... A> void observe(A&&...) {}
    template<class... A> bool ensure_cells(A&&...) { return false; }
};
struct CvecOptions {
    struct Item { std::string path; float scale; };
    bool any() const { return false; }
    std::vector<Item> files;
    int first = 0, last = 0, single = -1;
    std::string mode;
};
inline bool cvec_load(const CvecOptions&, int64_t, int64_t, int64_t, std::string&, std::string&) { return false; }
struct VisionState {
    void enable_strata(int64_t, int64_t) {}
    int64_t n_embd() const { return 0; }
    bool empty() const { return true; }
    void reset() {}
    template<class... A> void add(A&&...) {}
};
}  // namespace kurhah
namespace strata::kernels { struct SamplerParams {}; }

using namespace kurhah;
using Clock = std::chrono::steady_clock;

namespace {

// the integers of the JSON array after "key": (requests are written by our own front end; anything else is refused)
bool int_array(const std::string& s, const char* key, std::vector<int64_t>& out) {
    const std::string k = std::string("\"") + key + "\"";
    size_t p = s.find(k);
    if (p == std::string::npos) return false;
    p = s.find('[', p);
    const size_t e = s.find(']', p);
    if (p == std::string::npos || e == std::string::npos) return false;
    out.clear();
    const char* c = s.c_str() + p + 1;
    const char* end = s.c_str() + e;
    while (c < end) {
        char* next = nullptr;
        const long long v = std::strtoll(c, &next, 10);
        if (next == c) { ++c; continue; }
        out.push_back(v);
        c = next;
    }
    return true;
}

int64_t int_field(const std::string& s, const char* key, int64_t dflt) {
    const std::string k = std::string("\"") + key + "\"";
    size_t p = s.find(k);
    if (p == std::string::npos) return dflt;
    p = s.find(':', p);
    return p == std::string::npos ? dflt : std::strtoll(s.c_str() + p + 1, nullptr, 10);
}

double num_field(const std::string& s, const char* key, double dflt) {
    const std::string k = std::string("\"") + key + "\"";
    size_t p = s.find(k);
    if (p == std::string::npos) return dflt;
    p = s.find(':', p);
    return p == std::string::npos ? dflt : std::strtod(s.c_str() + p + 1, nullptr);
}

bool bool_field(const std::string& s, const char* key, bool dflt) {
    const std::string k = std::string("\"") + key + "\"";
    size_t p = s.find(k);
    if (p == std::string::npos) return dflt;
    p = s.find(':', p);
    return p == std::string::npos ? dflt : s.compare(p + 1, 5, "false") != 0 && s.compare(p + 2, 5, "false") != 0;
}

// the string value of "key": "..." (no escapes: the front end sends printable ASCII without quotes or backslashes); "" when
// absent or null
std::string str_field(const std::string& s, const char* key) {
    const std::string k = std::string("\"") + key + "\"";
    size_t p = s.find(k);
    if (p == std::string::npos) return "";
    p = s.find(':', p);
    if (p == std::string::npos) return "";
    size_t q = p + 1;
    while (q < s.size() && std::isspace((unsigned char) s[q])) ++q;
    if (q >= s.size() || s[q] != '"') return "";
    const size_t e = s.find('"', q + 1);
    return e == std::string::npos ? "" : s.substr(q + 1, e - q - 1);
}

std::mutex g_emit_mutex;   // the KV file writer emits from its own thread

// the swap victim (--policy, the hot "policy" key): lru 1, heat 0, heat_protected 2 (heat with the last windows protected and
// reset per request, reports/measurements/2026-10-28-ds-eviction); a bare number is taken as is. -1: unknown
int policy_of(const std::string& v) {
    if (v == "lru") return 1;
    if (v == "heat") return 0;
    if (v == "heat_protected" || v == "heatprot") return 2;
    if (v == "0" || v == "1" || v == "2") return v[0] - '0';
    return -1;
}

// the heat decay a policy starts from when no decay is given: policy 2 was tuned at 0.98 per window
float policy_decay(int policy, float other) { return policy == 2 ? 0.98f : other; }

void emit(const std::string& line) {
    std::lock_guard<std::mutex> lk(g_emit_mutex);
    std::fwrite(line.data(), 1, line.size(), stdout);
    std::fputc('\n', stdout);
    std::fflush(stdout);
}

// a JSON string value with its escapes decoded (\" \\ \/ \uXXXX as UTF-8): file paths ("" when absent)
std::string json_str_field(const std::string& s, const char* key) {
    const std::string k = std::string("\"") + key + "\"";
    size_t p = s.find(k);
    if (p == std::string::npos) return "";
    p = s.find(':', p + k.size());
    if (p == std::string::npos) return "";
    size_t q = p + 1;
    while (q < s.size() && std::isspace((unsigned char) s[q])) ++q;
    if (q >= s.size() || s[q] != '"') return "";
    std::string out;
    for (size_t i = q + 1; i < s.size(); ++i) {
        const char c = s[i];
        if (c == '"') return out;
        if (c != '\\' || i + 1 >= s.size()) { out += c; continue; }
        const char e = s[++i];
        if (e == 'u' && i + 4 < s.size()) {
            unsigned cp = (unsigned) std::strtoul(s.substr(i + 1, 4).c_str(), nullptr, 16);
            i += 4;
            if (cp >= 0xD800 && cp < 0xDC00 && i + 6 < s.size() && s[i + 1] == '\\' && s[i + 2] == 'u') {   // a surrogate pair
                const unsigned lo = (unsigned) std::strtoul(s.substr(i + 3, 4).c_str(), nullptr, 16);
                cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                i += 6;
            }
            if (cp < 0x80) out += (char) cp;
            else if (cp < 0x800) { out += (char) (0xC0 | (cp >> 6)); out += (char) (0x80 | (cp & 63)); }
            else if (cp < 0x10000) { out += (char) (0xE0 | (cp >> 12)); out += (char) (0x80 | ((cp >> 6) & 63)); out += (char) (0x80 | (cp & 63)); }
            else { out += (char) (0xF0 | (cp >> 18)); out += (char) (0x80 | ((cp >> 12) & 63)); out += (char) (0x80 | ((cp >> 6) & 63)); out += (char) (0x80 | (cp & 63)); }
        } else {
            out += e == 'n' ? '\n' : e == 't' ? '\t' : e;
        }
    }
    return "";
}

// Images of a request (docs/PROTOCOLE.md, "vision"): "vis_spans":[start,n,nx,ny,...] (start = index in the request's ids of the
// image's first token, n = nx * ny tokens) and "vision_file": a file of float32 rows, n_embd per token, the images one after the
// other in the order of the spans. The front end made them with kurhah-vision (the encoder runs on the CPU).
struct VisionReq {
    std::vector<int64_t> spans;
    std::vector<float> emb;
};

bool read_vision(const std::string& line, int64_t n_embd, size_t n_ids, VisionReq& v, std::string& err) {
    if (!int_array(line, "vis_spans", v.spans) || v.spans.empty() || v.spans.size() % 4 != 0) { err = "vis_spans: groups of four integers"; return false; }
    int64_t rows = 0, prev_end = 0;
    for (size_t k = 0; k < v.spans.size(); k += 4) {
        const int64_t s = v.spans[k], n = v.spans[k + 1], nx = v.spans[k + 2], ny = v.spans[k + 3];
        if (n <= 0 || nx <= 0 || ny <= 0 || nx * ny != n) { err = "vis_spans: n must be nx * ny"; return false; }
        if (s < prev_end || s + n >= (int64_t) n_ids) { err = "vis_spans: an image must lie inside the ids, in order, and not hold the last id"; return false; }
        prev_end = s + n;
        rows += n;
    }
    const std::string path = json_str_field(line, "vision_file");
    if (path.empty()) { err = "vision_file missing"; return false; }
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { err = "cannot open vision_file " + path; return false; }
    v.emb.resize((size_t) (rows * n_embd));
    const size_t got = std::fread(v.emb.data(), sizeof(float), v.emb.size(), f);
    std::fclose(f);
    if (got != v.emb.size()) { err = "vision_file holds " + std::to_string(got / (size_t) n_embd) + " rows of " + std::to_string(n_embd) + ", the spans need " + std::to_string(rows); return false; }
    return true;
}

std::string json_esc(const std::string& v) { return args::json_escape(v); }

// A sticky CUDA error (illegal address, launch failure, ECC, ...) leaves the context unusable: a handler that would go on
// serving rethrows instead, the main handler reports it and exits, and the controller restarts the engine. A recoverable
// error (out of memory, a failed host check) is not one.
bool cuda_context_dead() {
    const cudaError_t e = cudaGetLastError();
    return e != cudaSuccess && e != cudaErrorMemoryAllocation && e != cudaErrorNotReady;
}

// the tokens a chunked prefill read, as ONE line: {"event":"prompt_ids","pos":P0,"n":N,"ms":T,"ins":[ids]}. One token event
// per prompt token (130,000 lines, 20 MB of JSON for a 128K prompt) held the front end's reader for seconds after the read,
// and the first generated tokens queued behind them (the stream arrived in one burst at the end).
void emit_prompt_ids(int64_t p0, const int32_t* ids, int64_t n, double ms) {
    std::string line;
    line.reserve((size_t) n * 7 + 96);
    char head[128];
    std::snprintf(head, sizeof head, "{\"event\":\"prompt_ids\",\"pos\":%lld,\"n\":%lld,\"ms\":%.3f,\"ins\":[", (long long) p0,
                  (long long) n, ms);
    line += head;
    char num[16];
    for (int64_t t = 0; t < n; ++t) {
        const int k = std::snprintf(num, sizeof num, t ? ",%d" : "%d", ids[(size_t) t]);
        line.append(num, (size_t) k);
    }
    line += "]}";
    emit(line);
}

// Conversation state files (tools/kv_file.h). Protocol:
//   {"kv_save":"PATH"}  alone: the state now; on a request line: the state after its answer (after the done event)
//   {"kv_load":"PATH"}  alone: the state of the file (event kv_loaded with the file's tokens; a failure leaves position 0);
//                       on a request line with the WHOLE conversation in "ids": when the file's tokens begin the ids, only
//                       the rest is read (else the request runs from a reset, kv_loaded ok:false says why)
// A save copies the state to host memory before the next request is read (a device-to-host copy), then writes the file
// on a thread: {"event":"kv_saved","ok":true,"path":..,"bytes":..,"tokens":..,"capture_ms":..,"write_ms":..}.
class KvSession {
public:
    KvSession(std::string model_path, std::string arch, std::string config) : model_path_(std::move(model_path)) {
        id_.engine = std::string(KURHAH_VERSION) + "+kv1";
        id_.arch = std::move(arch);
        id_.config = std::move(config);
    }
    ~KvSession() { wait(); }
    void wait() { if (th_.joinable()) th_.join(); }
    const KvIdentity& identity() {
        if (id_.model.empty()) id_.model = kv_model_fingerprint(model_path_);
        return id_;
    }
    // capture(ConvState&) fills the parts; conv: the committed tokens (as many as the position)
    template <class Capture> void save(const std::string& path, const std::vector<int32_t>& conv, int64_t pos, Capture capture) {
        const auto fail = [&](const std::string& m) {
            emit("{\"event\":\"kv_saved\",\"ok\":false,\"path\":\"" + json_esc(path) + "\",\"message\":\"" + json_esc(m) + "\"}");
        };
        if (pos <= 0) return fail("nothing to save");
        if ((int64_t) conv.size() != pos) return fail("the token record is out of step with the engine");
        try {
            const KvIdentity& id = identity();
            wait();   // one write at a time
            const auto t0 = std::chrono::steady_clock::now();
            auto s = std::make_shared<ConvState>();
            s->pos = pos;
            s->tokens = conv;
            capture(*s);
            const double cap_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            th_ = std::thread([path, id, s, cap_ms]() {
                const auto t1 = std::chrono::steady_clock::now();
                try {
                    const uint64_t bytes = kv_write(path, id, *s);
                    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
                    char b[256];
                    std::snprintf(b, sizeof b, "\",\"bytes\":%llu,\"tokens\":%lld,\"capture_ms\":%.1f,\"write_ms\":%.1f}",
                                  (unsigned long long) bytes, (long long) s->pos, cap_ms, ms);
                    emit("{\"event\":\"kv_saved\",\"ok\":true,\"path\":\"" + json_esc(path) + b);
                } catch (const std::exception& e) {
                    emit("{\"event\":\"kv_saved\",\"ok\":false,\"path\":\"" + json_esc(path) + "\",\"message\":\"" + json_esc(e.what()) + "\"}");
                }
            });
        } catch (const std::exception& e) {
            fail(e.what());
        }
    }
    // Reads the file and hands it to load(ConvState&) (which writes the engine's state). False with `why` when the file is
    // refused or the load failed (the caller resets the engine: its state is then undefined).
    template <class Load> bool load(const std::string& path, int64_t max_cells, ConvState& s, Load load, std::string& why, double& ms) {
        const auto t0 = std::chrono::steady_clock::now();
        try {
            wait();
            kv_read(path, identity(), max_cells, s);
            load(s);
        } catch (const std::exception& e) {
            why = e.what();
            return false;
        }
        ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return true;
    }
    // {"event":"kv_loaded","ok":true,"path":..,"tokens":N,"bytes":B,"ms":T,"ins":[the N token ids]} (the front end's record of
    // the context: the engine now holds these positions) or {"event":"kv_loaded","ok":false,"path":..,"message":..}
    static void loaded_event(const std::string& path, bool ok, const ConvState& s, double ms, const std::string& why) {
        if (!ok) {
            emit("{\"event\":\"kv_loaded\",\"ok\":false,\"path\":\"" + json_esc(path) + "\",\"message\":\"" + json_esc(why) + "\"}");
            return;
        }
        char b[160];
        std::snprintf(b, sizeof b, "\",\"tokens\":%lld,\"bytes\":%llu,\"ms\":%.1f,\"ins\":[", (long long) s.pos, (unsigned long long) s.bytes(), ms);
        std::string line = "{\"event\":\"kv_loaded\",\"ok\":true,\"path\":\"" + json_esc(path) + b;
        line.reserve(line.size() + s.tokens.size() * 7 + 4);
        for (size_t t = 0; t < s.tokens.size(); ++t) line += (t ? "," : "") + std::to_string(s.tokens[t]);
        emit(line + "]}");
    }

private:
    std::string model_path_;
    KvIdentity id_;
    std::thread th_;
};

}  // namespace

// what the request loop reads of the geometry: layers = the arena layers the routing ids and blob sizes are indexed by
struct ServeGeom { int64_t n_layers, n_expert, k, hc, n_embd, n_vocab; };

inline ServeGeom serve_geom(const DsModel& m) {
    const DsDesc& d = m.desc();
    return {d.n_layers, d.n_expert, d.k, d.hc_count, d.n_embd, d.n_vocab};
}

DsWindowOptions ds_window_options(const WindowOptions& o) {
    DsWindowOptions g;
    g.max_cells = o.max_cells;
    g.stage_rows = o.stage_rows;
    g.trace_ids = o.trace_ids;
    g.trace_routing = o.trace_routing;
    g.trace_topn = o.trace_topn;
    g.profile = o.profile;
    g.cache_quota = o.cache_quota;
    g.vram_reserve_mib = o.vram_reserve_mib;
    g.cache_max_slots = o.cache_max_slots;
    g.adapt_swaps = o.adapt_swaps;
    g.spare_per_layer = o.spare_per_layer;
    g.publish_on_device = o.publish_on_device;
    g.land_per_layer = o.land_per_layer;
    g.cpu_share256 = o.cpu_share256;
    g.cpu_workers = o.cpu_workers;
    g.cpu_count_rule = o.cpu_count_rule;
    g.cpu_table = o.cpu_table;
    g.prefetch = o.prefetch;
    g.predict = o.predict;
    g.predict_stats = o.predict_stats;
    g.land_misses = o.land_misses;
    g.adapt_policy = o.adapt_policy;
    g.adapt_decay = o.adapt_decay;
    g.tail_skip = o.tail_skip;
    g.miss_skip_tau = o.miss_skip_tau;
    g.miss_skip_table = o.miss_skip_table;
    g.miss_skip_exact_first = o.miss_skip_exact_first;
    g.miss_skip_renorm = o.miss_skip_renorm;
    g.miss_skip_cap = o.miss_skip_cap;
    g.miss_skip_min_layer = o.miss_skip_min_layer;
    g.miss_skip_land = o.miss_skip_land;
    g.miss_skip_keep = o.miss_skip_keep;
    g.subst_table = o.subst_table;
    g.subst_forbid = o.subst_forbid;
    g.subst_w = o.subst_w;
    g.subst_renorm = o.subst_renorm;
    g.router_steer_alpha = o.router_steer_alpha;
    g.router_steer_pin = o.router_steer_pin;
    g.router_steer_ent_lo = o.router_steer_ent_lo;
    g.router_steer_ent_hi = o.router_steer_ent_hi;
    g.router_steer_min_layer = o.router_steer_min_layer;
    return g;
}

// The routing trace's file (routing_trace.h). The flag --trace-routing PATH, else the environment KURHAH_TRACE_ROUTING, names a
// FILE (appended to) or a DIRECTORY (an existing one, or a path ending in '/'): a directory gets one new file per engine run,
// routing-<epoch seconds>.chartrt. Empty: the trace is off (the default; then nothing is allocated or launched).
std::string resolve_trace_path(std::string p) {
    if (p.empty()) if (const char* e = std::getenv("KURHAH_TRACE_ROUTING")) p = e;
    if (p.empty()) return p;
    std::error_code ec;
    if (p.back() == '/' || std::filesystem::is_directory(p, ec)) {
        std::filesystem::create_directories(p, ec);
        const long long t = (long long) std::time(nullptr);
        std::filesystem::path f;
        for (int n = 0; n < 1000; ++n) {   // one new file per engine run: the epoch second, then -1, -2 ... when it exists
            f = std::filesystem::path(p) / ("routing-" + std::to_string(t) + (n ? "-" + std::to_string(n) : std::string()) + ".chartrt");
            if (!std::filesystem::exists(f, ec)) break;
        }
        p = f.string();
    }
    return p;
}

template <bool DS>
int serve_main(int argc, char** argv) {
    using ModelT = std::conditional_t<DS, DsModel, Model>;
    using WindowT = std::conditional_t<DS, DsWindow, Window>;
    WindowOptions o;
    o.trace_ids = true;
    if constexpr (DS) {   // DeepSeek-V4.1 defaults (the flags below override them)
        o.max_cells = 65536;
        o.adapt_swaps = 32;
        o.spare_per_layer = 2;   // D-DS6
        o.land_per_layer = 2;
        o.stage_rows = 4;        // wave 3 (2026-10-20): 8 -> 4 and the reserve 450 -> 300 MiB gave ~50 slots to the cache (-1.9 % ms/window measured;
                                 // the prompt's windows of <= 256 tokens are 4 rows: +2.8 % prompt time on the 12 chat prompts); the reserve
                                 // is now derived from what the window allocates after the fill (vram_budget.h), --reserve-mib fixes it
        o.prefetch = 1;          // wave 3: one abortable guess per layer (router of l+1 on l's FFN input)
        o.cpu_count_rule = 0;    // exact runs: the CPU lane takes cold experts only unless --cpu-share/--cpu-count say otherwise
    }
    MtpOptions mo;
    if (const char* v = std::getenv("KURHAH_MTP_WINDOW")) mo.window = std::atoll(v);   // diagnostic: 0 = every cell
    std::string mtp_dir, profile_save, trace_path;
    int trace_topn = 0;
    int lookup = 0;   // suffix drafts after the drafter's (0: off)
    int lookup_guard = 0;   // --lookup-guard N: guarded n-gram drafts of up to N tokens replacing the MTP chain (src/lookup_draft.h; qwen4exp; 0: off)
    bool precapture_graphs = false;   // --precapture-graphs 1: the window graphs of the sizes 2..stage_rows recorded at load, not at their first window (qwen4exp; src/graph_precapture.h; off by default)
    int lookup_min = std::getenv("KURHAH_LOOKUP_MIN") ? std::atoi(std::getenv("KURHAH_LOOKUP_MIN")) : 1;   // shortest match that drafts (n-gram tokens)
    int lookup_n = std::getenv("KURHAH_LOOKUP_N") ? std::atoi(std::getenv("KURHAH_LOOKUP_N")) : 4;        // longest match tried first
    // DeepSeek DSpark (--ds-dspark GGUF, default off): drafts verified in the exact window, verify budget by ds_dspark_budget
    std::string dspark_path;
    std::string tarkh_experts_path;
    int sam_draft = 0, sam_min_match = 3;
    bool sam_edit = true, ds_dspark_hazard = true;
    std::vector<std::string> ds_engram_files;   // --engram-file PATH (repeatable, deepseek41): Maya-XS's Engram sibling files; default: found beside the first shard
    DsDrafterOptions dso;
    // the verify cost curve MEASURED on the real model (2026-10-20, UD-IQ1_M, drafter loaded, 6 chat prompts, run r4 of
    // reports/measurements/2026-10-20-ds41-dspark): mean window ms 35.3 / 53.7 / 72.9 / 107.9 / 130.1 / 161.6 at T = 1..6, as
    // T(B) = 35.3 ms x u(B) (t_fixed 0); --ds-dspark-cost overrides. The default of ds_dspark_budget.h (7 + 0.43 x 60 x u) underestimates
    // the rows beyond 2 (u(4) 2.6 vs 3.06 measured).
    DsparkCost dcost = [] { DsparkCost c; c.t_fixed_ms = 0; c.t_miss_ms = 35.3 / 60; c.misses = 60; c.union_mult = {1.0, 1.52, 2.07, 3.06, 3.69, 4.58, 5.5, 6.4}; return c; }();
    int dspark_max = 5;          // drafts verified at most (also capped by --stage-rows - 1)
    bool ple_ram = true;         // the PLE table copied into RAM at start (no disk read per prompt or decoded token)
    bool vision = false;         // --vision 1 (qwen4exp): images in the prompt, see src/vision.h
    int64_t prefill_min = 256;   // prompts of at least this many tokens go through the chunked prefill (0: never)
    int64_t ds_prefill_compact = 0;   // --ds-prefill-compact N: DeepInfer's compact truncation, N kept rows (NOT exact; 0: off, ds_prefill.h)
    bool ds_prefill_fast = false;     // --ds-prefill-fast 1: the fast prompt path (NOT exact, ds_prefill.h DsPrefillOptions::fast)
    int ds_split_gpu = 0;             // --ds-split-gpu L: 2-GPU layer-split (GPU0: L0..L-1, GPU1: L..NL-1 + head; 0: single GPU)
    bool decay_given = false;   // --decay: otherwise the policy's own (policy_decay)
    PrefillOptions po;
    CvecOptions cv;   // a control vector on the residual stream (src/cvec.h; Qwen only, main() refuses it elsewhere)
    TierOptions to;   // the RAM budget and the disk tier (docs/PLAN-TIER-DISQUE.fr.md); the KURHAH_* environment gives the defaults
    to.read_env();
    if constexpr (DS) {   // 128 GiB of experts do not fit the RAM whole: the budget is automatic (MemAvailable minus the margin) unless a flag says otherwise
        if (!to.budget_set) { to.budget_set = true; to.budget_auto = true; }
        // lead decision 2026-10-20: 8 GiB margin (pinned-allocated arena, ring first); below it the gpu_run scope cap binds anyway and the
        // post-arena allocations stall in compaction (reports/measurements/2026-10-20-ds41-speed)
        if (!std::getenv("KURHAH_RAM_HEADROOM_GIB")) to.headroom_gib = 8;
    }
    try {
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        if (a.rfind("--", 0) != 0) throw args::Error("unexpected argument '" + a + "'");
        if (!args::is_bare(a) && i + 1 >= argc) throw args::Error(a + " needs a value");
        if (args::is_bare(a)) continue;   // --ds-dspark: read below
        if (a == "--max-cells") o.max_cells = args::as_ll(a, argv[++i]);
        else if (a == "--profile") { o.profile = argv[++i]; if (const std::string w = args::profile_quant_warning(argv[1], o.profile); !w.empty()) std::fprintf(stderr, "%s\n", w.c_str()); }
        else if (a == "--reserve-mib") o.vram_reserve_mib = args::as_ll(a, argv[++i]);
        else if (a == "--kv-init-cells") o.kv_init_cells = args::as_ll(a, argv[++i]);
        else if (a == "--swaps") o.adapt_swaps = args::as_int(a, argv[++i]);
        else if (a == "--spares") o.spare_per_layer = args::as_int(a, argv[++i]);
        else if (a == "--land") o.land_per_layer = args::as_int(a, argv[++i]);
        else if (a == "--predict") o.predict = args::as_int(a, argv[++i]) != 0;
        else if (a == "--predict-stats") o.predict_stats = args::as_int(a, argv[++i]) != 0;
        else if (a == "--prefetch") o.prefetch = args::as_int(a, argv[++i]);
        else if (a == "--cpu-share") o.cpu_share256 = (int) (args::as_f(a, argv[++i]) * 256 / 100 + 0.5);
        else if (a == "--cpu-workers") o.cpu_workers = args::as_int(a, argv[++i]);
        else if (a == "--cpu-count") o.cpu_count_rule = args::as_int(a, argv[++i]);
        else if (a == "--overlap") o.overlap_fetch = args::as_int(a, argv[++i]) != 0;
        else if (a == "--cpu-split") o.cpu_split_count = std::string(argv[++i]) == "count";
        else if (a == "--publish") o.publish_on_device = args::as_int(a, argv[++i]) != 0;
        else if (a == "--profile-save") profile_save = argv[++i];
        else if (a == "--trace-routing") trace_path = argv[++i];   // deepseek41: the routing trace (routing_trace.h), off by default
        else if (a == "--trace-topn") trace_topn = args::as_int(a, argv[++i]);   // with --trace-routing: the router's top-N record (format v2)
        else if (a == "--decay") { o.adapt_decay = (float) args::as_f(a, argv[++i]); decay_given = true; }
        else if (a == "--mtp") mtp_dir = argv[++i];
        else if (a == "--spec") mo.max_drafts = args::as_int(a, argv[++i]);
        else if (a == "--lookup") lookup = args::as_int(a, argv[++i]);
        else if (a == "--lookup-guard") lookup_guard = std::clamp(args::as_int(a, argv[++i]), 0, 7);
        else if (a == "--precapture-graphs") precapture_graphs = args::as_int(a, argv[++i]) != 0;
        else if (a == "--min-p") mo.min_p = (float) args::as_f(a, argv[++i]);
        else if (a == "--min-cum") mo.min_cum = (float) args::as_f(a, argv[++i]);
        else if (a == "--eager-drafts") mo.eager_drafts = args::as_int(a, argv[++i]);
        else if (a == "--mtp-window") mo.window = args::as_ll(a, argv[++i]);   // the draft steps attend to the last N cells (0: all)
        else if (a == "--tail-skip") o.tail_skip = args::as_int(a, argv[++i]);
        else if (a == "--miss-skip-tau") o.miss_skip_tau = (float) args::as_f(a, argv[++i]);   // deepseek41, NOT exact: see DsWindowOptions
        else if (a == "--miss-skip-table") o.miss_skip_table = argv[++i];
        else if (a == "--miss-skip-exact-first") o.miss_skip_exact_first = args::as_int(a, argv[++i]);
        else if (a == "--miss-skip-renorm") o.miss_skip_renorm = args::as_int(a, argv[++i]) != 0;
        else if (a == "--miss-skip-cap") o.miss_skip_cap = (float) args::as_f(a, argv[++i]);
        else if (a == "--miss-skip-min-layer") o.miss_skip_min_layer = args::as_int(a, argv[++i]);
        else if (a == "--miss-skip-land") o.miss_skip_land = args::as_int(a, argv[++i]);
        else if (a == "--miss-skip-keep") o.miss_skip_keep = argv[++i];
        else if (a == "--subst-table") o.subst_table = argv[++i];
        else if (a == "--subst-forbid") o.subst_forbid = argv[++i];
        else if (a == "--subst-w") o.subst_w = (float) args::as_f(a, argv[++i]);
        else if (a == "--subst-renorm") o.subst_renorm = args::as_int(a, argv[++i]) != 0;
        else if (a == "--tarkh-experts") tarkh_experts_path = argv[++i];
        else if (a == "--router-steer-alpha") o.router_steer_alpha = (float) args::as_f(a, argv[++i]);
        else if (a == "--router-steer-pin") o.router_steer_pin = args::as_int(a, argv[++i]);
        else if (a == "--router-steer-ent-lo") o.router_steer_ent_lo = (float) args::as_f(a, argv[++i]);
        else if (a == "--router-steer-ent-hi") o.router_steer_ent_hi = (float) args::as_f(a, argv[++i]);
        else if (a == "--router-steer-min-layer") o.router_steer_min_layer = args::as_int(a, argv[++i]);
        else if (a == "--sam-draft") sam_draft = std::clamp(args::as_int(a, argv[++i]), 0, 7);
        else if (a == "--sam-min-match") sam_min_match = std::max(1, args::as_int(a, argv[++i]));
        else if (a == "--sam-edit") sam_edit = args::as_int(a, argv[++i]) != 0;
        else if (a == "--ds-dspark-hazard") ds_dspark_hazard = args::as_int(a, argv[++i]) != 0;
        else if (a == "--stage-rows") o.stage_rows = args::as_int(a, argv[++i]);
        else if (a == "--arch") ++i;   // read by main
        else if (a == "--land-misses") o.land_misses = args::as_int(a, argv[++i]);
        else if (a == "--cpu-table") o.cpu_table = argv[++i];
        else if (a == "--prefill-min") prefill_min = args::as_ll(a, argv[++i]);
        else if (a == "--vision") vision = args::as_int(a, argv[++i]) != 0;
        else if (a == "--ds-prefill-compact") ds_prefill_compact = args::as_ll(a, argv[++i]);
        else if (a == "--ds-prefill-fast" || (DS && a == "--fast-prefill")) ds_prefill_fast = args::as_int(a, argv[++i]) != 0;   // the profiles' fast_prefill key
        else if (a == "--ds-split-gpu") ds_split_gpu = args::as_int(a, argv[++i]);
        else if (a == "--ple-ram") ple_ram = args::as_int(a, argv[++i]) != 0;
        else if (a == "--prefill-chunk") po.chunk = args::as_ll(a, argv[++i]);
        else if (a == "--prefill-ring") po.ring = args::as_int(a, argv[++i]);
        else if (a == "--cache-quota") o.cache_quota = argv[++i];
        else if (a == "--cache-slots") o.cache_max_slots = args::as_ll(a, argv[++i]);   // a fixed cache size: runs compared bit for bit must not depend on the VRAM left
        else if (a == "--policy") {
            o.adapt_policy = policy_of(argv[++i]);
            if (o.adapt_policy < 0) { emit("{\"event\":\"error\",\"message\":\"--policy: lru, heat or heat_protected\"}"); return 2; }
        }
        else if (a == "--ram-budget-gib") { const std::string v = argv[++i]; to.budget_set = true; to.budget_auto = v == "auto"; to.budget_gib = to.budget_auto ? 0 : args::as_f(a, v.c_str()); }
        else if (a == "--ram-floor-mib") to.floor_mib = args::as_ll(a, argv[++i]);
        else if (a == "--ram-headroom-gib") to.headroom_gib = args::as_f(a, argv[++i]);
        else if (a == "--arena-drop-cache") to.drop_cache = args::as_int(a, argv[++i]) != 0;   // fadvise(DONTNEED) on the GGUF shards after the arena copy (default off)
        else if (a == "--disk-ring") to.ring_slots = args::as_int(a, argv[++i]);
        else if (a == "--disk-depth") to.depth = args::as_int(a, argv[++i]);
        else if (a == "--disk-reserve") to.reserve = args::as_int(a, argv[++i]);
        else if (a == "--disk-uring") to.io_uring = args::as_int(a, argv[++i]) != 0;
        else if (a == "--disk-swapin") to.swapin = args::as_int(a, argv[++i]) != 0;
        else if (a == "--disk-promote") to.promote = args::as_int(a, argv[++i]) != 0;
        else if (a == "--disk-excl") to.excl = args::as_int(a, argv[++i]) != 0;
        else if (a == "--disk-gpu") to.gpu_cold = args::as_int(a, argv[++i]) != 0;
        else if (a == "--disk-spec") to.spec_min = args::as_f(a, argv[++i]);
        else if (a == "--disk-spec-cap") to.spec_cap = args::as_int(a, argv[++i]);
        else if (a == "--ds-dspark-gguf") dspark_path = argv[++i];
        else if (a == "--engram-file") ds_engram_files.push_back(argv[++i]);
        else if (a == "--ds-dspark-slots") dso.vram_slots = args::as_int(a, argv[++i]);
        else if (a == "--ds-dspark-max") dspark_max = args::as_int(a, argv[++i]);
        else if (a == "--ds-dspark-block") dso.block_rows = args::as_int(a, argv[++i]);
        else if (a == "--ds-dspark-resident") dso.resident_only = args::as_int(a, argv[++i]);
        else if (a == "--ds-dspark-land") dso.land = args::as_int(a, argv[++i]);
        else if (a == "--ds-dspark-cost") { if (!parse_dspark_cost(argv[++i], &dcost)) { std::fprintf(stderr, "bad --ds-dspark-cost\n"); return 2; } }
        else if (a == "--arena-load") { const std::string v = argv[++i]; to.load_mode = v == "buffered" ? 1 : v == "mmap" ? 2 : 0; }
        else if (a == "--control-vector") cv.files.push_back({argv[++i], 1.0f});
        else if (a == "--control-vector-scaled") {
            // FILE:SCALE, comma-separated; the LAST colon splits, so a Windows path (C:\...) keeps its drive
            const std::string list = argv[++i];
            for (size_t b = 0; b <= list.size();) {
                const size_t e = std::min(list.find(',', b), list.size());
                const std::string item = list.substr(b, e - b);
                b = e + 1;
                const size_t colon = item.rfind(':');
                char* end = nullptr;
                const float sc = colon == std::string::npos ? 0.0f : std::strtof(item.c_str() + colon + 1, &end);
                if (colon == std::string::npos || colon == 0 || end == item.c_str() + colon + 1 || *end != '\0') {
                    emit("{\"event\":\"error\",\"message\":\"--control-vector-scaled: expected FILE:SCALE[,...]\"}");
                    return 2;
                }
                cv.files.push_back({item.substr(0, colon), sc});
            }
        }
        else if (a == "--control-vector-layer-range") {
            if (i + 2 >= argc) { emit("{\"event\":\"error\",\"message\":\"--control-vector-layer-range takes two layers\"}"); return 2; }
            cv.first = args::as_int(a, argv[++i]);
            cv.last = args::as_int(a, argv[++i]);
        }
        else if (a == "--cvec-mode") {
            const std::string v = argv[++i];
            if (v != "add" && v != "project") { emit("{\"event\":\"error\",\"message\":\"--cvec-mode: add or project\"}"); return 2; }
            cv.mode = v == "project" ? 0 : 1;
        }
        else if (a == "--cvec-dir") {
            const std::string v = argv[++i];
            if (v == "per-layer") cv.single = -1;
            else if (v.rfind("single:", 0) == 0 && v.size() > 7) cv.single = std::atoi(v.c_str() + 7);
            else { emit("{\"event\":\"error\",\"message\":\"--cvec-dir: per-layer or single:L\"}"); return 2; }
        }
        else if (args::is_product_option(a)) ++i;   // a product option this engine does not use: skipped with its value
        else throw args::Error("unknown option " + a);
    }
    } catch (const args::Error& e) {
        emit(std::string("{\"event\":\"error\",\"message\":\"") + args::json_escape(e.what()) + "\"}");
        return 2;
    }
    // NON-EXACT modes (the miss skip) keep the cold experts of the cache a long prompt lends (ExpertCache::lend_cache, KURHAH_KEEP_COLD_MIB):
    // 2x faster decode after an 8k prompt on a file with a cold set; off in Exact (two runs of one Exact prompt diverged with it on)
    if (o.miss_skip_tau > 0 || o.miss_skip_cap > 0) setenv("KURHAH_KEEP_COLD_MIB", "6144", 0);
    const float decay_other = o.adapt_decay;   // the decay of policies 0 and 1 (a hot switch away from policy 2 goes back to it)
    if (!decay_given) o.adapt_decay = policy_decay(o.adapt_policy, o.adapt_decay);
    // --ds-dspark (a bare flag, the DeepInfer mode's): the drafter GGUF is --ds-dspark-gguf, else the first dspark-*.gguf in the
    // model's directory or its parent
    bool dspark_on = !dspark_path.empty();
    for (int i = 2; i < argc; ++i) dspark_on |= std::string(argv[i]) == "--ds-dspark";
    if (dspark_on && dspark_path.empty()) {
        namespace fs = std::filesystem;
        const fs::path dir = fs::path(argv[1]).parent_path();
        for (const fs::path& d : {dir, dir.parent_path()}) {
            std::error_code ec;
            for (const auto& e : fs::directory_iterator(d.empty() ? fs::path(".") : d, ec)) {
                const std::string n = e.path().filename().string();
                if (n.rfind("dspark-", 0) == 0 && n.size() > 5 && n.substr(n.size() - 5) == ".gguf") { dspark_path = e.path().string(); break; }
            }
            if (!dspark_path.empty()) break;
        }
        if (dspark_path.empty()) { emit("{\"event\":\"error\",\"message\":\"--ds-dspark: no dspark-*.gguf beside the model (give --ds-dspark-gguf)\"}"); return 2; }
    }
    try {
        const auto t0 = Clock::now();
        std::unique_ptr<ModelT> mp;
        if constexpr (DS) {
            if (!mtp_dir.empty() || o.tail_skip != 0 || o.cpu_split_count)   // --lookup (suffix drafts) is allowed: the verify-path exactness check
                throw std::runtime_error("--mtp, --tail-skip and --cpu-split count are not available for deepseek41 in this wave");
            DsOptions dop;   // the loader's sizing: the context the caches are backed for, the rows the miss staging holds, the free slots per layer (D-DS6)
            dop.max_cells = o.max_cells;
            dop.window_rows = o.stage_rows;
            dop.vram_reserve_mib = o.vram_reserve_mib;
            dop.fast_prompt = ds_prefill_fast || (std::getenv("KURHAH_DS_PREFILL_FAST") && std::atoi(std::getenv("KURHAH_DS_PREFILL_FAST")) != 0);
            dop.free_slots_per_layer = o.spare_per_layer + o.land_per_layer;
            dop.profile = o.profile;
            dop.cache_quota = o.cache_quota;
            dop.engram_files = ds_engram_files;
            dop.tarkh_experts = tarkh_experts_path;
            dop.split_layer = ds_split_gpu;
            dop.ram_headroom_gib = to.headroom_gib;
            if (to.budget_set && !to.budget_auto) dop.ram_budget_gib = to.budget_gib;
            void* hold = nullptr;   // the drafter's VRAM, held while the target plans its own (on head_dev: GPU 1 when split)
            if (!dspark_path.empty()) {
                ScopedDevice sd_ds(ds_split_gpu > 0 ? 1 : 0);
                const uint64_t est = DsDrafter::device_estimate(dspark_path, dso);
                if (cudaMalloc(&hold, est) != cudaSuccess) throw std::runtime_error("dspark: cannot reserve the drafter's VRAM");
            }
            mp = std::make_unique<DsModel>(argv[1], dop);
            if (hold) { ScopedDevice sd_ds(ds_split_gpu > 0 ? 1 : 0); cudaFree(hold); }
        } else {
            mp = std::make_unique<Model>(argv[1]);
        }
        ModelT& m = *mp;
        std::unique_ptr<DsDrafter> dspark;
        if constexpr (DS) if (!dspark_path.empty()) {
            ScopedDevice sd_ds(ds_split_gpu > 0 ? 1 : 0);
            dspark = std::make_unique<DsDrafter>(dspark_path, m, dso);   // before the arena: the RAM budget sees its pinned experts
        }
        const auto t1 = Clock::now();
        to.profile = o.profile;
        to.cache_quota = o.cache_quota;
        m.set_tier(to);
        m.load_experts(12);
        if constexpr (!DS) { if (ple_ram) m.load_ple(12); }
        const auto t2 = Clock::now();
        // the drafter first: the window's expert cache takes the VRAM that is left
        std::unique_ptr<Mtp> mtp;
        if constexpr (!DS) if (!mtp_dir.empty()) {
            mo.max_cells = o.max_cells;
            {   // the drafter's K/V backed on demand from the window's granules (KURHAH_LAZY_MTP=0: whole up front)
                const char* lm = std::getenv("KURHAH_LAZY_MTP");
                mo.lazy_kv = !o.profile.empty() && o.kv_init_cells > 0 && o.kv_init_cells < o.max_cells && !(lm && std::atoi(lm) == 0);
            }
            mtp = std::make_unique<Mtp>(m, mtp_dir, mo);
        }
        // the miss staging holds the longest window this server runs: 1 + drafter drafts + suffix drafts
        if (!mtp) lookup_guard = 0;   // the guard needs the MTP drafter (its first draft agrees, its state follows the conversation)
        LookupDrafter lookup_drafter(LookupDraftOptions::from_env(DS ? 0 : lookup_guard));
        tarkh::TarkhSamDrafter::Options sam_opt;
        sam_opt.max_draft = DS ? sam_draft : 0;
        sam_opt.min_match = sam_min_match;
        sam_opt.edit_aware = sam_edit;
        tarkh::TarkhSamDrafter sam_drafter(sam_opt);
        tarkh::TarkhHazardBudget::Options hz_opt;
        hz_opt.enabled = ds_dspark_hazard;
        tarkh::TarkhHazardBudget hazard_budget(dcost, hz_opt);
        const int base_rows = std::min(8, 1 + (mtp ? mo.max_drafts : 0) + lookup);   // the rows without --lookup-guard
        const char* stage_full = std::getenv("KURHAH_STAGE_FULL");
        const int prompt_rows = DS || (stage_full && std::atoi(stage_full) != 0) ? 8 : base_rows;   // the prompt is read in windows of these many tokens whatever --lookup-guard says: the bits of the prompt's cells must not depend on the guard
        const int max_rows = std::max(base_rows, std::min(8, 1 + lookup_guard));
        if constexpr (!DS) { if (const char* sf = std::getenv("KURHAH_STAGE_FULL"); !(sf && std::atoi(sf) != 0)) o.stage_rows = max_rows; }
        (void) max_rows;   // deepseek41: no drafter; the prompt runs in windows of --stage-rows (default 8), the generation in windows of 1
        if constexpr (!DS) if (cv.any()) {   // before the window and the prompt path: their graphs depend on the covered layers
            std::string summary, cerr;
            if (!cvec_load(cv, m.g().n_layers, m.g().n_embd, m.g().hc, summary, cerr)) throw std::runtime_error("control vector: " + cerr);
        }
        trace_path = resolve_trace_path(trace_path);
        if constexpr (!DS) if (trace_topn > 0) {   // the router's top-N record is a deepseek41 extra
            std::fprintf(stderr, "kurhah trace: --trace-topn is for deepseek41; ignored by this engine\n");
            trace_topn = 0;
        }
        if constexpr (!DS) o.precapture_graphs = precapture_graphs;
        else if (precapture_graphs) std::fprintf(stderr, "kurhah: --precapture-graphs 1 ignored (deepseek41 records the graph of a window size at its first window)\n");
        o.trace_routing = !trace_path.empty();
        if (trace_topn < 0 || trace_topn > 16) { std::fprintf(stderr, "kurhah trace: --trace-topn must be 0..16\n"); return 2; }
        if (trace_topn > 0 && !o.trace_routing) { std::fprintf(stderr, "kurhah trace: --trace-topn needs --trace-routing\n"); return 2; }
        o.trace_topn = trace_topn;
        VisionState vis;
        if constexpr (!DS) if (vision) vis.enable_strata(std::min<int64_t>(o.max_cells, 1 << 19), m.g().n_embd);   // before the window records its graphs
        std::unique_ptr<WindowT> wp;
        if constexpr (!DS) o.peer_graphs = mtp ? Mtp::graphs_planned(mo.max_drafts) : 0;   // the drafter's graphs come after the fill
        if constexpr (DS) {
            DsWindowOptions dwo = ds_window_options(o);
            dwo.fast_prompt = ds_prefill_fast || (std::getenv("KURHAH_DS_PREFILL_FAST") && std::atoi(std::getenv("KURHAH_DS_PREFILL_FAST")) != 0);
            wp = std::make_unique<DsWindow>(m, dwo);
        }
        else wp = std::make_unique<Window>(m, o);
        WindowT& w = *wp;
        if constexpr (!DS) if (vision) {
            w.vis_ = &vis;
            const Gguf gg(argv[1], true);
            const std::string key = gg.arch() + ".ple.image_token_id";
            w.vis_ple_id_ = (int32_t) (gg.has(key) ? gg.get_i(key) : gg.get_i(gg.arch() + ".ple.eos_token_id"));   // llama.cpp: image id, else the PLE's EOS
        }
        if constexpr (!DS) if constexpr (!DS) if (mtp) mtp->set_room([&w] { w.cache().graph_room("a drafter graph"); });
        if constexpr (!DS) o.max_cells = w.max_cells();   // capped at load when this card cannot back the context asked for
        // --trace-routing FILE|DIR (deepseek41, qwen4exp): one record per token the engine processes, appended to FILE (routing_trace.h)
        std::unique_ptr<RoutingTrace> trace;
        const ServeGeom tg = serve_geom(m);
        if (!trace_path.empty()) {
            RoutingTrace::Meta tm;
            std::unique_ptr<Gguf> gown;
            const Gguf* gfp;
            if constexpr (DS) gfp = &m.gguf();
            else { gown = std::make_unique<Gguf>(argv[1], true); gfp = gown.get(); }
            const Gguf& gf = *gfp;
            const std::string shard = gf.shard_path(0);
            tm.model_id = gf.has("general.name") ? gf.get_s("general.name") : shard.substr(shard.find_last_of('/') + 1);
            tm.n_layers = (int) tg.n_layers;
            tm.n_experts = (int) tg.n_expert;
            tm.top_k = (int) tg.k;
            tm.topn = trace_topn;   // format 2 with the router's top-N record when --trace-topn N
            std::vector<std::pair<uint32_t, uint32_t>> seen;   // the distinct (gate, down) expert types, in layer order
            for (int64_t l = 0; l < tg.n_layers; ++l) {
                const ExpertLayer& X = m.experts().layer(l);
                tm.blob_bytes.push_back(X.blob_bytes);
                const std::pair<uint32_t, uint32_t> ty{X.gate_type, X.down_type};
                if (std::find(seen.begin(), seen.end(), ty) == seen.end()) {
                    seen.push_back(ty);
                    tm.quant += (tm.quant.empty() ? "" : ",") + std::string(gtype_name(X.gate_type)) + "/" + gtype_name(X.down_type);
                }
            }
            trace = std::make_unique<RoutingTrace>(trace_path, tm);
            std::fprintf(stderr, "kurhah trace: routing trace %s (%s, %s, %d layers, %d experts, top %d)\n", trace_path.c_str(),
                         tm.model_id.c_str(), tm.quant.c_str(), tm.n_layers, tm.n_experts, tm.top_k);
        }
        // the routing trace of the committed rows [0, keep) of the last window: their input tokens and their layers' entries
        std::vector<int32_t> tr_ids;
        std::vector<uint8_t> tr_cls;
        std::vector<float> tr_w, tr_n;
        std::vector<int32_t> tr_ti;   // the top-N record of the rows (format 2), layer-major like tr_ids
        std::vector<float> tr_ts, tr_tp;
        auto trace_rows = [&](RoutingTrace::Phase phase, uint32_t wid, int64_t pos0, const int32_t* in, int keep) {
            if (trace) {
                const size_t L = (size_t) tg.n_layers, K = (size_t) tg.k, MT = (size_t) WindowT::kMaxWindow;
                const int32_t* ti = w.traced_ids();
                const uint8_t* tc = w.traced_classes();
                const float *tw = w.traced_weights(), *tn = w.traced_norms();
                tr_ids.resize(L * K); tr_cls.resize(L * K); tr_w.resize(L * K); tr_n.resize(L * K);
                const size_t N = (size_t) trace_topn;
                if (N) { tr_ti.resize(L * N); tr_ts.resize(L * N); tr_tp.resize(L * N); }
                for (int t = 0; t < keep; ++t) {
                    for (size_t l = 0; l < L; ++l)
                        for (size_t k = 0; k < K; ++k) {   // the window's layout: [l * 8 * K + t * K + k]
                            const size_t s = l * MT * K + (size_t) t * K + k, d = l * K + k;
                            tr_ids[d] = ti[s]; tr_cls[d] = tc[s]; tr_w[d] = tw[s]; tr_n[d] = tn[s];
                        }
                    if (N) {   // the top-N record: [(l * 8 + t) * N + r] (deepseek41 only: trace_topn is 0 elsewhere)
                        if constexpr (DS) {
                            for (size_t l = 0; l < L; ++l)
                                for (size_t r = 0; r < N; ++r) {
                                    const size_t s = (l * MT + (size_t) t) * N + r, d = l * N + r;
                                    tr_ti[d] = w.traced_topn_ids()[s]; tr_ts[d] = w.traced_topn_sel()[s]; tr_tp[d] = w.traced_topn_prob()[s];
                                }
                            trace->add_token(phase, wid, (uint32_t) (pos0 + t), in[t], tr_ids.data(), tr_cls.data(), tr_w.data(), tr_n.data(),
                                             tr_ti.data(), tr_ts.data(), tr_tp.data());
                        }
                    } else {
                        trace->add_token(phase, wid, (uint32_t) (pos0 + t), in[t], tr_ids.data(), tr_cls.data(), tr_w.data(), tr_n.data());
                    }
                }
            }
        };
        if constexpr (DS) if (dspark) w.enable_features(dspark->target_layers());
        if constexpr (!DS) { if constexpr (!DS) if (mtp && mo.lazy_kv) w.set_peer_backing([&](int64_t c) { return mtp->ensure_cells(c, [&](size_t n) { return w.take_granules(n); }); }); }
        std::unique_ptr<Prefill> prefill;
        std::unique_ptr<DsPrefill> dprefill;
        const auto t3 = Clock::now();
        cudaDeviceProp prop{};
        int dev = 0;
        cudaGetDevice(&dev);
        cudaGetDeviceProperties(&prop, dev);
        size_t free_b = 0, total_b = 0;
        { ScopedDevice sd0(0); cudaMemGetInfo(&free_b, &total_b); }
        uint64_t dense_bytes_total = m.device_bytes();
        if constexpr (DS) if (w.is_split()) {
            size_t f1 = 0, t1 = 0;
            { ScopedDevice sd1(1); cudaMemGetInfo(&f1, &t1); }
            free_b += f1; total_b += t1;
            dense_bytes_total += m.device_bytes_gpu(1);
        }
        const ServeGeom g = serve_geom(m);
        auto secs = [](auto a, auto b) { return std::chrono::duration<double>(b - a).count(); };
        char buf[1024];
        std::snprintf(buf, sizeof buf,
                      "{\"event\":\"ready\",\"gpu\":\"%s\",\"vram_total\":%zu,\"vram_used\":%zu,\"dense_bytes\":%llu,"
                      "\"window_bytes\":%llu,\"arena_bytes\":%llu,\"layers\":%lld,\"experts\":%lld,\"k\":%lld,"
                      "\"vocab\":%lld,\"max_cells\":%lld,\"cache_slots\":%lld,\"cache_bytes\":%llu,\"load_dense_s\":%.2f,\"load_experts_s\":%.2f,\"record_s\":%.2f,\"proto\":1",
                      prop.name, total_b, total_b - free_b, (unsigned long long) dense_bytes_total,
                      (unsigned long long) w.device_bytes(), (unsigned long long) m.experts().bytes(), (long long) g.n_layers,
                      (long long) g.n_expert, (long long) g.k, (long long) g.n_vocab, (long long) o.max_cells, (long long) w.cache_slots(), (unsigned long long) w.cache_bytes(),
                      secs(t0, t1), secs(t1, t2), secs(t2, t3));
        {   // the per-layer expert blob sizes (cache sizing tools) close the event
            std::string ready = buf;
            {   // RAM residency of the experts: the ones that stay on the disk (cold) are read at every miss, and a cold expert on the CPU lane
                // changes the bits of an Exact run. The fields are always there (0 when every expert is resident); the controller shows the warning.
                const double cold_gib = (double) m.experts().cold_bytes() / 1073741824.0;
                char rb[200];
                std::snprintf(rb, sizeof rb, ",\"experts_total\":%lld,\"experts_cold\":%lld,\"experts_cold_gib\":%.2f",
                              (long long) (g.n_layers * g.n_expert), (long long) m.experts().n_cold(), cold_gib);
                ready += rb;
            }
            if constexpr (DS) if (w.is_split()) {
                char sb[200];
                std::snprintf(sb, sizeof sb, ",\"split_layer\":%d,\"gpu_count\":2,\"cache_slots_gpu0\":%lld,\"cache_slots_gpu1\":%lld",
                              w.split_layer(), (long long) w.cache_gpu(0).cache_slots(), (long long) w.cache_gpu(1).cache_slots());
                ready += sb;
            }
            ready += ",\"blob_bytes\":[";
            for (int64_t l = 0; l < g.n_layers; ++l)
                ready += std::to_string(m.experts().layer(l).blob_bytes) + (l + 1 < g.n_layers ? "," : "]}");
            emit(ready);
        }
        if (m.experts().n_cold() > 0) {   // an explicit warning event, once: tok/s and (CPU lane) reproducibility depend on it
            char wb[400];
            std::snprintf(wb, sizeof wb,
                          "{\"event\":\"warning\",\"code\":\"experts_cold\",\"experts_cold\":%lld,\"experts_cold_gib\":%.2f,"
                          "\"message\":\"%lld experts (%.2f GiB) stay on the disk: the RAM budget does not hold them all; decode is slower and an Exact run with the CPU lane can differ between starts\"}",
                          (long long) m.experts().n_cold(), (double) m.experts().cold_bytes() / 1073741824.0, (long long) m.experts().n_cold(),
                          (double) m.experts().cold_bytes() / 1073741824.0);
            emit(wb);
        }
        std::string line;
        // one event per processed row; a window's time and PCIe bytes are spread over the rows it kept
        std::vector<uint8_t> seen((size_t) (g.n_layers * g.n_expert), 0);   // experts routed in this request
        std::vector<int64_t> last_win((size_t) (g.n_layers * g.n_expert), -1);   // window index an expert was last routed in
        int64_t win_index = 0;
        int64_t gap_hist[6] = {0, 0, 0, 0, 0, 0};   // re-miss distance in windows: 1, 2, 3-4, 5-8, 9-32, >32
        ServeStats stats;   // the done event's per-request counters (serve_stats.h)
        uint64_t last_ram = 0, last_pcie = 0;   // the last emitted window's expert bytes: the CPU lane's, the link's
        int64_t last_hits = 0;                  // ... and its kept rows' router hits
        uint64_t active_bytes = 0;              // the experts one token routes
        for (int64_t l = 0; l < g.n_layers; ++l) active_bytes += (uint64_t) g.k * m.experts().layer(l).blob_bytes;
        auto emit_rows = [&](const char* phase, int64_t pos0, const int32_t* in, const int32_t* out, int rows, int T,
                             double ms) {
            const int32_t* tr = w.traced_ids();
            // PCIe: the distinct non-resident experts of the window the GPU computed (fetched or prefetched) and the
            // swaps copied in meanwhile; RAM: the expert blobs the CPU read instead (those never cross the link)
            uint64_t pcie = 0;
            for (int64_t l = 0; l < g.n_layers; ++l) {
                const int32_t* r = tr + l * 8 * g.k;
                for (int64_t j = 0; j < T * g.k; ++j) {
                    bool dup = false;
                    for (int64_t q = 0; q < j; ++q) dup |= r[q] == r[j];
                    if (!dup && !w.resident(l, r[j])) pcie += m.experts().layer(l).blob_bytes;
                }
            }
            const uint64_t ram = w.cpu_bytes_last;
            uint64_t swap_b = w.swap_bytes_last;
            if constexpr (DS) if (w.is_split()) swap_b += w.cache_gpu(1).swap_bytes_last;
            pcie = (pcie > ram ? pcie - ram : 0) + swap_b;
            last_ram = ram;
            last_pcie = pcie;
            last_hits = 0;
            for (int t = 0; t < rows; ++t) {
                int hits = 0, miss_cold = 0;   // a miss is cold when its expert had not been routed before in this request
                std::string arr;
                arr.reserve(48 * 10 * 4);
                for (int64_t l = 0; l < g.n_layers; ++l)
                    for (int64_t j = 0; j < g.k; ++j) {
                        const int32_t e = tr[l * 8 * g.k + t * g.k + j];
                        const bool res = w.resident(l, e);
                        hits += res;
                        uint8_t& sn = seen[(size_t) (l * g.n_expert + e)];
                        if (!res && !sn) ++miss_cold;
                        int64_t& lw = last_win[(size_t) (l * g.n_expert + e)];
                        if (!res && sn && std::strcmp(phase, "gen") == 0 && lw >= 0 && lw < win_index) {
                            const int64_t d = win_index - lw;
                            ++gap_hist[d <= 1 ? 0 : d <= 2 ? 1 : d <= 4 ? 2 : d <= 8 ? 3 : d <= 32 ? 4 : 5];
                        }
                        lw = win_index;
                        sn = 1;
                        arr += std::to_string(e);
                        arr += (l + 1 == g.n_layers && j + 1 == g.k) ? "" : ",";
                    }
                std::snprintf(buf, sizeof buf,
                              "{\"event\":\"token\",\"phase\":\"%s\",\"pos\":%lld,\"in\":%d,\"out\":%d,\"ms\":%.3f,\"pcie\":%llu,\"ram\":%llu,"
                              "\"hits\":%d,\"miss_cold\":%d,\"win\":%d,\"keep\":%d,\"wms\":%.3f,\"cpu_ms\":%.3f,\"cpu_n\":%d,\"ids\":[",
                              phase, (long long) (pos0 + t), in[t], out[t], ms / rows, (unsigned long long) (pcie / rows),
                              (unsigned long long) (ram / rows), hits, miss_cold,
                              T, rows, ms, w.cpu_ms_last, w.cpu_experts_last);
                emit(std::string(buf) + arr + "]}");
                last_hits += hits;
            }
            ++win_index;
        };
        // protocol 1: stdin is polled once per generated window for {"cancel":true}; {"set":{...}} changes, between requests,
        // what is re-read per window or round (no recorded graph holds it); a key that needs a restart is refused
        LinePoller in;
        const int swaps_max = o.adapt_swaps, drafts_max = mo.max_drafts;   // what the staging was sized for
        int tail_default = o.tail_skip;
        auto apply_set = [&]() {
            static const char* const known[] = {"swaps", "decay", "policy", "spec", "min_p", "min_cum", "eager_drafts", "lookup", "lookup_min", "lookup_n", "tail_skip", "prefill_min"};
            for (const std::string& k : LinePoller::set_keys(line)) {
                bool ok_key = false;
                for (const char* kn : known) ok_key |= k == kn;
                if (!ok_key) throw std::runtime_error("set: '" + k + "' needs a restart");
            }
            const int swaps = (int) int_field(line, "swaps", o.adapt_swaps), spec = (int) int_field(line, "spec", mo.max_drafts);
            const int tk = (int) int_field(line, "tail_skip", tail_default);
            if (swaps < 0 || swaps > swaps_max) throw std::runtime_error("set: swaps in 0.." + std::to_string(swaps_max));
            if constexpr (!DS) if (mtp && (spec < 1 || spec > drafts_max)) throw std::runtime_error("set: spec in 1.." + std::to_string(drafts_max));
            if (tk != tail_default) { w.set_tail_skip(tk); w.set_tail_skip(0); }   // validates the rank before keeping it
            tail_default = tk;
            o.adapt_swaps = swaps;
            // "policy" as a name ("lru", "heat", "heat_protected": what the front end sends) or a number; absent: unchanged
            int policy = o.adapt_policy;
            if (line.find("\"policy\"") != std::string::npos) {
                const std::string pv = str_field(line, "policy");
                policy = pv.empty() ? (int) int_field(line, "policy", -1) : policy_of(pv);
                if (policy < 0 || policy > 2) throw std::runtime_error("set: policy is lru, heat or heat_protected");
            }
            if (line.find("\"decay\"") != std::string::npos) o.adapt_decay = (float) num_field(line, "decay", o.adapt_decay);
            else if (policy != o.adapt_policy && !decay_given) o.adapt_decay = policy_decay(policy, decay_other);
            o.adapt_policy = policy;
            w.set_adapt(o.adapt_swaps, o.adapt_decay, o.adapt_policy);
            mo.max_drafts = spec;
            mo.min_p = (float) num_field(line, "min_p", mo.min_p);
            mo.min_cum = (float) num_field(line, "min_cum", mo.min_cum);
            mo.eager_drafts = (int) int_field(line, "eager_drafts", mo.eager_drafts);
            if constexpr (!DS) if (mtp) mtp->set_policy(mo.max_drafts, mo.min_p, mo.min_cum, mo.eager_drafts);
            lookup = (int) int_field(line, "lookup", lookup);
            lookup_min = std::max(1, (int) int_field(line, "lookup_min", lookup_min));
            lookup_n = std::max(1, (int) int_field(line, "lookup_n", lookup_n));
            prefill_min = int_field(line, "prefill_min", prefill_min);
        };
        // conversation state files: the identity binds a file to this model and these settings (cvec: the vectors' arguments)
        std::string kv_config = "max_cells=" + std::to_string(o.max_cells);
        if constexpr (!DS) if (cv.any()) {
            KvHasher hh;
            for (int i = 2; i < argc; ++i) {
                const std::string a = argv[i];
                if (a.rfind("--control-vector", 0) == 0 || a.rfind("--cvec-", 0) == 0)
                    for (int j = i; j < argc && (j == i || argv[j][0] != '-'); ++j) hh.update(argv[j], std::strlen(argv[j]) + 1);
            }
            kv_config += ";cvec=" + kv_hex(hh.digest());
        }
        KvSession kv(argv[1], DS ? "deepseek41" : "qwen4exp", kv_config);
        std::vector<int32_t> conv;   // the committed tokens (position -> id): a saved state's token record
        auto kv_capture = [&](ConvState& s) {
            s.parts.emplace_back();
            w.save_state(s.parts.back());
            if constexpr (!DS) if constexpr (!DS) if (mtp) { s.parts.emplace_back(); mtp->save_state(s.parts.back()); }
        };
        auto kv_apply = [&](ConvState& s) {
            if constexpr (DS) {
                const StatePart* p = s.part("ds");
                if (!p) throw std::runtime_error("KV file without the DeepSeek state");
                w.load_state(*p, s.pos, s.tokens);
                if (dspark) dspark->reset();   // the drafter starts again from this position (its drafts are verified)
            } else {
                const StatePart* p = s.part("window");
                if (!p) throw std::runtime_error("KV file without the window state");
                w.load_state(*p, s.pos);
                vis.reset();   // a saved state never holds images (the save is skipped while one is in the context)
                if constexpr (!DS) if (mtp) { const StatePart* q = s.part("mtp"); if (q) mtp->load_state(*q); else mtp->reset(); }
            }
        };
        auto kv_reset = [&]() {
            w.reset();
            if constexpr (!DS) if (mtp) mtp->reset();
            if constexpr (DS) if (dspark) dspark->reset();
            conv.clear();
            vis.reset();
        };
        while (in.next(line)) {
            if (line.empty() || LinePoller::is_cancel(line)) continue;   // a cancel while idle is ignored
            if (line.find("\"set\"") != std::string::npos && line.find("\"ids\"") == std::string::npos) {
                try { apply_set(); emit("{\"event\":\"set\",\"ok\":true}"); }
                catch (const std::exception& e) { emit(std::string("{\"event\":\"error\",\"message\":\"") + args::json_escape(e.what()) + "\"}"); if (cuda_context_dead()) throw; }
                continue;
            }
            const std::string kv_save_path = json_str_field(line, "kv_save"), kv_load_path = json_str_field(line, "kv_load");
            if (line.find("\"ids\"") == std::string::npos && (!kv_save_path.empty() || !kv_load_path.empty())) {
                if (!kv_load_path.empty()) {   // a failed load leaves the engine reset (position 0)
                    ConvState s;
                    std::string why;
                    double ms = 0;
                    const bool okl = kv.load(kv_load_path, o.max_cells, s, kv_apply, why, ms);
                    if (okl) conv = s.tokens;
                    else kv_reset();
                    KvSession::loaded_event(kv_load_path, okl, s, ms, why);
                }
                if (!kv_save_path.empty() && vis.empty()) kv.save(kv_save_path, conv, w.position(), kv_capture);
                continue;
            }
            std::vector<int64_t> ids64, stop_v;
            if (!int_array(line, "ids", ids64) || ids64.empty()) { emit("{\"event\":\"error\",\"message\":\"request without ids\"}"); continue; }
            int_array(line, "stop", stop_v);
            const std::set<int64_t> stop(stop_v.begin(), stop_v.end());
            const int64_t max_new = int_field(line, "max_new", 256);
            const int tail = (int) int_field(line, "tail_skip", tail_default);
            const uint64_t skipped0 = w.device_skipped();
            // Engram host time (deepseek41 only): this request's share of the window's wait and of the reads on their thread
            const auto eng_of = [&](int which) -> double {
                if constexpr (DS) return which == 0 ? w.eng_ms_total : w.eng_join_ms_total;
                else return 0.0;
            };
            const double eng0 = eng_of(0), engj0 = eng_of(1);
            w.set_tail_skip(0);   // the prompt is read exactly
            if constexpr (DS) w.set_miss_skip_from(INT64_MAX);   // ... and so is every window until the generation starts (below)
            std::fill(seen.begin(), seen.end(), 0);
            bool do_reset = bool_field(line, "reset", true);
            if (!kv_load_path.empty()) {   // the whole conversation in ids: the file's tokens are skipped when they begin it
                ConvState s;
                std::string why;
                double ms = 0;
                bool okl = kv.load(kv_load_path, o.max_cells, s, kv_apply, why, ms);
                if (okl && !(s.tokens.size() < ids64.size() && std::equal(s.tokens.begin(), s.tokens.end(), ids64.begin()))) {
                    okl = false;
                    why = "the conversation does not continue the file's tokens";
                }
                KvSession::loaded_event(kv_load_path, okl, s, ms, why);
                if (okl) {
                    conv = s.tokens;
                    ids64.erase(ids64.begin(), ids64.begin() + (std::ptrdiff_t) s.tokens.size());
                    do_reset = false;
                } else {
                    do_reset = true;
                }
            }
            if (do_reset) { kv_reset(); sam_drafter.reset(); }
            VisionReq vq;
            if (line.find("\"vis_spans\"") != std::string::npos) {
                std::string err;
                try {
                    if (!vision) err = "this engine was started without --vision: it does not read images";
                    else if (read_vision(line, vis.n_embd(), ids64.size(), vq, err)) {
                        const int64_t base = w.position();
                        size_t row = 0;
                        for (size_t k = 0; k < vq.spans.size(); k += 4) {
                            vis.add(base + vq.spans[k], vq.spans[k + 1], (int) vq.spans[k + 2], (int) vq.spans[k + 3], vq.emb.data() + row * (size_t) vis.n_embd());
                            row += (size_t) vq.spans[k + 1];
                        }
                    }
                } catch (const std::exception& e) { err = e.what(); }
                if (!err.empty()) { emit("{\"event\":\"error\",\"message\":\"" + json_esc(err) + "\"}"); kv_reset(); continue; }
            }
            if (trace) trace->begin_request(str_field(line, "trace_label"));   // the label the API tagged the request with (x_kurhah_trace)
            // DSpark per request: "dspark": 0 runs this request without drafts (same engine, same VRAM); "dspark_rows": B forces
            // the verify window to B rows whatever the confidences (union and acceptance measurements)
            const bool use_dspark = DS && dspark && int_field(line, "dspark", 1) != 0;
            const int dspark_force = (int) int_field(line, "dspark_rows", 0);
            // verify-path check: "test_drafts": a token stream (normally this prompt's greedy output without drafts; element i = the
            // i-th generated token) proposed as drafts, dspark_rows - 1 (default 3) per window, every 4th position corrupted so that
            // rejections happen too. The generated tokens must equal the stream wherever drafting cannot change them: everywhere.
            std::vector<int64_t> test_drafts;
            int_array(line, "test_drafts", test_drafts);
            double t_dspark = 0;
            int64_t dspark_acc[8] = {}, dspark_off[8] = {};
            DsDraft dspark_next;           // the next window's drafts, made right after the commit (before adapt() starts its copies)
            bool dspark_ready = false;
            const std::vector<int32_t> ids(ids64.begin(), ids64.end());
            if (const std::string why = args::capacity_refusal(w.position(), (int64_t) ids.size(), max_new, o.max_cells); !why.empty()) {
                emit("{\"event\":\"error\",\"message\":\"" + args::json_escape(why) + "\"}");   // before any prefill: no cell is spent
                continue;
            }
            // sampling (temperature <= 0 or absent: greedy). Defaults are the model card's thinking-mode values.
            std::conditional_t<DS, ds::SamplerParams, strata::kernels::SamplerParams> sp;   // DeepSeek: Kurhah's own sampler (ds_sampler.h)
            sp.temperature = (float) num_field(line, "temperature", 0.0);
            sp.top_p = (float) num_field(line, "top_p", 0.95);
            sp.top_k = (int) num_field(line, "top_k", 20);
            sp.min_p = (float) num_field(line, "min_p", 0.0);
            sp.penalty_present = (float) num_field(line, "presence_penalty", 0.0);
            sp.penalty_freq = (float) num_field(line, "frequency_penalty", 0.0);
            sp.penalty_repeat = (float) num_field(line, "repetition_penalty", 1.0);
            sp.penalty_last_n = (sp.penalty_present != 0 || sp.penalty_freq != 0 || sp.penalty_repeat != 1) ? 1024 : 0;
            sp.seed = (uint64_t) int_field(line, "seed", 1234);
            sp.greedy = sp.temperature <= 0;
            const bool sampled = !sp.greedy;
            std::vector<int32_t> gen_hist;   // the generated tokens (the penalties' history)
            const char* reason = "length";
            int64_t made = 0;
            int32_t out[8], next = -1;
            // a long prompt but its last token: the chunked prefill (Strata's prompt kernels, not bitwise the window path);
            // its rows are observed by the drafter, one progress event per token
            size_t i = 0;
            if constexpr (DS) {   // the exact truncated decoder prefill (ds_prefill.h); the last prompt token goes through the window
                if (prefill_min > 0 && (int64_t) ids.size() > prefill_min && w.position() + (int64_t) ids.size() <= o.max_cells) {
                    if (!dprefill) {
                        DsPrefillOptions po;   // KURHAH_DS_PREFILL_MMQ=1: the opt-in, NON-exact MMQ expert path (ds_prefill.h)
                        po.trace = trace.get();   // --trace-routing: the prompt's records (null without the flag)
                        if (const char* c = std::getenv("KURHAH_DS_PREFILL_MMQ")) po.mmq = std::atoi(c) != 0;
                        if (const char* c = std::getenv("KURHAH_DS_PREFILL_CHUNK")) po.chunk = std::atoll(c);
                        if (po.mmq) std::fprintf(stderr, "kurhah prefill: MMQ experts (opt-in, NOT exact: not the window's arithmetic)\n");
                        po.compact_keep = ds_prefill_compact;   // --ds-prefill-compact N (opt-in, NOT exact); 0 leaves the exact prefill
                        if (po.compact_keep > 0) std::fprintf(stderr, "kurhah prefill: COMPACT truncation (opt-in, NOT exact), keep %lld rows\n", (long long) po.compact_keep);
                        po.fast = ds_prefill_fast;   // --ds-prefill-fast 1 / KURHAH_DS_PREFILL_FAST=1 (opt-in, NOT exact)
                        if (const char* c = std::getenv("KURHAH_DS_PREFILL_FAST")) po.fast = std::atoi(c) != 0;
                        if (po.fast) std::fprintf(stderr, "kurhah prefill: FAST prompt path (opt-in, NOT exact: busy experts as FP16 GEMMs)\n");
                        dprefill = std::make_unique<DsPrefill>(w, m, po);
                    }
                    const int64_t n0 = (int64_t) ids.size() - 1, p0 = w.position();
                    const auto ts = Clock::now();
                    dprefill->run(ids.data(), n0);
                    conv.insert(conv.end(), ids.begin(), ids.begin() + n0);
                    const double ms = std::chrono::duration<double, std::milli>(Clock::now() - ts).count();
                    emit_prompt_ids(p0, ids.data(), n0, ms);
                    std::fprintf(stderr, "kurhah prefill: %lld tokens in %.0f ms (%.0f tok/s)\n", (long long) n0, ms, (double) n0 / ms * 1e3);
                    {
                        const DsPrefillStats& st = dprefill->stats();
                        std::fprintf(stderr, "kurhah prefill stats (cumulative): %lld chunks (largest %lld), experts streamed %lld (%.1f GB), resident %lld, "
                                             "layer-rows %lld of %lld; of the streamed: %lld with their whole layer (prestage), %lld from the disk tier\n", (long long) st.chunks, (long long) st.chunk_used, (long long) st.experts_streamed,
                                     st.bytes_streamed / 1e9, (long long) st.experts_resident, (long long) st.rows_layer_done, (long long) st.rows_layer_full, (long long) st.experts_prestaged, (long long) st.cold_streamed);
                    }
                    std::snprintf(buf, sizeof buf, "{\"event\":\"prefill\",\"tokens\":%lld,\"ms\":%.1f,\"pcie\":%llu}", (long long) n0, ms,
                                  (unsigned long long) dprefill->stats().bytes_streamed);
                    emit(buf);
                    i = (size_t) n0;
                }
            }
            // The chunked prefill takes the expert formats that have MMQ kernels in this build (Prefill::Prefill refuses the others); a model
            // whose experts use another format (Q3_K, Q4_K, Q5_K, Q4_0, ...) then reads its prompts token by token, said once, never an error.
            if constexpr (!DS) if (!prefill && prefill_min > 0 && ((int64_t) ids.size() > prefill_min || !vq.spans.empty()) && w.position() + (int64_t) ids.size() <= o.max_cells) {
                try {
                    prefill = std::make_unique<Prefill>(w, m, po);
                } catch (const std::exception& e) {
                    std::fprintf(stderr, "kurhah prefill: %s: this model's prompts are read token by token (no chunked prefill for its expert formats)\n", e.what());
                    prefill_min = 0;
                }
            }
            if constexpr (!DS) if (prefill_min > 0 && ((int64_t) ids.size() > prefill_min || !vq.spans.empty()) && w.position() + (int64_t) ids.size() <= o.max_cells) {
                if (!prefill) prefill = std::make_unique<Prefill>(w, m, po);
                const int64_t n0 = (int64_t) ids.size() - 1, p0 = w.position();
                const auto ts = Clock::now();
                const int64_t D = g.hc * g.n_embd;
                prefill->run(ids.data(), n0, ids.back(),
                             [&](const float* R, int T, int64_t c0, const int32_t* nt, cudaStream_t st) {
                                 if (mtp)
                                     for (int t = 0; t < T; t += 8)
                                         mtp->observe(R + (size_t) t * D, nt + t, std::min(8, T - t), c0 + t, st);
                             });
                conv.insert(conv.end(), ids.begin(), ids.begin() + n0);
                const double ms = std::chrono::duration<double, std::milli>(Clock::now() - ts).count();
                emit_prompt_ids(p0, ids.data(), n0, ms);
                std::fprintf(stderr, "kurhah prefill: %lld tokens in %.0f ms (%.0f tok/s)\n", (long long) n0, ms,
                             (double) n0 / ms * 1e3);
                {   // the prompt read as one summary for front ends: its tokens, its time, the expert bytes streamed
                    static uint64_t streamed0 = 0;
                    const uint64_t b = prefill->stats().bytes_streamed - streamed0;
                    streamed0 = prefill->stats().bytes_streamed;
                    std::snprintf(buf, sizeof buf, "{\"event\":\"prefill\",\"tokens\":%lld,\"ms\":%.1f,\"pcie\":%llu}",
                                  (long long) n0, ms, (unsigned long long) b);
                    emit(buf);
                }
                i = (size_t) n0;
            }
            if (!vq.spans.empty() && i == 0) {   // the windows do not carry images (their graphs are recorded for tokens): only the prompt path does
                emit("{\"event\":\"error\",\"message\":\"images need the prompt path, which cannot run here (context too small)\"}");
                kv_reset();
                continue;
            }
            // the prompt (or its last token), in windows of up to 8 tokens, all kept
            while (i < ids.size()) {
                const int T = (int) std::min<size_t>((size_t) std::min(w.stage_rows(), prompt_rows), ids.size() - i);
                if (w.position() + T > o.max_cells) { reason = "context"; break; }
                const int64_t p0 = w.position();
                const auto ts = Clock::now();
                const uint32_t wid = trace ? trace->next_window() : 0;
                w.window(&ids[i], T, out);
                if (sampled && i + T == ids.size()) {   // the first generated token: drawn from the last prompt row
                    int32_t sm[8];
                    w.sample(sp, gen_hist.data(), (int) gen_hist.size(), sm, false);
                    out[T - 1] = sm[T - 1];
                }
                w.commit(T);
                conv.insert(conv.end(), ids.begin() + (std::ptrdiff_t) i, ids.begin() + (std::ptrdiff_t) (i + T));
                trace_rows(RoutingTrace::kPrompt, wid, p0, &ids[i], T);
                if constexpr (DS) if (use_dspark) { ScopedDevice sd_ds(w.head_dev()); dspark->observe(w.features(), T, p0, w.stream_gpu(w.head_dev())); }
                if constexpr (!DS) if (mtp) {   // cell p pairs R at p with the token at p + 1 (the next prompt token, then the first output)
                    int32_t nt[8];
                    for (int t = 0; t < T; ++t) nt[t] = i + t + 1 < ids.size() ? ids[i + t + 1] : out[T - 1];
                    mtp->observe(w.rows_R(), nt, T, p0, w.stream());
                }
                const double ms = std::chrono::duration<double, std::milli>(Clock::now() - ts).count();
                emit_rows("prompt", p0, &ids[i], out, T, T, ms);
                w.adapt();
                next = out[T - 1];
                i += T;
                if (i == ids.size()) gen_hist.push_back(next);
            }
            double t_draft = 0, t_win = 0, t_commit = 0, t_obs = 0, t_emit = 0, t_adapt = 0;
            int64_t n_win = 0, n_drafted = 0, n_accepted = 0, n_lookup = 0;
            bool drafting = false;
            const bool lk_ok = lookup_drafter.on() && !DS && (int64_t) conv.size() == w.position();   // the token record follows the engine
            if (!lk_ok) lookup_drafter.reset();
            auto since = [](Clock::time_point a) { return std::chrono::duration<double, std::milli>(Clock::now() - a).count(); };
            // generation: the next token plus the drafter's proposals, verified in one window
            if constexpr (DS) {   // miss skip / subst / Tail-Locked Router Steering: exact-first tokens stay exact
                if (o.miss_skip_tau > 0 || o.miss_skip_cap > 0 || !o.subst_table.empty() || o.router_steer_alpha > 0.0f)
                    w.set_miss_skip_from(w.position() + o.miss_skip_exact_first);
                if (sam_drafter.enabled()) {
                    sam_drafter.reset();
                    sam_drafter.push_batch(conv.data(), (int64_t) conv.size());
                }
            }
            if (tail > 0) {
                try { w.set_tail_skip(tail); }
                catch (const std::exception& e) { emit(std::string("{\"event\":\"error\",\"message\":\"") + args::json_escape(e.what()) + "\"}"); if (cuda_context_dead()) throw; }
            }
            stats.begin(w.disk_tier(), w.cold_experts_total, active_bytes, (size_t) max_new);
            const auto t_gen0 = Clock::now();   // the generation's wall time (windows, drafts, emits, adapt): gen_wall_ms in the done event
            while (i == ids.size() && made < max_new) {
                if (in.cancel_pending()) { reason = "cancel"; break; }   // between windows: the K/V holds what was committed
                if (stop.count(next)) { reason = "stop"; break; }
                int32_t win[8];
                win[0] = next;
                int d = 0;
                auto tq = Clock::now();
                if constexpr (!DS) if (mtp) {   // the drafts were launched at the end of the previous round (or now, for the first)
                    if (!drafting) mtp->draft_begin();
                    d = std::min<int64_t>(mtp->draft_end(win + 1), std::max<int64_t>(0, max_new - made - 1));
                    drafting = false;
                }
                DsDraft dsd;
                bool dsd_from_ready = false;
                DsparkChoice dsc;
                if constexpr (DS) if (use_dspark) {
                    dsd_from_ready = dspark_ready;
                    if (dspark_ready) dsd = dspark_next;
                    else { ScopedDevice sd_ds(w.head_dev()); dsd = dspark->draft(next, w.position()); }
                    dspark_ready = false;
                    dsc = ds_dspark_hazard ? hazard_budget.choose(dsd.conf, dsd.n) : dspark_choose_budget(dsd.conf, dsd.n, dcost);
                    int nd = dspark_force > 0 ? dspark_force - 1 : dsc.drafts;
                    nd = (int) std::min<int64_t>({(int64_t) nd, (int64_t) dsd.n, (int64_t) dspark_max, (int64_t) w.stage_rows() - 1,
                                                  std::max<int64_t>(0, max_new - made - 1)});
                    for (int t = 0; t < nd; ++t) win[1 + t] = dsd.tok[t];
                    d = nd;
                    if (!dsd_from_ready) t_dspark += dsd.ms;
                }
                if (!test_drafts.empty()) {
                    const int nd = (int) std::min<int64_t>({(int64_t) (dspark_force > 0 ? dspark_force - 1 : 3), (int64_t) w.stage_rows() - 1,
                                                            std::max<int64_t>(0, max_new - made - 1)});
                    for (int t = 0; t < nd; ++t) {
                        const int64_t j = made + 1 + t;
                        int32_t v = j < (int64_t) test_drafts.size() ? (int32_t) test_drafts[(size_t) j] : 0;
                        if ((w.position() + 1 + t) % 4 == 3) v = (int32_t) ((v + 1) % g.n_vocab);
                        win[1 + d + t] = v;
                    }
                    d += nd;
                }
                bool was_lookup = false;
                if (lk_ok && d > 0 && test_drafts.empty()) {
                    // guarded lookup: the tokens that followed an earlier occurrence of the conversation's tail replace the MTP
                    // chain when the match is long enough and the MTP's first draft agrees (src/lookup_draft.h). The MTP observed
                    // the kept cells either way, so its state follows the conversation
                    const int room = (int) std::min<int64_t>({(int64_t) lookup_drafter.options().max_len, (int64_t) w.stage_rows() - 1, std::max<int64_t>(0, max_new - made - 1)});
                    int32_t lk[8];
                    const int nl = lookup_drafter.propose(conv, next, win[1], room, lk);
                    int nk = 0;
                    while (nk < nl && !stop.count(lk[nk])) ++nk;
                    if (nk >= 2) {
                        std::copy(lk, lk + nk, win + 1);
                        d = nk;
                        was_lookup = true;
                        ++lookup_drafter.windows;
                        lookup_drafter.drafted += nk;
                        n_lookup += nk;
                    }
                }
                bool was_sam = false;
                tarkh::SamDraftResult sam_res;
                if constexpr (DS) if (sam_drafter.enabled() && d == 0 && test_drafts.empty()) {
                    const int room = (int) std::min<int64_t>({(int64_t) sam_draft, (int64_t) w.stage_rows() - 1, std::max<int64_t>(0, max_new - made - 1)});
                    if (room > 0) {
                        sam_res = sam_drafter.propose(next, room, false);
                        if (sam_res.n > 0) {
                            const int nd = ds_dspark_hazard ? std::min(sam_res.n, std::max(1, hazard_budget.choose(sam_res.conf, sam_res.n).drafts)) : sam_res.n;
                            int nk = 0;
                            while (nk < nd && !stop.count(sam_res.tok[nk])) { win[1 + nk] = sam_res.tok[nk]; ++nk; }
                            d = nk;
                            if (nk > 0) { was_sam = true; n_lookup += nk; }
                        }
                    }
                }
                if (lookup > 0) {   // suffix drafts: after the drafter's, the tokens that followed the last 3 earlier on
                    std::vector<int32_t> seq(ids.begin(), ids.end());
                    seq.insert(seq.end(), gen_hist.begin(), gen_hist.end());   // ends with win[0]
                    for (int t = 1; t <= d; ++t) seq.push_back(win[t]);
                    const int64_t n = (int64_t) seq.size();
                    const int room = (int) std::min<int64_t>({(int64_t) lookup, (int64_t) w.stage_rows() - 1 - d, std::max<int64_t>(0, max_new - made - 1 - d)});
                    // longest match first: the last ng tokens for ng = KURHAH_LOOKUP_N (default 4) down to 1; the most recent
                    // earlier occurrence (within the last 8192 tokens) gives the draft (offline: tools/ngram_draft/simulate.py)
                    // lookup_min (KURHAH_LOOKUP_MIN, or {"set":{"lookup_min":N}}): matches shorter than this draft nothing
                    // (a 1-token match is noise; a draft only pays when it is long)
                    for (int ng = std::min<int64_t>(lookup_n, n - 1); ng >= lookup_min && room > 0; --ng) {
                        auto same = [&](int64_t j) {   // seq[j - ng, j) == the last ng tokens
                            for (int q = 1; q <= ng; ++q) if (seq[j - q] != seq[n - q]) return false;
                            return true;
                        };
                        bool found = false;
                        for (int64_t j = n - 2, lo = std::max<int64_t>(ng, n - 8192); j >= lo && !found; --j)
                            if (same(j)) {
                                int k = 0;
                                while (k < room && j + k < n - 1 && !stop.count(seq[j + k])) { win[1 + d + k] = seq[j + k]; ++k; }
                                d += k;
                                n_lookup += k;
                                found = true;
                            }
                        if (found) break;
                    }
                }
                t_draft += since(tq);
                const int T = 1 + d;
                if (w.position() + T > o.max_cells) { reason = "context"; break; }
                const int64_t p0 = w.position();
                const auto ts = Clock::now();
                const uint32_t wid = trace ? trace->next_window() : 0;
                w.window(win, T, out);
                if (sampled) {   // gen_hist ends with win[0]
                    const auto tsm = Clock::now();
                    w.sample(sp, gen_hist.data(), (int) gen_hist.size(), out);
                    stats.sample(since(tsm));
                }
                t_win += since(ts);
                // keep the prefix the window confirms: draft j stands if the row before it predicted it
                int keep = 1;
                while (keep < T && out[keep - 1] == win[keep] && !stop.count(win[keep])) ++keep;
                tq = Clock::now();
                w.commit(keep);
                conv.insert(conv.end(), win, win + keep);
                trace_rows(RoutingTrace::kGenerated, wid, p0, win, keep);
                t_commit += since(tq);
                if constexpr (DS) if (use_dspark) {
                    ScopedDevice sd_ds(w.head_dev());
                    dspark->observe(w.features(), keep, p0, w.stream_gpu(w.head_dev()));
                    if (!stop.count(out[keep - 1]) && made + keep < max_new) {   // the drafts of the next window, before the host emits and adapts
                        dspark_next = dspark->draft(out[keep - 1], w.position());
                        t_dspark += dspark_next.ms;
                        dspark_ready = true;
                    }
                    for (int t = 1; t <= d; ++t) { ++dspark_off[t]; if (keep > t) ++dspark_acc[t]; }
                    int uniq = 0;   // the window's expert union: distinct routed experts over its rows, all layers
                    const int32_t* tr = w.traced_ids();
                    for (int64_t l = 0; l < g.n_layers; ++l) {
                        const int32_t* r = tr + l * 8 * g.k;
                        for (int64_t j = 0; j < T * g.k; ++j) {
                            bool dup = false;
                            for (int64_t q = 0; q < j; ++q) dup |= r[q] == r[j];
                            uniq += !dup;
                        }
                    }
                    std::string a = "{\"event\":\"dspark\",\"pos\":" + std::to_string(p0) + ",\"rows\":" + std::to_string(T) + ",\"keep\":" + std::to_string(keep) +
                                    ",\"budget_rows\":" + std::to_string(dsc.rows) + ",\"draft_ms\":" + std::to_string(dsd.ms) +
                                    ",\"draft_misses\":" + std::to_string(dsd.expert_misses) + ",\"uniq\":" + std::to_string(uniq) + ",\"drafts\":[";
                    for (int t = 0; t < dsd.n; ++t) a += std::to_string(dsd.tok[t]) + (t + 1 < dsd.n ? "," : "],\"conf\":[");
                    for (int t = 0; t < dsd.n; ++t) { std::snprintf(buf, sizeof buf, "%.4f%s", dsd.conf[t], t + 1 < dsd.n ? "," : "]}"); a += buf; }
                    emit(a);
                }
                if constexpr (DS) { if (keep == 1 && !stop.count(out[0]) && !std::getenv("KURHAH_NO_PREFETCH")) w.prefetch_next(out[0]); }   // the Engram rows of the next token are read while the host emits and adapts
                tq = Clock::now();
                if constexpr (!DS) if (mtp) {
                    int32_t nt[8];
                    for (int t = 0; t < keep; ++t) nt[t] = out[t];
                    mtp->observe(w.rows_R(), nt, keep, p0, w.stream());
                }
                if constexpr (!DS) if (mtp && !stop.count(out[keep - 1])) {   // the next drafts run on the GPU while the host emits and adapts
                    mtp->draft_begin();
                    drafting = true;
                }
                t_obs += since(tq);
                const double ms = std::chrono::duration<double, std::milli>(Clock::now() - ts).count();
                tq = Clock::now();
                emit_rows("gen", p0, win, out, keep, T, ms);
                stats.window(T, keep, ms, last_ram, last_pcie, last_hits, (int64_t) keep * g.n_layers * g.k);
                t_emit += since(tq);
                tq = Clock::now();
                w.adapt();
                t_adapt += since(tq);
                ++n_win;
                n_drafted += d;
                n_accepted += keep - 1;
                if (lk_ok) lookup_drafter.accepted(was_lookup, keep - 1);
                if constexpr (DS) {
                    const uint64_t cold_delta = (uint64_t) w.cold_experts_last;
                    if (use_dspark || was_sam) hazard_budget.observe(T, keep - 1, ms, cold_delta);
                    if (sam_drafter.enabled()) {
                        if (was_sam) sam_drafter.observe_outcome(win + 1, d, keep - 1, (keep - 1 < d) ? out[keep - 1] : -1);
                        sam_drafter.push_batch(win, keep);
                    }
                }
                made += keep;
                next = out[keep - 1];
                for (int t = 1; t < keep; ++t) gen_hist.push_back(win[t]);
                gen_hist.push_back(next);
            }
            const double nw = (double) std::max<int64_t>(1, n_win);
            {
                static uint64_t m0 = 0, l0 = 0;
                const uint64_t m1 = w.device_misses(), l1 = w.device_lookups();
                std::fprintf(stderr, "kurhah device hit rate this request: %.4f (%llu misses / %llu entries)\n",
                             1.0 - (double) (m1 - m0) / (double) std::max<uint64_t>(1, l1 - l0), (unsigned long long) (m1 - m0),
                             (unsigned long long) (l1 - l0));
                m0 = m1; l0 = l1;
                if constexpr (!DS) std::fprintf(stderr, "kurhah PLE gathers\n");
                int64_t sw_tot = w.swaps_total, ad_tot = w.adopted_total, ns_tot = w.cache().swap_nospare_total;
                if constexpr (DS) if (w.is_split()) {
                    sw_tot += w.cache_gpu(1).swaps_total;
                    ad_tot += w.cache_gpu(1).adopted_total;
                    ns_tot += w.cache_gpu(1).swap_nospare_total;
                }
                std::fprintf(stderr, "kurhah cache: %lld swaps, %lld adopted landings, %lld swaps refused for want of a free slot (cumulative)\n",
                             (long long) sw_tot, (long long) ad_tot, (long long) ns_tot);
                if constexpr (DS) {
                    if (w.miss_skip()) std::fprintf(stderr, "kurhah miss skip land: %lld skipped experts, %lld of them swapped in (cumulative)\n",
                                                    (long long) w.cache().skip_seen_total, (long long) w.cache().skip_swaps_total);
                }
                if (w.pred_all) std::fprintf(stderr, "kurhah prediction recall: all %.3f, missed %.3f (%lld missed entries)\n",
                                             (double) w.pred_hit / w.pred_all, (double) w.pred_miss_hit / std::max<int64_t>(1, w.pred_miss_all),
                                             (long long) w.pred_miss_all);
                if (w.pred_layers) std::fprintf(stderr, "kurhah prediction: %.2f non-resident candidates per layer-window, %.3f of them routed\n",
                                                (double) w.pred_cand / w.pred_layers, (double) w.pred_cand_used / std::max<int64_t>(1, w.pred_cand));
            }
            w.pf_stats_report();
            std::fprintf(stderr, "kurhah re-miss distance (windows): 1:%lld 2:%lld 3-4:%lld 5-8:%lld 9-32:%lld >32:%lld\n",
                         (long long) gap_hist[0], (long long) gap_hist[1], (long long) gap_hist[2], (long long) gap_hist[3],
                         (long long) gap_hist[4], (long long) gap_hist[5]);
            if (!profile_save.empty()) w.save_profile(profile_save);   // what the cache learned, after every request
            if constexpr (DS) if (sam_drafter.enabled()) {
                const auto& st = sam_drafter.stats();
                std::fprintf(stderr, "kurhah tarkh-sam: queries=%lld proposals=%lld drafted=%lld accepted=%lld (%.1f%%) edit_rules=%zu rewrites=%lld hazard_clean=%lld nvme_skipped=%lld\n",
                             (long long) st.queries, (long long) st.proposals, (long long) st.drafted_tokens, (long long) st.accepted_tokens,
                             100.0 * (double) st.accepted_tokens / (double) std::max<int64_t>(1, st.drafted_tokens),
                             sam_drafter.num_edit_rules(), (long long) st.edit_rewrites,
                             (long long) hazard_budget.clean_cost_updates(), (long long) hazard_budget.skipped_nvme_updates());
            }
            if (trace) trace->flush();
            if constexpr (DS) if (use_dspark) {
                std::string a = "{\"event\":\"dspark_done\",\"draft_ms_total\":" + std::to_string(t_dspark) + ",\"misses\":" + std::to_string(dspark->misses_total) +
                                ",\"lookups\":" + std::to_string(dspark->lookups_total) + ",\"gpu_ms\":" + dspark->prof_json() + ",\"offered\":[";
                for (int t = 1; t <= 5; ++t) a += std::to_string(dspark_off[t]) + (t < 5 ? "," : "],\"accepted\":[");
                for (int t = 1; t <= 5; ++t) a += std::to_string(dspark_acc[t]) + (t < 5 ? "," : "]}");
                emit(a);
            }
            std::snprintf(buf, sizeof buf, "{\"event\":\"done\",\"reason\":\"%s\",\"tokens\":%lld,\"windows\":%lld,\"drafted\":%lld,\"accepted\":%lld,\"lookup\":%lld,\"tail_skip\":%d,\"skipped\":%llu,"
                          "\"ms_per_window\":{\"draft\":%.3f,\"window\":%.3f,\"commit\":%.3f,\"observe\":%.3f,\"emit\":%.3f,\"adapt\":%.3f},\"gen_wall_ms\":%.3f,\"eng_ms\":%.3f,\"eng_join_ms\":%.3f}",
                          reason, (long long) made, (long long) n_win, (long long) n_drafted, (long long) n_accepted, (long long) n_lookup, w.tail_skip(),
                          (unsigned long long) (w.device_skipped() - skipped0), t_draft / nw, t_win / nw, t_commit / nw, t_obs / nw, t_emit / nw, t_adapt / nw,
                          std::chrono::duration<double, std::milli>(Clock::now() - t_gen0).count(),
                          eng_of(0) - eng0, eng_of(1) - engj0);
            {   // the per-request counters (serve_stats.h) join the event
                std::string d = buf;
                d.pop_back();
                emit(d + stats.json(w.cold_experts_total) + "}");
            }
            if (!kv_save_path.empty() && vis.empty()) kv.save(kv_save_path, conv, w.position(), kv_capture);   // after the answer
        }
    } catch (const std::exception& e) {
        emit("{\"event\":\"error\",\"message\":\"" + args::json_escape(e.what()) + "\"}");
        return 1;
    }
    return 0;   // falling off the end of a non-void function is undefined (main() had the implicit return)
}


int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr,
            "Kurhah v2 (v0.1.0 — DeepSeek-V4.1-Flash-1214 Edition) — usage:\n"
            "  %s <deepseek-v4.1-flash-1214-00001-of-N.gguf> [options]\n\n"
            "Key options:\n"
            "  --tarkh-experts PATH.tkex   Load TKEX0001 v2 Permuted-RHT routed experts (single or multi-shard .shard1..N)\n"
            "  --profile PATH.chrp         Native DeepSeek-V4.1-Flash-1214 routing heat profile\n"
            "  --ds-split-gpu 20           Dual-GPU S2 layer split (GPU0: layers 0..19, GPU1: layers 20..39 + head)\n"
            "  --ds-dspark-gguf PATH.gguf  Optional lossless DSpark-5 Q8_0 speculative draft head\n"
            "  --max-cells 65536           KV cache context capacity\n"
            "  --stage-rows 5 --disk-ring 192 --ram-headroom-gib 3 --prefill-min 1024\n",
            argv[0]);
        return 2;
    }
    std::string arch;
    for (int i = 2; i + 1 < argc; ++i)
        if (std::string(argv[i]) == "--arch") arch = argv[i + 1];
    try {
        if (arch.empty()) arch = Gguf(argv[1], true).arch();
    } catch (const std::exception& e) {
        emit("{\"event\":\"error\",\"message\":\"" + args::json_escape(e.what()) + "\"}");
        return 1;
    }
    if (arch != "deepseek41") {
        emit("{\"event\":\"error\",\"message\":\"Kurhah v2 (v0.1.0) supports DeepSeek-V4.1-Flash-1214 (arch=deepseek41) only; got: " + args::json_escape(arch) + "\"}");
        return 2;
    }
    if (std::getenv("KURHAH_VRAM_EMULATE_MIB")) kurhah::vram_free();
    return serve_main<true>(argc, argv);
}
