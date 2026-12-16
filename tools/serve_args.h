// kurhah-serve command line helpers: strict numbers with ranges, JSON string escaping, the options the product knows.
// Header only, no CUDA: tools/serve_args_check.cpp tests it.
#pragma once
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <cctype>
#include <cstdint>
#include <set>
#include <string>

namespace kurhah::args {

struct Error : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// JSON string body (no quotes): quote, backslash and every control character escaped, so any message is valid JSON.
inline std::string json_escape(const std::string& v) {
    std::string o;
    o.reserve(v.size() + 8);
    for (const char ch : v) {
        const unsigned char c = (unsigned char) ch;
        switch (c) {
            case '"': o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n"; break;
            case '\r': o += "\\r"; break;
            case '\t': o += "\\t"; break;
            case '\b': o += "\\b"; break;
            case '\f': o += "\\f"; break;
            default:
                if (c < 0x20) { char b[8]; std::snprintf(b, sizeof b, "\\u%04x", c); o += b; }
                else o += ch;
        }
    }
    return o;
}

// Ranges of options whose value would be undefined or meaningless outside them (the Python schemas.py bounds are tighter).
struct Range { const char* opt; long long lo, hi; };
inline const Range* range_of(const std::string& opt) {
    static const Range t[] = {
        {"--prefetch", 0, 32},         // the prefetch lists hold 32 slots per layer (1u << ks in kernels.cu)
        {"--spec", 0, 64},             {"--lookup", 0, 64},           {"--eager-drafts", 0, 64},
        {"--stage-rows", 1, 64},       {"--swaps", 0, 1 << 20},       {"--spares", 0, 1024},
        {"--land", 0, 1024},           {"--land-misses", 0, 1024},    {"--cpu-workers", 0, 1024},
        {"--cpu-count", 0, 1024},      {"--max-cells", 0, 1LL << 40}, {"--kv-init-cells", 0, 1LL << 40},
        {"--reserve-mib", 0, 1 << 24}, {"--prefill-min", 0, 1LL << 40}, {"--prefill-chunk", 1, 1LL << 40},
        {"--prefill-ring", 1, 4096},   {"--cpu-share", 0, 100},       {"--min-p", 0, 1},
        {"--min-cum", 0, 1},           {"--mtp-min-p", 0, 1},         {"--decay", 0, 1},
        {"--tail-skip", 0, 64},        {"--disk-ring", 0, 1 << 20},   {"--disk-depth", 0, 1 << 20},
        {"--precapture-graphs", 0, 1},   // 0 or 1: the window graphs recorded at load (opt-in)
    };
    for (const Range& r : t) if (opt == r.opt) return &r;
    return nullptr;
}

inline long long as_ll(const std::string& opt, const char* v) {
    errno = 0;
    char* end = nullptr;
    const long long x = std::strtoll(v, &end, 10);
    if (end == v || *end != '\0' || errno == ERANGE) throw Error(opt + ": '" + v + "' is not an integer");
    if (const Range* r = range_of(opt))
        if (x < r->lo || x > r->hi) throw Error(opt + ": " + v + " is out of range [" + std::to_string(r->lo) + ", " + std::to_string(r->hi) + "]");
    return x;
}
inline int as_int(const std::string& opt, const char* v) {
    const long long x = as_ll(opt, v);
    if (x < INT_MIN || x > INT_MAX) throw Error(opt + ": " + v + " does not fit an int");
    return (int) x;
}
inline double as_f(const std::string& opt, const char* v) {
    errno = 0;
    char* end = nullptr;
    const double x = std::strtod(v, &end);
    if (end == v || *end != '\0' || errno == ERANGE || !std::isfinite(x)) throw Error(opt + ": '" + v + "' is not a finite number");
    if (const Range* r = range_of(opt))
        if (x < (double) r->lo || x > (double) r->hi) throw Error(opt + ": " + v + " is out of range [" + std::to_string(r->lo) + ", " + std::to_string(r->hi) + "]");
    return x;
}

// Options that take no value.
inline bool is_bare(const std::string& a) { return a == "--ds-dspark"; }

// Every option some engine of the product takes (the three serve loops and kurhah_app/schemas.py): one an engine does not use
// is skipped with its value, as before; anything else is a typo and an error.
inline bool is_product_option(const std::string& a) {
    static const char* const t[] = {
        "--arch", "--max-cells", "--profile", "--reserve-mib", "--kv-init-cells", "--swaps", "--spares", "--land", "--predict",
        "--predict-stats", "--prefetch", "--cpu-share", "--cpu-workers", "--cpu-count", "--overlap", "--cpu-split", "--publish",
        "--profile-save", "--trace-routing", "--trace-topn", "--decay", "--mtp", "--spec", "--lookup", "--min-p", "--min-cum",
        "--eager-drafts", "--mtp-window", "--tail-skip", "--miss-skip-tau", "--miss-skip-table", "--miss-skip-exact-first",
        "--miss-skip-renorm", "--miss-skip-cap", "--miss-skip-min-layer", "--miss-skip-land", "--miss-skip-keep", "--subst-table",
        "--subst-forbid", "--subst-w", "--subst-renorm", "--stage-rows", "--land-misses", "--cpu-table", "--prefill-min", "--vision",
        "--ds-prefill-compact", "--ds-prefill-fast", "--fast-prefill", "--fast-prefill-min", "--exact-prefill", "--ple-ram",
        "--prefill-chunk", "--prefill-ring", "--cache-quota", "--cache-slots", "--policy", "--ram-budget-gib", "--ram-floor-mib",
        "--ram-headroom-gib", "--disk-ring", "--disk-depth", "--disk-reserve", "--disk-uring", "--disk-swapin", "--disk-promote",
        "--disk-excl", "--disk-gpu", "--disk-spec", "--disk-spec-cap", "--ds-dspark-gguf", "--ds-dspark-slots", "--ds-dspark-max",
        "--ds-dspark-block", "--ds-dspark-resident", "--ds-dspark-land", "--ds-dspark-cost", "--arena-load", "--control-vector",
        "--control-vector-scaled", "--control-vector-layer-range", "--cvec-mode", "--cvec-dir", "--cvec-capture", "--kv-cache",
        "--mtp-min-p", "--mtp-vocab", "--mtp-vocab-file", "--spec-adapt", "--miss-spare", "--fast-prefill", "--lookup-guard", "--arena-drop-cache",
        "--lookup-adapt",   // the dense Qwen3.8-27B engine reads it (lookup_adapt in schemas.py); the other engines skip it with its value
        "--precapture-graphs",
        "--tarkh-experts", "--router-steer-alpha", "--router-steer-pin", "--router-steer-ent-lo", "--router-steer-ent-hi",
        "--router-steer-min-layer", "--sam-draft", "--sam-min-match", "--sam-edit", "--ds-dspark-hazard",
    };
    for (const char* o : t) if (a == o) return true;
    return false;
}

// The quantization tags of a file name ("...-IQ3_S-IQ3_XXS-00001-of-00003.gguf" -> {iq3_s, iq3_xxs}), lower case, sorted.
inline std::set<std::string> quant_tags(const std::string& path) {
    std::string base = path.substr(path.find_last_of("/\\") == std::string::npos ? 0 : path.find_last_of("/\\") + 1);
    for (char& c : base) c = (char) std::tolower((unsigned char) c);
    std::set<std::string> out;
    for (size_t b = 0; b <= base.size();) {
        size_t e = base.find_first_of("-.", b);
        if (e == std::string::npos) e = base.size();
        const std::string t = base.substr(b, e - b);
        b = e + 1;
        bool q = t.size() >= 2 && (t[0] == 'q' || (t[0] == 'i' && t[1] == 'q')) && std::isdigit((unsigned char) t[t[0] == 'q' ? 1 : 2]);
        for (char c : t) q = q && (std::isalnum((unsigned char) c) || c == '_');
        if (q || t == "f16" || t == "bf16" || t == "mxfp4" || t == "nvfp4") out.insert(t);
    }
    return out;
}
// "" when the profile file name and the model file name agree, or either names no quantization; else a sentence for the log.
// The profile (CHRP/STRP v1) carries no model fingerprint, only the geometry the engine checks: it ranks which experts stay
// resident, never the arithmetic, so a profile built for another quantization of the same model is a placement hint, not an error.
inline std::string profile_quant_warning(const std::string& model_path, const std::string& profile_path) {
    const std::set<std::string> m = quant_tags(model_path), p = quant_tags(profile_path);
    if (m.empty() || p.empty() || m == p) return "";
    auto join = [](const std::set<std::string>& x) { std::string r; for (const auto& t : x) r += (r.empty() ? "" : "+") + t; return r; };
    return "kurhah: warning: the expert profile " + profile_path + " was built for " + join(p) + " but the model is " + join(m) +
           ": only the residency ranking is affected (never the arithmetic), the cache may hold less useful experts";
}

// The refusal of a request that cannot have all its cells: "" when it fits, else the message of the error event. `pos` is the
// cache's position before the request (a conversation kept with reset false), `prompt` the ids the request adds, `max_new` what
// it generates. Every generated token takes a cell, so the request fits iff pos + prompt + max_new <= cells. Without this check
// the engine reads a prompt that fills the cells step by step, finds no cell for its first token and answers "context" with no
// token (2026-11-05: 9 to 23 minutes lost per such run at 256k).
inline std::string capacity_refusal(int64_t pos, int64_t prompt, int64_t max_new, int64_t cells) {
    if (pos + prompt + max_new <= cells) return "";
    return "le prompt (" + std::to_string(pos + prompt) + " tokens) + max_tokens (" + std::to_string(max_new) +
           ") dépasse la capacité du profil (" + std::to_string(cells) + " cellules)";
}

}  // namespace kurhah::args
