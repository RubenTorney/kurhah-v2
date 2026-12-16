#include "ram_plan.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>

#include "platform/platform.h"

namespace kurhah {

namespace {
double gib(uint64_t b) { return (double) b / 1073741824.0; }

}  // namespace

MemInfo read_meminfo() {
    const plat::SysMem s = plat::sys_memory();   // src/platform: /proc/meminfo + cgroup v2 on Linux, GlobalMemoryStatusEx + job object on Windows
    MemInfo m;
    m.total = s.total;
    m.available = s.available;
    m.cgroup_max = s.limit_max;
    m.cgroup_free = s.limit_free;
    return m;
}

uint64_t auto_budget(uint64_t available, uint64_t cgroup_free, uint64_t headroom) {
    const uint64_t room = cgroup_free ? std::min(available, cgroup_free) : available;
    return room > headroom ? room - headroom : 0;
}

uint64_t clamp_fixed_budget(uint64_t budget, uint64_t usable, std::string* why) {
    const uint64_t cap = usable > kClampMargin ? usable - kClampMargin : 0;
    if (budget <= cap) return budget;
    if (why) {
        char w[200];
        std::snprintf(w, sizeof w, " [clamped from %.1f to %.1f GiB: %.1f GiB usable now (MemAvailable, cgroup room applied) - %.1f GiB margin]",
                      gib(budget), gib(cap), gib(usable), gib(kClampMargin));
        *why += w;
    }
    return cap;
}

uint64_t full_plan_bytes(const TierOptions& o, const PlanInputs& in) {
    uint64_t arena = 0;
    for (int64_t l = 0; l < in.n_layer; ++l) arena += in.blob[(size_t) l] * (uint64_t) in.n_expert;
    return in.embed_bytes + in.ring_bytes + in.mapped_bytes + in.process_bytes + ((uint64_t) std::max<int64_t>(0, o.floor_mib) << 20) + arena;
}

bool needs_auto_budget(const TierOptions& o, const PlanInputs& in, const MemInfo& mem) {
    if (o.budget_set) return false;
    const uint64_t head = (uint64_t) (std::max(0.0, o.headroom_gib) * 1073741824.0);
    return auto_budget(mem.available, mem.cgroup_max ? mem.cgroup_free : 0, head) < full_plan_bytes(o, in);
}

double read_memory_psi() { return plat::memory_pressure_pct(); }

std::string process_memory_text() { return plat::process_memory_text(); }

void TierOptions::read_env() {
    auto env = [](const char* n) -> const char* { const char* v = std::getenv(n); return v && *v ? v : nullptr; };
    if (const char* v = env("KURHAH_RAM_BUDGET_GIB")) {
        budget_set = true;
        if (std::strcmp(v, "auto") == 0) budget_auto = true;
        else budget_gib = std::atof(v);
    }
    if (const char* v = env("KURHAH_RAM_FLOOR_MIB")) floor_mib = std::atoll(v);
    if (const char* v = env("KURHAH_RAM_PROFILE")) profile = v;       // the tools that take the profile later: the ranking for the cold set
    if (const char* v = env("KURHAH_CACHE_QUOTA")) cache_quota = v;
    if (const char* v = env("KURHAH_RAM_HEADROOM_GIB")) headroom_gib = std::atof(v);
    if (const char* v = env("KURHAH_DISK_RING")) ring_slots = std::atoi(v);
    if (const char* v = env("KURHAH_DISK_DEPTH")) depth = std::atoi(v);
    if (const char* v = env("KURHAH_DISK_RESERVE")) reserve = std::atoi(v);
    if (const char* v = env("KURHAH_DISK_URING")) io_uring = std::atoi(v) != 0;
    if (const char* v = env("KURHAH_DISK_DIRECT")) direct_read = std::atoi(v) != 0;
    if (const char* v = env("KURHAH_DISK_SWAPIN")) swapin = std::atoi(v) != 0;
    if (const char* v = env("KURHAH_DISK_PROMOTE")) promote = std::atoi(v) != 0;
    if (const char* v = env("KURHAH_DISK_EXCL")) excl = std::atoi(v) != 0;
    if (const char* v = env("KURHAH_DISK_GPU")) gpu_cold = std::atoi(v) != 0;
    if (const char* v = env("KURHAH_DISK_SPEC")) spec_min = std::atof(v);
    if (const char* v = env("KURHAH_DISK_SPEC_CAP")) spec_cap = std::atoi(v);
    if (const char* v = env("KURHAH_ARENA_DROP_CACHE")) drop_cache = std::atoi(v) != 0;
    if (const char* v = env("KURHAH_ARENA_LOAD")) {
        if (std::strcmp(v, "buffered") == 0) load_mode = 1;
        else if (std::strcmp(v, "mmap") == 0) load_mode = 2;
        else load_mode = 0;
    }
}

std::vector<std::pair<uint16_t, uint16_t>> read_strp(const std::string& path, int64_t n_layer, int64_t n_expert, bool kurhah_only) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("cannot open the expert profile " + path);
    char magic[4];
    uint32_t hdr[5];
    if (std::fread(magic, 1, 4, f) != 4 || (std::memcmp(magic, "CHRP", 4) != 0 && (kurhah_only || std::memcmp(magic, "STRP", 4) != 0)) || std::fread(hdr, 4, 5, f) != 5 ||
        hdr[0] != 1 || hdr[1] != (uint32_t) n_layer || hdr[2] != (uint32_t) n_expert || hdr[4] > hdr[3]) {
        std::fclose(f);
        throw std::runtime_error(std::string("not a version-1 ") + (kurhah_only ? "CHRP" : "CHRP or STRP") + " profile for this model: " + path);
    }
    std::vector<uint16_t> raw((size_t) hdr[4] * 2);
    const bool full = std::fread(raw.data(), 2, raw.size(), f) == raw.size();
    std::fclose(f);
    if (!full) throw std::runtime_error("truncated expert profile " + path);
    std::vector<std::pair<uint16_t, uint16_t>> out;
    out.reserve(hdr[4]);
    for (size_t i = 0; i < hdr[4]; ++i) {
        if (raw[2 * i] >= n_layer || raw[2 * i + 1] >= n_expert) throw std::runtime_error("expert profile pair out of range");
        out.emplace_back(raw[2 * i], raw[2 * i + 1]);
    }
    return out;
}

std::vector<int> read_quota(const std::string& path, int64_t n_layer) {
    std::FILE* q = std::fopen(path.c_str(), "r");
    if (!q) throw std::runtime_error("cannot open the cache quota file " + path);
    std::vector<int> v((size_t) n_layer);
    for (int64_t l = 0; l < n_layer; ++l) {
        long long x = 0;
        if (std::fscanf(q, "%lld", &x) != 1 || x < 0) { std::fclose(q); throw std::runtime_error("cache quota: one count per layer"); }
        v[(size_t) l] = (int) x;
    }
    std::fclose(q);
    return v;
}

std::vector<uint8_t> choose_cold(const PlanInputs& in, const std::vector<std::pair<uint16_t, uint16_t>>& rank,
                                 const std::vector<int>& min_per_layer, uint64_t resident_bytes) {
    const size_t n = (size_t) (in.n_layer * in.n_expert);
    std::vector<uint8_t> warm(n, 0), cold(n, 1);
    // the full order: the profile's, then whatever it does not rank
    std::vector<uint8_t> ranked(n, 0);
    std::vector<std::pair<uint16_t, uint16_t>> order = rank;
    for (const auto& [l, e] : rank) ranked[(size_t) l * in.n_expert + e] = 1;
    for (int64_t l = 0; l < in.n_layer; ++l)
        for (int64_t e = 0; e < in.n_expert; ++e)
            if (!ranked[(size_t) (l * in.n_expert + e)]) order.emplace_back((uint16_t) l, (uint16_t) e);
    std::vector<int> per((size_t) in.n_layer, 0);
    uint64_t used = 0;
    for (const auto& [l, e] : order) {   // 1. every layer's minimum, best ranked first
        if (per[l] >= min_per_layer[l] || used + in.blob[l] > resident_bytes) continue;
        warm[(size_t) l * in.n_expert + e] = 1;
        ++per[l];
        used += in.blob[l];
    }
    for (const auto& [l, e] : order) {   // 2. then by rank
        const size_t i = (size_t) l * in.n_expert + e;
        if (warm[i] || used + in.blob[l] > resident_bytes) continue;
        warm[i] = 1;
        used += in.blob[l];
    }
    for (size_t i = 0; i < n; ++i) cold[i] = !warm[i];
    return cold;
}

RamPlan make_ram_plan(const TierOptions& o, const PlanInputs& in, const MemInfo& mem,
                      const std::vector<std::pair<uint16_t, uint16_t>>& rank, const std::vector<int>& quota) {
    RamPlan p;
    if (!o.budget_set) return p;
    p.active = true;
    p.usable_ram = mem.usable();
    p.floor = (uint64_t) std::max<int64_t>(0, o.floor_mib) << 20;
    p.embed = in.embed_bytes;
    p.ring = in.ring_bytes;
    p.mapped = in.mapped_bytes;
    p.process = in.process_bytes;
    p.ple = in.ple_bytes;
    p.n_experts = in.n_layer * in.n_expert;
    for (int64_t l = 0; l < in.n_layer; ++l) p.arena_full += in.blob[(size_t) l] * (uint64_t) in.n_expert;
    p.headroom = (uint64_t) (std::max(0.0, o.headroom_gib) * 1073741824.0);
    if (o.budget_auto) {
        p.budget = auto_budget(mem.available, mem.cgroup_max ? mem.cgroup_free : 0, p.headroom);
        char w[200];
        std::snprintf(w, sizeof w, "automatic: usable RAM %.1f GiB (MemAvailable%s) - %.1f GiB headroom for what lives outside the budget",
                      gib(p.usable_ram), mem.cgroup_max ? ", capped by the cgroup's room" : "", o.headroom_gib);
        p.why = w;
    } else {
        p.budget = (uint64_t) (o.budget_gib * 1073741824.0);
        p.budget = clamp_fixed_budget(p.budget, p.usable_ram, &p.why);
        if (!p.why.empty() && p.why[0] == ' ') p.why = "fixed by --ram-budget-gib" + p.why;
    }
    const uint64_t fixed = p.embed + p.ring + p.mapped + p.process;
    // the PLE table goes into RAM only when every expert fits beside it; the experts have the priority
    p.ple_in_ram = in.want_ple_ram && p.budget >= fixed + p.floor + p.arena_full + p.ple;
    const uint64_t held = fixed + p.floor + (p.ple_in_ram ? p.ple : 0);
    const uint64_t resident_budget = p.budget > held ? p.budget - held : 0;
    std::vector<int> minq((size_t) in.n_layer, 0);
    uint64_t min_bytes = 0;
    for (int64_t l = 0; l < in.n_layer; ++l) {
        const int q = quota.empty() ? 0 : quota[(size_t) l];
        minq[(size_t) l] = (int) std::min<int64_t>(in.n_expert, std::max<int64_t>(o.min_quota, (int64_t) std::ceil(o.min_quota_frac * q)));
        min_bytes += (uint64_t) minq[(size_t) l] * in.blob[(size_t) l];
    }
    if (resident_budget < min_bytes) {
        p.refused = true;
        char b[512];
        std::snprintf(b, sizeof b,
                      "the RAM budget of %.1f GiB leaves %.1f GiB for the experts (after %.2f GiB of fixed buffers and %.2f GiB of floor), "
                      "less than the %.1f GiB the per-layer minimum quota needs",
                      gib(p.budget), gib(resident_budget), gib(fixed), gib(p.floor), gib(min_bytes));
        p.refusal = b;
        return p;
    }
    p.experts_ram = std::min(resident_budget, p.arena_full);
    const uint64_t need = held + p.experts_ram;
    if (p.usable_ram < need) {
        p.refused = true;
        char b[512];
        std::snprintf(b, sizeof b, "the plan needs %.1f GiB of RAM and %.1f GiB are available (MemAvailable%s)", gib(need),
                      gib(p.usable_ram), mem.cgroup_max ? ", cgroup limit applied" : "");
        p.refusal = b;
        return p;
    }
    p.outside = p.usable_ram > need ? p.usable_ram - need : 0;
    if (resident_budget >= p.arena_full) {
        p.cold.assign((size_t) p.n_experts, 0);
    } else {
        p.cold = choose_cold(in, rank, minq, resident_budget);
    }
    p.warm_per_layer.assign((size_t) in.n_layer, 0);
    uint64_t warm_bytes = 0;
    for (int64_t l = 0; l < in.n_layer; ++l)
        for (int64_t e = 0; e < in.n_expert; ++e) {
            if (p.cold[(size_t) (l * in.n_expert + e)]) { ++p.n_cold; p.cold_bytes += in.blob[(size_t) l]; }
            else { ++p.n_warm; ++p.warm_per_layer[(size_t) l]; warm_bytes += in.blob[(size_t) l]; }
        }
    p.experts_ram = warm_bytes;
    return p;
}

std::string RamPlan::text() const {
    if (!active) return "";
    char b[400];
    std::string s = "kurhah RAM plan (computed before the expert arena is allocated)\n";
    auto line = [&](const char* what, uint64_t bytes, const char* note) {
        std::snprintf(b, sizeof b, "  %-34s %8.2f GiB  %s\n", what, gib(bytes), note);
        s += b;
    };
    line("budget", budget, "");
    if (const char* app = std::getenv("KURHAH_RAM_BUDGET_WHY"); app && *app && why.rfind("automatic", 0) != 0) {
        s += "    chosen by the application: ";   // kurhah_app/ram_budget.py (data/ram-budgets.json)
        s += app;
        s += "\n";
    }
    if (!why.empty()) s += "    " + why + "\n";
    line("  token embedding (pinned)", embed, "fixed buffer");
    line("  disk staging ring (pinned)", ring, "fixed buffer");
    line("  mapped host buffers", mapped, "fixed buffer");
    line("  process + CUDA allowance", process, "fixed, assumed: checked at the ready line");
    line("  floor", floor, "left free");
    if (ple_in_ram) line("  PLE table (copied into RAM)", ple, "fits beside every expert");
    else line("  PLE table", 0, "stays mapped from the model file (page cache, outside the budget)");
    line("  resident experts", experts_ram, "");
    if (refused) {
        s += "  REFUSED: " + refusal + "\n";
        return s;
    }
    std::snprintf(b, sizeof b, "  experts: %lld resident, %lld cold of %lld (%.2f GiB read from the disk on demand); MemAvailable %.1f GiB\n",
                  (long long) n_warm, (long long) n_cold, (long long) n_experts, gib(cold_bytes), gib(usable_ram));
    s += b;
    if (outside < headroom) {
        std::snprintf(b, sizeof b, "  WARNING: the plan leaves %.1f GiB of the usable RAM to what lives outside the budget (mapped model pages, "
                      "driver, application), under the %.1f GiB headroom: those pages may be reclaimed during a prompt\n", gib(outside), gib(headroom));
        s += b;
    }
    if (n_cold == 0) s += "  verdict: every expert is resident, no disk read in steady state\n";
    else s += "  verdict: cold experts are read from the model files (O_DIRECT) into the staging ring and computed on the CPU\n";
    return s;
}

}  // namespace kurhah
