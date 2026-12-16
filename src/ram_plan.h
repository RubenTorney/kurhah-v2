// Kurhah: the RAM budget and the plan that fits the routed experts into it (disk tier, docs/PLAN-TIER-DISQUE.fr.md,
// stages S0 and S1). The plan is computed and printed before the expert arena is allocated; it is refused (nothing
// allocated) when the budget cannot hold the minimum, or when the machine does not have the memory it needs.
//
// Accounting (everything the process holds in RAM, in the order the plan prints it):
//   fixed buffers   the token embedding (pinned), the disk tier's staging ring, the mapped host buffers, the process
//                   and CUDA allowance (measured at the ready line: the plan prints the allowance it assumed)
//   PLE table       28.8 GiB for the IQ3_S pack; copied into RAM only when the experts fit entirely with it; otherwise it
//                   stays mapped from the model file (page cache: reclaimable, outside the budget, said in the plan)
//   floor           headroom left under the budget (--ram-floor-mib)
//   resident experts  the budget's remainder, chosen by profile rank with a per-layer minimum quota; the others are cold
// Fixed buffers and the staging ring are counted apart from the expert residency.
#pragma once
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace kurhah {

struct MemInfo {
    uint64_t total = 0;        // MemTotal
    uint64_t available = 0;    // MemAvailable
    uint64_t cgroup_max = 0;   // memory.max of the process's cgroup (0: none)
    uint64_t cgroup_free = 0;  // memory.max - memory.current (0 with no limit)
    // what this process can still count on: MemAvailable, and the cgroup's room when it has a limit
    uint64_t usable() const { return (cgroup_max && cgroup_free < available) ? cgroup_free : available; }
};
MemInfo read_meminfo();
// The automatic budget: what the process can count on (MemAvailable, and the cgroup's room when `cgroup_free` > 0) minus the
// headroom left for what lives OUTSIDE the budget (the model file's mapped pages, the CUDA driver beyond its allowance, the
// application). The headroom comes off the cgroup's room too: min(MemAvailable - headroom, cgroup room) handed a 60 GiB scope
// its whole room and the mapped pages were reclaimed during every prompt (reports/measurements/2026-10-30-ram-budgets).
uint64_t auto_budget(uint64_t available, uint64_t cgroup_free, uint64_t headroom);
// A fixed budget (--ram-budget-gib) above the usable RAM minus kClampMargin is lowered to it, and `why` (when given) says so:
// the plan then always fits instead of being refused at load. The margin covers what the plan allocates beside the budget.
constexpr uint64_t kClampMargin = 512ull << 20;
uint64_t clamp_fixed_budget(uint64_t budget, uint64_t usable, std::string* why);
// /proc/pressure/memory, "some avg10" in percent; < 0 when unreadable
double read_memory_psi();
// One line: this process's resident anonymous / file / pinned memory and MemAvailable (the plan's figures to compare with)
std::string process_memory_text();

struct TierOptions {
    bool budget_set = false;          // --ram-budget-gib given (a number or auto)
    bool budget_auto = false;
    double budget_gib = 0;
    double headroom_gib = 8;          // auto: MemAvailable minus this
    int64_t floor_mib = 2560;         // the arena load stops, and the plan keeps this much, under it
    int ring_slots = 96;              // the staging ring: expert slots (2 MB each)
    int depth = 8;                    // reads in flight (one read = one matrix of an expert)
    int reserve = 2;                  // of those, kept for the reads a layer waits on (the others: speculative)
    int load_mode = 0;                // arena load: 0 O_DIRECT (buffered + fadvise fallback), 1 buffered + fadvise, 2 mapped memcpy (the previous loader)
    bool drop_cache = false;          // arena load: fadvise(DONTNEED) on the model files once the copy is done (--arena-drop-cache, KURHAH_ARENA_DROP_CACHE=1)
    bool io_uring = true;             // false: one I/O thread with pread
    bool direct_read = true;          // false: the tier's reads are buffered + fadvise (tests the fallback)
    bool swapin = true;               // a cold expert the cache wants is swapped into the VRAM from the ring (--disk-swapin 0: the static cold set)
    bool promote = false;             // a cold expert that was read becomes resident in the RAM, replacing the coolest one that is not in the VRAM
    // stage S2 (docs/PLAN-TIER-DISQUE.fr.md): each piece behind its own flag
    bool excl = true;                 // the RAM holds the complement of the VRAM cache: a VRAM victim with no RAM copy is copied back (D2H); cold reads are promoted by second chance
    bool gpu_cold = true;             // a cold expert the CPU share does not take is read from the staging ring by the GPU (the same fetch as a RAM miss)
    double spec_min = 0;              // > 0: speculative cold reads of the prefetch predictor's candidates whose predicted weight is at least this
    int spec_cap = 2;                 // ... at most this many per layer
    std::string profile;              // STRP ranking of the experts (the cold set is its tail)
    std::string cache_quota;          // the VRAM cache's per-layer slots (sizes the per-layer minimum)
    double min_quota_frac = 0.5;      // [hypothesis] of a layer's VRAM quota, resident in RAM at least
    int min_quota = 64;               // ... and at least this many experts
    // from the environment (KURHAH_RAM_BUDGET_GIB, KURHAH_RAM_FLOOR_MIB, KURHAH_DISK_RING, KURHAH_DISK_DEPTH,
    // KURHAH_ARENA_LOAD=direct|buffered|mmap, KURHAH_DISK_URING=0, KURHAH_RAM_PROFILE, KURHAH_CACHE_QUOTA): the defaults of the tools
    void read_env();
    bool enabled() const { return budget_set; }
};

struct PlanInputs {
    int64_t n_layer = 0, n_expert = 0;
    std::vector<uint64_t> blob;       // per layer: one expert's bytes
    uint64_t embed_bytes = 0;         // the pinned token embedding
    uint64_t ple_bytes = 0;           // the PLE table
    bool want_ple_ram = false;
    uint64_t ring_bytes = 0;          // the staging ring (known from the options and the layer shapes)
    uint64_t mapped_bytes = 8u << 20; // the engine's mapped host buffers
    uint64_t process_bytes = 1536ull << 20;   // process + CUDA context allowance (the plan's assumption, checked at ready)
};

// What a plan that holds every expert needs inside its budget: the fixed buffers, the floor and the whole arena (no PLE copy).
uint64_t full_plan_bytes(const TierOptions& o, const PlanInputs& in);
// No --ram-budget-gib (the Qwen path loads the whole arena then): true when the whole arena and its fixed buffers do not fit
// in the usable RAM minus o.headroom_gib, so the engine must plan an automatic budget instead of loading experts until the
// cgroup reclaims its mapped pages or kills it (64 GB tier: 46.8 GiB of experts in a 60 GiB room).
bool needs_auto_budget(const TierOptions& o, const PlanInputs& in, const MemInfo& mem);

struct RamPlan {
    bool active = false;              // false: no budget, the whole arena as before
    bool refused = false;
    std::string refusal;
    uint64_t budget = 0, floor = 0, embed = 0, ring = 0, mapped = 0, process = 0, ple = 0;
    bool ple_in_ram = false;
    uint64_t arena_full = 0, experts_ram = 0, cold_bytes = 0;
    int64_t n_experts = 0, n_warm = 0, n_cold = 0;
    uint64_t usable_ram = 0;
    uint64_t outside = 0;             // usable RAM left once the plan holds what it needs: room for what lives outside the budget
    uint64_t headroom = 0;            // the headroom that room should keep (o.headroom_gib)
    std::string why;                  // how the budget was chosen (automatic rule, application's table), printed under it
    std::vector<uint8_t> cold;        // (layer, expert) -> 1 when the expert is read from the disk
    std::vector<int> warm_per_layer;
    std::string text() const;
};

// The cold set for `blob` bytes of resident experts: per-layer minimum quota first (by rank), then the rank order.
// rank: (layer, expert) pairs, best first (those missing from it come last, in (layer, expert) order).
std::vector<uint8_t> choose_cold(const PlanInputs& in, const std::vector<std::pair<uint16_t, uint16_t>>& rank,
                                 const std::vector<int>& min_per_layer, uint64_t resident_bytes);
RamPlan make_ram_plan(const TierOptions& o, const PlanInputs& in, const MemInfo& mem,
                      const std::vector<std::pair<uint16_t, uint16_t>>& rank, const std::vector<int>& quota);
// The ranked pairs of an expert profile: Kurhah's "CHRP" v1 (docs/PROFIL-EXPERTS.fr.md), or, unless kurhah_only, the legacy
// Strata-era "STRP" v1 (same layout, other magic; the Qwen path). Throws std::runtime_error when it is not one for this geometry.
std::vector<std::pair<uint16_t, uint16_t>> read_strp(const std::string& path, int64_t n_layer, int64_t n_expert, bool kurhah_only = false);
// One non-negative integer per layer, whitespace-separated.
std::vector<int> read_quota(const std::string& path, int64_t n_layer);

}  // namespace kurhah
