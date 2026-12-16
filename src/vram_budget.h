// Kurhah: the device memory an engine plans with, and what it keeps free for the allocations that come after its plan.
//
// The expert cache takes the VRAM that is free once the model, the window's block and its first graph are allocated, minus a
// reserve. The reserve was a fixed 450 MiB (300 for Ornith and DeepSeek), measured on the RTX 3090; on an 11 GB card the
// allocations made after the fill (the graphs of the other window sizes, the cuBLAS handle of the fast prompt path, the prompt
// path's kernels loaded on first use) found nothing left (2026-10-28, RTX 2080 Ti: "q35 prefill: cublasCreate"). The reserve is
// now the sum of those allocations, each measured at load when it can be and estimated otherwise (VramRuntime), plus a floor
// proportional to the card; ExpertCache::make_room() gives cache granules back to the device when an allocation still finds
// too little, so a request never fails for memory the cache holds.
//
// Labels as in the plans: [MES] measured in this process, [EST] computed from the geometry or a measurement elsewhere.
// Test-only knob: KURHAH_VRAM_EMULATE_MIB=<n> makes the process run as on a card with n MiB free at load (vram_free()).
#pragma once
#include <cstdint>
#include <functional>
#include <string>

namespace kurhah {

// cudaMemGetInfo's free bytes. With KURHAH_VRAM_EMULATE_MIB=<n> the first call allocates a ballast that leaves n MiB free
// (kept until the process exits), so every later measure and allocation sees the smaller card. The device's total is read
// from vram_total(): the card minus the ballast.
uint64_t vram_free();
uint64_t vram_total();
uint64_t vram_ballast();   // bytes of the emulation's ballast (0 without the knob)

// The floor of the reserve: driver, fragmentation, the allocations nobody counts (streams, events, the library handles' own
// state, a desktop's growth). 64 MiB + 0.5 % of the card's memory (24 GiB: 187 MiB; 11 GiB: 120 MiB): on the RTX 3090 the
// whole session after the fill (graphs, an 8192-token fast prompt, cuBLAS) grew the device by 94 MiB (Ornith, 2026-10-28).
uint64_t vram_floor(uint64_t total);

// What a window allocates on the device after its expert cache is filled; the cache is sized from the free memory minus
// total(). Every line is filled by the window before ExpertCache::fill_cache().
struct VramRuntime {
    uint64_t floor = 0;          // vram_floor()
    uint64_t graphs = 0;         // the graphs instantiated later: the other window sizes at graph_each, the small ones (commits,
                                 // the drafter's) at kSmallGraph
    uint64_t blas = 0;           // the cuBLAS handle and its first kernels (fast prompt path) [MES: created before the fill]
    uint64_t kernels = 0;        // the prompt path's kernels and buffers outside the lent region, loaded on first use [EST]
    uint64_t graph_each = 0;     // [MES] one window graph (record(1) instantiated a second time)
    int windows_later = 0, small_later = 0;   // graphs counted in `graphs`
    bool measured = false;       // graphs and cuBLAS measured by the window (false: a plan's estimate)
    uint64_t total() const { return floor + graphs + blas + kernels; }
    std::string text() const;    // one line: the total and its parts
};

// The reserve the cache leaves free: override_mib >= 0 (--reserve-mib, KURHAH_RESERVE_MIB) replaces the derived total.
uint64_t vram_reserve(const VramRuntime& r, int64_t override_mib);

// A model plan's estimate, before the window measures anything: the floor of a card of `total` bytes, `windows_later` window
// graphs of `graph_each` bytes and `small_later` small ones, a cuBLAS handle of kBlasEst when `blas`, the prompt path's `kernels`.
constexpr uint64_t kBlasEst = 16ull << 20;   // a cuBLAS handle: 10 MiB measured on the RTX 3090
// A graph of one layer or less (a commit, a drafter step): the driver's 2 MiB granule. A whole-model window graph is measured:
// 14 MiB for Ornith and Qwen3.8 on the RTX 3090 (2026-10-28), ~2.8 KB a node.
constexpr uint64_t kSmallGraph = 2ull << 20;
VramRuntime vram_runtime_estimate(uint64_t total, int windows_later, int small_later, uint64_t graph_each, bool blas, uint64_t kernels);

// ---- planning arithmetic (no device: tools/vram_budget_check.cpp tests these) ----

// The graphs still to come: `windows` window graphs of `each` bytes (at least kSmallGraph when the measure said 0) and `small`
// small graphs of kSmallGraph.
uint64_t vram_graphs_later(uint64_t each, int windows, int small);

// Lazily backed K/V: the largest context (cells) whose `arrays` arrays of `cell_bytes` per cell fit in `granules` granules of
// `gran` bytes (each array is a whole number of granules); at most `max_cells`.
int64_t kv_cells_for_granules(uint64_t granules, int arrays, uint64_t cell_bytes, uint64_t gran, int64_t max_cells);

// The prompt path's chunk: `chunk` rows halved while bytes_for(rows) exceeds `room`, down to `min_rows`; 0 when even that does
// not fit.
int64_t fit_chunk(int64_t chunk, int64_t min_rows, uint64_t room, const std::function<uint64_t(int64_t)>& bytes_for);

}  // namespace kurhah
