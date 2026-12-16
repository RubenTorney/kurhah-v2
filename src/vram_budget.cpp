#include "vram_budget.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <stdexcept>

namespace kurhah {

namespace {
constexpr double kMiB = 1048576.0;
uint64_t g_ballast = 0;
uint64_t g_total = 0;

void mem_info(size_t& f, size_t& t) {
    if (cudaMemGetInfo(&f, &t) != cudaSuccess) {
        (void) cudaGetLastError();
        throw std::runtime_error("cudaMemGetInfo failed");
    }
}

void emulate_once() {
    static std::once_flag once;
    std::call_once(once, [] {
        size_t f = 0, t = 0;
        mem_info(f, t);
        g_total = t;
        const char* v = std::getenv("KURHAH_VRAM_EMULATE_MIB");
        if (!v || std::atoll(v) <= 0) return;
        const uint64_t want = (uint64_t) std::atoll(v) << 20;
        if (f <= want) {
            std::fprintf(stderr, "kurhah vram: KURHAH_VRAM_EMULATE_MIB=%s: only %.0f MiB free, nothing to emulate\n", v, f / kMiB);
            return;
        }
        void* p = nullptr;
        uint64_t b = f - want;
        while (b > (64ull << 20) && cudaMalloc(&p, b) != cudaSuccess) {   // a fragmented device: a little less each try
            (void) cudaGetLastError();
            b -= 32ull << 20;
        }
        if (!p) return;
        g_ballast = b;   // never freed: the process runs as on the smaller card, whose size is the rest
        g_total = t > b ? t - b : t;
        mem_info(f, t);
        std::fprintf(stderr, "kurhah vram: emulating a card with %.0f MiB free (ballast %.0f MiB, KURHAH_VRAM_EMULATE_MIB)\n", f / kMiB, b / kMiB);
    });
}
}  // namespace

uint64_t vram_free() {
    emulate_once();
    size_t f = 0, t = 0;
    mem_info(f, t);
    return f;
}

uint64_t vram_total() {
    emulate_once();
    return g_total;
}

uint64_t vram_ballast() { return g_ballast; }

uint64_t vram_floor(uint64_t total) { return (64ull << 20) + total / 200; }

std::string VramRuntime::text() const {
    char b[400];
    const char* tag = measured ? "[MES]" : "[EST]";
    std::snprintf(b, sizeof b, "%.0f MiB = floor %.0f + graphs %.0f (%d windows later x %.1f MiB %s, %d small x %.0f) + cuBLAS %.0f %s + prompt kernels %.0f [EST]",
                  total() / kMiB, floor / kMiB, graphs / kMiB, windows_later, graph_each / kMiB, tag, small_later, kSmallGraph / kMiB,
                  blas / kMiB, tag, kernels / kMiB);
    return b;
}

uint64_t vram_reserve(const VramRuntime& r, int64_t override_mib) {
    if (const char* v = std::getenv("KURHAH_RESERVE_MIB")) override_mib = std::atoll(v);
    return override_mib >= 0 ? (uint64_t) override_mib << 20 : r.total();
}

VramRuntime vram_runtime_estimate(uint64_t total, int windows_later, int small_later, uint64_t graph_each, bool blas, uint64_t kernels) {
    VramRuntime r;
    r.floor = vram_floor(total);
    r.graph_each = graph_each;
    r.windows_later = std::max(0, windows_later);
    r.small_later = std::max(0, small_later);
    r.graphs = vram_graphs_later(graph_each, r.windows_later, r.small_later);
    r.blas = blas ? kBlasEst : 0;
    r.kernels = kernels;
    return r;
}

uint64_t vram_graphs_later(uint64_t each, int windows, int small) {
    return (uint64_t) std::max(0, windows) * std::max(each, kSmallGraph) + (uint64_t) std::max(0, small) * kSmallGraph;
}

int64_t kv_cells_for_granules(uint64_t granules, int arrays, uint64_t cell_bytes, uint64_t gran, int64_t max_cells) {
    if (arrays <= 0 || cell_bytes == 0 || gran == 0) return max_cells;
    const uint64_t per_array = granules / (uint64_t) arrays;   // whole granules under each array
    return std::min<int64_t>(max_cells, (int64_t) (per_array * gran / cell_bytes));
}

int64_t fit_chunk(int64_t chunk, int64_t min_rows, uint64_t room, const std::function<uint64_t(int64_t)>& bytes_for) {
    int64_t r = std::max<int64_t>(1, chunk);
    min_rows = std::max<int64_t>(1, std::min(min_rows, r));
    while (r > min_rows && bytes_for(r) > room) r = std::max(min_rows, r / 2);
    return bytes_for(r) <= room ? r : 0;
}

}  // namespace kurhah
