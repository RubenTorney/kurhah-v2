// Kurhah: the CPU's share of a layer's missed experts, computed while the GPU runs its own share.
//
// The arithmetic is Strata's CPU expert rows (iq_avx2: i-quant gate/up against Q8_K, IQ4_NL down against Q8_0) and
// ggml's Q2_0 down, through the narrow ABI in native/cpu_experts.cpp (vendored for Pluton, provenance in
// third_party/README.md). Every token is computed alone (one-token kernels), so a row's result does not depend on the
// other rows of its window. A CPU-computed expert does not round like the GPU kernel: with a CPU share the output is
// the model's, not bit-identical to the all-GPU path (Strata's default makes the same trade).
#pragma once
#include <atomic>
#include <cstdint>
#include <functional>
#include <thread>
#include <vector>

#include "arena.h"

namespace kurhah {

class CpuPool {
public:
    explicit CpuPool(int workers);   // workers besides the calling thread, which takes tasks too
    ~CpuPool();
    CpuPool(const CpuPool&) = delete;
    CpuPool& operator=(const CpuPool&) = delete;
    // Runs fn(0..n) over the workers and the caller; returns when all are done. Not reentrant.
    void run(int n, const std::function<void(int)>& fn);
    int threads() const { return (int) workers_.size() + 1; }
    static void pin_caller();   // the host thread on core 0
    // Workers spin while active (a window is being served) and sleep otherwise.
    void set_active(bool on);

private:
    void loop();
    std::vector<std::thread> workers_;
    std::atomic<uint64_t> gen_{0};
    std::atomic<int> next_{0}, done_{0};
    std::atomic<bool> stop_{false}, active_{false};
    int n_ = 0;
    const std::function<void(int)>* fn_ = nullptr;
};

// One layer's CPU experts: for each (row t, slot j) entry of `ids` (n_rows x k) whose expert `pick(e)` selects, the
// expert's output for row t's activation x[t] is written to out[(t * k + j) * n_embd ...]. Entries are grouped by
// expert, so an expert's weights stream once for its rows.
// Where an expert's three matrices are: the gate rows at `gate`, the up rows at gate + up_off, the down rows at `down`.
// An arena blob is contiguous (up_off = gate_bytes, down = gate + gate_bytes + up_bytes); a cold expert is read from the
// disk tier's ring, where the matrices sit in three areas (gate < up < down in memory). The arithmetic is the same.
struct ExpertSrc {
    const uint8_t* gate = nullptr;
    size_t up_off = 0;
    const uint8_t* down = nullptr;
};
// `src` (may be null: every picked expert is in the arena) gives the matrices of an expert; it is asked for the experts
// `pick` selects only.
void cpu_layer_experts(CpuPool& pool, const ExpertArena& A, int64_t layer, const float* x, const int32_t* ids,
                       int n_rows, int k, int64_t n_embd, int64_t n_ff, const std::function<bool(int32_t)>& pick,
                       float* out, const std::function<ExpertSrc(int32_t)>* src = nullptr);

}  // namespace kurhah
