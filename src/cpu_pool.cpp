#include <thread>
#include "cpu_pool.h"
#include "platform/platform.h"

#include <immintrin.h>
#include <cstdlib>

#include <algorithm>
#include <vector>
#include <atomic>
#include <map>

#include "strata/kernels/cpu/iq_avx2.hpp"

// native/cpu_experts.cpp (the hetero-infer repository's narrow CPU ABI over Strata's iq_avx2 rows, MIT)
extern "C" {
void hx_cpu_quant_x(const float* x, void* q);   // 2560 floats -> Q8_K
void hx_cpu_quant_h(const float* x, void* q);   // 640 floats -> Q8_0
void hx_cpu_gu(int type, const uint8_t* blob, size_t row, size_t up, int lo, int count, const void* act, float* out);
void hx_cpu_down(int type, const uint8_t* blob, size_t row, size_t down, int lo, int count, const void* act, float* out);
void hx_cpu_down_iq4nl_multi(const uint8_t* w, size_t row, int lo, int count, const void* const* acts, int nt,
                             float* const* outs);
void hx_cpu_down_q2_multi(const uint8_t* blob, size_t row, size_t down, int lo, int count, const void* const* acts,
                          int nt, float* const* outs);
}

namespace kurhah {

namespace {
// The gate/up rows' decode: Strata's Zen 3 one (kIq256Zen3) by default, the same bits as the plain one for the same
// token and width (iq_avx2.cpp); KURHAH_IQ_VARIANT picks another (0 plain, 1 gather) for checks and benches.
int gu_variant() {
    static const int v = std::getenv("KURHAH_IQ_VARIANT") ? std::atoi(std::getenv("KURHAH_IQ_VARIANT"))
                                                           : strata::kernels::cpu::kIq256Zen3;
    return v;
}
// One thread per physical core: logical CPUs 0..cores-1 are distinct cores on this machine (lscpu); the host thread
// takes core 0 and worker i core i + 1, as Strata's pool does (pool.hpp). KURHAH_NO_PIN=1 leaves placement to the OS.
void pin_to(int cpu) {
    if (std::getenv("KURHAH_NO_PIN")) return;
    plat::pin_current_thread(cpu);   // src/platform: Linux pthread_setaffinity_np (cpu = the CPU number), Windows SetThreadGroupAffinity
}
}  // namespace

CpuPool::CpuPool(int workers) {
    for (int i = 0; i < workers; ++i)
        workers_.emplace_back([this, i] {
            // past the physical cores, the SMT siblings of the workers' cores (cpu c + cores), never the host's (cores)
            const int cores = std::max(1, (int) plat::logical_cpus() / 2);
            pin_to(i + 1 < cores ? i + 1 : i + 2);
            loop();
        });
}

void CpuPool::pin_caller() { pin_to(0); }

void CpuPool::set_active(bool on) {
    active_.store(on, std::memory_order_relaxed);
    if (on) gen_.notify_all();   // wake the sleepers so they spin through the window (a no-op run is not needed)
}

CpuPool::~CpuPool() {
    stop_.store(true);
    gen_.fetch_add(1);
    gen_.notify_all();
    for (auto& t : workers_) t.join();
}

void CpuPool::loop() {
    uint64_t seen = gen_.load();
    while (true) {
        uint64_t g;
        // inside a window: spin, never give the core away (a descheduled worker stalls a whole layer for a
        // scheduler tick); between windows: sleep until the next run or activation wakes us
        while ((g = gen_.load(std::memory_order_acquire)) == seen) {
            if (active_.load(std::memory_order_relaxed)) _mm_pause();
            else gen_.wait(seen, std::memory_order_acquire);
        }
        seen = g;
        if (stop_.load()) return;
        for (int i; (i = next_.fetch_add(1)) < n_;) (*fn_)(i);
        done_.fetch_add(1, std::memory_order_release);
    }
}

void CpuPool::run(int n, const std::function<void(int)>& fn) {
    if (n <= 0) return;
    fn_ = &fn;
    n_ = n;
    next_.store(0);
    done_.store(0);
    gen_.fetch_add(1, std::memory_order_release);
    gen_.notify_all();   // a worker may have gone to sleep just before the window began
    for (int i; (i = next_.fetch_add(1)) < n_;) fn(i);
    while (done_.load(std::memory_order_acquire) < (int) workers_.size()) _mm_pause();
}

void cpu_layer_experts(CpuPool& pool, const ExpertArena& A, int64_t layer, const float* x, const int32_t* ids,
                       int n_rows, int k, int64_t n_embd, int64_t n_ff, const std::function<bool(int32_t)>& pick,
                       float* out, const std::function<ExpertSrc(int32_t)>* src) {
    namespace cpu = strata::kernels::cpu;
    const ExpertLayer& L = A.layer(layer);
    // the CPU's experts, each with the rows that route to it, in order of expert id: the multi-token kernels decode an
    // expert's weights once for all its rows (every row's arithmetic is the one-row call's, whatever the row count)
    struct Job { ExpertSrc s; int nt; int t[8]; int ent[8]; size_t ff0; };
    static std::vector<Job> jobs;
    static std::vector<int32_t> slot_of(512, -1);
    jobs.clear();
    std::vector<int32_t> picked;
    for (int t = 0; t < n_rows; ++t)
        for (int j = 0; j < k; ++j) {
            const int32_t e = ids[t * k + j];
            if (e < 0 || e >= 512 || !pick(e)) continue;
            if (slot_of[e] < 0) { slot_of[e] = 0; picked.push_back(e); }
        }
    if (picked.empty()) return;
    std::sort(picked.begin(), picked.end());
    size_t n_ent = 0;
    for (int32_t e : picked) {
        slot_of[e] = (int32_t) jobs.size();
        if (src) {
            jobs.push_back({(*src)(e), 0, {}, {}, 0});
        } else {
            const uint8_t* b = A.host_blob(layer, e);
            jobs.push_back({{b, (size_t) L.gate_bytes, b + L.gate_bytes + L.up_bytes}, 0, {}, {}, 0});
        }
    }
    for (int t = 0; t < n_rows; ++t)
        for (int j = 0; j < k; ++j) {
            const int32_t e = ids[t * k + j];
            if (e < 0 || e >= 512 || slot_of[e] < 0) continue;
            Job& J = jobs[(size_t) slot_of[e]];
            J.t[J.nt] = t;
            J.ent[J.nt] = t * k + j;
            ++J.nt;
        }
    for (Job& J : jobs) { J.ff0 = n_ent; n_ent += (size_t) J.nt; }
    for (int32_t e : picked) slot_of[e] = -1;
    // Q8_K activations of the rows that need them
    static std::vector<uint8_t> qx, qh;
    static std::vector<float> ff;
    qx.resize((size_t) n_rows * 2920);
    bool need[8] = {};
    for (const Job& J : jobs) for (int q = 0; q < J.nt; ++q) need[J.t[q]] = true;
    for (int t = 0; t < n_rows; ++t)
        if (need[t]) hx_cpu_quant_x(x + (size_t) t * n_embd, qx.data() + (size_t) t * 2920);
    const size_t gu_row = L.gate_bytes / n_ff, d_row = L.down_bytes / n_embd;
    constexpr int kGu = 128, kDown = 512;   // rows a task
    const int G = (int) (n_ff / kGu), D = (int) (n_embd / kDown), nj = (int) jobs.size();
    ff.resize(n_ent * n_ff);
    qh.resize(n_ent * 680);
    // one run: every expert's gate/up tasks (the experts with the most rows first), then their down tasks. The thread
    // that finishes an expert's last gate/up task quantizes its rows (the same function on the same values) and
    // releases its down tasks; a down task taken before that waits (every gate/up task is already taken by then, so
    // the wait is at most one task long). No barrier between the phases.
    int order[128];
    for (int i = 0; i < nj; ++i) order[i] = i;
    std::stable_sort(order, order + nj, [&](int a, int b) { return jobs[(size_t) a].nt > jobs[(size_t) b].nt; });
    std::atomic<int> gu_left[128];
    std::atomic<int> ready[128];
    for (int i = 0; i < nj; ++i) { gu_left[i].store(G, std::memory_order_relaxed); ready[i].store(0, std::memory_order_relaxed); }
    pool.run(nj * (G + D), [&](int i) {
        if (i < nj * G) {
            const int ji = order[i / G];
            const Job& J = jobs[(size_t) ji];
            const int lo = (i % G) * kGu;
            const void* act[8];
            float* o[8];
            for (int q = 0; q < J.nt; ++q) {
                act[q] = qx.data() + (size_t) J.t[q] * 2920;
                o[q] = ff.data() + (J.ff0 + q) * n_ff;
            }
            cpu::iq256_gu_rows_v(gu_variant(), (int) L.gate_type, J.s.gate, gu_row, J.s.up_off, (int) n_embd, act, J.nt, o,
                                 lo, lo + kGu);
            if (gu_left[ji].fetch_sub(1, std::memory_order_acq_rel) == 1) {
                for (int q = 0; q < J.nt; ++q) hx_cpu_quant_h(ff.data() + (J.ff0 + q) * n_ff, qh.data() + (J.ff0 + q) * 680);
                ready[ji].store(1, std::memory_order_release);
            }
            return;
        }
        const int di = i - nj * G;
        const int ji = order[di / D];
        const Job& J = jobs[(size_t) ji];
        while (!ready[ji].load(std::memory_order_acquire)) _mm_pause();
        const int lo = (di % D) * kDown;
        const void* hq[8];
        float* o[8];
        for (int q = 0; q < J.nt; ++q) hq[q] = qh.data() + (J.ff0 + q) * 680;
        if (L.down_type == 20) {   // IQ4_NL: the multi-token rows
            for (int q = 0; q < J.nt; ++q) o[q] = out + (size_t) J.ent[q] * n_embd;
            hx_cpu_down_iq4nl_multi(J.s.down, d_row, lo, kDown, hq, J.nt, o);
        } else {   // Q2_0: ggml's per-token dot, the codes unpacked once for all the rows
            for (int q = 0; q < J.nt; ++q) o[q] = out + (size_t) J.ent[q] * n_embd + lo;
            hx_cpu_down_q2_multi(J.s.gate, d_row, (size_t) (J.s.down - J.s.gate), lo, kDown, hq, J.nt, o);
        }
    });
}

}  // namespace kurhah
