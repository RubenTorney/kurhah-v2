#include "ds_cpu_layer.h"

#include <immintrin.h>

#include <algorithm>
#include <atomic>
#include <stdexcept>
#include <string>
#include <vector>

#include "ds_cpu_experts.h"

namespace kurhah {

void ds_cpu_layer_experts(CpuPool& pool, const ExpertArena& A, int64_t la, const float* x, const int32_t* ids, int n_rows, int k,
                          int64_t n_embd, int64_t n_ff, float clamp, const std::function<bool(int32_t)>& pick, float* out,
                          const std::function<ExpertSrc(int32_t)>* src) {
    const ExpertLayer& L = A.layer(la);
    const int gu_type = (int) L.gate_type, d_type = (int) L.down_type;
    if (L.gate_type != L.up_type || !ds_cpu_supported(gu_type, d_type))
        throw std::runtime_error("ds_cpu_layer_experts: unsupported expert types in arena layer " + std::to_string(la));
    const int64_t n_expert = A.n_expert();
    // the CPU's experts, each with the rows that route to it, in order of expert id
    struct Job { ExpertSrc s; int nt; int t[8]; int ent[8]; size_t ff0; };
    static std::vector<Job> jobs;
    static std::vector<int32_t> slot_of;
    if ((int64_t) slot_of.size() < n_expert) slot_of.assign((size_t) n_expert, -1);
    jobs.clear();
    std::vector<int32_t> picked;
    for (int t = 0; t < n_rows; ++t)
        for (int j = 0; j < k; ++j) {
            const int32_t e = ids[t * k + j];
            if (e < 0 || e >= n_expert || !pick(e)) continue;
            if (slot_of[(size_t) e] < 0) { slot_of[(size_t) e] = 0; picked.push_back(e); }
        }
    if (picked.empty()) return;
    std::sort(picked.begin(), picked.end());
    size_t n_ent = 0;
    for (int32_t e : picked) {
        slot_of[(size_t) e] = (int32_t) jobs.size();
        if (src) {
            jobs.push_back({(*src)(e), 0, {}, {}, 0});
        } else {
            const uint8_t* b = A.host_blob(la, e);
            jobs.push_back({{b, (size_t) L.gate_bytes, b + L.gate_bytes + L.up_bytes}, 0, {}, {}, 0});
        }
    }
    for (int t = 0; t < n_rows; ++t)
        for (int j = 0; j < k; ++j) {
            const int32_t e = ids[t * k + j];
            if (e < 0 || e >= n_expert || slot_of[(size_t) e] < 0) continue;
            Job& J = jobs[(size_t) slot_of[(size_t) e]];
            J.t[J.nt] = t;
            J.ent[J.nt] = t * k + j;
            ++J.nt;
        }
    for (Job& J : jobs) { J.ff0 = n_ent; n_ent += (size_t) J.nt; }
    for (int32_t e : picked) slot_of[(size_t) e] = -1;
    // Q8_K activations of the rows that need them
    const size_t xb = ds_cpu_q8k_bytes((int) n_embd), hb = ds_cpu_q8k_bytes((int) n_ff);
    static std::vector<uint8_t> qx, qh;
    static std::vector<float> gg, uu, hh;
    qx.resize((size_t) n_rows * xb);
    bool need[8] = {};
    for (const Job& J : jobs) for (int q = 0; q < J.nt; ++q) need[J.t[q]] = true;
    for (int t = 0; t < n_rows; ++t)
        if (need[t]) ds_cpu_quant(x + (size_t) t * n_embd, qx.data() + (size_t) t * xb, (int) n_embd);
    const size_t gu_row = ds_cpu_row_bytes(gu_type, (int) n_embd), d_row = ds_cpu_row_bytes(d_type, (int) n_ff);
    constexpr int kGu = 128, kDown = 512;   // rows a task
    const int G = (int) ((n_ff + kGu - 1) / kGu), D = (int) ((n_embd + kDown - 1) / kDown), nj = (int) jobs.size();
    gg.resize(n_ent * (size_t) n_ff);
    uu.resize(n_ent * (size_t) n_ff);
    hh.resize(n_ent * (size_t) n_ff);
    qh.resize(n_ent * hb);
    if (nj > 512) throw std::runtime_error("ds_cpu_layer_experts: too many experts");
    int order[512];
    for (int i = 0; i < nj; ++i) order[i] = i;
    std::stable_sort(order, order + nj, [&](int a, int b) { return jobs[(size_t) a].nt > jobs[(size_t) b].nt; });
    std::vector<std::atomic<int>> gu_left((size_t) nj), ready((size_t) nj);
    for (int i = 0; i < nj; ++i) {
        gu_left[(size_t) i].store(G, std::memory_order_relaxed);
        ready[(size_t) i].store(0, std::memory_order_relaxed);
    }
    pool.run(nj * (G + D), [&](int i) {
        if (i < nj * G) {
            const int ji = order[i / G];
            const Job& J = jobs[(size_t) ji];
            const int lo = (i % G) * kGu, hi = (int) std::min<int64_t>(n_ff, lo + kGu);
            const void* act[8];
            float *og[8], *ou[8];
            for (int q = 0; q < J.nt; ++q) {
                act[q] = qx.data() + (size_t) J.t[q] * xb;
                og[q] = gg.data() + (J.ff0 + (size_t) q) * (size_t) n_ff;
                ou[q] = uu.data() + (J.ff0 + (size_t) q) * (size_t) n_ff;
            }
            ds_cpu_dot_rows(gu_type, J.s.gate, gu_row, (int) n_embd, act, J.nt, og, lo, hi);
            ds_cpu_dot_rows(gu_type, J.s.gate + J.s.up_off, gu_row, (int) n_embd, act, J.nt, ou, lo, hi);
            if (gu_left[(size_t) ji].fetch_sub(1, std::memory_order_acq_rel) == 1) {
                for (int q = 0; q < J.nt; ++q) {
                    const size_t e = J.ff0 + (size_t) q;
                    ds_cpu_swiglu_clamp(gg.data() + e * (size_t) n_ff, uu.data() + e * (size_t) n_ff, hh.data() + e * (size_t) n_ff,
                                         (int) n_ff, clamp);
                    ds_cpu_quant(hh.data() + e * (size_t) n_ff, qh.data() + e * hb, (int) n_ff);
                }
                ready[(size_t) ji].store(1, std::memory_order_release);
            }
            return;
        }
        const int di = i - nj * G;
        const int ji = order[di / D];
        const Job& J = jobs[(size_t) ji];
        while (!ready[(size_t) ji].load(std::memory_order_acquire)) _mm_pause();
        const int lo = (di % D) * kDown, hi = (int) std::min<int64_t>(n_embd, lo + kDown);
        const void* hq[8];
        float* o[8];
        for (int q = 0; q < J.nt; ++q) {
            hq[q] = qh.data() + (J.ff0 + (size_t) q) * hb;
            o[q] = out + (size_t) J.ent[q] * (size_t) n_embd;   // absolute row index: the task writes rows [lo, hi)
        }
        ds_cpu_dot_rows(d_type, J.s.down, d_row, (int) n_ff, hq, J.nt, o, lo, hi);
    });
}

}  // namespace kurhah
