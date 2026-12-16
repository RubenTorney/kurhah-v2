// Kurhah: the CPU's share of a DeepSeek-V4.1 layer's routed experts, the deepseek41 counterpart of cpu_layer_experts
// (cpu_pool.h) and of the GLM branch's glm_cpu_layer_experts (same scheduling, same structure; the arithmetic is
// ds_cpu_experts.h's ggml x86 rows, valid for the six expert types of the UD files).
//
// For each (row t, slot j) entry of `ids` (n_rows x k) whose expert `pick(e)` selects, the expert's output for row t's
// activation x[t] (unweighted, n_embd floats) is written to out[(t * k + j) * n_embd ...]. Entries are grouped by expert so
// an expert's weights stream once for all its rows; every row equals the one-row call's whatever the row count.
// Scheduling: per expert, gate+up tasks of 128 rows, down tasks of 512 rows; the thread that finishes an expert's last
// gate/up task computes the SwiGLU and quantizes h, then releases the expert's down tasks. One CpuPool::run per call.
#pragma once
#include <cstdint>
#include <functional>

#include "arena.h"
#include "cpu_pool.h"

namespace kurhah {

// la: the ARENA layer (its gate_type / down_type and blob layout come from arena.layer(la)); n_embd, n_ff: the expert's
// geometry (multiples of 256); clamp: the layer's SwiGLU limit. `src` (may be null: every picked expert is an arena blob)
// gives the matrices of a cold expert read into the disk tier's ring, as in cpu_layer_experts.
void ds_cpu_layer_experts(CpuPool& pool, const ExpertArena& A, int64_t la, const float* x, const int32_t* ids, int n_rows, int k,
                          int64_t n_embd, int64_t n_ff, float clamp, const std::function<bool(int32_t)>& pick, float* out,
                          const std::function<ExpertSrc(int32_t)>* src = nullptr);

}  // namespace kurhah
