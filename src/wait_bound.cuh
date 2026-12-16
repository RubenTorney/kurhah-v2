// Kurhah: bounded waits of GPU kernels on flags the host publishes (CPU lane results, landing flags).
// A kernel that waits on a flag the host never publishes (CPU lane died, plan error) gives up after limit_ns, sets
// err[0] = 1 (err[1] = which wait, err[2] = the value waited for) and goes on; the host reads err after the window
// (ExpertCache::check_cold_gen), fails it, and the controller restarts the engine. Once err[0] is set, the later waits
// of the window skip at once. Normal path: one clock read + compare per 200 ns nap, no change to any result.
// Included by every .cu that waits (no -rdc: each translation unit holds its own g_wait, set by its wait_init).
#pragma once
#include <cstdint>

namespace kurhah {
struct WaitCtx { volatile uint32_t* err; unsigned long long limit_ns; };
__device__ WaitCtx g_wait;
__device__ __forceinline__ unsigned long long wait_timer() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}
// wait until *f >= value (nonzero_only: until *f != 0); false = gave up
__device__ __forceinline__ bool bounded_wait(const volatile uint32_t* f, uint32_t value, uint32_t site, bool nonzero_only) {
    const WaitCtx w = g_wait;
    if (w.err && w.err[0]) return false;
    const unsigned long long t0 = wait_timer();
    const unsigned long long lim = w.limit_ns ? w.limit_ns : 10000000000ull;
    while (nonzero_only ? *f == 0 : *f < value) {
        __nanosleep(200);
        if (wait_timer() - t0 > lim) {
            if (w.err) { w.err[2] = value; w.err[1] = site; __threadfence_system(); w.err[0] = 1; __threadfence_system(); }
            return false;
        }
    }
    return true;
}
}  // namespace kurhah
