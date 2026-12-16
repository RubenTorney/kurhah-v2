# Pillar 4 — 12-Prompt Verbatim Side-by-Side Comparison (`DeepSeek-V4.1-Flash-1214`)

All outputs are **100% unedited**, deterministic (`temp=0.0`), executed with byte-identical prompts and objective automated verifiers (`g++ -std=c++20`, `nvcc -arch=sm_86`, `pytest`/`assert`, `sqlite3`, `json`, strict constraint checkers).

| Prompt | Category | `tkex_139g_hq_plus` | `tkex_174g_xl` | `unsloth_ud_iq3_xxs` |
|---|---|---|---|---|
| **P01** | Systems C++20 Lock-Free | **PASS** (`31.47 t/s`, `558 tok`) | **PASS** (`19.47 t/s`, `826 tok`) | **PASS** (`15.29 t/s`, `933 tok`) |
| **P02** | CUDA sm_86 Warp Reduction | **FAIL** (`33.93 t/s`, `1000 tok`) | **FAIL** (`24.7 t/s`, `1000 tok`) | **FAIL** (`17.61 t/s`, `1000 tok`) |
| **P03** | Python Bug-Hunt + Fix | **PASS** (`33.01 t/s`, `251 tok`) | **PASS** (`22.17 t/s`, `251 tok`) | **PASS** (`15.25 t/s`, `251 tok`) |
| **P04** | Competition Math (AIME-style) | **FAIL** (`36.93 t/s`, `387 tok`) | **PASS** (`25.89 t/s`, `627 tok`) | **PASS** (`19.03 t/s`, `695 tok`) |
| **P05** | Strict Nested JSON Schema | **PASS** (`28.16 t/s`, `149 tok`) | **PASS** (`15.5 t/s`, `160 tok`) | **PASS** (`11.78 t/s`, `160 tok`) |
| **P06** | Algorithms & Edge Cases (Python Dinic) | **PASS** (`33.79 t/s`, `489 tok`) | **PASS** (`21.63 t/s`, `452 tok`) | **PASS** (`14.52 t/s`, `418 tok`) |
| **P07** | Constraint Logic Puzzle | **PASS** (`36.02 t/s`, `723 tok`) | **PASS** (`21.58 t/s`, `519 tok`) | **PASS** (`15.77 t/s`, `439 tok`) |
| **P08** | SQL Window Analytics | **FAIL** (`32.18 t/s`, `106 tok`) | **PASS** (`19.48 t/s`, `130 tok`) | **PASS** (`12.43 t/s`, `119 tok`) |
| **P09** | Strict Negative Constraints (IFEval-hard) | **FAIL** (`30.95 t/s`, `188 tok`) | **PASS** (`17.21 t/s`, `209 tok`) | **PASS** (`11.07 t/s`, `180 tok`) |
| **P10** | Technical EN->FR Precision | **PASS** (`32.46 t/s`, `105 tok`) | **PASS** (`17.0 t/s`, `105 tok`) | **PASS** (`14.03 t/s`, `105 tok`) |
| **P11** | Needle & Conflicting Overrides | **PASS** (`30.22 t/s`, `23 tok`) | **PASS** (`15.53 t/s`, `23 tok`) | **PASS** (`10.55 t/s`, `23 tok`) |
| **P12** | Long-Generation Coherence (HTML/JS Physics) | **FAIL** (`31.57 t/s`, `1500 tok`) | **FAIL** (`19.23 t/s`, `1500 tok`) | **FAIL** (`14.48 t/s`, `1500 tok`) |

---
## P01 — Systems C++20 Lock-Free

### `tkex_139g_hq_plus` — **PASS** (`558` tok @ `31.47 t/s`, hit `89.5%`, verifier: `rc=0 ord+align=True`)

````text
```cpp
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <thread>
#include <vector>
#include <iostream>

template <typename T, std::size_t N>
class SpscQueue {
    static_assert(N > 0 && (N & (N - 1)) == 0, "N must be a power of two");

public:
    SpscQueue() : head_(0), tail_(0) {}

    bool push(const T& value) {
        const std::size_t tail = tail_.load(std::memory_order_relaxed);
        const std::size_t next = (tail + 1) & (N - 1);
        if (next == head_.load(std::memory_order_acquire)) {
            return false;
        }
        buffer_[tail] = value;
        tail_.store(next, std::memory_order_release);
        return true;
    }

    bool pop(T& value) {
        const std::size_t head = head_.load(std::memory_order_relaxed);
        if (head == tail_.load(std::memory_order_acquire)) {
            return false;
        }
        value = buffer_[head];
        head_.store((head + 1) & (N - 1), std::memory_order_release);
        return true;
    }

private:
    alignas(64) std::atomic<std::size_t> head_;
    alignas(64) std::atomic<std::size_t> tail_;
    alignas(64) T buffer_[N];
};

int main() {
    constexpr std::size_t N = 1024;
    constexpr std::size_t ITEMS = 200000;

    SpscQueue<std::uint64_t, N> queue;

    std::thread producer([&]() {
        for (std::uint64_t i = 0; i < ITEMS; ++i) {
            while (!queue.push(i)) {
                std::this_thread::yield();
            }
        }
    });

    std::thread consumer([&]() {
        std::uint64_t received = 0;
        std::uint64_t value = 0;
        while (received < ITEMS) {
            if (queue.pop(value)) {
                if (value != received) {
                    std::cerr << "Mismatch at " << received << ": got " << value << "\n";
                    std::exit(1);
                }
                ++received;
            } else {
                std::this_thread::yield();
            }
        }
    });

    producer.join();
    consumer.join();

    return 0;
}
```
````

### `tkex_174g_xl` — **PASS** (`826` tok @ `19.47 t/s`, hit `86.0%`, verifier: `rc=0 ord+align=True`)

````text
```cpp
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <thread>
#include <vector>

template <typename T, std::size_t N>
class SpscQueue {
    static_assert(N > 0 && (N & (N - 1)) == 0, "N must be a power of two");
    static_assert(N >= 2, "N must be at least 2");

public:
    SpscQueue() noexcept : head_(0), tail_(0) {}

    bool push(const T& value) noexcept {
        const std::size_t tail = tail_.load(std::memory_order_relaxed);
        const std::size_t next = (tail + 1) & (N - 1);
        if (next == head_.load(std::memory_order_acquire)) {
            return false;
        }
        buffer_[tail] = value;
        tail_.store(next, std::memory_order_release);
        return true;
    }

    bool pop(T& value) noexcept {
        const std::size_t head = head_.load(std::memory_order_relaxed);
        if (head == tail_.load(std::memory_order_acquire)) {
            return false;
        }
        value = buffer_[head];
        head_.store((head + 1) & (N - 1), std::memory_order_release);
        return true;
    }

private:
    alignas(64) std::atomic<std::size_t> head_;
    alignas(64) std::atomic<std::size_t> tail_;
    alignas(64) T buffer_[N];
};

int main() {
    constexpr std::size_t kItems = 200000;
    constexpr std::size_t kCapacity = 1024;

    SpscQueue<std::uint64_t, kCapacity> queue;
    std::atomic<bool> producer_done{false};
    std::atomic<std::size_t> consumed{0};
    std::atomic<bool> ok{true};

    std::thread producer([&]() {
        for (std::size_t i = 0; i < kItems; ++i) {
            while (!queue.push(static_cast<std::uint64_t>(i))) {
                std::this_thread::yield();
            }
        }
        producer_done.store(true, std::memory_order_release);
    });

    std::thread consumer([&]() {
        std::size_t count = 0;
        std::uint64_t expected = 0;
        while (count < kItems) {
            std::uint64_t value = 0;
            if (queue.pop(value)) {
                if (value != expected) {
                    ok.store(false, std::memory_order_relaxed);
                    break;
                }
                ++expected;
                ++count;
                consumed.store(count, std::memory_order_relaxed);
            } else if (producer_done.load(std::memory_order_acquire)) {
                // Producer finished; drain remaining items.
                while (queue.pop(value)) {
                    if (value != expected) {
                        ok.store(false, std::memory_order_relaxed);
                        break;
                    }
                    ++expected;
                    ++count;
                    consumed.store(count, std::memory_order_relaxed);
                }
                if (count < kItems) {
                    ok.store(false, std::memory_order_relaxed);
                }
                break;
            } else {
                std::this_thread::yield();
            }
        }
    });

    producer.join();
    consumer.join();

    if (!ok.load(std::memory_order_relaxed) || consumed.load(std::memory_order_relaxed) != kItems) {
        std::cerr << "Verification failed\n";
        return 1;
    }

    std::cout << "Verified " << kItems << " items\n";
    return 0;
}
```
````

### `unsloth_ud_iq3_xxs` — **PASS** (`933` tok @ `15.29 t/s`, hit `81.9%`, verifier: `rc=0 ord+align=True`)

````text
```cpp
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <thread>
#include <type_traits>
#include <utility>

template <typename T, std::size_t N>
class SpscQueue {
    static_assert(N >= 2, "N must be at least 2");
    static_assert((N & (N - 1)) == 0, "N must be a power of two");
    static_assert(std::is_default_constructible_v<T>, "T must be default constructible");

public:
    SpscQueue() noexcept : head_(0), tail_(0) {}

    SpscQueue(const SpscQueue&) = delete;
    SpscQueue& operator=(const SpscQueue&) = delete;

    bool push(const T& value) noexcept {
        const std::size_t tail = tail_.load(std::memory_order_relaxed);
        const std::size_t next = (tail + 1) & mask_;
        if (next == head_.load(std::memory_order_acquire)) {
            return false;
        }
        buffer_[tail] = value;
        tail_.store(next, std::memory_order_release);
        return true;
    }

    bool push(T&& value) noexcept {
        const std::size_t tail = tail_.load(std::memory_order_relaxed);
        const std::size_t next = (tail + 1) & mask_;
        if (next == head_.load(std::memory_order_acquire)) {
            return false;
        }
        buffer_[tail] = std::move(value);
        tail_.store(next, std::memory_order_release);
        return true;
    }

    bool pop(T& out) noexcept {
        const std::size_t head = head_.load(std::memory_order_relaxed);
        if (head == tail_.load(std::memory_order_acquire)) {
            return false;
        }
        out = std::move(buffer_[head]);
        head_.store((head + 1) & mask_, std::memory_order_release);
        return true;
    }

    bool empty() const noexcept {
        return head_.load(std::memory_order_acquire) ==
               tail_.load(std::memory_order_acquire);
    }

private:
    static constexpr std::size_t mask_ = N - 1;

    alignas(64) std::atomic<std::size_t> head_;
    alignas(64) std::atomic<std::size_t> tail_;
    alignas(64) T buffer_[N];
};

int main() {
    constexpr std::size_t kItems = 200000;
    SpscQueue<std::uint64_t, 1024> queue;

    std::atomic<bool> producer_done{false};
    std::atomic<std::uint64_t> consumed{0};
    std::atomic<bool> ok{true};

    std::thread producer([&]() {
        for (std::uint64_t i = 0; i < kItems; ++i) {
            while (!queue.push(i)) {
                std::this_thread::yield();
            }
        }
        producer_done.store(true, std::memory_order_release);
    });

    std::thread consumer([&]() {
        std::uint64_t expected = 0;
        std::uint64_t value = 0;
        while (expected < kItems) {
            if (queue.pop(value)) {
                if (value != expected) {
                    ok.store(false, std::memory_order_relaxed);
                    return;
                }
                ++expected;
                consumed.store(expected, std::memory_order_relaxed);
            } else if (producer_done.load(std::memory_order_acquire) &&
                       queue.empty()) {
                break;
            } else {
                std::this_thread::yield();
            }
        }
        if (expected != kItems) {
            ok.store(false, std::memory_order_relaxed);
        }
    });

    producer.join();
    consumer.join();

    if (!ok.load(std::memory_order_relaxed) ||
        consumed.load(std::memory_order_relaxed) != kItems) {
        std::cerr << "Verification failed\n";
        return 1;
    }

    std::cout << "Verified " << kItems << " items\n";
    return 0;
}
```
````


---
## P02 — CUDA sm_86 Warp Reduction

### `tkex_139g_hq_plus` — **FAIL** (`1000` tok @ `33.93 t/s`, hit `89.5%`, verifier: `nvcc_fail: At end of source: error: expected a ">"

At end of source: error: expected a "("

At end of source: error: expected an expression

At end of source: error: expected a ")"

At end o`)

````text
```cuda
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>

__global__ void int8_dot_kernel(const int8_t* __restrict__ a,
                                const int8_t* __restrict__ b,
                                int n,
                                int* __restrict__ out) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    const int warps_per_block = blockDim.x >> 5;
    const int global_warp = blockIdx.x * warps_per_block + warp_id;
    const int total_warps = gridDim.x * warps_per_block;

    int acc = 0;

    // Each warp processes 4 int8 elements per lane per iteration (dp4a packs 4 bytes).
    const int stride = total_warps * 32 * 4;
    int base = global_warp * 32 * 4 + lane * 4;

    for (int pos = base; pos < n; pos += stride) {
        int packed_a = 0;
        int packed_b = 0;

        // Safe tail bounds checking: only load bytes that are within [0, n).
        if (pos + 3 < n) {
            // Fast path: all 4 bytes valid.
            packed_a = *reinterpret_cast<const int*>(a + pos);
            packed_b = *reinterpret_cast<const int*>(b + pos);
        } else {
            // Tail path: load valid bytes individually, zero-pad invalid ones.
            int8_t va[4] = {0, 0, 0, 0};
            int8_t vb[4] = {0, 0, 0, 0};
            for (int k = 0; k < 4; ++k) {
                if (pos + k < n) {
                    va[k] = a[pos + k];
                    vb[k] = b[pos + k];
                }
            }
            packed_a = *reinterpret_cast<const int*>(va);
            packed_b = *reinterpret_cast<const int*>(vb);
        }

        acc += __dp4a(packed_a, packed_b, 0);
    }

    // Warp-level reduction using __shfl_xor_sync.
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_xor_sync(0xffffffff, acc, offset);
    }

    // Lane 0 of each warp writes the warp's partial sum.
    if (lane == 0) {
        out[global_warp] = acc;
    }
}

__global__ void final_reduce_kernel(const int* __restrict__ partial,
                                    int num_partials,
                                    int* __restrict__ result) {
    int sum = 0;
    for (int i = threadIdx.x; i < num_partials; i += blockDim.x) {
        sum += partial[i];
    }
    // Simple block reduction via shared memory.
    __shared__ int smem[256];
    smem[threadIdx.x] = sum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            smem[threadIdx.x] += smem[threadIdx.x + s];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        *result = smem[0];
    }
}

int main() {
    const int N = 4099;

    std::vector<int8_t> h_a(N);
    std::vector<int8_t> h_b(N);

    // Deterministic pseudo-random int8 values in [-128, 127].
    uint32_t seed = 123456789u;
    for (int i = 0; i < N; ++i) {
        seed = seed * 1664525u + 1013904223u;
        h_a[i] = static_cast<int8_t>((seed >> 24) & 0xFF);
        seed = seed * 1664525u + 1013904223u;
        h_b[i] = static_cast<int8_t>((seed >> 24) & 0xFF);
    }

    // CPU reference: exact integer dot product.
    int64_t cpu_ref = 0;
    for (int i = 0; i < N; ++i) {
        cpu_ref += static_cast<int64_t
````

### `tkex_174g_xl` — **FAIL** (`1000` tok @ `24.7 t/s`, hit `87.1%`, verifier: `nvcc_fail: At end of source: error: expected a ")"

At end of source: error: expected an expression

At end of source: error: expected a ")"

At end of source: error: expected a ";"

At end o`)

````text
```cuda
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>

__global__ void dp4a_warp_kernel(const int8_t* __restrict__ a,
                                 const int8_t* __restrict__ b,
                                 int* __restrict__ out,
                                 int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int lane = threadIdx.x & 31;
    int warp_id = tid >> 5;

    int acc = 0;

    // Each thread processes 4 consecutive elements per iteration.
    // Warp covers 32 * 4 = 128 elements per iteration.
    int base = warp_id * 128;
    for (int i = 0; i < 128; i += 4) {
        int idx = base + lane * 4 + i;
        int8_t va[4] = {0, 0, 0, 0};
        int8_t vb[4] = {0, 0, 0, 0};
        if (idx + 3 < n) {
            va[0] = a[idx + 0]; va[1] = a[idx + 1];
            va[2] = a[idx + 2]; va[3] = a[idx + 3];
            vb[0] = b[idx + 0]; vb[1] = b[idx + 1];
            vb[2] = b[idx + 2]; vb[3] = b[idx + 3];
        } else {
            for (int k = 0; k < 4; ++k) {
                if (idx + k < n) {
                    va[k] = a[idx + k];
                    vb[k] = b[idx + k];
                }
            }
        }
        int pa = *reinterpret_cast<int*>(va);
        int pb = *reinterpret_cast<int*>(vb);
        acc = __dp4a(pa, pb, acc);
    }

    // Warp-level reduction using shuffle XOR.
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_xor_sync(0xffffffff, acc, offset);
    }

    if (lane == 0) {
        out[warp_id] = acc;
    }
}

int main() {
    const int N = 4099;
    std::vector<int8_t> h_a(N), h_b(N);
    srand(12345);
    for (int i = 0; i < N; ++i) {
        h_a[i] = static_cast<int8_t>((rand() % 256) - 128);
        h_b[i] = static_cast<int8_t>((rand() % 256) - 128);
    }

    // CPU reference
    int64_t cpu_sum = 0;
    for (int i = 0; i < N; ++i) {
        cpu_sum += static_cast<int>(h_a[i]) * static_cast<int>(h_b[i]);
    }

    int8_t *d_a, *d_b;
    int *d_out;
    cudaMalloc(&d_a, N * sizeof(int8_t));
    cudaMalloc(&d_b, N * sizeof(int8_t));
    cudaMemcpy(d_a, h_a.data(), N * sizeof(int8_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_b.data(), N * sizeof(int8_t), cudaMemcpyHostToDevice);

    // Number of warps needed: ceil(N / 128)
    int num_warps = (N + 127) / 128;
    int threads_per_block = 256; // 8 warps per block
    int blocks = (num_warps + 7) / 8;
    int total_warps = blocks * 8;

    cudaMalloc(&d_out, total_warps * sizeof(int));

    dp4a_warp_kernel<<<blocks, threads_per_block>>>(d_a, d_b, d_out, N);
    cudaDeviceSynchronize();

    std::vector<int> h_out(total_warps);
    cudaMemcpy(h_out.data(), d_out, total_warps * sizeof(int), cudaMemcpyDeviceToHost);

    int64_t gpu_sum = 0;
    for (int i = 0; i < num_warps; ++i) {
        gpu_sum += h_out[i];
    }

    printf("CPU sum: %lld\n", (long
````

### `unsloth_ud_iq3_xxs` — **FAIL** (`1000` tok @ `17.61 t/s`, hit `83.2%`, verifier: `nvcc_fail: At end of source: error: expected an identifier

At end of source: error: expected a ";"

At end of source: error: expected a "}"
/tmp/tmpf4lj76_s/dp4a.cu(57): note #3196-D: to mat`)

````text
```cuda
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

__global__ void dp4a_warp_reduce_kernel(const int8_t* __restrict__ a,
                                        const int8_t* __restrict__ b,
                                        int32_t* __restrict__ out,
                                        int n) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int lane = threadIdx.x & 31;
    const int warp_id = tid >> 5;

    int32_t acc = 0;

    // Each thread processes 4 consecutive elements per iteration.
    // Warp covers 32 * 4 = 128 elements per iteration.
    const int warp_base = warp_id * 128;
    const int thread_base = warp_base + lane * 4;

    if (thread_base + 3 < n) {
        int32_t va, vb;
        // Load 4 int8 values safely via byte loads
        va = (int32_t)(uint8_t)a[thread_base]
           | ((int32_t)(uint8_t)a[thread_base + 1] << 8)
           | ((int32_t)(uint8_t)a[thread_base + 2] << 16)
           | ((int32_t)(uint8_t)a[thread_base + 3] << 24);
        vb = (int32_t)(uint8_t)b[thread_base]
           | ((int32_t)(uint8_t)b[thread_base + 1] << 8)
           | ((int32_t)(uint8_t)b[thread_base + 2] << 16)
           | ((int32_t)(uint8_t)b[thread_base + 3] << 24);
        acc = __dp4a(va, vb, acc);
    } else {
        // Tail: handle remaining elements individually with bounds checks
        for (int i = 0; i < 4; ++i) {
            int idx = thread_base + i;
            if (idx < n) {
                int32_t va = (int32_t)(uint8_t)a[idx];
                int32_t vb = (int32_t)(uint8_t)b[idx];
                acc = __dp4a(va, vb, acc);
            }
        }
    }

    // Warp-level reduction using shuffle XOR
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_xor_sync(0xffffffff, acc, offset);
    }

    // Lane 0 of each warp writes the warp sum
    if (lane == 0) {
        out[warp_id] = acc;
    }
}

int main() {
    const int N = 4099;
    std::vector<int8_t> h_a(N), h_b(N);
    srand(42);
    for (int i = 0; i < N; ++i) {
        h_a[i] = (int8_t)((rand() % 256) - 128);
        h_b[i] = (int8_t)((rand() % 256) - 128);
    }

    // CPU reference
    int64_t cpu_sum = 0;
    for (int i = 0; i < N; ++i) {
        cpu_sum += (int32_t)h_a[i] * (int32_t)h_b[i];
    }

    int8_t *d_a, *d_b;
    int32_t *d_out;
    cudaMalloc(&d_a, N * sizeof(int8_t));
    cudaMalloc(&d_b, N * sizeof(int8_t));
    cudaMemcpy(d_a, h_a.data(), N * sizeof(int8_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_b.data(), N * sizeof(int8_t), cudaMemcpyHostToDevice);

    const int threads = 256;
    const int warps_per_block = threads / 32;
    const int total_warps = (N + 127) / 128;
    const int blocks = (total_warps + warps_per_block - 1) / warps_per_block;

    cudaMalloc(&d_out, total_warps * sizeof(int32_t));
    cudaMemset(d_out, 0, total_warps * sizeof(int32_t));

    dp4a_warp_reduce_kernel<<<blocks, threads>>>(d_a, d_b, d_out, N);
    cudaDeviceSynchronize();

    std::vector<int32_t>
````


---
## P03 — Python Bug-Hunt + Fix

### `tkex_139g_hq_plus` — **PASS** (`251` tok @ `33.01 t/s`, hit `88.8%`, verifier: `all_ttl_lru_asserts_pass`)

````text
```python
from collections import OrderedDict

class TTLLRUCache:
    def __init__(self, capacity: int, clock):
        self.capacity = capacity
        self.clock = clock
        self.store = OrderedDict()

    def _purge_expired(self) -> None:
        now = self.clock()
        expired = [k for k, (_, exp) in self.store.items() if now >= exp]
        for k in expired:
            del self.store[k]

    def put(self, key: str, value, ttl: float) -> None:
        now = self.clock()
        self._purge_expired()
        if key in self.store:
            self.store.move_to_end(key)
        elif len(self.store) >= self.capacity:
            self.store.popitem(last=False)
        self.store[key] = (value, now + ttl)

    def get(self, key: str):
        item = self.store.get(key)
        if item is None:
            return None
        val, exp = item
        if self.clock() >= exp:
            del self.store[key]
            return None
        self.store.move_to_end(key)
        return val
```
````

### `tkex_174g_xl` — **PASS** (`251` tok @ `22.17 t/s`, hit `84.0%`, verifier: `all_ttl_lru_asserts_pass`)

````text
```python
from collections import OrderedDict

class TTLLRUCache:
    def __init__(self, capacity: int, clock):
        self.capacity = capacity
        self.clock = clock
        self.store = OrderedDict()

    def _purge_expired(self) -> None:
        now = self.clock()
        expired = [k for k, (_, exp) in self.store.items() if now >= exp]
        for k in expired:
            del self.store[k]

    def put(self, key: str, value, ttl: float) -> None:
        now = self.clock()
        self._purge_expired()
        if key in self.store:
            self.store.move_to_end(key)
        elif len(self.store) >= self.capacity:
            self.store.popitem(last=False)
        self.store[key] = (value, now + ttl)

    def get(self, key: str):
        item = self.store.get(key)
        if item is None:
            return None
        val, exp = item
        if self.clock() >= exp:
            del self.store[key]
            return None
        self.store.move_to_end(key)
        return val
```
````

### `unsloth_ud_iq3_xxs` — **PASS** (`251` tok @ `15.25 t/s`, hit `79.6%`, verifier: `all_ttl_lru_asserts_pass`)

````text
```python
from collections import OrderedDict

class TTLLRUCache:
    def __init__(self, capacity: int, clock):
        self.capacity = capacity
        self.clock = clock
        self.store = OrderedDict()

    def _purge_expired(self) -> None:
        now = self.clock()
        expired = [k for k, (_, exp) in self.store.items() if now >= exp]
        for k in expired:
            del self.store[k]

    def put(self, key: str, value, ttl: float) -> None:
        now = self.clock()
        self._purge_expired()
        if key in self.store:
            self.store.move_to_end(key)
        elif len(self.store) >= self.capacity:
            self.store.popitem(last=False)
        self.store[key] = (value, now + ttl)

    def get(self, key: str):
        item = self.store.get(key)
        if item is None:
            return None
        val, exp = item
        if self.clock() >= exp:
            del self.store[key]
            return None
        self.store.move_to_end(key)
        return val
```
````


---
## P04 — Competition Math (AIME-style)

### `tkex_139g_hq_plus` — **FAIL** (`387` tok @ `36.93 t/s`, hit `93.0%`, verifier: `got=50 expected=10`)

````text
We need the remainder of \(7^{2026}+11^{2026}\) modulo \(100\).  
Since \(100=4\cdot 25\), compute modulo \(4\) and modulo \(25\), then combine by CRT.

**Modulo 4:**  
\(7\equiv 3\pmod 4\), \(11\equiv 3\pmod 4\).  
\(3^{2026}\equiv 3^{2026\bmod 2}=3^0\equiv 1\pmod 4\) since \(2026\) is even.  
Thus \(7^{2026}+11^{2026}\equiv 1+1\equiv 2\pmod 4\).

**Modulo 25:**  
\(\varphi(25)=20\).  
\(2026\bmod 20=6\).  
\(7^6\pmod{25}\): \(7^2=49\equiv -1\), so \(7^6=(7^2)^3\equiv (-1)^3\equiv -1\equiv 24\pmod{25}\).  
\(11^6\pmod{25}\): \(11^2=121\equiv -4\), \(11^4\equiv 16\), \(11^6\equiv 16\cdot 11=176\equiv 1\pmod{25}\).  
Sum: \(24+1\equiv 0\pmod{25}\).

So the number is \(0\pmod{25}\) and \(2\pmod 4\).  
Multiples of 25 modulo 100 are \(0,25,50,75\).  
Check mod 4: \(0\equiv0\), \(25\equiv1\), \(50\equiv2\), \(75\equiv3\).  
The one congruent to \(2\pmod 4\) is \(50\).

ANSWER: 50
````

### `tkex_174g_xl` — **PASS** (`627` tok @ `25.89 t/s`, hit `90.4%`, verifier: `got=10 expected=10`)

````text
We need the remainder of \(7^{2026} + 11^{2026} \pmod{100}\).

---

**Step 1: Mod 4**

- \(7 \equiv 3 \pmod{4}\), and \(3^2 \equiv 1 \pmod{4}\).  
  \(2026\) is even, so \(7^{2026} \equiv (3^2)^{1013} \equiv 1^{1013} \equiv 1 \pmod{4}\).

- \(11 \equiv 3 \pmod{4}\), same reasoning: \(11^{2026} \equiv 1 \pmod{4}\).

Sum mod 4: \(1 + 1 \equiv 2 \pmod{4}\).

---

**Step 2: Mod 25**

Euler’s theorem: \(\varphi(25) = 20\).

- \(7\) is coprime to 25.  
  \(2026 \bmod 20 = 2026 - 20 \cdot 101 = 2026 - 2020 = 6\).  
  So \(7^{2026} \equiv 7^6 \pmod{25}\).

  Compute:  
  \(7^2 = 49 \equiv -1 \pmod{25}\) (since \(49 - 50 = -1\)).  
  Then \(7^6 = (7^2)^3 \equiv (-1)^3 \equiv -1 \equiv 24 \pmod{25}\).

- \(11\) is coprime to 25.  
  \(2026 \bmod 20 = 6\), so \(11^{2026} \equiv 11^6 \pmod{25}\).

  Compute:  
  \(11^2 = 121 \equiv -4 \pmod{25}\) (since \(121 - 125 = -4\)).  
  \(11^4 \equiv (-4)^2 = 16 \pmod{25}\).  
  \(11^6 = 11^4 \cdot 11^2 \equiv 16 \cdot (-4) = -64 \equiv 11 \pmod{25}\) (since \(-64 + 75 = 11\)).

Sum mod 25: \(24 + 11 = 35 \equiv 10 \pmod{25}\).

---

**Step 3: CRT**

We have:
\[
x \equiv 2 \pmod{4}, \quad x \equiv 10 \pmod{25}.
\]

From \(x \equiv 10 \pmod{25}\), \(x = 10 + 25k\).  
Mod 4: \(10 + 25k \equiv 2 + k \equiv 2 \pmod{4} \implies k \equiv 0 \pmod{4}\).

Smallest \(k = 0\) gives \(x = 10\). Check: \(10 \equiv 2 \pmod{4}\), yes.

So remainder is \(10\).

---

ANSWER: 10
````

### `unsloth_ud_iq3_xxs` — **PASS** (`695` tok @ `19.03 t/s`, hit `87.5%`, verifier: `got=10 expected=10`)

````text
Alright, let's go step-by-step.

We want the remainder of  
\[
7^{2026} + 11^{2026} \pmod{100}.
\]

---

## Step 1: Break into mod 4 and mod 25

Since \(100 = 4 \times 25\) and \(\gcd(4,25)=1\), we can use CRT.

---

### Mod 4

- \(7 \equiv 3 \pmod{4}\), \(11 \equiv 3 \pmod{4}\).
- \(3^2 \equiv 1 \pmod{4}\), so \(3^{\text{even}} \equiv 1 \pmod{4}\).
- 2026 is even, so:
\[
7^{2026} \equiv 1 \pmod{4}, \quad 11^{2026} \equiv 1 \pmod{4}.
\]
Sum: \(1+1=2 \pmod{4}\).

So:
\[
S \equiv 2 \pmod{4}.
\]

---

### Mod 25

Euler’s theorem: \(\varphi(25) = 20\), so for numbers coprime to 25, \(a^{20} \equiv 1 \pmod{25}\).

- \(2026 = 20 \times 101 + 6\), so \(a^{2026} \equiv a^{6} \pmod{25}\) for \(a\) coprime to 25.

#### For 7 mod 25:
Compute \(7^2 = 49 \equiv 24 \equiv -1 \pmod{25}\).  
Then \(7^6 = (7^2)^3 \equiv (-1)^3 = -1 \equiv 24 \pmod{25}\).

#### For 11 mod 25:
\(11^2 = 121 \equiv 21 \equiv -4 \pmod{25}\).  
\(11^4 \equiv (-4)^2 = 16 \pmod{25}\).  
\(11^6 = 11^4 \cdot 11^2 \equiv 16 \cdot 21 = 336\).  
\(336 \mod 25\): \(25 \times 13 = 325\), remainder \(11\).  
So \(11^6 \equiv 11 \pmod{25}\).

Sum mod 25:
\[
24 + 11 = 35 \equiv 10 \pmod{25}.
\]

So:
\[
S \equiv 10 \pmod{25}.
\]

---

## Step 2: Solve CRT

We have:
\[
S \equiv 2 \pmod{4}, \quad S \equiv 10 \pmod{25}.
\]

Let \(S = 10 + 25k\).  
Mod 4: \(10 + 25k \equiv 2 + k \equiv 2 \pmod{4}\) (since \(25 \equiv 1 \mod 4\)).  
So \(2 + k \equiv 2 \pmod{4} \implies k \equiv 0 \pmod{4}\).

Smallest \(k=0\) gives \(S=10\). Check: \(10 \mod 4 = 2\), \(10 \mod 25 = 10\). Works.

---

\[
\boxed{10}
\]

ANSWER: 10
````


---
## P05 — Strict Nested JSON Schema

### `tkex_139g_hq_plus` — **PASS** (`149` tok @ `28.16 t/s`, hit `84.6%`, verifier: `keys_ok=True id=INC-4821`)

````text
{"incident_id":"INC-4821","severity":"P1","affected_services":["billing-api","webhook-relay"],"timeline":[{"utc":"2026-11-14T03:12Z","event":"alert INC-4821 fired as a P1 outage across billing-api and webhook-relay"},{"utc":"2026-11-14T03:29Z","event":"engineers rolled back the ingress secret"},{"utc":"2026-11-14T03:41Z","event":"error rates returned to 0% and the incident was marked resolved"}],"root_cause":"TLS certificate rotation omitted the intermediate chain","resolved":true}
````

### `tkex_174g_xl` — **PASS** (`160` tok @ `15.5 t/s`, hit `78.8%`, verifier: `keys_ok=True id=INC-4821`)

````text
{"incident_id":"INC-4821","severity":"P1","affected_services":["billing-api","webhook-relay"],"timeline":[{"utc":"2026-11-14T03:12Z","event":"Alert INC-4821 fired as a P1 outage across billing-api and webhook-relay after a TLS certificate rotation omitted the intermediate chain."},{"utc":"2026-11-14T03:29Z","event":"Engineers rolled back the ingress secret."},{"utc":"2026-11-14T03:41Z","event":"Error rates returned to 0% and the incident was marked resolved."}],"root_cause":"A TLS certificate rotation omitted the intermediate chain.","resolved":true}
````

### `unsloth_ud_iq3_xxs` — **PASS** (`160` tok @ `11.78 t/s`, hit `74.6%`, verifier: `keys_ok=True id=INC-4821`)

````text
{"incident_id":"INC-4821","severity":"P1","affected_services":["billing-api","webhook-relay"],"timeline":[{"utc":"2026-11-14T03:12Z","event":"Alert INC-4821 fired as a P1 outage across billing-api and webhook-relay after a TLS certificate rotation omitted the intermediate chain."},{"utc":"2026-11-14T03:29Z","event":"Engineers rolled back the ingress secret."},{"utc":"2026-11-14T03:41Z","event":"Error rates returned to 0% and the incident was marked resolved."}],"root_cause":"A TLS certificate rotation omitted the intermediate chain.","resolved":true}
````


---
## P06 — Algorithms & Edge Cases (Python Dinic)

### `tkex_139g_hq_plus` — **PASS** (`489` tok @ `33.79 t/s`, hit `88.8%`, verifier: `all_dinic_edge_cases_pass`)

````text
```python
from collections import deque

def max_flow(n: int, edges: list[tuple[int, int, int]], s: int, t: int) -> int:
    if s == t:
        return 0

    # Build adjacency list with edge objects: [to, cap, rev_index]
    graph = [[] for _ in range(n)]

    for u, v, cap in edges:
        if u == v:
            continue  # self-loops don't affect flow
        if cap <= 0:
            continue  # zero/negative capacity edges are useless
        if u < 0 or v < 0 or u >= n or v >= n:
            continue  # ignore invalid endpoints
        # forward edge
        graph[u].append([v, cap, len(graph[v])])
        # reverse edge with 0 capacity
        graph[v].append([u, 0, len(graph[u]) - 1])

    flow = 0

    while True:
        # BFS to build level graph
        level = [-1] * n
        level[s] = 0
        queue = deque([s])
        while queue:
            u = queue.popleft()
            for e in graph[u]:
                if e[1] > 0 and level[e[0]] < 0:
                    level[e[0]] = level[u] + 1
                    queue.append(e[0])

        if level[t] < 0:
            break  # no augmenting path

        # DFS with current-arc optimization
        it = [0] * n

        def dfs(u, pushed):
            if u == t:
                return pushed
            while it[u] < len(graph[u]):
                e = graph[u][it[u]]
                v, cap, rev = e
                if cap > 0 and level[v] == level[u] + 1:
                    tr = dfs(v, min(pushed, cap))
                    if tr > 0:
                        e[1] -= tr
                        graph[v][rev][1] += tr
                        return tr
                it[u] += 1
            return 0

        while True:
            pushed = dfs(s, float('inf'))
            if pushed == 0:
                break
            flow += pushed

    return flow
```
````

### `tkex_174g_xl` — **PASS** (`452` tok @ `21.63 t/s`, hit `87.4%`, verifier: `all_dinic_edge_cases_pass`)

````text
```python
from collections import deque

def max_flow(n: int, edges: list[tuple[int, int, int]], s: int, t: int) -> int:
    if s == t:
        return 0

    graph = [[] for _ in range(n)]

    def add_edge(u: int, v: int, cap: int) -> None:
        if u == v or cap <= 0:
            return
        graph[u].append([v, cap, len(graph[v])])
        graph[v].append([u, 0, len(graph[u]) - 1])

    for u, v, cap in edges:
        add_edge(u, v, cap)

    flow = 0
    level = [-1] * n
    it = [0] * n

    def bfs() -> bool:
        for i in range(n):
            level[i] = -1
        level[s] = 0
        q = deque([s])
        while q:
            u = q.popleft()
            for v, cap, _ in graph[u]:
                if cap > 0 and level[v] < 0:
                    level[v] = level[u] + 1
                    q.append(v)
        return level[t] >= 0

    def dfs(u: int, pushed: int) -> int:
        if u == t:
            return pushed
        while it[u] < len(graph[u]):
            e = graph[u][it[u]]
            v, cap, rev = e
            if cap > 0 and level[v] == level[u] + 1:
                tr = dfs(v, min(pushed, cap))
                if tr > 0:
                    e[1] -= tr
                    graph[v][rev][1] += tr
                    return tr
            it[u] += 1
        return 0

    INF = float('inf')
    while bfs():
        for i in range(n):
            it[i] = 0
        while True:
            pushed = dfs(s, INF)
            if pushed == 0:
                break
            flow += pushed

    return flow
```
````

### `unsloth_ud_iq3_xxs` — **PASS** (`418` tok @ `14.52 t/s`, hit `83.7%`, verifier: `all_dinic_edge_cases_pass`)

````text
```python
from collections import deque

def max_flow(n: int, edges: list[tuple[int, int, int]], s: int, t: int) -> int:
    if s == t:
        return 0

    graph = [[] for _ in range(n)]

    def add_edge(u: int, v: int, cap: int) -> None:
        if u == v or cap <= 0:
            return
        graph[u].append([v, cap, len(graph[v])])
        graph[v].append([u, 0, len(graph[u]) - 1])

    for u, v, cap in edges:
        add_edge(u, v, cap)

    flow = 0
    INF = float("inf")

    while True:
        level = [-1] * n
        level[s] = 0
        q = deque([s])
        while q:
            u = q.popleft()
            for v, cap, _ in graph[u]:
                if cap > 0 and level[v] < 0:
                    level[v] = level[u] + 1
                    q.append(v)

        if level[t] < 0:
            break

        it = [0] * n

        def dfs(u: int, pushed: int) -> int:
            if u == t:
                return pushed
            while it[u] < len(graph[u]):
                e = graph[u][it[u]]
                v, cap, rev = e
                if cap > 0 and level[v] == level[u] + 1:
                    tr = dfs(v, min(pushed, cap))
                    if tr > 0:
                        e[1] -= tr
                        graph[v][rev][1] += tr
                        return tr
                it[u] += 1
            return 0

        while True:
            pushed = dfs(s, INF)
            if pushed == 0:
                break
            flow += pushed

    return flow
```
````


---
## P07 — Constraint Logic Puzzle

### `tkex_139g_hq_plus` — **PASS** (`723` tok @ `36.02 t/s`, hit `91.4%`, verifier: `got=['epsilon', 'alpha', 'beta', 'gamma', 'delta']`)

````text
Let's go step-by-step.

**Rule 4:** Epsilon is in slot 1.  
So slot 1 = Epsilon.

**Rule 1:** Alpha is immediately left of Beta.  
Possible pairs: (Alpha, Beta) could be in slots (2,3), (3,4), or (4,5).  
But slot 1 is taken by Epsilon, so Alpha can't be in slot 1.

**Rule 2:** Gamma is not in slot 1 or 5.  
So Gamma can be in slot 2, 3, or 4.

**Rule 5:** Gamma is immediately left of Delta.  
So Gamma and Delta must be consecutive, Gamma first.  
Possible Gamma-Delta pairs: (2,3), (3,4), (4,5).  
But Gamma can't be in slot 5 (rule 2), so (4,5) is possible only if Gamma is in slot 4 and Delta in slot 5 — that's allowed since Gamma is not in slot 5.  
Gamma can't be in slot 1, so (1,2) is out.

**Rule 3:** Delta is somewhere to the right of Beta.  
So Delta's slot number > Beta's slot number.

Let's test possibilities:

---

**Case 1:** Gamma in slot 2, Delta in slot 3.  
Then Delta (slot 3) must be right of Beta → Beta must be in slot 1 or 2.  
Slot 1 is Epsilon, so Beta can't be in slot 1. Beta in slot 2? But slot 2 is Gamma — conflict. So impossible.

---

**Case 2:** Gamma in slot 3, Delta in slot 4.  
Delta (slot 4) right of Beta → Beta must be in slot 1, 2, or 3.  
Slot 1 is Epsilon, slot 3 is Gamma, so Beta must be in slot 2.  
Alpha immediately left of Beta → Alpha in slot 1. But slot 1 is Epsilon — conflict. So impossible.

---

**Case 3:** Gamma in slot 4, Delta in slot 5.  
Delta (slot 5) right of Beta → Beta can be in slot 1–4.  
Slot 1 is Epsilon, slot 4 is Gamma. So Beta could be in slot 2 or 3.  
Alpha immediately left of Beta:  
- If Beta in slot 2 → Alpha in slot 1 (conflict with Epsilon).  
- If Beta in slot 3 → Alpha in slot 2 (possible).  

So Beta in slot 3, Alpha in slot 2.  
Slots so far:  
1: Epsilon  
2: Alpha  
3: Beta  
4: Gamma  
5: Delta  

Check all rules:  
(1) Alpha immediately left of Beta: slot 2 left of slot 3 ✔  
(2) Gamma not in slot 1 or 5: Gamma in slot 4 ✔  
(3) Delta right of Beta: Delta slot 5 > Beta slot 3 ✔  
(4) Epsilon in slot 1 ✔  
(5) Gamma immediately left of Delta: Gamma slot 4, Delta slot 5 ✔  

All satisfied, unique arrangement.

**Final order:** Epsilon, Alpha, Beta, Gamma, Delta.

**ORDER: Epsilon, Alpha, Beta, Gamma, Delta**
````

### `tkex_174g_xl` — **PASS** (`519` tok @ `21.58 t/s`, hit `86.3%`, verifier: `got=['epsilon', 'alpha', 'beta', 'gamma', 'delta']`)

````text
Let’s go through the rules step-by-step.

---

**Rule 4:** Epsilon is in slot 1.  
So:  
Slot 1 = Epsilon.

---

**Rule 1:** Alpha is immediately left of Beta.  
Possible pairs: (Alpha, Beta) could be in slots (2,3), (3,4), or (4,5).  
But slot 1 is taken by Epsilon, so Alpha can’t be in slot 1.

---

**Rule 3:** Delta is somewhere to the right of Beta.  
So Beta cannot be in slot 5 (no room for Delta to the right).

---

**Rule 5:** Gamma is immediately left of Delta.  
So Gamma and Delta form a consecutive pair (Gamma, Delta).

---

**Rule 2:** Gamma is not in slot 1 or 5.  
Gamma can be in slots 2, 3, or 4.

---

Let’s test possible positions for Gamma–Delta:

- If Gamma in slot 2 → Delta in slot 3.  
  Then Alpha–Beta must be somewhere else. Possible Alpha–Beta pairs: (3,4) or (4,5).  
  But slot 3 is Delta, so (3,4) impossible. (4,5) possible? Then Beta in slot 5 → violates Rule 3 (Delta must be right of Beta, but Delta is in slot 3, left of Beta). So no.

- If Gamma in slot 3 → Delta in slot 4.  
  Alpha–Beta possible pairs: (2,3) or (4,5).  
  (2,3): slot 3 is Gamma, so impossible.  
  (4,5): slot 4 is Delta, so impossible. So no.

- If Gamma in slot 4 → Delta in slot 5.  
  Alpha–Beta possible pairs: (2,3) or (3,4).  
  (3,4): slot 4 is Gamma, so impossible.  
  (2,3): works. Alpha in 2, Beta in 3. Delta in 5 is right of Beta (slot 3) ✔. Gamma in 4 is not slot 1 or 5 ✔.

---

Check all slots:  
1: Epsilon  
2: Alpha  
3: Beta  
4: Gamma  
5: Delta  

All rules satisfied.

---

**Final order:**  
ORDER: Epsilon, Alpha, Beta, Gamma, Delta
````

### `unsloth_ud_iq3_xxs` — **PASS** (`439` tok @ `15.77 t/s`, hit `82.5%`, verifier: `got=['epsilon', 'alpha', 'beta', 'gamma', 'delta']`)

````text
Let’s go step-by-step.

---

**Rule 4:** Epsilon is in slot 1.  
So:  
Slot 1 = Epsilon.

---

**Rule 1:** Alpha is immediately left of Beta.  
Possible positions for (Alpha, Beta): (2,3), (3,4), (4,5).  
(1,2) is impossible because slot 1 is Epsilon.

---

**Rule 3:** Delta is somewhere to the right of Beta.  
So Beta cannot be in slot 5.

---

**Rule 5:** Gamma is immediately left of Delta.  
Possible positions for (Gamma, Delta): (2,3), (3,4), (4,5).  
Gamma cannot be in slot 1 or 5 (Rule 2), so (1,2) is out anyway.

---

Let’s test possible (Alpha, Beta) placements:

---

**Case 1:** Alpha=2, Beta=3.  
Then Delta must be right of Beta → Delta in slot 4 or 5.  
Gamma immediately left of Delta:  
- If Delta=4 → Gamma=3, but slot 3 is Beta → impossible.  
- If Delta=5 → Gamma=4, possible.  
So: slots: 1=Epsilon, 2=Alpha, 3=Beta, 4=Gamma, 5=Delta.  
Check Gamma not in 1 or 5 → Gamma=4 OK.  
This works.

---

**Case 2:** Alpha=3, Beta=4.  
Delta right of Beta → Delta=5.  
Gamma immediately left of Delta → Gamma=4, but slot 4 is Beta → impossible.

---

**Case 3:** Alpha=4, Beta=5.  
Delta right of Beta → impossible (no slot right of 5).

---

Only Case 1 works.

---

Final order:  
Slot 1: Epsilon  
Slot 2: Alpha  
Slot 3: Beta  
Slot 4: Gamma  
Slot 5: Delta  

**ORDER: Epsilon, Alpha, Beta, Gamma, Delta**
````


---
## P08 — SQL Window Analytics

### `tkex_139g_hq_plus` — **FAIL** (`106` tok @ `32.18 t/s`, hit `87.7%`, verifier: `exception: misuse of window function LAG()`)

````text
```sql
SELECT user_id, COUNT(*) AS session_count
FROM (
  SELECT user_id,
         SUM(CASE WHEN ts - LAG(ts) OVER (PARTITION BY user_id ORDER BY ts) > 1800 OR LAG(ts) OVER (PARTITION BY user_id ORDER BY ts) IS NULL THEN 1 ELSE 0 END) OVER (PARTITION BY user_id ORDER BY ts) AS session_id
  FROM events
)
GROUP BY user_id
ORDER BY user_id ASC;
```
````

### `tkex_174g_xl` — **PASS** (`130` tok @ `19.48 t/s`, hit `84.8%`, verifier: `rows=[(1, 3), (2, 1)]`)

````text
```sql
WITH ordered AS (
  SELECT
    user_id,
    ts,
    LAG(ts) OVER (PARTITION BY user_id ORDER BY ts) AS prev_ts
  FROM events
),
session_starts AS (
  SELECT
    user_id,
    CASE
      WHEN prev_ts IS NULL OR ts - prev_ts > 1800 THEN 1
      ELSE 0
    END AS is_new_session
  FROM ordered
)
SELECT
  user_id,
  SUM(is_new_session) AS session_count
FROM session_starts
GROUP BY user_id
ORDER BY user_id ASC;
```
````

### `unsloth_ud_iq3_xxs` — **PASS** (`119` tok @ `12.43 t/s`, hit `81.0%`, verifier: `rows=[(1, 3), (2, 1)]`)

````text
```sql
WITH ordered AS (
  SELECT
    user_id,
    ts,
    CASE
      WHEN ts - LAG(ts) OVER (PARTITION BY user_id ORDER BY ts) > 1800
        OR LAG(ts) OVER (PARTITION BY user_id ORDER BY ts) IS NULL
      THEN 1
      ELSE 0
    END AS is_new_session
  FROM events
)
SELECT
  user_id,
  SUM(is_new_session) AS session_count
FROM ordered
GROUP BY user_id
ORDER BY user_id ASC;
```
````


---
## P09 — Strict Negative Constraints (IFEval-hard)

### `tkex_139g_hq_plus` — **FAIL** (`188` tok @ `30.95 t/s`, hit `88.8%`, verifier: `paras=3 sents=[2, 2, 2] no_z=False no_bul=True starts=True`)

````text
Routing in a Mixture-of-Experts transformer sends each token to a small subset of specialized expert sub-networks chosen by a learned gate, rather than passing it through one monolithic feed-forward block. A dense transformer instead applies the same full feed-forward layer to every token, so all parameters participate in every forward pass.

Memory demands differ sharply because MoE models hold many more total parameters across their experts while activating only a fraction per token, which lowers compute per token but still requires storing the entire expert pool. Dense transformers keep a single compact parameter set that is fully active, making their memory footprint simpler and often smaller at equal active capacity.

Throughput favors MoE when hardware can dispatch tokens across experts efficiently, since sparse activation cuts the arithmetic work per token and enables larger effective model capacity at similar cost. Dense transformers deliver steadier, more predictable throughput because every token follows an identical path with no gate decisions or load-balancing overhead.
````

### `tkex_174g_xl` — **PASS** (`209` tok @ `17.21 t/s`, hit `84.5%`, verifier: `paras=3 sents=[2, 2, 2] no_z=True no_bul=True starts=True`)

````text
Routing in a sparse Mixture of Experts model sends each token to only a small subset of expert sub-networks selected by a learned gate, whereas a dense transformer passes every token through the same full feed-forward layer. This selective dispatch means the gate must balance load across experts and make discrete choices that are harder to train than a single continuous pathway.

Memory in a sparse MoE model is dominated by storing many expert parameters even though each token activates few of them, while a dense transformer keeps one compact set of weights that every token uses. The practical consequence is that MoE can hold far more total capacity at a similar per-token compute cost, but it demands more storage and careful sharding across devices.

Throughput for MoE depends heavily on how evenly tokens spread across experts, since uneven routing creates idle experts and communication overhead that can erode its compute savings. A dense transformer offers predictable, uniform work per token and simpler scaling, so MoE wins on throughput mainly when routing is well balanced and the hardware can handle the extra parameter traffic.
````

### `unsloth_ud_iq3_xxs` — **PASS** (`180` tok @ `11.07 t/s`, hit `80.4%`, verifier: `paras=3 sents=[2, 2, 2] no_z=True no_bul=True starts=True`)

````text
Routing in a dense transformer sends every token through the same full feed-forward network, so each token activates all parameters in that layer. Routing in a mixture-of-experts model instead uses a learned gate to select a small subset of expert feed-forward networks for each token, activating only a fraction of total parameters.

Memory in a dense transformer scales directly with parameter count because every weight must be stored and loaded for each forward pass. Memory in an MoE model is dominated by the total expert pool, which can be very large, yet only the selected experts are read per token, so capacity grows without a matching rise in per-token compute.

Throughput in a dense transformer is predictable and uniform across tokens, which simplifies hardware scheduling and batch efficiency. Throughput in an MoE model can be higher for a given compute budget, but it depends on balanced expert assignment and efficient all-to-all communication across devices.
````


---
## P10 — Technical EN->FR Precision

### `tkex_139g_hq_plus` — **PASS** (`105` tok @ `32.46 t/s`, hit `90.8%`, verifier: `len=372`)

````text
Les chargements non alignés en mémoire globale brisent la coalescence des warps sur les multiprocesseurs de streaming Ampere, amplifiant le trafic des lignes de cache L2 jusqu'à 4x. Le compactage des poids INT4 dans des chargements vectorisés de 128 bits, tout en éliminant les conflits de bancs en mémoire partagée, porte l'utilisation soutenue de la HBM au-delà de 85 %.
````

### `tkex_174g_xl` — **PASS** (`105` tok @ `17.0 t/s`, hit `87.1%`, verifier: `len=372`)

````text
Les chargements non alignés en mémoire globale brisent la coalescence des warps sur les multiprocesseurs de streaming Ampere, amplifiant jusqu'à 4x le trafic des lignes de cache L2. Le compactage des poids INT4 dans des chargements vectorisés de 128 bits, tout en éliminant les conflits de bancs en mémoire partagée, porte l'utilisation soutenue de la HBM au-delà de 85 %.
````

### `unsloth_ud_iq3_xxs` — **PASS** (`105` tok @ `14.03 t/s`, hit `83.8%`, verifier: `len=372`)

````text
Les chargements non alignés en mémoire globale brisent la coalescence des warps sur les multiprocesseurs de streaming Ampere, amplifiant jusqu'à 4x le trafic des lignes de cache L2. Le compactage des poids INT4 dans des chargements vectorisés de 128 bits, tout en éliminant les conflits de bancs en mémoire partagée, porte l'utilisation soutenue de la HBM au-delà de 85 %.
````


---
## P11 — Needle & Conflicting Overrides

### `tkex_139g_hq_plus` — **PASS** (`23` tok @ `30.22 t/s`, hit `86.9%`, verifier: `got={'max_batch': 8, 'kv_bits': 4, 'spec_k': 11}`)

````text
{"max_batch": 8, "kv_bits": 4, "spec_k": 11}
````

### `tkex_174g_xl` — **PASS** (`23` tok @ `15.53 t/s`, hit `83.6%`, verifier: `got={'max_batch': 8, 'kv_bits': 4, 'spec_k': 11}`)

````text
{"max_batch": 8, "kv_bits": 4, "spec_k": 11}
````

### `unsloth_ud_iq3_xxs` — **PASS** (`23` tok @ `10.55 t/s`, hit `80.5%`, verifier: `got={'max_batch': 8, 'kv_bits': 4, 'spec_k': 11}`)

````text
{"max_batch": 8, "kv_bits": 4, "spec_k": 11}
````


---
## P12 — Long-Generation Coherence (HTML/JS Physics)

### `tkex_139g_hq_plus` — **FAIL** (`1500` tok @ `31.57 t/s`, hit `88.0%`, verifier: `len=4609 complete_html=False`)

````text
```html
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Spring-Mass Pendulum Simulation (RK4)</title>
<style>
  * { box-sizing: border-box; }
  body {
    margin: 0;
    padding: 0;
    background: #0b0f1a;
    color: #e6edf3;
    font-family: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
    display: flex;
    flex-direction: column;
    align-items: center;
    min-height: 100vh;
  }
  h1 {
    font-size: 1.1rem;
    font-weight: 600;
    letter-spacing: 0.04em;
    margin: 14px 0 6px;
    color: #9fb3c8;
  }
  #canvasWrap {
    position: relative;
    width: min(92vw, 760px);
    aspect-ratio: 16 / 10;
    background: #101624;
    border: 1px solid #22304a;
    border-radius: 10px;
    overflow: hidden;
    box-shadow: 0 8px 24px rgba(0,0,0,0.45);
  }
  canvas { display: block; width: 100%; height: 100%; }
  #controls {
    width: min(92vw, 760px);
    margin-top: 12px;
    display: flex;
    flex-wrap: wrap;
    gap: 12px;
    align-items: center;
    justify-content: space-between;
    padding: 12px 16px;
    background: #131b2b;
    border: 1px solid #22304a;
    border-radius: 10px;
  }
  .group { display: flex; align-items: center; gap: 10px; }
  button {
    background: #1f6feb;
    color: #fff;
    border: none;
    border-radius: 8px;
    padding: 9px 18px;
    font-size: 0.95rem;
    font-weight: 600;
    cursor: pointer;
    transition: background 0.15s ease, transform 0.1s ease;
    min-width: 96px;
  }
  button:hover { background: #388bfd; }
  button:active { transform: scale(0.97); }
  button.paused { background: #2d8a4e; }
  button.paused:hover { background: #3aa862; }
  input[type="range"] {
    -webkit-appearance: none;
    appearance: none;
    width: 180px;
    height: 6px;
    background: #22304a;
    border-radius: 3px;
    outline: none;
    cursor: pointer;
  }
  input[type="range"]::-webkit-slider-thumb {
    -webkit-appearance: none;
    appearance: none;
    width: 16px;
    height: 16px;
    border-radius: 50%;
    background: #58a6ff;
    border: 2px solid #0b0f1a;
    box-shadow: 0 0 6px rgba(88,166,255,0.6);
  }
  input[type="range"]::-moz-range-thumb {
    width: 16px;
    height: 16px;
    border-radius: 50%;
    background: #58a6ff;
    border: 2px solid #0b0f1a;
    box-shadow: 0 0 6px rgba(88,166,255,0.6);
  }
  label { font-size: 0.9rem; color: #9fb3c8; }
  .value { font-variant-numeric: tabular-nums; color: #58a6ff; font-weight: 600; min-width: 42px; text-align: right; }
  .hint { font-size: 0.78rem; color: #6b7d95; width: 100%; text-align: center; margin-top: 4px; }
</style>
</head>
<body>
<h1>SPRING-MASS PENDULUM · RK4 INTEGRATOR</h1>
<div id="canvasWrap"><canvas id="canvas"></canvas></div>
<div id="controls">
  <div class="group">
    <button id="playBtn">Pause</button>
  </div>
  <div class="group">
    <label for="gravitySlider">Gravity</label>
    <input id="gravitySlider" type="range" min="0" max="20" step="0.1" value="9.8">
    <span class="value" id="gravityValue">9.8</span>
  </div>
  <div class="hint">Drag the mass to reposition it · Release to let it swing · RK4 fixed-step integration</div>
</div>

<script>
(function () {
  "use strict";

  const canvas = document.getElementById("canvas");
  const ctx = canvas.getContext("2d");
  const playBtn = document.getElementById("playBtn");
  const gravitySlider = document.getElementById("gravitySlider");
  const gravityValue = document.getElementById("gravityValue");

  // ---------- Simulation parameters ----------
  const PIVOT_X = 0.5;          // normalized canvas coords (0..1)
  const PIVOT_Y = 0.16;
  const SPRING_REST_LEN = 0.30; // normalized length at rest
  const SPRING_K = 55;          // spring stiffness (N/m-ish, scaled)
  const MASS = 1.0;             // mass
  const DAMPING = 0.35;         // linear damping coefficient
  const RK4_STEP = 1 / 240;     // fixed integration step (seconds)
  const MAX_SUBSTEPS = 8;       // cap per frame to avoid spiral of death

  let gravity = parseFloat(gravitySlider.value);
  let running = true;

  // State: position (x, y) relative to pivot in normalized units, velocity (vx, vy)
  // We treat the spring as a 2D spring attached to a fixed pivot, with gravity acting downward.
  // This is a "spring-mass pendulum": the mass hangs from a spring and swings.
  let state = {
    x: 0.0,
    y: SPRING_REST_LEN,
    vx: 0.0,
    vy: 0.0
  };

  // ---------- Physics ----------
  // Acceleration function: a = F/m
  // Spring force: F_spring = -k * (L - restLen) * unit_vector_from_pivot_to_mass
  //
````

### `tkex_174g_xl` — **FAIL** (`1500` tok @ `19.23 t/s`, hit `84.4%`, verifier: `len=4722 complete_html=False`)

````text
```html
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Spring-Mass Pendulum Simulation (RK4)</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    background: #0d1117;
    color: #e6edf3;
    font-family: system-ui, -apple-system, sans-serif;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    min-height: 100vh;
    gap: 12px;
    padding: 16px;
  }
  canvas {
    background: #161b22;
    border: 1px solid #30363d;
    border-radius: 8px;
    box-shadow: 0 4px 24px rgba(0,0,0,0.5);
    display: block;
  }
  .controls {
    display: flex;
    align-items: center;
    gap: 16px;
    background: #161b22;
    border: 1px solid #30363d;
    border-radius: 8px;
    padding: 12px 20px;
    flex-wrap: wrap;
    justify-content: center;
  }
  .control-group {
    display: flex;
    align-items: center;
    gap: 8px;
  }
  label {
    font-size: 14px;
    color: #8b949e;
    white-space: nowrap;
  }
  input[type="range"] {
    width: 160px;
    accent-color: #58a6ff;
    cursor: pointer;
  }
  .value {
    font-size: 14px;
    color: #58a6ff;
    font-variant-numeric: tabular-nums;
    min-width: 48px;
    text-align: right;
  }
  button {
    background: #238636;
    color: #fff;
    border: none;
    border-radius: 6px;
    padding: 8px 20px;
    font-size: 14px;
    font-weight: 600;
    cursor: pointer;
    transition: background 0.15s;
  }
  button:hover { background: #2ea043; }
  button.paused { background: #da3633; }
  button.paused:hover { background: #f85149; }
  .info {
    font-size: 12px;
    color: #8b949e;
    text-align: center;
    max-width: 600px;
    line-height: 1.5;
  }
</style>
</head>
<body>
<canvas id="canvas" width="700" height="600"></canvas>
<div class="controls">
  <div class="control-group">
    <label for="gravity">Gravity:</label>
    <input type="range" id="gravity" min="0" max="30" step="0.1" value="9.81">
    <span class="value" id="gravityVal">9.81</span>
  </div>
  <div class="control-group">
    <label for="stiffness">Stiffness:</label>
    <input type="range" id="stiffness" min="10" max="500" step="1" value="120">
    <span class="value" id="stiffnessVal">120</span>
  </div>
  <div class="control-group">
    <label for="damping">Damping:</label>
    <input type="range" id="damping" min="0" max="5" step="0.05" value="0.3">
    <span class="value" id="dampingVal">0.30</span>
  </div>
  <button id="toggleBtn">Pause</button>
  <button id="resetBtn">Reset</button>
</div>
<div class="info">
  Spring-mass pendulum: a mass attached to a spring anchored at the top. The spring can stretch and rotate freely.
  Integrated with 4th-order Runge-Kutta (RK4). Drag the mass to reposition it.
</div>

<script>
(function() {
  "use strict";

  const canvas = document.getElementById("canvas");
  const ctx = canvas.getContext("2d");
  const W = canvas.width;
  const H = canvas.height;

  // --- Physical parameters ---
  const params = {
    gravity: 9.81,
    stiffness: 120,   // spring constant k (N/m)
    damping: 0.3,     // damping coefficient
    mass: 1.0,        // mass (kg)
    restLength: 150,  // natural spring length in pixels
    anchorX: W / 2,
    anchorY: 80,
    pixelsPerMeter: 100
  };

  // State: [x, y, vx, vy] in pixel coordinates (scaled by pixelsPerMeter for physics)
  // We'll work in pixel units directly, treating pixelsPerMeter as conversion.
  // Actually, let's work in meters for physics and convert to pixels for rendering.
  // State in meters: [x, y, vx, vy] relative to anchor.
  // Anchor at (0,0) in physics coords, y positive downward.

  let state = [0, 0, 0, 0]; // x, y (meters), vx, vy (m/s)
  let running = true;
  let lastTime = performance.now();
  let accumulator = 0;
  const FIXED_DT = 1 / 240; // physics timestep

  // Initialize: mass hanging below anchor at rest length, slightly offset
  function resetState() {
    const restM = params.restLength / params.pixelsPerMeter;
    state = [0.3, restM, 0, 0]; // slightly offset to the right
  }
  resetState();

  // --- RK4 integrator ---
  // Derivative function: returns [dx, dy, dvx, dvy]
  function derivatives(s) {
    const x = s[0], y = s[1], vx = s[2], vy = s[3];
    const m = params.mass;
    const k = params.stiffness;
    const c = params.damping;
    const g = params.gravity;
    const restM = params.restLength / params.pixelsPerMeter;

    // Distance from anchor (origin)
    const r = Math.sqrt(x * x + y * y);
    if (r < 1e-9) return [vx, vy, 0, g];

    // Spring force: F = -k * (r - restLength) * (unit vector)
    const stretch = r - restM;
    const fx_spring = -k
````

### `unsloth_ud_iq3_xxs` — **FAIL** (`1500` tok @ `14.48 t/s`, hit `80.7%`, verifier: `len=4567 complete_html=False`)

````text
```html
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Spring-Mass Pendulum · RK4</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    background: #0b0e14;
    display: flex;
    justify-content: center;
    align-items: center;
    min-height: 100vh;
    font-family: system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif;
    color: #e6edf3;
  }
  .container {
    background: #161b22;
    border-radius: 24px;
    padding: 20px;
    box-shadow: 0 20px 40px rgba(0,0,0,0.6), 0 0 0 1px #30363d;
    display: flex;
    flex-direction: column;
    gap: 16px;
  }
  canvas {
    display: block;
    border-radius: 16px;
    background: #0d1117;
    box-shadow: inset 0 0 0 1px #30363d;
    cursor: grab;
    width: 100%;
    height: auto;
  }
  .controls {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 16px;
    padding: 4px 8px;
  }
  .control-group {
    display: flex;
    align-items: center;
    gap: 10px;
    background: #0d1117;
    padding: 8px 16px;
    border-radius: 40px;
    border: 1px solid #30363d;
  }
  label {
    font-size: 0.9rem;
    font-weight: 500;
    color: #8b949e;
    letter-spacing: 0.3px;
  }
  input[type="range"] {
    -webkit-appearance: none;
    appearance: none;
    width: 160px;
    height: 6px;
    background: #30363d;
    border-radius: 3px;
    outline: none;
  }
  input[type="range"]::-webkit-slider-thumb {
    -webkit-appearance: none;
    appearance: none;
    width: 18px;
    height: 18px;
    background: #58a6ff;
    border-radius: 50%;
    cursor: pointer;
    box-shadow: 0 0 8px #58a6ff88;
    transition: transform 0.1s;
  }
  input[type="range"]::-webkit-slider-thumb:hover {
    transform: scale(1.15);
  }
  input[type="range"]::-moz-range-thumb {
    width: 18px;
    height: 18px;
    background: #58a6ff;
    border: none;
    border-radius: 50%;
    cursor: pointer;
    box-shadow: 0 0 8px #58a6ff88;
  }
  .value-badge {
    background: #21262d;
    padding: 4px 10px;
    border-radius: 20px;
    font-size: 0.85rem;
    font-weight: 600;
    color: #58a6ff;
    min-width: 48px;
    text-align: center;
    font-variant-numeric: tabular-nums;
  }
  button {
    background: #21262d;
    border: 1px solid #30363d;
    color: #e6edf3;
    padding: 10px 24px;
    border-radius: 40px;
    font-size: 0.95rem;
    font-weight: 600;
    cursor: pointer;
    transition: all 0.15s;
    letter-spacing: 0.3px;
    display: flex;
    align-items: center;
    gap: 8px;
  }
  button:hover {
    background: #30363d;
    border-color: #58a6ff;
  }
  button:active {
    transform: scale(0.97);
  }
  button.playing {
    background: #1f6feb;
    border-color: #58a6ff;
    color: white;
  }
  button.playing:hover {
    background: #388bfd;
  }
  .status {
    margin-left: auto;
    font-size: 0.8rem;
    color: #8b949e;
    font-variant-numeric: tabular-nums;
    display: flex;
    gap: 16px;
  }
  .status span {
    color: #58a6ff;
    font-weight: 600;
  }
</style>
</head>
<body>
<div class="container">
  <canvas id="canvas" width="700" height="500"></canvas>
  <div class="controls">
    <div class="control-group">
      <label for="gravitySlider">Gravity</label>
      <input type="range" id="gravitySlider" min="0" max="20" step="0.1" value="9.8">
      <span class="value-badge" id="gravityValue">9.8</span>
    </div>
    <button id="playPauseBtn" class="playing">
      <span id="btnIcon">⏸</span>
      <span id="btnText">Pause</span>
    </button>
    <div class="status">
      <div>Energy: <span id="energyDisplay">0.00</span></div>
      <div>t: <span id="timeDisplay">0.00</span>s</div>
    </div>
  </div>
</div>

<script>
(function() {
  'use strict';

  // ─── Canvas setup ───────────────────────────────────────────────────────────
  const canvas = document.getElementById('canvas');
  const ctx = canvas.getContext('2d');
  const W = canvas.width;
  const H = canvas.height;

  // ─── Physical parameters ────────────────────────────────────────────────────
  // Spring-mass pendulum: a mass attached to a spring, swinging in 2D.
  // Coordinates: x = horizontal displacement from pivot, y = vertical displacement
  // (positive y is DOWNWARD, so gravity acts in +y direction).
  //
  // Equations of motion:
  //   m * x'' = -k * (r - L0) * (x / r)      (spring force, radial)
  //   m * y'' = -k * (r - L0) * (y / r) + m * g   (spring force + gravity)
  //
  // where r = sqrt(x² + y²), L0 = rest length of spring.
  //
  // State
````

