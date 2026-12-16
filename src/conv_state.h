// One conversation's state as host bytes, for a file (tools/kv_file.h): what a window (and its drafter) must hold to continue
// a conversation exactly where it stopped. Each engine lists its state arrays as device regions: the recurrent states whole,
// the position-addressed caches (K/V, compressed rows, indexer pools) up to the position only. A part = one object's state
// (the window, a drafter): its host scalars and its regions' bytes, in the engine's own order (the file does not interpret them;
// the loader checks the counts and sizes against the same engine's regions for the same position).
#pragma once
#include <cuda_runtime.h>

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace kurhah {

struct StateRegion {
    void* dev;
    uint64_t bytes;
};

struct StatePart {
    std::string name;
    std::vector<uint8_t> host;                  // the object's scalars (StateWriter / StateReader)
    std::vector<std::vector<uint8_t>> dev;      // its regions' bytes, in order
};

struct ConvState {
    int64_t pos = 0;
    std::vector<int32_t> tokens;                // the committed tokens, position -> id (pos of them)
    std::vector<StatePart> parts;
    uint64_t bytes() const {
        uint64_t b = tokens.size() * 4;
        for (const auto& p : parts) {
            b += p.host.size();
            for (const auto& d : p.dev) b += d.size();
        }
        return b;
    }
    const StatePart* part(const std::string& n) const {
        for (const auto& p : parts) if (p.name == n) return &p;
        return nullptr;
    }
};

struct StateWriter {
    std::vector<uint8_t>& b;
    template <class T> void put(const T& v) {
        const size_t at = b.size();
        b.resize(at + sizeof(T));
        std::memcpy(b.data() + at, &v, sizeof(T));
    }
    template <class T> void put_n(const T* v, size_t n) {
        const size_t at = b.size();
        b.resize(at + n * sizeof(T));
        if (n) std::memcpy(b.data() + at, v, n * sizeof(T));
    }
};

struct StateReader {
    const std::vector<uint8_t>& b;
    size_t at = 0;
    template <class T> T get() {
        T v;
        get_n(&v, 1);
        return v;
    }
    template <class T> void get_n(T* v, size_t n) {
        if (at + n * sizeof(T) > b.size()) throw std::runtime_error("kv state: host scalars truncated");
        if (n) std::memcpy(v, b.data() + at, n * sizeof(T));
        at += n * sizeof(T);
    }
};

// device -> host, synchronous (the caller has synchronized the engine's streams)
inline void state_pull(const std::vector<StateRegion>& r, StatePart& p) {
    p.dev.resize(r.size());
    for (size_t i = 0; i < r.size(); ++i) {
        p.dev[i].resize(r[i].bytes);
        if (r[i].bytes && cudaMemcpy(p.dev[i].data(), r[i].dev, r[i].bytes, cudaMemcpyDeviceToHost) != cudaSuccess)
            throw std::runtime_error("kv state: device read failed");
    }
}

// host -> device; the regions must be the ones the same engine lists for the same position
inline void state_push(const std::vector<StateRegion>& r, const StatePart& p) {
    if (r.size() != p.dev.size()) throw std::runtime_error("kv state: '" + p.name + "' has " + std::to_string(p.dev.size()) + " arrays, the engine " + std::to_string(r.size()));
    for (size_t i = 0; i < r.size(); ++i)
        if (r[i].bytes != p.dev[i].size()) throw std::runtime_error("kv state: '" + p.name + "' array " + std::to_string(i) + " size differs from the engine's");
    for (size_t i = 0; i < r.size(); ++i)
        if (r[i].bytes && cudaMemcpy(r[i].dev, p.dev[i].data(), r[i].bytes, cudaMemcpyHostToDevice) != cudaSuccess)
            throw std::runtime_error("kv state: device write failed");
    if (cudaDeviceSynchronize() != cudaSuccess) throw std::runtime_error("kv state: device write failed");
}

}  // namespace kurhah
