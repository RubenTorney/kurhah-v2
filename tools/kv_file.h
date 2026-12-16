// kurhah-serve: a conversation's state in a file (Strata's session files, simplified), so that a chat can be resumed later
// without reading its prompt again.
//
// Format 1, little-endian:
//   "KURHAHKV" | u32 format (1) | u32 header length | header (one JSON object, ASCII)
//   | i32 tokens[n_tokens] | u32 parts | per part: u32 name length, name, u64 host length, host bytes, u32 arrays,
//     per array: u64 length, bytes | u64 payload hash (kv_hash64 over everything after the header)
// The header binds the file: "engine" (version + state layout), "model" (sampled fingerprint of the GGUF shards: size, first
// and last MiB), "config" (the settings that change what the saved bytes mean: architecture, max_cells, K/V type). A load
// with any other identity is refused before the payload is read; the hash catches a truncated or damaged file. The hash is
// not an authentication: load trusted files only. Writes go to "<path>.tmp", flushed, then renamed over <path>.
#pragma once
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <regex>
#include <stdexcept>
#include <string>
#include <vector>
#include <ctime>

#ifndef _WIN32
#include <unistd.h>
#else
#include <io.h>
#endif

#include "../src/conv_state.h"

namespace kurhah {

#ifndef KURHAH_VERSION
#define KURHAH_VERSION "dev"
#endif

// non-cryptographic 64-bit hash, 8 bytes a step (corruption checks, not adversarial input)
struct KvHasher {
    uint64_t h = 0x9E3779B97F4A7C15ull, n = 0;
    static uint64_t mix(uint64_t x) {
        x ^= x >> 33; x *= 0xff51afd7ed558ccdull; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ull; x ^= x >> 33;
        return x;
    }
    void update(const void* data, size_t len) {
        const uint8_t* p = (const uint8_t*) data;
        n += len;
        size_t i = 0;
        for (; i + 8 <= len; i += 8) {
            uint64_t w;
            std::memcpy(&w, p + i, 8);
            h = (h ^ (w * 0x87c37b91114253d5ull)) * 0x4cf5ad432745937full + 0x52dce729;
            h = (h << 31) | (h >> 33);
        }
        if (i < len) {
            uint64_t w = 0;
            std::memcpy(&w, p + i, len - i);
            h = (h ^ (w * 0x87c37b91114253d5ull) ^ (len - i)) * 0x4cf5ad432745937full;
        }
    }
    uint64_t digest() const { return mix(h ^ n); }
};

inline std::string kv_hex(uint64_t v) {
    char b[17];
    std::snprintf(b, sizeof b, "%016llx", (unsigned long long) v);
    return b;
}

// The model's files as the fingerprint sees them: every shard of "<stem>-00001-of-0000N.gguf", else the one file. Per file: its
// index, size, first and last MiB (a model folder moved elsewhere still matches; an edit inside a file of the same size does not
// show: model files must not change while their sessions are kept).
inline std::string kv_model_fingerprint(const std::string& first) {
    namespace fs = std::filesystem;
    std::vector<fs::path> files;
    const fs::path p(first);
    std::smatch m;
    const std::string name = p.filename().string();
    static const std::regex re("(.*)-([0-9]{5})-of-([0-9]{5})\\.gguf");
    if (std::regex_match(name, m, re)) {
        const int n = std::stoi(m[3].str());
        for (int i = 1; i <= n; ++i) {
            char b[64];
            std::snprintf(b, sizeof b, "-%05d-of-%05d.gguf", i, n);
            files.push_back(p.parent_path() / (m[1].str() + b));
        }
    } else {
        files.push_back(p);
    }
    KvHasher h;
    std::vector<uint8_t> buf(1 << 20);
    for (size_t i = 0; i < files.size(); ++i) {
        std::error_code ec;
        const uint64_t size = fs::file_size(files[i], ec);
        if (ec) throw std::runtime_error("kv: cannot read the model file " + files[i].filename().string());
        h.update(&i, sizeof i);
        h.update(&size, sizeof size);
        FILE* f = std::fopen(files[i].string().c_str(), "rb");
        if (!f) throw std::runtime_error("kv: cannot open the model file " + files[i].filename().string());
        const size_t a = std::fread(buf.data(), 1, buf.size(), f);
        h.update(buf.data(), a);
        if (size > buf.size()) {
#ifdef _WIN32
            _fseeki64(f, (int64_t) (size - buf.size()), SEEK_SET);
#else
            fseeko(f, (off_t) (size - buf.size()), SEEK_SET);
#endif
            const size_t b = std::fread(buf.data(), 1, buf.size(), f);
            h.update(buf.data(), b);
        }
        std::fclose(f);
    }
    return kv_hex(h.digest());
}

struct KvIdentity {
    std::string engine, arch, model, config;   // config: a readable "key=value;..." string (compared whole)
};

// the value of "key" in the header (strings without escapes, integers); "" when absent
inline std::string kv_header_field(const std::string& j, const char* key) {
    const std::string k = std::string("\"") + key + "\":";
    size_t p = j.find(k);
    if (p == std::string::npos) return "";
    p += k.size();
    if (p < j.size() && j[p] == '"') {
        const size_t e = j.find('"', p + 1);
        return e == std::string::npos ? "" : j.substr(p + 1, e - p - 1);
    }
    size_t e = p;
    while (e < j.size() && (std::isdigit((unsigned char) j[e]) || j[e] == '-')) ++e;
    return j.substr(p, e - p);
}

class KvOut {
public:
    explicit KvOut(FILE* f) : f_(f) {}
    void put(const void* p, size_t n) {
        if (n && std::fwrite(p, 1, n, f_) != n) throw std::runtime_error("kv: write failed (disk full?)");
        h_.update(p, n);
        bytes_ += n;
    }
    template <class T> void val(const T& v) { put(&v, sizeof v); }
    uint64_t digest() const { return h_.digest(); }
    uint64_t bytes() const { return bytes_; }
private:
    FILE* f_;
    KvHasher h_;
    uint64_t bytes_ = 0;
};

// Returns the file's size. Throws on failure (the temporary file is removed; an older file at `path` stays as it was).
inline uint64_t kv_write(const std::string& path, const KvIdentity& id, const ConvState& s) {
    namespace fs = std::filesystem;
    const std::string tmp = path + ".tmp";
    std::error_code ec;
    if (fs::path(path).has_parent_path()) fs::create_directories(fs::path(path).parent_path(), ec);
    FILE* f = std::fopen(tmp.c_str(), "wb");
    if (!f) throw std::runtime_error("kv: cannot create " + tmp);
    std::vector<char> vbuf(8 << 20);
    std::setvbuf(f, vbuf.data(), _IOFBF, vbuf.size());
    try {
        char hd[1024];
        std::snprintf(hd, sizeof hd,
                      "{\"format\":1,\"engine\":\"%s\",\"arch\":\"%s\",\"model\":\"%s\",\"config\":\"%s\",\"pos\":%lld,\"n_tokens\":%lld,"
                      "\"state_bytes\":%llu,\"created\":%lld}",
                      id.engine.c_str(), id.arch.c_str(), id.model.c_str(), id.config.c_str(), (long long) s.pos, (long long) s.tokens.size(),
                      (unsigned long long) s.bytes(), (long long) std::time(nullptr));
        const std::string header = hd;
        const uint32_t fmt = 1, hl = (uint32_t) header.size();
        if (std::fwrite("KURHAHKV", 1, 8, f) != 8 || std::fwrite(&fmt, 4, 1, f) != 1 || std::fwrite(&hl, 4, 1, f) != 1 ||
            std::fwrite(header.data(), 1, hl, f) != hl)
            throw std::runtime_error("kv: write failed (disk full?)");
        KvOut o(f);
        o.put(s.tokens.data(), s.tokens.size() * 4);
        o.val((uint32_t) s.parts.size());
        for (const auto& p : s.parts) {
            o.val((uint32_t) p.name.size());
            o.put(p.name.data(), p.name.size());
            o.val((uint64_t) p.host.size());
            o.put(p.host.data(), p.host.size());
            o.val((uint32_t) p.dev.size());
            for (const auto& d : p.dev) {
                o.val((uint64_t) d.size());
                o.put(d.data(), d.size());
            }
        }
        const uint64_t dg = o.digest();
        if (std::fwrite(&dg, 8, 1, f) != 1 || std::fflush(f) != 0) throw std::runtime_error("kv: write failed (disk full?)");
#ifdef _WIN32
        _commit(_fileno(f));
#else
        fsync(fileno(f));
#endif
        std::fclose(f);
        f = nullptr;
        fs::rename(tmp, path, ec);
        if (ec) throw std::runtime_error("kv: cannot rename the file: " + ec.message());
        return 16 + hl + o.bytes() + 8;
    } catch (...) {
        if (f) std::fclose(f);
        fs::remove(tmp, ec);
        throw;
    }
}

// The header of a state file (the front end reads it too); throws when it is not one.
inline std::string kv_read_header(FILE* f) {
    char magic[8];
    uint32_t fmt = 0, hl = 0;
    if (std::fread(magic, 1, 8, f) != 8 || std::memcmp(magic, "KURHAHKV", 8) != 0) throw std::runtime_error("not a Kurhah KV file");
    if (std::fread(&fmt, 4, 1, f) != 1 || fmt != 1) throw std::runtime_error("unsupported KV file format");
    if (std::fread(&hl, 4, 1, f) != 1 || hl > (1u << 20)) throw std::runtime_error("damaged KV file header");
    std::string h(hl, '\0');
    if (std::fread(h.data(), 1, hl, f) != hl) throw std::runtime_error("damaged KV file header");
    return h;
}

// Reads `path` into `s` if its identity is `id` (else throws with the reason: nothing is read past the header).
inline void kv_read(const std::string& path, const KvIdentity& id, int64_t max_cells, ConvState& s) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("no KV file");
    std::vector<char> vbuf(8 << 20);
    std::setvbuf(f, vbuf.data(), _IOFBF, vbuf.size());
    struct Closer { FILE* f; ~Closer() { std::fclose(f); } } closer{f};
    const std::string h = kv_read_header(f);
    if (kv_header_field(h, "engine") != id.engine) throw std::runtime_error("KV file of another engine version (" + kv_header_field(h, "engine") + ")");
    if (kv_header_field(h, "arch") != id.arch) throw std::runtime_error("KV file of another architecture");
    if (kv_header_field(h, "model") != id.model) throw std::runtime_error("KV file of another model");
    if (kv_header_field(h, "config") != id.config) throw std::runtime_error("KV file of another configuration (" + kv_header_field(h, "config") + ")");
    const int64_t pos = std::atoll(kv_header_field(h, "pos").c_str()), n = std::atoll(kv_header_field(h, "n_tokens").c_str());
    if (pos < 1 || pos > max_cells || n != pos) throw std::runtime_error("KV file position out of range");
    KvHasher hs;
    auto get = [&](void* p, size_t len) {
        if (len && std::fread(p, 1, len, f) != len) throw std::runtime_error("truncated KV file");
        hs.update(p, len);
    };
    auto get_u32 = [&] { uint32_t v; get(&v, 4); return v; };
    auto get_u64 = [&] { uint64_t v; get(&v, 8); return v; };
    s = ConvState{};
    s.pos = pos;
    s.tokens.resize((size_t) n);
    get(s.tokens.data(), (size_t) n * 4);
    const uint32_t np = get_u32();
    if (np > 8) throw std::runtime_error("damaged KV file");
    for (uint32_t i = 0; i < np; ++i) {
        StatePart p;
        const uint32_t nl = get_u32();
        if (nl > 64) throw std::runtime_error("damaged KV file");
        p.name.resize(nl);
        get(p.name.data(), nl);
        const uint64_t hl = get_u64();
        if (hl > (1u << 20)) throw std::runtime_error("damaged KV file");
        p.host.resize(hl);
        get(p.host.data(), hl);
        const uint32_t nd = get_u32();
        if (nd > 4096) throw std::runtime_error("damaged KV file");
        p.dev.resize(nd);
        for (auto& d : p.dev) {
            const uint64_t dl = get_u64();
            if (dl > (64ull << 30)) throw std::runtime_error("damaged KV file");
            d.resize(dl);
            get(d.data(), dl);
        }
        s.parts.push_back(std::move(p));
    }
    uint64_t dg = 0;
    if (std::fread(&dg, 8, 1, f) != 1 || dg != hs.digest()) throw std::runtime_error("damaged KV file (hash)");
}

}  // namespace kurhah
