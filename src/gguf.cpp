#include "gguf.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace kurhah {

namespace {

[[noreturn]] void fail(const std::string& msg) { throw std::runtime_error("gguf: " + msg); }

struct Cursor {
    const uint8_t* p;
    const uint8_t* end;
    const std::string* path;
    void need(uint64_t n) const {
        if ((uint64_t) (end - p) < n) fail(*path + ": truncated header");
    }
    template <class T> T get() {
        need(sizeof(T));
        T v;
        std::memcpy(&v, p, sizeof(T));
        p += sizeof(T);
        return v;
    }
    std::string str() {
        const uint64_t n = get<uint64_t>();
        if (n > (1u << 24)) fail(*path + ": string too long");
        need(n);
        std::string s(reinterpret_cast<const char*>(p), n);
        p += n;
        return s;
    }
};

enum : uint32_t { kU8, kI8, kU16, kI16, kU32, kI32, kF32, kBool, kStr, kArr, kU64, kI64, kF64 };

int64_t read_int(Cursor& c, uint32_t t) {
    switch (t) {
    case kU8: return c.get<uint8_t>();
    case kI8: return c.get<int8_t>();
    case kU16: return c.get<uint16_t>();
    case kI16: return c.get<int16_t>();
    case kU32: return c.get<uint32_t>();
    case kI32: return c.get<int32_t>();
    case kI64: return c.get<int64_t>();
    case kU64: {
        const uint64_t v = c.get<uint64_t>();
        if (v > (uint64_t) INT64_MAX) fail("u64 metadata above INT64_MAX");
        return (int64_t) v;
    }
    case kBool: return c.get<uint8_t>() != 0;
    default: fail("not an integer type");
    }
}

bool is_int(uint32_t t) { return t <= kI32 || t == kU64 || t == kI64; }

Value read_value(Cursor& c, uint32_t t) {
    if (t == kBool) return (bool) (c.get<uint8_t>() != 0);
    if (is_int(t)) return read_int(c, t);
    if (t == kF32) return (double) c.get<float>();
    if (t == kF64) return c.get<double>();
    if (t == kStr) return c.str();
    if (t != kArr) fail("unknown metadata type " + std::to_string(t));
    const uint32_t et = c.get<uint32_t>();
    const uint64_t n = c.get<uint64_t>();
    if (n > (1ull << 28)) fail("array too long");
    if (et == kStr) {
        std::vector<std::string> v;
        v.reserve(n);
        for (uint64_t i = 0; i < n; ++i) v.push_back(c.str());
        return v;
    }
    if (et == kF32 || et == kF64) {
        std::vector<double> v(n);
        for (uint64_t i = 0; i < n; ++i) v[i] = et == kF32 ? (double) c.get<float>() : c.get<double>();
        return v;
    }
    if (is_int(et) || et == kBool) {
        std::vector<int64_t> v(n);
        for (uint64_t i = 0; i < n; ++i) v[i] = read_int(c, et);
        return v;
    }
    fail("unsupported array element type " + std::to_string(et));
}

}  // namespace

const char* gtype_name(uint32_t t) {
    switch (t) {
    case 0: return "F32"; case 1: return "F16"; case 2: return "Q4_0"; case 3: return "Q4_1";
    case 6: return "Q5_0"; case 7: return "Q5_1"; case 8: return "Q8_0"; case 9: return "Q8_1";
    case 10: return "Q2_K"; case 11: return "Q3_K"; case 12: return "Q4_K"; case 13: return "Q5_K";
    case 14: return "Q6_K"; case 15: return "Q8_K"; case 16: return "IQ2_XXS"; case 17: return "IQ2_XS";
    case 18: return "IQ3_XXS"; case 19: return "IQ1_S"; case 20: return "IQ4_NL"; case 21: return "IQ3_S";
    case 22: return "IQ2_S"; case 23: return "IQ4_XS"; case 24: return "I8"; case 25: return "I16";
    case 26: return "I32"; case 27: return "I64"; case 28: return "F64"; case 29: return "IQ1_M";
    case 30: return "BF16"; case 39: return "MXFP4"; case 42: return "Q2_0";
    default: return "?";
    }
}

bool gtype_block(uint32_t t, uint64_t& bb, uint64_t& be) {
    struct B { uint32_t t, bytes, elems; };
    static const B tab[] = {
        {0, 4, 1}, {1, 2, 1}, {2, 18, 32}, {3, 20, 32}, {6, 22, 32}, {7, 24, 32}, {8, 34, 32}, {9, 36, 32},
        {10, 84, 256}, {11, 110, 256}, {12, 144, 256}, {13, 176, 256}, {14, 210, 256}, {15, 292, 256},
        {16, 66, 256}, {17, 74, 256}, {18, 98, 256}, {19, 50, 256}, {20, 18, 32}, {21, 110, 256}, {22, 82, 256},
        {23, 136, 256}, {24, 1, 1}, {25, 2, 1}, {26, 4, 1}, {27, 8, 1}, {28, 8, 1}, {29, 56, 256}, {30, 2, 1},
        {39, 17, 32},  // MXFP4 (ggml block_mxfp4: E8M0 scale + 32 x 4 bits; the DSpark drafter's experts)
        {42, 18, 64},  // Strata's Q2_0 (ggml fork): fp16 scale + 64 x 2 bits
    };
    for (const auto& b : tab)
        if (b.t == t) { bb = b.bytes; be = b.elems; return true; }
    return false;
}

Gguf::Gguf(const std::string& first, bool header_only) : header_only_(header_only) {
    std::string dir, base = first;
    if (auto s = first.find_last_of('/'); s != std::string::npos) { dir = first.substr(0, s + 1); base = first.substr(s + 1); }
    std::vector<std::string> paths{first};
    // "<stem>-00001-of-0000N.gguf": open every shard named by the pattern
    if (auto k = base.rfind("-00001-of-"); k != std::string::npos && base.size() >= k + 20) {
        const int n = std::atoi(base.substr(k + 10, 5).c_str());
        for (int i = 2; i <= n; ++i) {
            char idx[16];
            std::snprintf(idx, sizeof idx, "%05d", i);
            std::string b = base;
            b.replace(k + 1, 5, idx);
            paths.push_back(dir + b);
        }
    }
    open(paths, false);
}

Gguf::Gguf(const std::vector<std::string>& member_files, bool header_only) : header_only_(header_only) {
    if (member_files.empty()) fail("no member file given");
    open(member_files, true);
}

void Gguf::open(const std::vector<std::string>& paths, bool members) {
    for (const auto& p : paths) {
        Map m;
        m.path = p;
        try {
            m.file = std::make_shared<plat::MappedFile>(p);
        } catch (const std::exception& e) {
            fail(e.what());
        }
        m.size = m.file->size();
        m.base = m.file->data();
        maps_.push_back(m);
    }
    split_no_.assign(maps_.size(), -1);
    split_count_.assign(maps_.size(), -1);
    for (int i = 0; i < (int) maps_.size(); ++i) parse(i);
    if (!members) {
        if (has("split.count") && get_i("split.count") != (int64_t) maps_.size())
            fail("split.count " + std::to_string(get_i("split.count")) + " but " + std::to_string(maps_.size()) + " shards");
    } else {
        // members of a larger split: they must be of ONE split (the same split.count) and be different members of it
        for (size_t i = 0; i < maps_.size(); ++i) {
            if (split_count_[i] < 0) continue;
            for (size_t j = 0; j < i; ++j) {
                if (split_count_[j] >= 0 && split_count_[j] != split_count_[i])
                    fail("members of different splits: split.count " + std::to_string(split_count_[j]) + " in " + maps_[j].path + ", " +
                         std::to_string(split_count_[i]) + " in " + maps_[i].path);
                if (split_no_[j] >= 0 && split_no_[j] == split_no_[i])
                    fail("two members are split.no " + std::to_string(split_no_[i]) + ": " + maps_[j].path + " and " + maps_[i].path);
            }
            if (split_no_[i] >= split_count_[i])
                fail(maps_[i].path + ": split.no " + std::to_string(split_no_[i]) + " >= split.count " + std::to_string(split_count_[i]));
        }
    }
    // per shard: tensors must not overlap
    for (int s = 0; s < (int) maps_.size(); ++s) {
        std::vector<const Tensor*> v;
        for (const auto& t : tensors_) if (t.shard == s) v.push_back(&t);
        std::sort(v.begin(), v.end(), [](auto a, auto b) { return a->offset < b->offset; });
        for (size_t i = 1; i < v.size(); ++i)
            if (v[i - 1]->offset + v[i - 1]->bytes > v[i]->offset) fail("overlap: " + v[i - 1]->name + " / " + v[i]->name);
    }
}

Gguf::~Gguf() = default;   // the mappings are released by the MappedFile of each shard

void Gguf::parse(int shard) {
    const Map& m = maps_[shard];
    Cursor c{m.base, m.base + m.size, &m.path};
    if (c.get<uint32_t>() != 0x46554747u) fail(m.path + ": bad magic");
    const uint32_t ver = c.get<uint32_t>();
    if (ver != 3) fail(m.path + ": GGUF version " + std::to_string(ver) + " (only 3)");
    const uint64_t n_tensors = c.get<uint64_t>(), n_kv = c.get<uint64_t>();
    if (n_tensors > (1u << 20) || n_kv > (1u << 20)) fail(m.path + ": absurd counts");
    uint64_t align = 32;
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key = c.str();
        const uint32_t t = c.get<uint32_t>();
        Value v = read_value(c, t);
        if (key == "general.alignment") align = (uint64_t) std::get<int64_t>(v);
        if (key == "split.no" || key == "split.count")
            if (const auto* iv = std::get_if<int64_t>(&v)) (key == "split.no" ? split_no_ : split_count_)[(size_t) shard] = *iv;
        if (shard == 0 || !meta_.count(key)) meta_[key] = std::move(v);
    }
    std::vector<Tensor> local;
    for (uint64_t i = 0; i < n_tensors; ++i) {
        Tensor t;
        t.name = c.str();
        const uint32_t nd = c.get<uint32_t>();
        if (nd == 0 || nd > 4) fail(t.name + ": dims " + std::to_string(nd));
        for (uint32_t d = 0; d < nd; ++d) t.ne.push_back(c.get<uint64_t>());
        t.type = c.get<uint32_t>();
        t.offset = c.get<uint64_t>();
        t.shard = shard;
        uint64_t bb = 0, be = 0;
        if (!gtype_block(t.type, bb, be)) fail(t.name + ": unknown type " + std::to_string(t.type));
        if (t.ne[0] % be) fail(t.name + ": row not a whole number of blocks");
        t.bytes = t.elems() / be * bb;
        local.push_back(std::move(t));
    }
    if (align == 0 || (align & (align - 1))) fail("bad alignment");
    const uint64_t data0 = ((uint64_t) (c.p - m.base) + align - 1) / align * align;
    for (auto& t : local) {
        t.offset += data0;
        if (!header_only_) {
            if (t.offset > m.size || t.bytes > m.size - t.offset) fail(t.name + ": extent outside " + m.path);
            t.data = m.base + t.offset;
        }
        if (by_name_.count(t.name)) fail("duplicate tensor " + t.name);
        by_name_[t.name] = tensors_.size();
        tensors_.push_back(std::move(t));
    }
}

const Tensor* Gguf::find(const std::string& n) const {
    auto it = by_name_.find(n);
    return it == by_name_.end() ? nullptr : &tensors_[it->second];
}

const Tensor& Gguf::at(const std::string& n) const {
    if (auto* t = find(n)) return *t;
    fail("missing tensor " + n);
}

int64_t Gguf::get_i(const std::string& k) const {
    auto it = meta_.find(k);
    if (it == meta_.end()) fail("missing key " + k);
    if (auto* v = std::get_if<int64_t>(&it->second)) return *v;
    if (auto* b = std::get_if<bool>(&it->second)) return *b;
    fail(k + " is not an integer");
}

double Gguf::get_f(const std::string& k) const {
    auto it = meta_.find(k);
    if (it == meta_.end()) fail("missing key " + k);
    if (auto* v = std::get_if<double>(&it->second)) return *v;
    if (auto* v = std::get_if<int64_t>(&it->second)) return (double) *v;
    fail(k + " is not a number");
}

std::string Gguf::get_s(const std::string& k) const {
    auto it = meta_.find(k);
    if (it == meta_.end()) fail("missing key " + k);
    if (auto* v = std::get_if<std::string>(&it->second)) return *v;
    fail(k + " is not a string");
}

}  // namespace kurhah
