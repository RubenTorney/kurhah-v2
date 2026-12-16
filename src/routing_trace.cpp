// RoutingTrace (routing_trace.h): the writer of Kurhah's routing trace, format version 1. Little-endian; records are appended.
// The layout of a token record and of its layer blocks is documented in docs/cartographie/README.fr.md (Format).
#include "routing_trace.h"

#ifdef _WIN32
#include <filesystem>
#else
#include <unistd.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace kurhah {

#if __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error "routing trace: the format is little-endian (the writer copies the host's bytes)"
#endif

namespace {

constexpr char kMagic[8] = {'C', 'H', 'A', 'R', 'T', 'R', 'T', '1'};
constexpr size_t kFixed = 128;      // the header before the per-layer blob sizes
constexpr size_t kTokenHead = 24;   // kind, phase, 2 reserved, request, label, window, pos, token
constexpr size_t kEntryBytes = 11;  // per entry: u16 expert, u8 class, f32 weight, f32 norm
constexpr size_t kTopNBytes = 10;   // format 2, per top-N rank: u16 expert, f32 selection score, f32 probability
constexpr uint8_t kLabelKind = 1, kTokenKind = 2;
constexpr size_t kLabelMax = 4096;

void put_u16(uint8_t* p, uint32_t v) {
    const uint16_t x = (uint16_t) v;
    std::memcpy(p, &x, 2);
}
void put_u32(uint8_t* p, uint32_t v) { std::memcpy(p, &v, 4); }
void put_u64(uint8_t* p, uint64_t v) { std::memcpy(p, &v, 8); }
void put_f32(uint8_t* p, float v) { std::memcpy(p, &v, 4); }
uint32_t get_u32(const uint8_t* p) {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}
uint64_t get_u64(const uint8_t* p) {
    uint64_t v;
    std::memcpy(&v, p, 8);
    return v;
}
// a NUL-padded field of n bytes holding at most n - 1 bytes of s
void put_fixed(uint8_t* p, size_t n, const std::string& s) {
    std::memset(p, 0, n);
    std::memcpy(p, s.data(), std::min(s.size(), n - 1));
}
std::string get_fixed(const uint8_t* p, size_t n) {
    size_t len = 0;
    while (len < n && p[len]) ++len;
    return std::string((const char*) p, len);
}

}  // namespace

RoutingTrace::RoutingTrace(const std::string& path, const Meta& meta) : path_(path), meta_(meta) {
    if (meta_.n_layers < 1 || meta_.n_experts < 1 || meta_.n_experts > 65536 || meta_.top_k < 1 || meta_.top_k > 64)
        throw std::runtime_error("routing trace: layout out of range");
    if ((int) meta_.blob_bytes.size() != meta_.n_layers) throw std::runtime_error("routing trace: one blob size per layer");
    if (meta_.topn < 0 || meta_.topn > 16) throw std::runtime_error("routing trace: top-N out of range (0..16)");
    version_ = meta_.topn > 0 ? kFormatVersionTopN : kFormatVersion;
    layer_bytes_ = (size_t) meta_.top_k * kEntryBytes + (size_t) meta_.topn * kTopNBytes;
    token_bytes_ = kTokenHead + (size_t) meta_.n_layers * layer_bytes_;

    bool fresh = true;
    if (FILE* f = std::fopen(path_.c_str(), "rb")) {
        std::fseek(f, 0, SEEK_END);
        const long size = std::ftell(f);
        std::rewind(f);
        fresh = size <= 0;
        if (!fresh) {
            const long valid = scan(f, size);   // throws on a file that is not this trace
            std::fclose(f);
            if (valid < size) {   // a partial record of a crash: cut off, the appended records must follow whole ones
                std::fprintf(stderr, "kurhah: routing trace %s: %ld bytes of a partial record cut off\n", path_.c_str(), size - valid);
#ifdef _WIN32
                std::error_code ec;
                std::filesystem::resize_file(path_, (uintmax_t) valid, ec);
                if (ec) throw std::runtime_error("routing trace: cannot cut off the partial record of " + path_);
#else
                if (::truncate(path_.c_str(), valid) != 0) throw std::runtime_error("routing trace: cannot cut off the partial record of " + path_);
#endif
            }
        } else {
            std::fclose(f);
        }
    }
    f_ = std::fopen(path_.c_str(), "ab");
    if (!f_) throw std::runtime_error("routing trace: cannot open " + path_ + " for writing");
    if (fresh) {
        const size_t hn = kFixed + 8 * (size_t) meta_.n_layers;
        std::vector<uint8_t> h(hn, 0);
        std::memcpy(h.data(), kMagic, 8);
        put_u32(h.data() + 8, version_);
        put_u32(h.data() + 12, (uint32_t) hn);
        put_fixed(h.data() + 16, 64, meta_.model_id);
        put_fixed(h.data() + 80, 32, meta_.quant);
        put_u32(h.data() + 112, (uint32_t) meta_.n_layers);
        put_u32(h.data() + 116, (uint32_t) meta_.n_experts);
        put_u32(h.data() + 120, (uint32_t) meta_.top_k);
        put_u32(h.data() + 124, (uint32_t) meta_.topn);
        for (int l = 0; l < meta_.n_layers; ++l) put_u64(h.data() + kFixed + 8 * (size_t) l, meta_.blob_bytes[(size_t) l]);
        write(h.data(), h.size());
        flush();
    }
}

RoutingTrace::~RoutingTrace() {
    if (f_) std::fclose(f_);
}

// Reads an existing trace: its header must be this one, its records set the numbering and the labels. Returns the offset
// of the end of the last whole record.
long RoutingTrace::scan(FILE* f, long size) {
    const size_t hn = kFixed + 8 * (size_t) meta_.n_layers;
    std::vector<uint8_t> h(hn);
    if ((size_t) size < hn || std::fread(h.data(), 1, hn, f) != hn)
        throw std::runtime_error("routing trace: " + path_ + " is not a routing trace (short header)");
    if (std::memcmp(h.data(), kMagic, 8) != 0 || get_u32(h.data() + 8) != version_ || get_u32(h.data() + 12) != hn)
        throw std::runtime_error("routing trace: " + path_ + " is not a format-" + std::to_string(version_) + " routing trace");
    if (get_u32(h.data() + 124) != (uint32_t) meta_.topn)
        throw std::runtime_error("routing trace: " + path_ + " was written with another top-N record size");
    const std::string model = get_fixed(h.data() + 16, 64), quant = get_fixed(h.data() + 80, 32);
    if (model != meta_.model_id.substr(0, 63) || quant != meta_.quant.substr(0, 31) || get_u32(h.data() + 112) != (uint32_t) meta_.n_layers ||
        get_u32(h.data() + 116) != (uint32_t) meta_.n_experts || get_u32(h.data() + 120) != (uint32_t) meta_.top_k)
        throw std::runtime_error("routing trace: " + path_ + " was written for another model or layout");
    for (int l = 0; l < meta_.n_layers; ++l)
        if (get_u64(h.data() + kFixed + 8 * (size_t) l) != meta_.blob_bytes[(size_t) l])
            throw std::runtime_error("routing trace: " + path_ + " was written for another model (blob sizes)");

    long pos = (long) hn;
    while (pos < size) {
        uint8_t kind = 0;
        if (std::fread(&kind, 1, 1, f) != 1) break;
        if (kind == kLabelKind) {
            uint8_t b[6];
            if (std::fread(b, 1, sizeof b, f) != sizeof b) break;
            const uint32_t id = get_u32(b);
            const size_t n = (size_t) b[4] | ((size_t) b[5] << 8);
            std::string name(n, '\0');
            if (n && std::fread(&name[0], 1, n, f) != n) break;
            labels_[name] = id;
            next_label_ = std::max<uint32_t>(next_label_, id + 1);
            pos += 1 + (long) sizeof b + (long) n;
            continue;
        }
        if (kind == kTokenKind) {
            if (pos + (long) token_bytes_ > size) break;
            uint8_t b[kTokenHead - 1];
            if (std::fread(b, 1, sizeof b, f) != sizeof b) break;
            request_ = std::max(request_, get_u32(b + 3));   // record offset 4
            window_ = std::max(window_, get_u32(b + 11));    // record offset 12
            if (std::fseek(f, (long) (token_bytes_ - kTokenHead), SEEK_CUR) != 0) break;
            pos += (long) token_bytes_;
            continue;
        }
        throw std::runtime_error("routing trace: unknown record kind " + std::to_string((int) kind) + " in " + path_);
    }
    return pos;
}

void RoutingTrace::write(const void* p, size_t n) {
    if (!ok_) return;
    if (std::fwrite(p, 1, n, f_) != n) {
        ok_ = false;
        std::fprintf(stderr, "kurhah: routing trace %s: write failed, the trace stops here\n", path_.c_str());
    }
}

void RoutingTrace::begin_request(const std::string& label) {
    ++request_;
    label_id_ = 0;
    if (label.empty()) return;
    if (label.size() > kLabelMax) throw std::invalid_argument("routing trace: label longer than 4096 bytes");
    const auto it = labels_.find(label);
    if (it != labels_.end()) {
        label_id_ = it->second;
        return;
    }
    label_id_ = next_label_++;
    labels_[label] = label_id_;
    std::vector<uint8_t> rec(1 + 4 + 2 + label.size());
    rec[0] = kLabelKind;
    put_u32(rec.data() + 1, label_id_);
    put_u16(rec.data() + 5, (uint32_t) label.size());
    std::memcpy(rec.data() + 7, label.data(), label.size());
    write(rec.data(), rec.size());
}

void RoutingTrace::add_token(Phase phase, uint32_t window, uint32_t pos, int32_t token, const int32_t* ids, const uint8_t* cls,
                             const float* w, const float* norm, const int32_t* tids, const float* tsel, const float* tprob) {
    if (!ok_) return;
    const int L = meta_.n_layers, K = meta_.top_k;
    buf_.assign(token_bytes_, 0);
    uint8_t* r = buf_.data();
    r[0] = kTokenKind;
    r[1] = (uint8_t) phase;
    put_u32(r + 4, request_);
    put_u32(r + 8, label_id_);
    put_u32(r + 12, window);
    put_u32(r + 16, pos);
    put_u32(r + 20, (uint32_t) token);
    for (int l = 0; l < L; ++l) {
        // layer block: K u16 ids, K u8 classes, K f32 weights, K f32 norms
        uint8_t* b = r + kTokenHead + (size_t) l * layer_bytes_;
        for (int k = 0; k < K; ++k) {
            const size_t s = (size_t) l * K + (size_t) k;
            put_u16(b + 2 * k, (uint32_t) ids[s]);
            b[2 * K + k] = cls[s];
            put_f32(b + 3 * K + 4 * k, w[s]);
            put_f32(b + 7 * K + 4 * k, norm[s]);
        }
        // format 2: the top-N block after the K entries: N u16 expert ids, N f32 selection scores, N f32 probabilities
        const size_t N = (size_t) meta_.topn;
        uint8_t* t = b + (size_t) K * kEntryBytes;
        for (size_t n = 0; n < N; ++n) {
            const size_t s = (size_t) l * N + n;
            put_u16(t + 2 * n, tids ? (uint32_t) tids[s] : 0xFFFFu);
            put_f32(t + 2 * N + 4 * n, tsel ? tsel[s] : NAN);
            put_f32(t + 6 * N + 4 * n, tprob ? tprob[s] : NAN);
        }
    }
    write(r, token_bytes_);
    ++tokens_;
}

void RoutingTrace::flush() {
    if (ok_ && f_ && std::fflush(f_) != 0) {
        ok_ = false;
        std::fprintf(stderr, "kurhah: routing trace %s: flush failed, the trace stops here\n", path_.c_str());
    }
}

}  // namespace kurhah
