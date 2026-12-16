// DeepSeek-V4.1 Engram host half (see ds_engram.h): metadata, row ids, IQ4_NL row dequantization, the row reader.
// The hash and the metadata checks follow llama.cpp PR #30817 b72050d deepseek41.cpp (engram_hash, load_arch_hparams),
// MIT, Copyright (c) 2023-2026 The ggml authors; the IQ4_NL table is ggml's kvalues_iq4nl (ggml-common.h). The reader is
// Kurhah's own code (the PLE request pattern of window.cpp, the O_DIRECT reads of direct_file.h).
#include "ds_engram.h"

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

#include "direct_file.h"
#include "ds_engram_layout.h"
#include "ds_f16.h"
#include "gguf.h"
#include "quant_dq.h"

namespace kurhah::ds {

namespace {

constexpr int8_t kIq4Nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

[[noreturn]] void fail(const std::string& m) { throw std::runtime_error("ds_engram: " + m); }

}  // namespace

int DsEngramMeta::index_of_layer(int il) const {
    const auto it = std::find(layers.begin(), layers.end(), il);
    return it == layers.end() ? -1 : (int)(it - layers.begin());
}

DsEngramMeta ds_engram_meta(const Gguf& g, const Gguf* table_file) {
    // the keys of either convention, normalised (ds_engram_layout.h: the same reader as the description's)
    DsEngramDesc e;
    ds_read_engram(g, g.get_i("deepseek41.block_count"), e);
    if (e.layers.empty()) fail("no Engram layers");
    DsEngramMeta m;
    for (int64_t v : e.layers) m.layers.push_back((int)v);
    m.max_ngram = (int)e.ngram;
    m.n_head = (int)e.heads;
    m.head_dim = (int)e.head_dim;
    for (uint64_t v : e.mult) m.mult.push_back(v);
    for (uint64_t v : e.offsets) m.offsets.push_back(v);
    for (uint64_t v : e.primes) m.primes.push_back(v);
    m.pad_id = (uint32_t)e.pad_id;
    for (int64_t v : e.token_map) m.token_map.push_back((int32_t)v);
    m.segs = ds_engram_segments(e, g, table_file);
    const DsEngramSegment& s0 = m.segs[0];
    for (const auto& s : m.segs)
        if (s.type != s0.type || s.row_bytes != s0.row_bytes) fail("the Engram tables differ in type or row size");
    m.table_type = s0.type;
    m.row_bytes = s0.row_bytes;
    m.table_rows = (uint64_t)(m.segs.back().first + m.segs.back().rows);
    m.table_shard = s0.shard;
    m.table_offset = s0.offset;
    m.table_path = s0.path;
    if (!ds_engram_table_type_ok(m.table_type))
        fail(std::string("table type ") + gtype_name(m.table_type) + " not supported (IQ4_NL and Q6_K; see ds_engram.h)");
    if (m.table_type == (uint32_t)GType::Q6_K && (m.head_dim % 256 != 0 || m.row_bytes != (uint64_t)(m.head_dim / 256) * 210))
        fail("Q6_K table rows must be whole blocks of 256 values (head_dim " + std::to_string(m.head_dim) + ", row " + std::to_string(m.row_bytes) + " bytes)");
    return m;
}

void ds_engram_row_ids(const DsEngramMeta& m, int e, int32_t token, const int32_t* hist, int64_t pos, int32_t* out) {
    const int n_gram = m.max_ngram, n_prev = n_gram - 1, n_head = m.n_head, n_cols = m.n_cols();
    const uint64_t* mult = m.mult.data() + (size_t)e * n_gram;
    const uint64_t* primes = m.primes.data() + (size_t)e * n_cols;
    const uint64_t* offs = m.offsets.data() + (size_t)e * n_cols;
    const int64_t pad = m.token_map[m.pad_id];
    const auto cid = [&](int32_t t) -> int64_t {
        return t < 0 || t >= (int32_t)m.token_map.size() ? kEngramDead : (int64_t)m.token_map[(size_t)t];
    };
    uint64_t toks[16];
    int64_t c = cid(token);
    bool blocked = c == kEngramDead;
    toks[0] = (uint64_t)(blocked ? pad : c);
    for (int s = 1; s < n_gram; ++s) {
        c = pos - s < 0 ? kEngramDead : cid(hist[n_prev - s]);
        blocked = blocked || c == kEngramDead;
        toks[s] = (uint64_t)(blocked ? pad : c);
    }
    uint64_t rolling = toks[0] * mult[0];
    for (int o = 1; o < n_gram; ++o) {
        rolling ^= toks[o] * mult[o];
        for (int h = 0; h < n_head; ++h) {
            const int col = (o - 1) * n_head + h;
            out[col] = (int32_t)(rolling % primes[col] + offs[col]);
        }
    }
}

void ds_engram_token_rows(const DsEngramMeta& m, int32_t token, const int32_t* hist, int64_t pos, int32_t* out) {
    for (int e = 0; e < m.n_layers(); ++e) ds_engram_row_ids(m, e, token, hist, pos, out + (size_t)e * m.n_cols());
}

void ds_engram_dequant_row(const DsEngramMeta& m, const uint8_t* row, float* o) {
    if (m.table_type == (uint32_t)GType::Q6_K) {
        // ggml dequantize_row_q6_K (Maya-XS tables): the 32-value sub-blocks of quant_dq.h, which kurhah-quant-cpu-check compares with
        // ggml's own function bit for bit; a product of two rounded multiplications, so no contraction can change a bit
        for (int sb = 0; sb < m.head_dim / 32; ++sb) qdq::subblock(14, row, sb, o + 32 * sb);
        return;
    }
    // ggml dequantize_row_iq4_nl: blocks of 32 (fp16 d, 16 bytes of nibbles; qs[j] holds elements j and j + 16)
    for (int b = 0; b < m.head_dim / 32; ++b) {
        const uint8_t* blk = row + b * 18;
        uint16_t dbits;
        std::memcpy(&dbits, blk, 2);
        const float d = f32_from_f16(dbits);
        const uint8_t* qs = blk + 2;
        for (int j = 0; j < 16; ++j) {
            o[b * 32 + j] = d * (float)kIq4Nl[qs[j] & 0x0F];
            o[b * 32 + j + 16] = d * (float)kIq4Nl[qs[j] >> 4];
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
struct DsEngramReader::Impl {
    DsEngramReader* owner = nullptr;
    const DsEngramMeta* m = nullptr;
    Mode mode = Mode::Direct;
    std::vector<std::unique_ptr<DirectFile>> files;         // Direct: one per table segment (Engram layer)
    std::vector<std::unique_ptr<plat::MappedFile>> mapped;  // Mmap: one per table segment
    std::vector<const uint8_t*> maps;

    std::vector<std::thread> threads;
    std::mutex mu;
    std::condition_variable cv_work, cv_done;
    bool stop = false;
    uint64_t gen = 0;                    // submission generation
    std::vector<int32_t> rows;           // current submission
    std::vector<uint8_t> staged;         // n * row_bytes, row order
    std::atomic<int> next{0};
    int n = 0, done = 0;
    std::string error;

    // the segment holding global row `row`
    size_t seg_of(int64_t row) const {
        for (size_t s = 0; s < m->segs.size(); ++s)
            if (row >= m->segs[s].first && row < m->segs[s].first + m->segs[s].rows) return s;
        fail("row id out of range");
    }

    void read_row(int i, uint8_t* buf) {
        const uint64_t rb = m->row_bytes;
        const size_t s = seg_of(rows[(size_t)i]);
        const uint64_t off = m->segs[s].offset + (uint64_t)(rows[(size_t)i] - m->segs[s].first) * rb;
        uint8_t* dst = staged.data() + (size_t)i * rb;
        if (mode == Mode::Direct) {
            const uint64_t s0 = floor_sector(off), s1 = ceil_sector(off + rb);
            const uint64_t got = files[s]->read_window(buf, s0, s1 - s0);
            if (got < off + rb - s0) throw std::runtime_error("short read");
            std::memcpy(dst, buf + (off - s0), rb);
        } else {
            std::memcpy(dst, maps[s] + off, rb);
        }
        owner->rows_read_.fetch_add(1);
        owner->bytes_read_.fetch_add(mode == Mode::Direct ? ceil_sector(off + rb) - floor_sector(off) : rb);
    }

    void worker() {
        void* raw = nullptr;
        raw = plat::alloc_aligned(kSector, 2 * kSector);
        uint8_t* buf = static_cast<uint8_t*>(raw);
        uint64_t seen = 0;
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(mu);
                cv_work.wait(lk, [&] { return stop || gen != seen; });
                if (stop) break;
                seen = gen;
            }
            int my = 0;
            std::string err;
            for (int i; (i = next.fetch_add(1)) < n;) {
                try {
                    if (!buf) throw std::runtime_error("no aligned buffer");
                    read_row(i, buf);
                } catch (const std::exception& e) {
                    err = e.what();
                }
                ++my;
            }
            std::lock_guard<std::mutex> lk(mu);
            done += my;
            if (!err.empty()) error = err;
            if (done == n) cv_done.notify_all();
        }
        plat::free_aligned(raw);
    }
};

DsEngramReader::DsEngramReader(const DsEngramMeta& m, Mode mode, int n_threads) : impl_(new Impl), mode_(mode) {
    Impl& I = *impl_;
    I.owner = this;
    I.m = &m;
    I.mode = mode;
    for (const DsEngramSegment& S : m.segs) {
        const uint64_t end = S.offset + (uint64_t)S.rows * m.row_bytes;
        if (mode == Mode::Direct) {
            I.files.push_back(std::make_unique<DirectFile>(S.path, true));
            if (end > I.files.back()->size()) fail("table extends past the end of " + S.path);
        } else {
            try {
                I.mapped.push_back(std::make_unique<plat::MappedFile>(S.path));
            } catch (const std::exception& e) {
                fail(e.what());
            }
            if (end > I.mapped.back()->size()) fail("table extends past the end of " + S.path);
            I.mapped.back()->advise_random();
            I.maps.push_back(I.mapped.back()->data());
        }
    }
    if (mode == Mode::Direct)
        for (int t = 0; t < std::max(1, n_threads); ++t) I.threads.emplace_back([&I] { I.worker(); });
}

DsEngramReader::~DsEngramReader() {
    Impl& I = *impl_;
    {
        std::lock_guard<std::mutex> lk(I.mu);
        I.stop = true;
    }
    I.cv_work.notify_all();
    for (auto& t : I.threads) t.join();
}

bool DsEngramReader::direct() const { return mode_ == Mode::Direct && !impl_->files.empty() && impl_->files[0]->direct(); }

void DsEngramReader::submit(const int32_t* rows, int n) {
    Impl& I = *impl_;
    for (int i = 0; i < n; ++i)
        if (rows[i] < 0 || (uint64_t)rows[i] >= I.m->table_rows) fail("row id out of range");
    std::lock_guard<std::mutex> lk(I.mu);
    I.rows.assign(rows, rows + n);
    I.staged.resize((size_t)n * I.m->row_bytes);
    I.n = n;
    I.done = 0;
    I.error.clear();
    I.next.store(0);
    if (mode_ == Mode::Mmap) {   // one request per row: the kernel reads them in parallel (window.cpp PLE pattern)
        for (int i = 0; i < n; ++i) {
            const size_t sg = I.seg_of(rows[i]);
            plat::will_need(I.maps[sg] + I.m->segs[sg].offset + (uint64_t)(rows[i] - I.m->segs[sg].first) * I.m->row_bytes, I.m->row_bytes);
        }
        return;
    }
    ++I.gen;
    I.cv_work.notify_all();
}

void DsEngramReader::wait(uint8_t* out) {
    Impl& I = *impl_;
    if (mode_ == Mode::Mmap) {
        uint8_t buf[1];
        for (int i = 0; i < I.n; ++i) I.read_row(i, buf);
    } else {
        std::unique_lock<std::mutex> lk(I.mu);
        I.cv_done.wait(lk, [&] { return I.done == I.n; });
        if (!I.error.empty()) fail("row read: " + I.error);
    }
    std::memcpy(out, I.staged.data(), I.staged.size());
}

}  // namespace kurhah::ds
