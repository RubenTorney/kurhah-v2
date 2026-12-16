// Kurhah: read-only GGUF v3 reader. The file is mapped read-only; tensor bytes are never copied here.
#pragma once
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <variant>
#include <vector>

#include "platform/platform.h"

namespace kurhah {

// ggml tensor types present in the target model (subset of ggml.h; numbering is the on-disk contract)
enum class GType : uint32_t {
    F32 = 0, F16 = 1, Q4_0 = 2, Q4_1 = 3, Q5_0 = 6, Q5_1 = 7, Q8_0 = 8, Q8_1 = 9,
    Q2_K = 10, Q3_K = 11, Q4_K = 12, Q5_K = 13, Q6_K = 14, Q8_K = 15,
    IQ2_XXS = 16, IQ2_XS = 17, IQ3_XXS = 18, IQ1_S = 19, IQ4_NL = 20, IQ3_S = 21, IQ2_S = 22, IQ4_XS = 23,
    I8 = 24, I16 = 25, I32 = 26, I64 = 27, F64 = 28, IQ1_M = 29, BF16 = 30,
};

const char* gtype_name(uint32_t t);
// bytes per block and weights per block; false for a type this reader does not size (refused, never guessed)
bool gtype_block(uint32_t t, uint64_t& block_bytes, uint64_t& block_elems);

struct Tensor {
    std::string name;
    uint32_t type = 0;
    std::vector<uint64_t> ne;      // ggml order: ne[0] is the contiguous (row) dimension
    uint64_t offset = 0;           // absolute offset in its file
    uint64_t bytes = 0;
    int shard = 0;
    const uint8_t* data = nullptr; // into the mapping
    uint64_t elems() const { uint64_t n = 1; for (auto v : ne) n *= v; return n; }
};

using Value = std::variant<int64_t, uint64_t, double, bool, std::string, std::vector<int64_t>, std::vector<double>,
                           std::vector<std::string>>;

class Gguf {
public:
    // Opens every shard (the first shard's split metadata names the count); throws std::runtime_error on any
    // inconsistency: bad magic/version, extents outside the file, overlapping tensors, unknown types, duplicate names.
    // header_only (tools only): tensor extents are not checked against the file sizes and no tensor pointer is set
    // (data == nullptr); for headers of partial downloads and synthetic headers. The engine never passes it.
    explicit Gguf(const std::string& first_shard, bool header_only = false);
    // Opens exactly these files, as they are: no "-00001-of-N" expansion and no check that split.count equals the number of files.
    // For files that are members of a larger split whose other members belong to another set (Maya-XS: the Engram tables are
    // shards 3 and 4 of a five-file split whose first three files are not this model's). Every member is parsed as any shard
    // (extents, overlaps, duplicate tensor names across the members); the members that carry split.count must agree on it and
    // must not repeat a split.no. Same header_only meaning as above. Never used on the shards of the model itself.
    Gguf(const std::vector<std::string>& member_files, bool header_only);
    ~Gguf();
    Gguf(const Gguf&) = delete;
    Gguf& operator=(const Gguf&) = delete;

    const std::map<std::string, Value>& meta() const { return meta_; }
    const std::vector<Tensor>& tensors() const { return tensors_; }
    const Tensor* find(const std::string& name) const;
    const Tensor& at(const std::string& name) const;   // throws if missing

    int64_t get_i(const std::string& key) const;        // integer metadata (any int width), throws if missing
    double get_f(const std::string& key) const;
    std::string get_s(const std::string& key) const;
    bool has(const std::string& key) const { return meta_.count(key) != 0; }
    std::string arch() const { return get_s("general.architecture"); }
    bool header_only() const { return header_only_; }
    size_t n_shards() const { return maps_.size(); }
    const std::string& shard_path(size_t i) const { return maps_[i].path; }
    uint64_t shard_size(size_t i) const { return maps_[i].size; }

private:
    struct Map { std::shared_ptr<plat::MappedFile> file; const uint8_t* base = nullptr; uint64_t size = 0; std::string path; };
    void open(const std::vector<std::string>& paths, bool members);
    void parse(int shard);
    bool header_only_ = false;
    std::vector<Map> maps_;
    std::vector<int64_t> split_no_, split_count_;   // per file: split.no / split.count of its own header (-1 when absent)
    std::map<std::string, Value> meta_;
    std::vector<Tensor> tensors_;
    std::map<std::string, size_t> by_name_;
};

}  // namespace kurhah
