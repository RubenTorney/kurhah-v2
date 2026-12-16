// Kurhah: a model shard opened for reads that leave no copy in the page cache (disk tier, docs/PLAN-TIER-DISQUE.fr.md).
//
// O_DIRECT where the file system allows it (the reads then go from the NVMe to the caller's aligned buffer); otherwise
// ordinary reads followed by posix_fadvise(DONTNEED) on the range read, so the cache does not keep a second copy of
// what the process holds (Strata's NoCacheFile, src/core/ram_budget.cpp, same fallback). Offsets, lengths and buffers
// of direct reads are multiples of kSector. The system calls are in src/platform (Windows: FILE_FLAG_NO_BUFFERING).
#pragma once
#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

#include "platform/platform.h"

namespace kurhah {

constexpr uint64_t kSector = 4096;
inline uint64_t floor_sector(uint64_t v) { return v & ~(kSector - 1); }
inline uint64_t ceil_sector(uint64_t v) { return (v + kSector - 1) & ~(kSector - 1); }

class DirectFile {
public:
    // Opens `path`; `want_direct` false opens it buffered from the start (fadvise fallback). Throws if it cannot open.
    DirectFile(const std::string& path, bool want_direct);
    ~DirectFile();
    DirectFile(const DirectFile&) = delete;
    DirectFile& operator=(const DirectFile&) = delete;

    int fd() const { return plat::native_fd(h_.load()); }   // Linux: the descriptor to read from (direct when direct()); -1 elsewhere
    plat::FileHandle handle() const { return h_.load(); }
    bool direct() const { return direct_.load(); }
    uint64_t size() const { return size_; }
    const std::string& path() const { return path_; }
    // Reads [off, off + len) (off, len, dst multiples of kSector) into dst, stopping at the end of the file; returns the
    // bytes read (< len only at the end of the file). A direct read the file system refuses (EINVAL) switches this
    // file to the buffered fallback and retries. Throws std::runtime_error on an I/O error.
    uint64_t read_window(void* dst, uint64_t off, uint64_t len);
    // Hints the cache to drop [off, off + len) (the buffered fallback calls it after each read).
    void drop(uint64_t off, uint64_t len) const;
    bool fell_back() const { return fell_back_.load(); }

private:
    std::string path_;
    std::atomic<plat::FileHandle> h_{plat::kBadFile};
    std::vector<plat::FileHandle> old_;   // handles replaced by the buffered fallback
    std::atomic<bool> direct_{false}, fell_back_{false};
    std::mutex mu_;   // the switch to the buffered fallback
    uint64_t size_ = 0;
};

}  // namespace kurhah
