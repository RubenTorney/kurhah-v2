// Kurhah platform layer, POSIX / Linux implementation. The bodies are the code that was in direct_file.cpp, gguf.cpp,
// arena.cpp, disk_tier.cpp, model.cpp, window.cpp, ds_engram.cpp, cpu_pool.cpp and ram_plan.cpp, moved here unchanged in
// behaviour (same flags, same fallbacks).
#if !defined(_WIN32)
#include "platform.h"

#include <fcntl.h>
#include <poll.h>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <thread>

namespace kurhah::plat {

const char* os_name() { return "linux"; }
void init_process() {}

// ---------------------------------------------------------------------------------------------------- memory
size_t page_size() {
    const long p = sysconf(_SC_PAGESIZE);
    return p > 0 ? (size_t) p : 4096;
}

void* map_anon(uint64_t bytes, bool lazy, bool huge) {
    void* a = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | (lazy ? MAP_NORESERVE : 0), -1, 0);
    if (a == MAP_FAILED) return nullptr;
    if (huge) madvise(a, bytes, MADV_HUGEPAGE);
    return a;
}

void unmap_anon(void* p, uint64_t bytes) {
    if (p) munmap(p, bytes);
}

void* alloc_aligned(size_t align, size_t bytes) {
    void* p = nullptr;
    if (align < sizeof(void*)) align = sizeof(void*);
    return posix_memalign(&p, align, bytes) == 0 ? p : nullptr;
}

void free_aligned(void* p) { std::free(p); }

bool lock_memory(void* p, size_t bytes) { return mlock(p, bytes) == 0; }

void setenv_default(const char* name, const char* value) { setenv(name, value, 0); }

// ---------------------------------------------------------------------------------------------------- mapped file
struct MappedFile::Native {
    int fd = -1;
};

MappedFile::MappedFile(const std::string& path) : n_(new Native) {
    n_->fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (n_->fd < 0) throw std::runtime_error("cannot open " + path + ": " + std::strerror(errno));
    struct stat st {};
    if (fstat(n_->fd, &st) != 0) {
        ::close(n_->fd);
        throw std::runtime_error("cannot stat " + path);
    }
    size_ = (uint64_t) st.st_size;
    void* a = mmap(nullptr, size_, PROT_READ, MAP_SHARED, n_->fd, 0);
    if (a == MAP_FAILED) {
        const int e = errno;
        ::close(n_->fd);
        throw std::runtime_error("cannot mmap " + path + ": " + std::strerror(e));
    }
    base_ = static_cast<const uint8_t*>(a);
}

MappedFile::~MappedFile() {
    if (base_) munmap(const_cast<uint8_t*>(base_), size_);
    if (n_ && n_->fd >= 0) ::close(n_->fd);
}

void MappedFile::advise_random() const { madvise(const_cast<uint8_t*>(base_), size_, MADV_RANDOM); }

void will_need(const void* p, size_t len) {
    static const uintptr_t page = (uintptr_t) page_size();
    const uintptr_t a = (uintptr_t) p;
    const uintptr_t lo = a & ~(page - 1);
    madvise((void*) lo, (a + len) - lo, MADV_WILLNEED);
}

// ---------------------------------------------------------------------------------------------------- file reads
FileHandle file_open_read(const std::string& path, bool want_direct, bool& direct, std::string& err) {
    int fd = -1;
    direct = false;
    if (want_direct) {
        fd = ::open(path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
        direct = fd >= 0;
    }
    if (fd < 0) {
        fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) {
            err = "cannot open " + path + ": " + std::strerror(errno);
            return kBadFile;
        }
        // no read-ahead: the reads are explicit and the cache should not grow
        posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);
    }
    return fd;
}

void file_close(FileHandle h) {
    if (h >= 0) ::close((int) h);
}

uint64_t file_size(FileHandle h) {
    struct stat st {};
    if (fstat((int) h, &st) != 0) return 0;
    return (uint64_t) st.st_size;
}

int64_t file_read_at(FileHandle h, void* dst, uint64_t off, uint64_t len, std::string* err) {
    for (;;) {
        const ssize_t r = ::pread((int) h, dst, len, (off_t) off);
        if (r >= 0) return (int64_t) r;
        if (errno == EINTR) continue;
        if (errno == EINVAL) return kReadRefused;
        if (err) *err = std::strerror(errno);
        return kReadError;
    }
}

void file_drop_cache(FileHandle h, uint64_t off, uint64_t len) { posix_fadvise((int) h, (off_t) off, (off_t) len, POSIX_FADV_DONTNEED); }

void file_drop_cache_path(const std::string& path) {
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd >= 0) {
        posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
        ::close(fd);
    }
}

// ---------------------------------------------------------------------------------------------------- CPU
unsigned logical_cpus() {
    const unsigned n = std::thread::hardware_concurrency();
    return n ? n : 1;
}

bool pin_current_thread(int idx) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(idx, &set);
    return pthread_setaffinity_np(pthread_self(), sizeof set, &set) == 0;
}

// ---------------------------------------------------------------------------------------------------- system memory
namespace {
uint64_t read_u64_file(const std::string& path, bool& ok_) {
    std::ifstream f(path);
    std::string s;
    ok_ = false;
    if (!(f >> s)) return 0;
    if (s == "max") return 0;
    char* end = nullptr;
    const unsigned long long v = std::strtoull(s.c_str(), &end, 10);
    if (end == s.c_str()) return 0;
    ok_ = true;
    return v;
}
}  // namespace

SysMem sys_memory() {
    SysMem m;
    std::ifstream mi("/proc/meminfo");
    std::string k, unit;
    uint64_t v = 0;
    while (mi >> k >> v) {
        std::getline(mi, unit);
        if (k == "MemTotal:") m.total = v << 10;
        else if (k == "MemAvailable:") m.available = v << 10;
    }
    // the cgroup (v2) the process lives in, and its parents: the smallest limit counts
    std::ifstream cg("/proc/self/cgroup");
    std::string line, path;
    while (std::getline(cg, line))
        if (line.rfind("0::", 0) == 0) path = line.substr(3);
    uint64_t best_free = 0, best_max = 0;
    while (!path.empty()) {
        bool a = false, b = false;
        const uint64_t mx = read_u64_file("/sys/fs/cgroup" + path + "/memory.max", a);
        const uint64_t cur = read_u64_file("/sys/fs/cgroup" + path + "/memory.current", b);
        if (a && b) {
            // memory.current counts the page cache of the scope (a previous engine's file reads, the warm-up): the inactive
            // file pages are reclaimed before anything is refused, as MemAvailable counts them (2026-10-30-ram-budgets: a
            // 122 GiB scope with 118 GiB free on the host looked like 84 GiB of room)
            uint64_t inact = 0;
            {
                std::ifstream st("/sys/fs/cgroup" + path + "/memory.stat");
                std::string sk;
                uint64_t sv = 0;
                while (st >> sk >> sv)
                    if (sk == "inactive_file") { inact = sv; break; }
            }
            const uint64_t used = cur > inact ? cur - inact : 0;
            const uint64_t fr = mx > used ? mx - used : 0;
            if (!best_max || fr < best_free) { best_max = mx; best_free = fr; }
        }
        const size_t s = path.find_last_of('/');
        if (s == std::string::npos || s == 0) break;
        path.resize(s);
    }
    m.limit_max = best_max;
    m.limit_free = best_free;
    return m;
}

double memory_pressure_pct() {
    std::ifstream f("/proc/pressure/memory");
    std::string line;
    while (std::getline(f, line))
        if (line.rfind("some", 0) == 0) {
            const size_t p = line.find("avg10=");
            if (p != std::string::npos) return std::atof(line.c_str() + p + 6);
        }
    return -1.0;
}

std::string process_memory_text() {
    std::ifstream f("/proc/self/status");
    std::string line;
    double anon = -1, file = -1, shmem = -1, pin = -1, lck = -1, rss = -1;
    auto kb = [](const std::string& l) { return std::atof(l.c_str() + l.find(':') + 1) / 1048576.0; };
    while (std::getline(f, line)) {
        if (line.rfind("VmRSS:", 0) == 0) rss = kb(line);
        else if (line.rfind("RssAnon:", 0) == 0) anon = kb(line);
        else if (line.rfind("RssFile:", 0) == 0) file = kb(line);
        else if (line.rfind("RssShmem:", 0) == 0) shmem = kb(line);
        else if (line.rfind("VmPin:", 0) == 0) pin = kb(line);
        else if (line.rfind("VmLck:", 0) == 0) lck = kb(line);
    }
    char b[256];
    std::snprintf(b, sizeof b, "kurhah memory: VmRSS %.2f GiB (anon %.2f, file-mapped %.2f, shmem %.2f), pinned %.2f GiB, locked %.2f GiB; MemAvailable %.1f GiB",
                  rss, anon, file, shmem, pin, lck, sys_memory().available / 1073741824.0);
    return b;
}

// ---------------------------------------------------------------------------------------------------- standard input
bool stdin_wait(int timeout_ms) {
    pollfd p{0, POLLIN, 0};
    return poll(&p, 1, timeout_ms) > 0 && (p.revents & (POLLIN | POLLHUP));
}

int64_t stdin_read(char* buf, size_t n) { return (int64_t) read(0, buf, n); }

}  // namespace kurhah::plat
#endif  // !_WIN32
