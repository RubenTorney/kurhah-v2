// Kurhah platform layer: everything the engine asks of the operating system, behind one header.
//
// Linux is the measured platform: every function below has, in platform_linux.cpp, the exact system calls the code made
// before the layer existed (open O_DIRECT, pread, mmap, madvise, pthread_setaffinity_np, /proc/meminfo ...), moved, not
// changed. platform_win32.cpp is the Windows implementation, written against Win32 (CreateFileW with
// FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, CreateFileMapping, VirtualAlloc, SetThreadGroupAffinity,
// GlobalMemoryStatusEx ...). It has NOT been compiled or run (no Windows machine at the time of writing): see
// docs/WINDOWS-PORT.en.md for what the owner must test.
//
// Windows design references (MIT, read, not copied): Strata's src/platform/direct_file.cpp and memory.cpp and
// src/kernels/cpu/pool_affinity_win.hpp (https://github.com/Niko1221/strata, see third_party/README.md).
//
// Contract: functions that can fail by OS refusal return false / nullptr / a negative value and never throw, except
// MappedFile's constructor (throws std::runtime_error with the OS message). Nothing here allocates device memory.
#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace kurhah::plat {

#if defined(_WIN32)
constexpr bool kWindows = true;
#else
constexpr bool kWindows = false;
#endif
const char* os_name();   // "linux" or "windows"

// Once, first thing in main() of an executable that speaks the stdin/stdout protocol. Linux: nothing. Windows: stdin /
// stdout / stderr to binary mode (no CR LF translation of the JSON lines) and the console to UTF-8.
void init_process();

// ---------------------------------------------------------------------------------------------------- memory
size_t page_size();
// Private read-write anonymous memory, zero-filled, backed on first touch. `lazy`: no reservation up front (Linux
// MAP_NORESERVE; Windows: MEM_RESERVE | MEM_COMMIT either way, the commit charge is taken at once, see the port doc).
// `huge`: advise transparent huge pages (Linux madvise(MADV_HUGEPAGE); Windows: ignored, large pages need a privilege).
// nullptr on failure.
void* map_anon(uint64_t bytes, bool lazy = false, bool huge = true);
void unmap_anon(void* p, uint64_t bytes);
// `align` a power of two. Free with free_aligned only.
void* alloc_aligned(size_t align, size_t bytes);
void free_aligned(void* p);
// Keeps [p, p + bytes) in RAM (Linux mlock, Windows VirtualLock). Not used by the engine yet (cudaHostRegister pins what
// the GPU reads); here for the Windows port's working-set work. false when refused.
bool lock_memory(void* p, size_t bytes);
// setenv(name, value, overwrite = 0): an explicit environment value wins.
void setenv_default(const char* name, const char* value);

// A read-only mapping of a whole file (Linux mmap PROT_READ MAP_SHARED, Windows CreateFileMapping + MapViewOfFile).
class MappedFile {
public:
    // Throws std::runtime_error ("cannot open <path>: <os message>") when the file cannot be opened or mapped.
    explicit MappedFile(const std::string& path);
    ~MappedFile();
    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;
    const uint8_t* data() const { return base_; }
    uint64_t size() const { return size_; }
    // The access will be random: no read-ahead (madvise MADV_RANDOM; Windows: nothing, a view has no such hint).
    void advise_random() const;

private:
    const uint8_t* base_ = nullptr;
    uint64_t size_ = 0;
    struct Native;
    std::unique_ptr<Native> n_;
};
// Asks the OS to bring [p, p + len) of a mapped file into memory in the background (madvise MADV_WILLNEED /
// PrefetchVirtualMemory). The range is widened to whole pages. Advice only: no result.
void will_need(const void* p, size_t len);

// ---------------------------------------------------------------------------------------------------- file reads
// A file opened for reads that bypass the page cache where the file system allows it. The handle is an fd (POSIX) or a
// HANDLE (Win32) in an intptr_t; use only the functions below. Offsets, lengths and buffers of direct reads are
// multiples of 4096.
using FileHandle = intptr_t;
constexpr FileHandle kBadFile = -1;
// Opens `path` for reading. want_direct: O_DIRECT / FILE_FLAG_NO_BUFFERING. If the direct open is refused it opens
// buffered and sets direct = false. kBadFile and err set when even the buffered open fails. Buffered handles are opened
// with a random-access hint (no read-ahead).
FileHandle file_open_read(const std::string& path, bool want_direct, bool& direct, std::string& err);
void file_close(FileHandle h);
uint64_t file_size(FileHandle h);   // 0 on failure
enum : int64_t { kReadError = -1, kReadRefused = -2 };
// One positioned read, any number of threads on the same handle at once. Returns the bytes read (0 at the end of the
// file), kReadRefused when the file system refuses this direct read (Linux EINVAL; Windows ERROR_INVALID_PARAMETER),
// kReadError otherwise with *err set. Retries interrupted calls itself.
int64_t file_read_at(FileHandle h, void* dst, uint64_t off, uint64_t len, std::string* err);
// Hints the page cache to drop [off, off + len) (posix_fadvise DONTNEED). Windows: nothing (a buffered read goes through
// the cache manager, which has no per-range drop; the direct path is the way not to fill it).
void file_drop_cache(FileHandle h, uint64_t off, uint64_t len);
void file_drop_cache_path(const std::string& path);   // the whole file, by name
// Linux: the descriptor behind a handle (for io_uring); -1 elsewhere.
inline int native_fd(FileHandle h) { return kWindows ? -1 : (int) h; }

// ---------------------------------------------------------------------------------------------------- CPU
unsigned logical_cpus();   // std::thread::hardware_concurrency, at least 1
// Pins the calling thread to one logical CPU. `idx` uses the numbering the engine was tuned with: 0 .. cores-1 are
// distinct physical cores, cores .. 2*cores-1 their SMT siblings (the Linux numbering of the Ryzen 5600X). Linux: idx is
// the CPU number, unchanged. Windows: translated through the processor topology (SMT siblings are adjacent there).
// false when refused (the thread then runs unpinned).
bool pin_current_thread(int idx);

// ---------------------------------------------------------------------------------------------------- system memory
struct SysMem {
    uint64_t total = 0;        // physical RAM
    uint64_t available = 0;    // reclaimable without paging: MemAvailable / ullAvailPhys
    uint64_t limit_max = 0;    // the process's own limit: cgroup v2 memory.max / job object (0: none)
    uint64_t limit_free = 0;   // limit_max - current use (0 with no limit)
};
SysMem sys_memory();
// Memory pressure in percent ("some avg10" of /proc/pressure/memory); < 0 when the platform has no such measure
// (Windows: always, see the port doc).
double memory_pressure_pct();
// One line: this process's resident / pinned memory and the available RAM (the plan's figures to compare with).
std::string process_memory_text();

// ---------------------------------------------------------------------------------------------------- standard input
// For the line protocol of kurhah-serve. stdin_wait: true when a read will not block (data, end of input or error);
// timeout_ms < 0 waits (Linux poll; Windows: returns true at once, the read blocks), 0 only looks.
bool stdin_wait(int timeout_ms);
// One read of up to n bytes from standard input; <= 0 at the end of input or on error.
int64_t stdin_read(char* buf, size_t n);

}  // namespace kurhah::plat
