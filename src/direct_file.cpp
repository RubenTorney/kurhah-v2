#include "direct_file.h"

#include <stdexcept>

namespace kurhah {

DirectFile::DirectFile(const std::string& path, bool want_direct) : path_(path) {
    bool direct = false;
    std::string err;
    const plat::FileHandle h = plat::file_open_read(path, want_direct, direct, err);
    if (h == plat::kBadFile) throw std::runtime_error(err);
    direct_ = direct;
    fell_back_ = want_direct && !direct;
    h_ = h;
    size_ = plat::file_size(h);
}

DirectFile::~DirectFile() {
    if (h_.load() != plat::kBadFile) plat::file_close(h_.load());
    for (plat::FileHandle o : old_) plat::file_close(o);
}

void DirectFile::drop(uint64_t off, uint64_t len) const { plat::file_drop_cache(h_.load(), off, len); }

uint64_t DirectFile::read_window(void* dst, uint64_t off, uint64_t len) {
    uint8_t* p = static_cast<uint8_t*>(dst);
    uint64_t got = 0;
    while (got < len) {
        std::string err;
        const int64_t r = plat::file_read_at(h_.load(), p + got, off + got, len - got, &err);
        if (r == plat::kReadRefused && direct_.load()) {   // the file system takes O_DIRECT at open but not this read: buffered from now on
            std::lock_guard<std::mutex> lk(mu_);
            if (direct_.load()) {
                bool d = false;
                std::string e2;
                const plat::FileHandle nh = plat::file_open_read(path_, false, d, e2);
                if (nh == plat::kBadFile) throw std::runtime_error("cannot reopen " + path_);
                direct_ = false;
                fell_back_ = true;
                old_.push_back(h_.load());   // the old handle stays open (another thread may be reading it): closed with the object
                h_ = nh;
            }
            continue;
        }
        if (r < 0) throw std::runtime_error("read " + path_ + ": " + (r == plat::kReadRefused ? std::string("invalid argument") : err));
        if (r == 0) break;   // the end of the file
        got += (uint64_t) r;
    }
    if (!direct_.load()) drop(off, got);
    return got;
}

}  // namespace kurhah
