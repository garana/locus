#include "locus/sys/mmap_file.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <system_error>
#include <utility>
#include <vector>

namespace locus::sys {

namespace {

[[noreturn]] void fail(const char* what) {
    throw std::system_error(errno, std::generic_category(), what);
}

/** Live mappings as [begin, end) (in_file_mapping). */
struct Registry {
    std::mutex mu;
    std::vector<std::pair<std::uintptr_t, std::uintptr_t>> live;
};

Registry& registry() {
    static Registry r;
    return r;
}

std::atomic<UnmapHook> unmap_hook{nullptr};

/** mapping_generation's count. */
std::atomic<std::uint64_t> map_gen{0};

/** add_unmap_hook's hooks: written under extra_mu, read lock-free (a
 *  slot is set before the count that covers it). */
constexpr std::size_t kExtraHooks = 4;
std::atomic<UnmapHook> extra_hooks[kExtraHooks] = {};
std::atomic<std::size_t> n_extra{0};
std::mutex extra_mu;

}  // namespace

bool in_file_mapping(const void* p, std::size_t n) {
    const auto b = reinterpret_cast<std::uintptr_t>(p);
    Registry& r = registry();
    std::lock_guard lk(r.mu);
    return std::any_of(r.live.begin(), r.live.end(), [&](const auto& m) {
        return b >= m.first && b <= m.second && n <= m.second - b;
    });
}

std::uint64_t mapping_generation() { return map_gen.load(); }

UnmapHook set_unmap_hook(UnmapHook hook) {
    return unmap_hook.exchange(hook);
}

void add_unmap_hook(UnmapHook hook) {
    std::lock_guard lk(extra_mu);
    const std::size_t n = n_extra.load();
    for (std::size_t i = 0; i < n; ++i) {
        if (extra_hooks[i].load() == hook) {
            return;
        }
    }
    if (n == kExtraHooks) {
        throw std::length_error("add_unmap_hook: too many hooks");
    }
    extra_hooks[n].store(hook);
    n_extra.store(n + 1);
}

MappedFile::MappedFile(const std::string& path) {
    int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        fail("open");
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        ::close(fd);
        fail("fstat");
    }
    size_ = static_cast<std::size_t>(st.st_size);
    if (size_ > 0) {
        data_ = ::mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd, 0);
        if (data_ == MAP_FAILED) {
            data_ = nullptr;
            ::close(fd);
            fail("mmap");
        }
        const auto b = reinterpret_cast<std::uintptr_t>(data_);
        Registry& r = registry();
        std::lock_guard lk(r.mu);
        r.live.emplace_back(b, b + size_);
        map_gen.fetch_add(1);
    }
    ::close(fd);
}

MappedFile::MappedFile(MappedFile&& other) noexcept
    : data_(std::exchange(other.data_, nullptr)),
      size_(std::exchange(other.size_, 0)) {}

MappedFile& MappedFile::operator=(MappedFile&& other) noexcept {
    if (this != &other) {
        this->~MappedFile();
        data_ = std::exchange(other.data_, nullptr);
        size_ = std::exchange(other.size_, 0);
    }
    return *this;
}

MappedFile::~MappedFile() {
    if (data_ != nullptr) {
        // Moved before the hooks and again after the range leaves the
        // live list: an answer read between the two is not kept.
        map_gen.fetch_add(1);
        if (auto hook = unmap_hook.load()) {
            hook(data_, size_);
        }
        const std::size_t n = n_extra.load();
        for (std::size_t i = 0; i < n; ++i) {
            extra_hooks[i].load()(data_, size_);
        }
        {
            const auto b = reinterpret_cast<std::uintptr_t>(data_);
            Registry& r = registry();
            std::lock_guard lk(r.mu);
            std::erase(r.live, std::pair{b, b + size_});
        }
        map_gen.fetch_add(1);
        ::munmap(data_, size_);
    }
}

void advise_willneed(const void* p, std::size_t n) {
    if (p == nullptr || n == 0) {
        return;
    }
    static const std::size_t page =
        static_cast<std::size_t>(::sysconf(_SC_PAGESIZE));
    const auto addr = reinterpret_cast<std::uintptr_t>(p);
    const std::uintptr_t base = addr & ~(page - 1);
    // Best-effort hint; failures (e.g. non-mmap memory) are fine.
    (void)::madvise(reinterpret_cast<void*>(base),
                    n + (addr - base), MADV_WILLNEED);
}

std::uint64_t nonresident_bytes(const void* p, std::size_t n) {
    if (p == nullptr || n == 0) {
        return 0;
    }
    static const std::size_t page =
        static_cast<std::size_t>(::sysconf(_SC_PAGESIZE));
    const auto addr = reinterpret_cast<std::uintptr_t>(p);
    const std::uintptr_t base = addr & ~(page - 1);
    const std::size_t len = n + (addr - base);
    const std::size_t pages = (len + page - 1) / page;
    // macOS declares the vector char *, Linux unsigned char *. One
    // buffer a thread, grown as needed (three calls a pick).
#if defined(__APPLE__)
    thread_local std::vector<char> vec;
#else
    thread_local std::vector<unsigned char> vec;
#endif
    if (vec.size() < pages) vec.resize(pages);
    if (::mincore(reinterpret_cast<void*>(base), len, vec.data()) != 0) {
        return 0;
    }
    std::uint64_t out = 0;
    for (std::size_t i = 0; i < pages; ++i) {
        if ((static_cast<unsigned char>(vec[i]) & 1u) == 0) out += page;
    }
    return out;
}

void advise_dontneed(const void* p, std::size_t n) {
    if (p == nullptr || n == 0) {
        return;
    }
    static const std::size_t page =
        static_cast<std::size_t>(::sysconf(_SC_PAGESIZE));
    const auto addr = reinterpret_cast<std::uintptr_t>(p);
    const std::uintptr_t base = (addr + page - 1) & ~(page - 1);
    const std::uintptr_t end = (addr + n) & ~(page - 1);
    if (end <= base) {
        return;  // range smaller than one full page
    }
    (void)::madvise(reinterpret_cast<void*>(base), end - base,
                    MADV_DONTNEED);
}

bool lock_resident(const void* p, std::size_t n) {
    if (p == nullptr || n == 0) {
        return true;
    }
    static const std::size_t page =
        static_cast<std::size_t>(::sysconf(_SC_PAGESIZE));
    const auto addr = reinterpret_cast<std::uintptr_t>(p);
    const std::uintptr_t base = addr & ~(page - 1);
    return ::mlock(reinterpret_cast<void*>(base),
                   n + (addr - base)) == 0;
}

}  // namespace locus::sys
