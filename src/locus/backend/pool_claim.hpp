#pragma once

#include <cstddef>
#include <utility>

namespace locus::backend {

/**
 * Lets the CUDA weight pool keep device pages of the host bytes in
 * [p, p + n) (i#1837). The pool keys a page by host address and never
 * reads the host bytes again, so it keeps pages only of bytes in a
 * live model file mapping or in a range registered here; any other
 * weight is copied to the device for each call. The caller keeps the
 * bytes unchanged until cuda_pool_unregister(p, n). A range inside a
 * live file mapping needs none (false, nothing recorded); the same
 * range again counts once more; a range that overlaps another
 * registered one but is not the same is refused (false). Prefer
 * PoolClaim. Returns false on non-CUDA builds.
 * @returns Whether the range was recorded.
 */
bool cuda_pool_register(const void* p, std::size_t n);

/**
 * Ends one cuda_pool_register(p, n) of this exact range; at the last
 * one, frees every pool page that lies wholly in it. Call it before
 * the bytes are freed or changed. No-op for a range never recorded,
 * and on non-CUDA builds.
 */
void cuda_pool_unregister(const void* p, std::size_t n);

/**
 * Registers a range with the CUDA weight pool for its life
 * (cuda_pool_register in the constructor, cuda_pool_unregister in the
 * destructor). Declare it as a member after the buffer it covers, so
 * it ends before the buffer is freed. Movable (a moved std::vector
 * keeps its bytes' address), not copyable.
 */
class PoolClaim {
  public:
    PoolClaim() = default;
    /** @param p The bytes' start. @param n Their size. */
    PoolClaim(const void* p, std::size_t n)
        : p_(p), n_(n), on_(cuda_pool_register(p, n)) {}
    ~PoolClaim() { end(); }
    PoolClaim(const PoolClaim&) = delete;
    PoolClaim& operator=(const PoolClaim&) = delete;
    PoolClaim(PoolClaim&& o) noexcept
        : p_(o.p_), n_(o.n_), on_(std::exchange(o.on_, false)) {}
    PoolClaim& operator=(PoolClaim&& o) noexcept {
        if (this != &o) {
            end();
            p_ = o.p_;
            n_ = o.n_;
            on_ = std::exchange(o.on_, false);
        }
        return *this;
    }

    /** @returns Whether the range was recorded (cuda_pool_register). */
    bool active() const { return on_; }

  private:
    void end() {
        if (on_) {
            cuda_pool_unregister(p_, n_);
            on_ = false;
        }
    }

    const void* p_ = nullptr;
    std::size_t n_ = 0;
    bool on_ = false;
};

}  // namespace locus::backend
