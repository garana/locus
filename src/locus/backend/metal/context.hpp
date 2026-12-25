#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <string_view>

namespace locus::backend::metal {

/**
 * The native Metal backend's device state (i#865, stage 1 of #10): the
 * default MTLDevice, one command queue, buffers in shared storage (the
 * CPU and the GPU see the same memory on Apple silicon, so there is no
 * staging copy), and the kernels of kernels.metal, compiled from source
 * when the context opens. Plain C++ here; the Objective-C++ stays in
 * context.mm. Builds without Metal (not Apple) get a stub whose
 * usable() is false and whose open() throws.
 *
 * Not thread-safe: one thread drives a context, as with the Vulkan
 * backend.
 */
class Context {
  public:
    /**
     * A device buffer in shared storage. `data` is its CPU address:
     * writes there are seen by the next dispatch, and a dispatch's
     * writes are seen there once it returns.
     */
    struct Buffer {
        void* handle = nullptr;  ///< the MTLBuffer (retained)
        void* data = nullptr;
        std::size_t bytes = 0;
    };

    /** One kernel argument: a buffer at a byte offset. */
    struct Arg {
        const Buffer* buf = nullptr;
        std::size_t offset = 0;
        /** The buffer index to bind at; -1 (the default): the next one
         *  in order. The params block goes after the in-order ones. */
        int index = -1;
    };

    /**
     * @returns Whether this build has Metal and the machine a Metal
     *     device. Opens no context.
     */
    static bool usable();

    /**
     * @returns The process's context, opened on first use (device,
     *     queue, kernel library).
     * @throws std::runtime_error without a device, or when the kernels
     *     fail to compile.
     */
    static Context& get();

    /** @returns Whether get() has made the context (no device probe, no
     *  compile): a cleanup with nothing to clean returns at once. */
    static bool made();

    ~Context();
    Context(const Context&) = delete;
    Context& operator=(const Context&) = delete;

    /** @returns The device's name, such as "Apple M4 Max". */
    const std::string& device_name() const;

    /** @returns The highest Apple GPU family the device supports (8: the
     *  M2's, 9: the M3's and M4's), or 0 below 7 or off Apple. */
    int apple_family() const;

    /** @returns Whether a batch can time each dispatch for gpu_profile()
     *  (i#1426): its first timestamp sample buffer was made. */
    bool times_dispatches();

    /** @returns Whether the device samples timestamps at the stage
     *  boundary (the start and end of an encoder), which
     *  times_dispatches() needs. */
    bool samples_stage_boundary();

    /** Times the next batch begun while gpu_profile() records, whatever
     *  LOCUS_GPU_PROFILE_EVERY's count (tests). */
    void time_next_batch();

    /**
     * Sets how many dispatches a batch commits early, without waiting,
     * before it records the rest in a second command buffer
     * (LOCUS_METAL_EARLY_COMMIT's value). Takes effect from the next
     * batch (tests).
     * @param n Dispatches in the early part (0: one command buffer a
     *     batch).
     */
    void set_early_commit(std::size_t n);

    /** @returns The dispatches a batch commits early (0: none). */
    std::size_t early_commit() const;

    /**
     * @param bytes The size (0 gives a 1-byte buffer).
     * @returns A zeroed shared-storage buffer.
     * @throws std::runtime_error when the device cannot allocate it.
     */
    Buffer alloc(std::size_t bytes);

    /**
     * @returns A shared-storage buffer holding a copy of `src` (one
     *     memcpy into the buffer, no staging).
     */
    Buffer upload(std::span<const std::byte> src);

    /** A buffer over host memory and where the wrapped bytes start. */
    struct Wrapped {
        Buffer buf;
        std::uint64_t offset = 0;  ///< bytes from the buffer's start
    };

    /**
     * Wraps [p, p + n) without copying it (i#868): one shared-storage
     * buffer over the whole pages that hold it (newBufferWithBytesNoCopy
     * on the page-aligned range), so a mapped GGUF's tensors reach the
     * GPU with no second copy. The memory must stay mapped, and must
     * not be written, while the buffer lives; free() only drops the
     * buffer. The rounded range must lie inside one mapping (a mapped
     * file's whole pages are).
     * @returns The buffer and the offset of p in it.
     * @throws std::runtime_error when the device refuses the range.
     */
    Wrapped wrap(const void* p, std::size_t n);

    /** Releases b (no-op on an empty one) and empties it. */
    void free(Buffer& b);

    /** @returns Whether kernel `name` is in the compiled library. */
    bool has_kernel(std::string_view name) const;

    /**
     * Opens a batch: dispatches record into one command buffer, each
     * after a barrier, so it sees every earlier one's writes (unless
     * overlap_next() says otherwise), until end_batch(). After the
     * first LOCUS_METAL_EARLY_COMMIT dispatches (16) the buffer is
     * committed and a second one opened, so the GPU may run a dispatch
     * before end_batch(): write a buffer a dispatch reads before
     * recording that dispatch.
     * @throws std::logic_error when a batch is already open.
     */
    void begin_batch();

    /** @returns Whether a batch is open. */
    bool batch_open() const;

    /**
     * In the open batch, the next dispatch need not wait for the one
     * before it (it neither reads nor writes what that one writes), so
     * the GPU may run them together. It still waits for every dispatch
     * recorded before the last barrier.
     */
    void overlap_next();

    /**
     * Submits the open batch and waits for it.
     * @throws std::logic_error without an open batch;
     *     std::runtime_error when the command buffer fails.
     */
    void end_batch();

    /** Drops the open batch unsubmitted, so its dispatches after the
     *  early commit never run, and waits for the early part if it was
     *  committed (a no-op without a batch): an error path's way out. */
    void abandon_batch() noexcept;

    /**
     * Runs kernel `name` over `threads` threads (a 1-D grid, in
     * threadgroups of `group` threads): recorded into the open batch,
     * or, without one, submitted alone and waited for. Buffers bind
     * in order at indices 0, 1, ... (or at their Arg::index), then
     * `params` (if any) as a constant block after the in-order ones.
     * @param tg_mem Bytes of runtime-sized threadgroup memory at
     *     [[threadgroup(0)]] (0: none).
     * @throws std::invalid_argument for an unknown kernel or a group
     *     size past the kernel's limit; std::runtime_error when the
     *     command buffer fails.
     */
    void dispatch(std::string_view name, std::span<const Arg> args,
                  std::span<const std::byte> params, std::uint32_t threads,
                  std::uint32_t group, std::uint32_t tg_mem = 0);

  private:
    struct Impl;
    explicit Context(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

/**
 * @returns The lock every user of the Metal context holds while it
 *     records or submits (the context is not thread-safe): the matvec
 *     entry points and the forward.
 */
std::mutex& device_mutex();

}  // namespace locus::backend::metal
