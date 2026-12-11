#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <string_view>

namespace locus::backend::cuda_detail {

/**
 * Times one entry point's GPU work for the GPU flame graphs (i#1394),
 * only while LOCUS_GPU_PROFILE=1 (otherwise it does nothing). It records
 * a CUDA event on `stream` when it is made and another when it ends,
 * and nothing else: no synchronization is added, so the work runs as
 * without it. The pair is read later, once both events have completed,
 * and reported to gpu_profile() as "<phase>;<name>[ <detail>]" on
 * device "cuda<ordinal>".
 *
 * Default-stream kernels run in order, so a scope's events time exactly
 * its own kernels. Only the outermost default-stream scope on a thread
 * records (an entry point that calls another is one span); a scope on
 * another stream (the weight prefetch copies) always records, as that
 * work can overlap the kernels.
 */
class ProfScope {
  public:
    /**
     * @param name The work's name, e.g. "matvec".
     * @param detail Appended after a space when not empty, e.g. "q4_k".
     * @param stream The stream the work runs on (0: the default one).
     */
    explicit ProfScope(std::string_view name, std::string_view detail = {},
                       cudaStream_t stream = nullptr);
    ~ProfScope();
    ProfScope(const ProfScope&) = delete;
    ProfScope& operator=(const ProfScope&) = delete;

  private:
    cudaEvent_t start_ = nullptr;
    cudaStream_t stream_ = nullptr;
    std::uint64_t ref_seq_ = 0;  // the reference before start_
    bool counted_ = false;  // took the default stream's depth
    char name_[64] = {};
};

/** Reports the timed pairs whose events have completed, without
 *  waiting. Call after a blocking copy, where all earlier work is done,
 *  so a request's last spans arrive at once. Does nothing when off. */
void prof_poll();

}  // namespace locus::backend::cuda_detail
