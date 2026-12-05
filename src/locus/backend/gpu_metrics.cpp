#include "locus/backend/gpu_metrics.hpp"

#include <functional>
#include <map>
#include <memory>
#include <mutex>

namespace locus::backend {

const char* mem_kind_name(MemKind k) {
    switch (k) {
        case MemKind::kWeights: return "weights";
        case MemKind::kMapped: return "mapped";
        case MemKind::kKv: return "kv";
        case MemKind::kScratch: return "scratch";
        case MemKind::kTable: return "table";
        case MemKind::kCount: break;
    }
    return "other";
}

const char* gpu_api_name(GpuApi a) {
    switch (a) {
        case GpuApi::kVulkan: return "vulkan";
        case GpuApi::kCuda: return "cuda";
        case GpuApi::kMetal: return "metal";
        case GpuApi::kCount: break;
    }
    return "other";
}

GpuMetrics& gpu_metrics(GpuApi a) {
    static GpuMetrics m[static_cast<int>(GpuApi::kCount)];
    return m[static_cast<int>(a)];
}

namespace {

/** The kernel counters of every API. Leaked: a backend may still count
 *  from a static destructor at exit. */
struct KernelRegistry {
    std::mutex mu;
    std::map<std::string, std::unique_ptr<KernelCount>, std::less<>>
        by_api[static_cast<int>(GpuApi::kCount)];
};

KernelRegistry& registry() {
    static KernelRegistry* r = new KernelRegistry;
    return *r;
}

}  // namespace

KernelCount& kernel_count(GpuApi a, std::string_view name) {
    KernelRegistry& r = registry();
    std::lock_guard lk(r.mu);
    auto& m = r.by_api[static_cast<int>(a)];
    auto it = m.find(name);
    if (it == m.end()) {
        it = m.emplace(std::string(name), std::make_unique<KernelCount>())
                 .first;
    }
    return *it->second;
}

void for_each_kernel_count(
    GpuApi a,
    const std::function<void(const std::string&, const KernelCount&)>& fn) {
    KernelRegistry& r = registry();
    std::lock_guard lk(r.mu);
    for (const auto& [name, c] : r.by_api[static_cast<int>(a)]) {
        fn(name, *c);
    }
}

}  // namespace locus::backend
