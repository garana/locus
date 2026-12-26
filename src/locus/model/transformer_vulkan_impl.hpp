#pragma once

#include <cstdint>
#include <span>

#include "locus/backend/vulkan/forward_state.hpp"
#include "locus/metrics/stage_metrics.hpp"
#include "locus/model/transformer.hpp"
#include "locus/tok/tokenizer.hpp"

/**
 * Internal to the Vulkan transformer forwards: the helpers that
 * transformer_vulkan.cpp, transformer_vulkan_multi.cpp and
 * transformer_vulkan_batch.cpp share. Not a public API. The functions
 * are defined in transformer_vulkan.cpp; their comments are there.
 */
namespace locus::backend::vkfwd {

using namespace vkf;

void mark(State& s, metrics::Stage st);
std::uint32_t shexp_ff(const model::Hparams& hp);
void trace_decline(const char* path, std::uint32_t n, const char* why);
void trace_step(State& s, const char* path, std::uint32_t n);
void trace_seq(std::uint32_t pos, tok::TokenId token,
               std::span<const float> out);
bool batch_declined(const char* why);
bool kv_check();
bool gpu_route_ok(State& s, const model::TransformerModel& m,
                  const model::TransformerModel::Layer& lay);
void rec_moe_routed(State& s, const model::Hparams& hp,
                    const model::TransformerModel::Layer& lay,
                    std::uint32_t n, VulkanContext::Buffer bx,
                    VulkanContext::Buffer bxb, VulkanContext::Buffer bgate,
                    VulkanContext::Buffer bup);

}  // namespace locus::backend::vkfwd
