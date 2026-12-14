#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "locus/backend/cpu_ops.hpp"
#include "locus/backend/registry.hpp"
#include "locus/gguf/gguf.hpp"

namespace locus::image {

/**
 * Qwen3-VL's vision tower (i#1511), as HiDream-O1-Image's edits use it:
 * an image in, the embeddings the language model takes in place of its
 * image tokens out, plus the deepstack features it adds to the residual
 * after its first layers.
 *
 * Tower (the reference's Qwen3VLVisionModel): a 2 x 16 x 16 patch conv
 * (two frames, so a still image is fed twice); learned positions on a
 * 48 x 48 grid, bilinearly interpolated to the image's patch grid and
 * added; pre-norm blocks (LayerNorm, attention over the whole image
 * with 2D RoPE, LayerNorm, Linear, tanh GELU, Linear). After each
 * deepstack block a merger joins each 2 x 2 group into one row
 * (4 x width), LayerNorms it and maps it to the LM's width through
 * Linear, GELU, Linear; the final merger LayerNorms each patch first,
 * then does the same.
 *
 * Weights come from convert-hidream-o1.py: v.* tensors and
 * qwen3vl.vision.* keys. Matrices stay in the GGUF mapping, so the
 * GgufFile must outlive the tower.
 */
class Qwen3Vision {
  public:
    /** One image's outputs. */
    struct Encoded {
        /** Tokens of out_dim() floats, token-major, in merge order. */
        std::vector<float> embeds;
        /** One per deepstack layer, laid out as embeds. */
        std::vector<std::vector<float>> deepstack;
    };

    /**
     * @param g A GGUF with the v.* tensors and qwen3vl.vision.* keys.
     * @throws gguf::Error on a missing or wrong-sized tensor or key.
     */
    static Qwen3Vision load(const gguf::GgufFile& g);

    /** @returns Whether g holds a vision tower (its block count key). */
    static bool present(const gguf::GgufFile& g);

    /** @returns Pixels per patch side (16). */
    std::uint32_t patch_size() const { return patch_; }
    /** @returns Patches per merged token side (2). */
    std::uint32_t merge_size() const { return merge_; }
    /** @returns The width of one output token (the LM's, 4096). */
    std::uint32_t out_dim() const { return out_; }
    /** @returns The blocks after which a deepstack feature is taken. */
    const std::vector<std::uint32_t>& deepstack_layers() const {
        return ds_layers_;
    }
    /** @returns Floats per patch: 3 channels x 2 frames x 16 x 16. */
    std::uint32_t patch_dim() const { return 3 * frames_ * patch_ * patch_; }

    /**
     * The reference processor's patches for one image whose sides are
     * multiples of patch_size() * merge_size() (its resize leaves such
     * an image as it is): x / 255, (x - image_mean) / image_std, the
     * frame repeated, the patches in merge order (each 2 x 2 group
     * contiguous, the groups row-major).
     *
     * @param rgb h * w * 3 bytes, row-major RGB.
     * @returns (h / 16) * (w / 16) patches of patch_dim() floats, in
     *     [channel][frame][y][x] order.
     * @throws std::invalid_argument on a bad size.
     */
    std::vector<float> patches(std::span<const std::uint8_t> rgb,
                               std::uint32_t h, std::uint32_t w) const;

    /**
     * The tower, the deepstack mergers and the final merger on one
     * image's patches.
     *
     * @param patches gh * gw patches as patches() lays them out.
     * @param gh Patch rows; a multiple of merge_size().
     * @param gw Patch columns; a multiple of merge_size().
     * @param op The backend ops the matrices run on.
     * @returns gh * gw / 4 tokens, and as many per deepstack layer.
     * @throws std::invalid_argument on a bad size.
     */
    Encoded encode(std::span<const float> patches, std::uint32_t gh,
                   std::uint32_t gw, const backend::Ops& op) const;

  private:
    struct Linear {
        backend::Mat w;
        std::span<const float> b;
    };
    struct Norm {
        std::span<const float> g, b;
    };
    struct Block {
        Norm n1, n2;
        Linear qkv, proj, fc1, fc2;
    };
    struct Merger {
        Norm norm;  ///< over 4 x width (deepstack) or width (final)
        Linear fc1, fc2;
    };

    /** 2D RoPE on one token's heads (q or k, heads x hd), for the patch
     *  at row y and column x. */
    void rope(float* t, std::uint32_t y, std::uint32_t x) const;
    /** Linear, GELU, Linear on n rows of 4 x width; into out. */
    void merge(const Merger& m, std::span<const float> rows, std::uint32_t n,
               const backend::Ops& op, std::vector<float>& out) const;

    std::uint32_t patch_ = 0, frames_ = 0, merge_ = 0, width_ = 0,
                  heads_ = 0, ffn_ = 0, out_ = 0, grid_ = 0;
    float eps_ = 0.0f;
    float mean_[3] = {}, std_[3] = {};
    std::vector<float> inv_freq_;  ///< hd / 4 rotary frequencies
    backend::Mat patch_mat_;       ///< width x patch_dim(), F32
    std::span<const float> patch_b_;
    std::span<const float> pos_;   ///< grid_ * grid_ rows of width_
    std::vector<Block> blocks_;
    std::vector<std::uint32_t> ds_layers_;
    std::vector<Merger> ds_mergers_;
    Merger merger_;
};

}  // namespace locus::image
