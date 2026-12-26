#include "locus/kv/paged_cache.hpp"

#include <algorithm>
#include <cassert>
#include <cstring>
#include <stdexcept>

namespace locus::kv {

PagedKvCache::PagedKvCache(const Geometry& geom)
    : geom_(geom),
      alloc_(geom.n_blocks),
      layer_stride_(static_cast<std::size_t>(geom.block_tokens) *
                    geom.kv_dim * 2),
      block_stride_(static_cast<std::size_t>(geom.n_layers) *
                    layer_stride_) {
    if (geom.n_layers == 0 || geom.kv_dim == 0 ||
        geom.block_tokens == 0 || geom.n_blocks == 0) {
        throw std::invalid_argument("empty cache geometry");
    }
    if (quantized()) {
        if (geom.kv_dim % kKvBlock != 0) {
            throw std::invalid_argument(
                "quantized KV needs kv_dim % 32 == 0");
        }
        q_row_bytes_ = kv_row_bytes(geom.kv_dim, geom.kv_type);
        q_layer_stride_ =
            static_cast<std::size_t>(geom.block_tokens) * 2 *
            q_row_bytes_;
        q_block_stride_ =
            static_cast<std::size_t>(geom.n_layers) * q_layer_stride_;
        qpool_.resize(q_block_stride_ * geom.n_blocks);
        qpool_ptr_ = qpool_.data();
    } else {
        pool_.resize(block_stride_ * geom.n_blocks);
        pool_ptr_ = pool_.data();
    }
}

PagedKvCache::PagedKvCache(const Geometry& geom, float* storage,
                           void (*release)(float*))
    : PagedKvCache(geom) {
    if (release != nullptr) {
        external_ = {storage, release};
    }
    if (quantized()) {
        throw std::invalid_argument(
            "float external storage requires an F32 KV cache");
    }
    pool_.clear();
    pool_.shrink_to_fit();
    pool_ptr_ = storage;
}

PagedKvCache::PagedKvCache(const Geometry& geom,
                           std::uint8_t* storage,
                           void (*release)(float*))
    : PagedKvCache(geom) {
    if (release != nullptr) {
        external_ = {reinterpret_cast<float*>(storage), release};
    }
    if (!quantized()) {
        throw std::invalid_argument(
            "byte external storage requires a quantized KV cache");
    }
    qpool_.clear();
    qpool_.shrink_to_fit();
    qpool_ptr_ = storage;
}

std::uint32_t PagedKvCache::blocks_needed(const Seq& seq,
                                          std::uint32_t n_more) const {
    const std::uint32_t want = seq.n_tokens + n_more;
    const std::uint32_t have = capacity(seq);
    if (want <= have) {
        return 0;
    }
    return (want - have + geom_.block_tokens - 1) / geom_.block_tokens;
}

bool PagedKvCache::ensure_capacity(Seq& seq, std::uint32_t n_more) {
    const std::uint32_t need_blocks = blocks_needed(seq, n_more);
    if (need_blocks == 0) {
        return true;
    }
    if (need_blocks > alloc_.free_blocks()) {
        return false;  // all-or-nothing
    }
    for (std::uint32_t i = 0; i < need_blocks; ++i) {
        seq.blocks.push_back(alloc_.allocate().value());
        commit_block(seq.blocks.back());
    }
    return true;
}

void PagedKvCache::commit_block(BlockId id) {
    if (!mirror_ || mirror_commit_ == nullptr || id < mirror_backed_) {
        return;
    }
    const std::size_t off = std::size_t{mirror_backed_} * block_stride_;
    const std::size_t n = (std::size_t{id} + 1) * block_stride_ - off;
    if (!mirror_commit_(mirror_.get(), off, n)) {
        mirror_.reset();  // the device is full: readers use the host
        mirror_store_ = nullptr;
        mirror_commit_ = nullptr;
        return;
    }
    mirror_backed_ = id + 1;
}

void PagedKvCache::release(Seq& seq) {
    for (BlockId id : seq.blocks) {
        alloc_.release(id);
    }
    seq.blocks.clear();
    seq.n_tokens = 0;
}

void PagedKvCache::retain_prefix(
    Seq& child, const std::vector<BlockId>& blocks) {
    assert(child.blocks.empty());
    for (BlockId id : blocks) {
        alloc_.retain(id);
        child.blocks.push_back(id);
    }
    child.n_tokens = static_cast<std::uint32_t>(blocks.size()) *
                     geom_.block_tokens;
}

bool PagedKvCache::fork(const Seq& parent, Seq& child) {
    assert(child.blocks.empty());
    const std::uint32_t tail = parent.n_tokens % geom_.block_tokens;
    const std::size_t full =
        parent.n_tokens / geom_.block_tokens;

    // Reserve the tail copy first so failure leaves no side
    // effects on the parent's ref counts.
    BlockId copy_id = kInvalidBlock;
    if (tail != 0 && full < parent.blocks.size()) {
        auto id = alloc_.allocate();
        if (!id) {
            return false;
        }
        copy_id = *id;
        commit_block(copy_id);
        // The parent's block may be current only on the device.
        pull_blocks(std::span<const BlockId>(&parent.blocks[full], 1));
        if (quantized()) {
            std::memcpy(qpool_ptr_ + *id * q_block_stride_,
                        qpool_ptr_ +
                            parent.blocks[full] * q_block_stride_,
                        q_block_stride_);
        } else {
            std::memcpy(pool_ptr_ + *id * block_stride_,
                        pool_ptr_ +
                            parent.blocks[full] * block_stride_,
                        block_stride_ * sizeof(float));
        }
    }
    for (std::size_t b = 0; b < full; ++b) {
        alloc_.retain(parent.blocks[b]);
        child.blocks.push_back(parent.blocks[b]);
    }
    if (copy_id != kInvalidBlock) {
        child.blocks.push_back(copy_id);
        push_blocks(std::span<const BlockId>(&copy_id, 1));
        // The host copied the tail rows; the mirror's copy of that
        // block still holds whatever the block held before.
        for (std::uint32_t rel = 0; rel < geom_.n_layers; ++rel) {
            push_rows(copy_id, rel, 0, tail);
        }
    }
    child.n_tokens = parent.n_tokens;
    return true;
}

void PagedKvCache::attach_mirror(const Mirror& m) {
    if (!mirrorable(geom_.kv_type)) {
        throw std::invalid_argument("a KV mirror needs an F32 or F16 cache");
    }
    if (m.dev == nullptr || m.store == nullptr || m.release == nullptr) {
        throw std::invalid_argument("incomplete KV mirror");
    }
    mirror_ = {m.dev, m.release};
    mirror_store_ = m.store;
    mirror_commit_ = m.commit;
    mirror_backed_ = 0;
    // Blocks handed out before the mirror came: back them all now.
    if (alloc_.free_blocks() < geom_.n_blocks) {
        commit_block(geom_.n_blocks - 1);
    }
}

void PagedKvCache::sync_rows(const Seq& seq, std::uint32_t layer,
                             std::uint32_t pos, std::uint32_t n) {
    if (!mirror_) {
        return;
    }
    assert(layer >= geom_.layer_base &&
           layer - geom_.layer_base < geom_.n_layers);
    assert(pos + n <= capacity(seq));
    const std::uint32_t rel = layer - geom_.layer_base;
    const std::uint32_t bt = geom_.block_tokens;
    // One K and one V copy per block the range touches.
    while (n > 0 && mirror_) {
        const std::uint32_t in_block = pos % bt;
        const std::uint32_t take = std::min(n, bt - in_block);
        push_rows(seq.blocks[pos / bt], rel, in_block, take);
        pos += take;
        n -= take;
    }
}

void PagedKvCache::push_rows(BlockId b, std::uint32_t rel,
                             std::uint32_t in_block, std::uint32_t n) {
    if (!mirror_ || n == 0) {
        return;
    }
    const std::size_t k_off = b * block_stride_ + rel * layer_stride_ +
                              std::size_t{in_block} * geom_.kv_dim;
    const std::size_t v_off = k_off + layer_stride_ / 2;
    const std::size_t len = std::size_t{n} * geom_.kv_dim;
    if (!mirror_store_(mirror_.get(), k_off, host_elem(k_off), len) ||
        !mirror_store_(mirror_.get(), v_off, host_elem(v_off), len)) {
        mirror_.reset();  // stale from here on: readers use the host
        mirror_store_ = nullptr;
    }
}

void PagedKvCache::copy_blocks(std::span<const BlockId> ids, bool pull) {
    auto* fn = pull ? dev_sync_.pull : dev_sync_.push;
    if (fn == nullptr || host_only_ || ids.empty()) {
        return;
    }
    const std::size_t bb = block_bytes();
    std::vector<std::size_t> off, len;
    off.reserve(ids.size());
    len.reserve(ids.size());
    for (const BlockId id : ids) {
        off.push_back(std::size_t{id} * bb);
        len.push_back(bb);
    }
    fn(pool_key(), off.data(), len.data(), ids.size());
}

void PagedKvCache::pull_blocks(std::span<const BlockId> ids) {
    copy_blocks(ids, true);
}

void PagedKvCache::push_blocks(std::span<const BlockId> ids) {
    copy_blocks(ids, false);
}

void PagedKvCache::to_host() {
    if (host_only_) {
        return;
    }
    host_only_ = true;
    if (dev_sync_.to_host == nullptr) {
        return;
    }
    // Every block but those a disk load is filling (held): their host
    // bytes are newer than the device's, and the worker may be writing
    // them now. Runs of blocks go as one range each.
    const std::size_t bb = block_bytes();
    std::vector<std::size_t> off, len;
    for (BlockId id = 0; id < geom_.n_blocks; ++id) {
        if (!held_.empty() && held_[id] != 0) {
            continue;
        }
        const std::size_t at = std::size_t{id} * bb;
        if (!off.empty() && off.back() + len.back() == at) {
            len.back() += bb;
        } else {
            off.push_back(at);
            len.push_back(bb);
        }
    }
    dev_sync_.to_host(pool_key(), off.data(), len.data(), off.size());
}

void PagedKvCache::hold_blocks(std::span<const BlockId> ids, bool on) {
    if (held_.empty()) {
        held_.assign(geom_.n_blocks, 0);
    }
    for (const BlockId id : ids) {
        held_.at(id) = on ? 1 : 0;
    }
}

void PagedKvCache::poison_host() {
    if (host_only_) {
        return;
    }
    const std::size_t bb = block_bytes();
    for (BlockId id = 0; id < geom_.n_blocks; ++id) {
        if (held_.empty() || held_[id] == 0) {
            std::memset(block_data(id), 0xFF, bb);
        }
    }
}

void PagedKvCache::sync_block(BlockId id) {
    // A disk load replaced the host bytes: the device copy follows.
    push_blocks(std::span<const BlockId>(&id, 1));
    if (!mirror_) {
        return;
    }
    const std::size_t off = std::size_t{id} * block_stride_;
    if (!mirror_store_(mirror_.get(), off, host_elem(off), block_stride_)) {
        mirror_.reset();  // stale from here on: readers use the host
        mirror_store_ = nullptr;
    }
}

const void* PagedKvCache::host_elem(std::size_t off) const {
    // An F16 pool keeps the F32 layout in halves (kv_row_bytes), so an
    // element offset is the same in both.
    return geom_.kv_type == KvType::kF16
               ? static_cast<const void*>(qpool_ptr_ + off * 2)
               : static_cast<const void*>(pool_ptr_ + off);
}

float* PagedKvCache::k(const Seq& seq, std::uint32_t layer,
                       std::uint32_t pos) {
    return row(seq, layer, pos, false);
}

float* PagedKvCache::v(const Seq& seq, std::uint32_t layer,
                       std::uint32_t pos) {
    return row(seq, layer, pos, true);
}

float* PagedKvCache::row(const Seq& seq, std::uint32_t layer,
                         std::uint32_t pos, bool value) {
    assert(!quantized() && "k()/v() are F32-only; use load_row");
    assert(layer >= geom_.layer_base &&
           layer - geom_.layer_base < geom_.n_layers);
    assert(pos < capacity(seq));
    const std::uint32_t rel = layer - geom_.layer_base;  // slice-local
    const std::size_t b = pos / geom_.block_tokens;
    const std::size_t in_block = pos % geom_.block_tokens;
    return pool_ptr_ + seq.blocks[b] * block_stride_ +
           rel * layer_stride_ +
           (value ? layer_stride_ / 2 : 0) +
           in_block * geom_.kv_dim;
}

std::uint8_t* PagedKvCache::qrow(const Seq& seq, std::uint32_t layer,
                                 std::uint32_t pos,
                                 bool value) const {
    assert(layer >= geom_.layer_base &&
           layer - geom_.layer_base < geom_.n_layers);
    assert(pos < capacity(seq));
    const std::uint32_t rel = layer - geom_.layer_base;  // slice-local
    const std::size_t b = pos / geom_.block_tokens;
    const std::size_t in_block = pos % geom_.block_tokens;
    // Per layer: block_tokens K rows, then block_tokens V rows.
    return qpool_ptr_ + seq.blocks[b] * q_block_stride_ +
           rel * q_layer_stride_ +
           (value ? q_layer_stride_ / 2 : 0) +
           in_block * q_row_bytes_;
}

void PagedKvCache::store_row(const Seq& seq, std::uint32_t layer,
                             std::uint32_t pos, bool value,
                             std::span<const float> src) {
    assert(src.size() == geom_.kv_dim);
    if (quantized()) {
        kv_quantize_row(src.data(), geom_.kv_dim,
                        qrow(seq, layer, pos, value), geom_.kv_type);
    } else {
        std::memcpy(row(seq, layer, pos, value), src.data(),
                    geom_.kv_dim * sizeof(float));
    }
}

void PagedKvCache::load_row(const Seq& seq, std::uint32_t layer,
                            std::uint32_t pos, bool value,
                            std::span<float> dst) const {
    assert(dst.size() == geom_.kv_dim);
    if (quantized()) {
        kv_dequantize_row(qrow(seq, layer, pos, value), geom_.kv_dim,
                          dst.data(), geom_.kv_type);
    } else {
        // const row access without exposing the mutable helper.
        const std::uint32_t rel = layer - geom_.layer_base;  // slice
        const std::size_t b = pos / geom_.block_tokens;
        const std::size_t in_block = pos % geom_.block_tokens;
        const float* r = pool_ptr_ + seq.blocks[b] * block_stride_ +
                         rel * layer_stride_ +
                         (value ? layer_stride_ / 2 : 0) +
                         in_block * geom_.kv_dim;
        std::memcpy(dst.data(), r, geom_.kv_dim * sizeof(float));
    }
}

}  // namespace locus::kv
