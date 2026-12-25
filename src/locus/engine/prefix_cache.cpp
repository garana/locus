#include "locus/engine/prefix_cache.hpp"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <iterator>
#include <optional>

namespace locus::engine {

namespace {

/**
 * 64-bit avalanche (splitmix64's finalizer), applied once per BLOCK
 * boundary rather than once per token. Per-token work stays at the
 * two-operation FNV step below, which matters because every lookup
 * hashes the prompt once and that cost is the floor on a lookup: a
 * full avalanche per token made a small-cache lookup slower than the
 * linear scan it replaces.
 */
std::uint64_t mix64(std::uint64_t x) {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

constexpr std::uint64_t kDigestSeed = 0x6c6f637573707266ull;  // "locusprf"
constexpr std::uint64_t kFnvPrime = 0x100000001b3ull;

/**
 * Folds one token into the running accumulator (FNV-1a over token
 * VALUES, not object bytes, so no padding or endianness is in play and
 * the digest is a pure function of the token sequence).
 */
std::uint64_t accum_push(std::uint64_t h, tok::TokenId t) {
    return (h ^ static_cast<std::uint64_t>(
                    static_cast<std::uint32_t>(t))) * kFnvPrime;
}

/** The digest's starting value for `scope` (i#1748): the shared scope
 *  0 keeps the plain seed, so its digests do not change. */
std::uint64_t seed_for(std::uint64_t scope) {
    return scope == 0 ? kDigestSeed : kDigestSeed ^ mix64(scope);
}

}  // namespace

PrefixCache::PrefixCache(kv::PagedKvCache& cache,
                         std::uint32_t slots)
    : cache_(cache),
      block_tokens_(cache.geometry().block_tokens),
      slots_(slots),
      holders_(cache.total_blocks(), 0),
      pos_(cache.total_blocks(), 0) {}

void PrefixCache::hold(kv::BlockId b) {
    if (holders_.at(b)++ == 0) {
        pos_[b] = static_cast<std::uint32_t>(held_.size());
        held_.push_back(b);
    }
}

void PrefixCache::unhold(kv::BlockId b) {
    assert(holders_.at(b) > 0);
    if (--holders_.at(b) == 0) {
        // Swap-remove: the last held block takes b's place.
        const kv::BlockId moved = held_.back();
        held_[pos_[b]] = moved;
        pos_[moved] = pos_[b];
        held_.pop_back();
    }
}

std::optional<PrefixCache::EntryIt> PrefixCache::find_exact(
    std::span<const tok::TokenId> prompt, std::size_t blocks,
    std::uint64_t digest, std::uint64_t scope) const {
    const auto bucket = index_.find(digest);
    if (bucket == index_.end()) {
        return std::nullopt;
    }
    const std::size_t klen = blocks * block_tokens_;
    for (const EntryIt& it : bucket->second) {
        // The digest only narrowed the candidates; the scope and the
        // token sequence are the key. Verify them in full, so a
        // collision costs this comparison and never yields a wrong hit.
        if (it->scope == scope && it->key.size() == klen &&
            std::equal(it->key.begin(), it->key.end(), prompt.begin())) {
            return it;
        }
    }
    return std::nullopt;
}

std::vector<kv::BlockId> PrefixCache::match(
    std::span<const tok::TokenId> prompt, std::uint64_t scope) const {
    const std::size_t prompt_blocks = prompt.size() / block_tokens_;
    if (prompt_blocks == 0 || index_.empty()) {
        return {};
    }
    // One forward pass: digest[j] is the digest of the prompt's first
    // j blocks, so the array is 1-based and slot 0 is unused padding
    // (the empty prefix is never a key).
    std::vector<std::uint64_t> digest(prompt_blocks + 1);
    std::uint64_t acc = seed_for(scope);
    for (std::size_t j = 1; j <= prompt_blocks; ++j) {
        const std::size_t base = (j - 1) * block_tokens_;
        for (std::uint32_t i = 0; i < block_tokens_; ++i) {
            acc = accum_push(acc, prompt[base + i]);
        }
        digest[j] = mix64(acc);
    }
    // Longest first: the first verified boundary IS the longest cached
    // prefix, which is what the linear scan used to compute. Two
    // entries cannot tie, because two keys of equal length that are
    // both prefixes of this prompt are the same key, and insert()
    // keeps keys unique.
    for (std::size_t j = prompt_blocks; j >= 1; --j) {
        if (const auto it = find_exact(prompt, j, digest[j], scope)) {
            return (*it)->blocks;
        }
    }
    return {};
}

std::uint32_t PrefixCache::insert(
    std::span<const tok::TokenId> prompt,
    const std::vector<kv::BlockId>& seq_blocks, std::uint64_t scope) {
    const std::size_t full = prompt.size() / block_tokens_;
    if (full == 0 || full > seq_blocks.size()) {
        return 0;
    }
    const std::size_t klen = full * block_tokens_;
    std::uint64_t acc = seed_for(scope);
    for (std::size_t i = 0; i < klen; ++i) {
        acc = accum_push(acc, prompt[i]);
    }
    const std::uint64_t h = mix64(acc);
    if (const auto it = find_exact(prompt, full, h, scope)) {
        entries_.splice(entries_.begin(), entries_, *it);
        return 0;  // already cached; refresh LRU only
    }
    Entry e;
    e.key.assign(prompt.begin(), prompt.begin() + klen);
    e.blocks.assign(seq_blocks.begin(), seq_blocks.begin() + full);
    e.digest = h;
    e.scope = scope;
    for (kv::BlockId b : e.blocks) {
        cache_.retain_block(b);
        hold(b);
    }
    entries_.push_front(std::move(e));
    index_[h].push_back(entries_.begin());
    while (entries_.size() > slots_) {
        evict_lru();
    }
    return static_cast<std::uint32_t>(klen);
}

void PrefixCache::unindex(EntryIt it) {
    const auto bucket = index_.find(it->digest);
    if (bucket == index_.end()) {
        return;
    }
    std::vector<EntryIt>& v = bucket->second;
    v.erase(std::remove(v.begin(), v.end(), it), v.end());
    if (v.empty()) {
        index_.erase(bucket);
    }
}

void PrefixCache::evict_lru() {
    if (entries_.empty()) {
        return;
    }
    const EntryIt last = std::prev(entries_.end());
    if (on_evict) {
        // Blocks still pinned here.
        on_evict(last->key, last->blocks, last->scope);
    }
    for (kv::BlockId b : last->blocks) {
        cache_.release_block(b);
        unhold(b);
    }
    unindex(last);  // while `last` is still valid
    entries_.pop_back();
}

std::uint32_t PrefixCache::reclaimable() const {
    return reclaimable_at_least(UINT32_MAX);
}

std::uint32_t PrefixCache::reclaimable_at_least(std::uint32_t n) const {
    // A block is reclaimable when every one of its refs is an entry's.
    // held_ lists each block the entries hold once (i#1799).
    assert(holders_.size() == cache_.total_blocks());
    std::uint32_t found = 0;
    for (const kv::BlockId b : held_) {
        if (found >= n) {
            break;
        }
        if (cache_.block_refs(b) == holders_[b]) {
            ++found;
        }
    }
    return found;
}

std::uint32_t PrefixCache::reclaimable_by_map_for_test() const {
    std::unordered_map<kv::BlockId, std::uint32_t> holders;
    for (const Entry& e : entries_) {
        for (const kv::BlockId b : e.blocks) {
            ++holders[b];
        }
    }
    std::uint32_t n = 0;
    for (const auto& [b, h] : holders) {
        if (cache_.block_refs(b) == h) {
            ++n;
        }
    }
    return n;
}

std::uint32_t PrefixCache::evict_until_free(std::uint32_t need) {
    if (cache_.free_blocks() >= need) {
        return 0;
    }
    // i#1747: eviction frees only blocks no sequence holds; when even
    // emptying the cache cannot reach `need`, keep every entry.
    const std::uint32_t short_by = need - cache_.free_blocks();
    if (reclaimable_at_least(short_by) < short_by) {
        return 0;
    }
    std::uint32_t freed = 0;
    while (cache_.free_blocks() < need && !entries_.empty()) {
        const std::uint32_t before = cache_.free_blocks();
        evict_lru();
        freed += cache_.free_blocks() - before;
    }
    return freed;
}

}  // namespace locus::engine
