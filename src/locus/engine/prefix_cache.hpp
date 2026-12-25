#pragma once

#include <cstdint>
#include <functional>
#include <list>
#include <optional>
#include <span>
#include <unordered_map>
#include <vector>

#include "locus/kv/paged_cache.hpp"
#include "locus/tok/tokenizer.hpp"

namespace locus::engine {

/**
 * Exact prompt-prefix KV cache. Registers the block-aligned prefix
 * of finished prompts (pinning their full KV blocks by ref-count)
 * so a later request sharing that prefix can adopt the blocks and
 * skip re-prefilling them. Reuse is byte-exact: a token prefix at
 * positions 0..k always produces the same KV, so the shared blocks
 * match what recomputation would write.
 *
 * Keyed on the exact prefix tokens (block granularity); a small LRU
 * bounds it, and evict_until_free() drops entries under pool
 * pressure. Single-threaded, owned by the engine.
 *
 * Lookup is digest-indexed (issue 65). Every key is block-aligned, so
 * a prompt can only match at a block boundary: the cache indexes
 * entries by a 64-bit digest of their key and match() walks the
 * prompt's block boundaries from longest to shortest, probing the
 * index once per boundary. That makes a lookup O(prompt) instead of
 * O(entries x prompt).
 *
 * The digest is ONLY an index. It narrows the candidate set; the
 * authoritative key is still the token sequence, which match() and
 * insert() compare in full before accepting a candidate. A digest
 * collision therefore costs one extra comparison and can never return
 * a wrong hit, so reuse stays token-exact.
 */
class PrefixCache {
  public:
    PrefixCache(kv::PagedKvCache& cache, std::uint32_t slots);

    /** @returns the blocks of the longest cached prefix of `prompt`
     * (empty if none), i.e. the blocks to adopt. Only entries of the
     * same `scope` match (i#1748: a client must not see from its
     * cached tokens what another client sent; 0 is the shared scope).
     */
    std::vector<kv::BlockId> match(std::span<const tok::TokenId> prompt,
                                   std::uint64_t scope = 0) const;

    /** Registers `prompt`'s full block-aligned prefix under `scope`,
     * mapping it to the leading blocks of `seq_blocks` and pinning
     * them. No-op if the prefix is already cached in that scope (just
     * refreshes LRU).
     * @returns prompt tokens newly written to the cache (0 if the
     *     prefix was already cached, or nothing was cacheable). */
    std::uint32_t insert(std::span<const tok::TokenId> prompt,
                         const std::vector<kv::BlockId>& seq_blocks,
                         std::uint64_t scope = 0);

    /** Evicts LRU entries until the pool has `need` free blocks or
     * the cache is empty. Evicts nothing when even emptying the cache
     * could not reach `need` (free + reclaimable() < need), so a
     * request that cannot fit does not throw the cache away
     * (i#1747). @returns blocks freed. */
    std::uint32_t evict_until_free(std::uint32_t need);

    /**
     * The blocks that evicting every entry would free: those whose
     * references all come from cache entries. A block held by anything
     * else (a sequence, or any other ref) stays out. A block held by
     * several entries (nested prefixes share their leading blocks)
     * counts once. One pass over the distinct blocks the entries hold
     * (i#1799: a count per block kept by insert and eviction, no map).
     */
    std::uint32_t reclaimable() const;

    /**
     * reclaimable() that stops once it has found `n` blocks, for
     * evict_until_free's "can eviction reach the need" test.
     * @returns min(n, reclaimable()).
     */
    std::uint32_t reclaimable_at_least(std::uint32_t n) const;

    /** The same count the old way, a map over every entry's blocks
     *  (tests compare the two). */
    std::uint32_t reclaimable_by_map_for_test() const;

    /** @returns The entries holding block `b` (tests). */
    std::uint32_t holders_for_test(kv::BlockId b) const {
        return holders_.at(b);
    }

    /** Calls `fn(key, blocks, scope)` for every entry, least recently
     *  used first. */
    template <typename F>
    void for_each_oldest_first(F&& fn) const {
        for (auto it = entries_.rbegin(); it != entries_.rend(); ++it) {
            fn(std::span<const tok::TokenId>(it->key), it->blocks,
               it->scope);
        }
    }

    /** When set, called with an entry's key, blocks and scope as it is
     *  evicted, before its blocks are released (the disk tier's
     *  write-back, i#416). */
    std::function<void(std::span<const tok::TokenId>,
                       const std::vector<kv::BlockId>&, std::uint64_t)>
        on_evict;

  private:
    struct Entry {
        std::vector<tok::TokenId> key;    // block-aligned prefix
        std::vector<kv::BlockId> blocks;  // one per block_tokens
        std::uint64_t digest = 0;         // index key (see class note)
        std::uint64_t scope = 0;          // who may match it (i#1748)
    };
    using EntryIt = std::list<Entry>::iterator;

    void evict_lru();
    /** One more entry holds `b` (beside its retain_block). */
    void hold(kv::BlockId b);
    /** One entry less holds `b` (beside its release_block). */
    void unhold(kv::BlockId b);
    /** Removes `it` from its digest bucket, dropping the bucket when
     * it empties. Called with `it` still valid. */
    void unindex(EntryIt it);
    /** @returns the entry whose key is exactly `prompt`'s first
     * `blocks * block_tokens_` tokens, or nullopt. `digest` must be
     * that prefix's digest; candidates sharing it are verified
     * token-by-token before being accepted. */
    std::optional<EntryIt> find_exact(std::span<const tok::TokenId> prompt,
                                      std::size_t blocks,
                                      std::uint64_t digest,
                                      std::uint64_t scope) const;

    kv::PagedKvCache& cache_;
    std::uint32_t block_tokens_;
    std::uint32_t slots_;
    // front = most recently used. Iterators are stable across splice
    // and across other entries' erasure, which is what lets the index
    // hold them.
    std::list<Entry> entries_;
    // digest -> the entries carrying it. A vector because a collision
    // is possible (and harmless: see the class note).
    std::unordered_map<std::uint64_t, std::vector<EntryIt>> index_;
    /** Entries holding each block (i#1799), one count per pool block:
     *  +1 beside each retain_block, -1 beside each release_block. */
    std::vector<std::uint32_t> holders_;
    /** The distinct blocks with holders_ > 0, in no order; pos_[b] is
     *  b's index in held_ while it is there. reclaimable() walks it. */
    std::vector<kv::BlockId> held_;
    std::vector<std::uint32_t> pos_;
};

}  // namespace locus::engine
