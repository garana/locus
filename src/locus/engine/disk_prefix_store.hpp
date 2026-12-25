#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

#include "locus/kv/kv_quant.hpp"
#include "locus/tok/tokenizer.hpp"

namespace locus::engine {

/**
 * Everything besides the tokens that decides whether cached KV can be
 * reused (i#416): KV computed by another model, backend, KV type, pool
 * geometry or RoPE / context override differs, so any field that
 * differs makes a stored prefix a miss.
 */
struct DiskKey {
    /** Hash of the GGUF header and tensor table (the caller's). */
    std::uint64_t model_hash = 0;
    /** Model file size in bytes. */
    std::uint64_t model_size = 0;
    /** The backend that computed the KV ("cpu", "vulkan", ...);
     *  at most 32 bytes. */
    std::string backend;
    kv::KvType kv_type = kv::KvType::kF32;
    std::uint32_t block_tokens = 0;
    std::uint32_t kv_dim = 0;
    std::uint32_t n_layers = 0;
    std::uint32_t layer_base = 0;
    /** A digest of any RoPE or context override that changes K
     *  (0 when none). */
    std::uint64_t overrides = 0;
    /** Attention ran on the device over a KV mirror (CUDA, i#466): its
     *  sums differ from the host's, so later layers' K/V do too. Only
     *  the engine's own cache knows (the mirror attaches when it fits),
     *  so the engine sets it (DiskPrefixStore::set_device_attention). */
    bool device_attention = false;
    /** The routed experts ran on the GPU, not the host (Vulkan,
     *  i#654): the two sum in other orders. The route depends on the
     *  free device memory once the KV pool exists, so the engine sets
     *  it (DiskPrefixStore::set_experts_on_gpu). */
    bool experts_on_gpu = false;
    /** Routed on the host, the picks ran on the CPU, not uploaded to
     *  the GPU (Vulkan, experts that do not fit, i#1174): other K/V
     *  bits again. The header stores the route as 0 (host, GPU picks:
     *  all a binary before i#1174 wrote), 1 (GPU) or 2 (host, CPU
     *  picks), so older files keep their meaning (i#1179). */
    bool experts_on_host_cpu = false;
    /** The prefill budget, when it differs from the model's own chunk
     *  (Engine::Config::prefill_budget, i#1189); 0 otherwise. It sets
     *  how a prompt is cut into chunks, which on the GPU backends
     *  changes the K/V bits. The header mixes it into `overrides`, so
     *  the layout stays and a default budget keeps its files. */
    std::uint32_t prefill_budget = 0;
    /** backend::cuda_gemm_changes when disk_key_for read the prefill
     *  GEMM choice into `overrides`; not stored. When it moves later,
     *  the run computes K/V with the other choice, so the engine stops
     *  using the store (i#1410). */
    std::uint64_t gemm_changes = 0;
};

/**
 * Creates `dir` (mode 0700) when it is missing, and checks that only
 * this user can change what is in it: its files hold clients' prompt
 * tokens, and a read trusts the KV in them.
 *
 * @param dir The cache directory.
 * @returns `dir` with every symlink resolved: the caller opens files
 *     through it, so repointing a symlink in `dir` later does not move
 *     the cache.
 * @throws std::runtime_error when `dir` is not a directory, another
 *     user owns it, or its group or others can write to it.
 */
std::filesystem::path ensure_private_dir(const std::filesystem::path& dir);

/**
 * Prefix-cache KV blocks on persistent storage (i#416), so a prompt
 * prefix seen before is read back instead of computed again, also
 * after a server restart.
 *
 * One file per cached prefix, named by a 64-bit digest of the key and
 * the prefix tokens. The file holds the full key, the tokens and one
 * checksum per block, and a read compares all of them: a digest
 * collision, a file from another key, a torn write or a flipped bit
 * reads as a miss (and the file is removed), never as wrong KV. Files
 * are written under a temporary name and renamed, and need no fsync,
 * since a torn file fails its checksum.
 *
 * The directory is capped in bytes; a write evicts the least recently
 * used files (by unlink) until it fits. Reads and writes refresh a
 * file's place; across restarts the order comes from file mtimes.
 * Files of other keys in the same directory share the cap.
 *
 * Thread-safe: the index is under one mutex, and the file I/O of
 * read() and write() runs outside it, so find() does not wait behind
 * a long read. One store per directory: a second store or process on
 * the same directory does not see the other's new files (the cap can
 * be exceeded, and a removed file is only a miss later).
 */
class DiskPrefixStore {
  public:
    static constexpr std::uint32_t kFormatVersion = 3;  // 3: keyed flag

    /**
     * Opens (creating it if needed) the cache directory `dir`, indexes
     * the files in it and removes temporary files a crash left behind.
     *
     * @param block_bytes Bytes of one KV block (all layers of
     *     block_tokens positions).
     * @param cap_bytes Disk budget for all files in `dir`.
     * @throws std::invalid_argument on a zero block_tokens or
     *     block_bytes, or a backend name over 32 bytes.
     * @throws std::filesystem::filesystem_error when `dir` cannot be
     *     created or listed.
     */
    DiskPrefixStore(std::filesystem::path dir, DiskKey key,
                    std::size_t block_bytes, std::uint64_t cap_bytes);

    /**
     * @returns the blocks of the longest prefix of `prompt` with a
     *     file on disk (0 if none). The file is only checked by read().
     *     Every call takes the request's `scope` (i#1748; 0 shared):
     *     a file of one scope is invisible to another.
     */
    virtual std::uint32_t find(std::span<const tok::TokenId> prompt,
                               std::uint64_t scope = 0) const;

    /**
     * Reads the stored blocks of `prompt`'s first `n_blocks` blocks,
     * block i into dst[i] (block_bytes each). On a mismatch (key,
     * tokens, size or a checksum) the file is removed; on an I/O error
     * it is kept.
     *
     * @returns true when every block was read and verified; on false
     *     the contents of dst are unspecified.
     */
    virtual bool read(std::span<const tok::TokenId> prompt,
                      std::uint32_t n_blocks,
                      std::span<std::uint8_t* const> dst,
                      std::uint64_t scope = 0);

    /**
     * Stores `prompt`'s first `n_blocks` blocks, block i read from
     * src[i] (block_bytes each), evicting least recently used files to
     * stay under the cap. A prefix already stored is only refreshed.
     *
     * @returns false when the file alone exceeds the cap or on an I/O
     *     error (nothing is left behind).
     */
    virtual bool write(std::span<const tok::TokenId> prompt,
                       std::uint32_t n_blocks,
                       std::span<const std::uint8_t* const> src,
                       std::uint64_t scope = 0);

    /** @returns the file that holds `prompt`'s first `n_blocks`
     *  blocks (whether or not it exists); empty when the prompt is
     *  shorter than that or n_blocks is 0. */
    std::filesystem::path path_for(std::span<const tok::TokenId> prompt,
                                   std::uint32_t n_blocks,
                                   std::uint64_t scope = 0) const;

    /** @returns bytes of the indexed files in the directory. */
    std::uint64_t used_bytes() const;
    /**
     * @returns the hash naming this store's key (i#1180): the
     *     checksum of the key's header, which seeds every file name.
     *     It moves when anything in the key does (the model, the
     *     backend and its compute digest, the route, the MAC key), so
     *     the server prints it at boot and clean_disk_prefix keeps the
     *     files whose header hashes to one of the hashes given.
     */
    std::uint64_t key_hash() const;

    const DiskKey& key() const { return key_; }

    /** Sets DiskKey::device_attention. The engine calls it once, at
     *  construction, before any read or write. */
    void set_device_attention(bool on);
    /** Sets DiskKey::experts_on_gpu, as set_device_attention does. */
    void set_experts_on_gpu(bool on);
    /** Sets DiskKey::experts_on_host_cpu, as set_device_attention
     *  does. */
    void set_experts_on_host_cpu(bool on);
    /** Sets DiskKey::prefill_budget (0: the model's chunk), as
     *  set_device_attention does. */
    void set_prefill_budget(std::uint32_t budget);
    /**
     * Ends every file with an HMAC-SHA-256 of its bytes under `key`
     * (i#830), so a file that someone without the key planted or
     * changed reads as a miss; the checksums alone catch damage, not
     * tampering. Files written without the key, or with another, are
     * named apart (the header carries a one-way hash of the key), so
     * they are never read and stores with other keys do not remove
     * each other's files. Call it once, before any read or write.
     *
     * @param key The shared key (--prefix-cache-key-file); empty: none.
     */
    void set_mac_key(std::string key);
    std::size_t block_bytes() const { return block_bytes_; }
    std::uint64_t cap_bytes() const { return cap_bytes_; }

    /** Virtual so a test can wrap the I/O (a slow or failing read). */
    virtual ~DiskPrefixStore() = default;

  protected:
    /**
     * For a store that keeps its bytes elsewhere (HelperPrefixStore,
     * i#655): the key, digests and file format of this class, no
     * directory. The derived class overrides find, read and write.
     */
    DiskPrefixStore(DiskKey key, std::size_t block_bytes,
                    std::uint64_t cap_bytes, std::nullptr_t no_dir);

    /** @returns the digest naming `prompt`'s first `n_blocks` blocks. */
    std::uint64_t digest_of(std::span<const tok::TokenId> prompt,
                            std::uint32_t n_blocks,
                            std::uint64_t scope = 0) const;
    /** @returns the digest of every block count 1..prompt blocks
     *  (index 0 unused). A nonzero `scope` (i#1748) salts the seed, so
     *  its files are named apart; scope 0 keeps the plain names. */
    std::vector<std::uint64_t> digests(std::span<const tok::TokenId> prompt,
                                       std::uint64_t scope = 0) const;
    /** The serialized header for `n_blocks` blocks of `prompt`,
     *  without its trailing checksum. A nonzero `scope` follows the
     *  tokens, so a file of one scope never reads as another's; scope
     *  0 writes nothing there, so existing files stay valid. */
    std::vector<std::uint8_t> header(std::span<const tok::TokenId> prompt,
                                     std::uint32_t n_blocks,
                                     std::uint64_t scope = 0) const;
    /** @returns the bytes of a file whose header has `header_bytes`. */
    std::uint64_t file_bytes(std::size_t header_bytes,
                             std::uint32_t n_blocks) const;
    /**
     * @returns the start of a file for `prompt`'s first `n_blocks`
     *     blocks (the header, the block checksums of src[i] and the
     *     header checksum); the blocks follow it in the file.
     */
    std::vector<std::uint8_t> meta(std::span<const tok::TokenId> prompt,
                                   std::uint32_t n_blocks,
                                   std::span<const std::uint8_t* const> src,
                                   std::uint64_t scope = 0) const;
    /**
     * Checks `blob` (one file's bytes) against this key, `prompt`'s
     * first `n_blocks` blocks and every checksum, as read() checks a
     * file, and copies block i into dst[i].
     *
     * @returns true when it matches; on false dst is unspecified.
     */
    bool decode(std::span<const std::uint8_t> blob,
                std::span<const tok::TokenId> prompt, std::uint32_t n_blocks,
                std::span<std::uint8_t* const> dst,
                std::uint64_t scope = 0) const;
    /** @returns whether files end with a tag (set_mac_key). */
    bool keyed() const { return !mac_key_.empty(); }
    /** Bytes of the tag at a keyed file's end. */
    static constexpr std::size_t kTagBytes = 32;
    /** Writes the tag of blob[0, bytes - kTagBytes) into its last
     *  kTagBytes; a no-op when not keyed. */
    void seal(std::uint8_t* blob, std::size_t bytes) const;

  private:
    struct File {
        std::uint64_t bytes = 0;
        /** Larger is more recent. */
        std::uint64_t tick = 0;
        /** Set once when indexed, so a read that finds a mismatch
         *  removes only the file it read, not a newer one under the
         *  same name. */
        std::uint64_t gen = 0;
    };

    std::filesystem::path path_of(std::uint64_t digest) const;
    /** Drops a file from the index when its gen is `gen` (0: any).
     *  @returns its path, for the caller to unlink after releasing the
     *  lock, or an empty path when nothing was dropped. */
    std::filesystem::path forget(std::uint64_t digest, std::uint64_t gen);
    /** @returns true when `digest` is indexed and its file exists;
     *  forgets an indexed file that no longer exists. */
    bool stored(std::uint64_t digest);
    /** Marks a file most recently used in the index (the caller sets
     *  its mtime after releasing the lock). */
    void touch(std::uint64_t digest);

    std::filesystem::path dir_;
    DiskKey key_;
    std::size_t block_bytes_;
    std::uint64_t cap_bytes_;
    /** Digest seed: a hash of the serialized key, so the same tokens
     *  under another key name another file. */
    std::uint64_t key_seed_ = 0;
    /** set_mac_key's key; empty: files carry no tag. */
    std::string mac_key_;
    /** A one-way 64-bit name of mac_key_ (0: none), in the header, so
     *  stores with other keys name their files apart. */
    std::uint64_t key_id_ = 0;

    mutable std::mutex mu_;
    std::unordered_map<std::uint64_t, File> files_;
    std::uint64_t used_ = 0;
    std::uint64_t clock_ = 0;
    /** Names the temporary files of writes in flight. */
    std::uint64_t tmp_seq_ = 0;
};

/**
 * @returns the key hash (DiskPrefixStore::key_hash) of the store file
 *     at `path`, from its header; nullopt when the file cannot be read
 *     as one of this format version, or `path` is a symlink.
 */
std::optional<std::uint64_t> disk_prefix_file_key(
    const std::filesystem::path& path);

/** What clean_disk_prefix did. */
struct PrefixCleanResult {
    /** Files of another key: removed (or, dry run, to remove). */
    std::uint64_t removed = 0;
    std::uint64_t removed_bytes = 0;
    /** Files of a key in the keep set. */
    std::uint64_t kept = 0;
    /** Store-named files whose header did not parse: left alone. */
    std::uint64_t skipped = 0;
};

/**
 * Removes from the disk prefix directory `dir` every store file
 * ("<16 hex digits>.lkv") whose key hash is not in `keep` (i#1180):
 * files of other models, backends or builds that no server will read
 * again. Never follows a symlink: `dir` opens with O_NOFOLLOW, and
 * every later step (the listing, fstatat, openat with O_NOFOLLOW,
 * unlinkat) goes through that descriptor, so a `dir` swapped during
 * the walk cannot redirect it; a symlink entry is left alone. `dir`
 * must pass the store's own startup check: the user's, and not group-
 * or world-writable. A file whose header does not parse, other entries
 * and .tmp files are left alone.
 *
 * @param keep The key hashes to keep (each server's boot line), at
 *     least one.
 * @param dry_run Count, but remove nothing.
 * @param removed_paths When set, receives each file removed.
 * @throws std::invalid_argument when `keep` is empty;
 *     std::runtime_error when `dir` is a symlink, not a directory,
 *     owned by another user, or writable by group or others.
 */
PrefixCleanResult clean_disk_prefix(
    const std::filesystem::path& dir, std::span<const std::uint64_t> keep,
    bool dry_run, std::vector<std::filesystem::path>* removed_paths =
                      nullptr);

}  // namespace locus::engine
