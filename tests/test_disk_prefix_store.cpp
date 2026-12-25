#include <sys/stat.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <span>
#include <string>
#include <thread>
#include <vector>

#include "catch_amalgamated.hpp"
#include "locus/engine/disk_prefix_store.hpp"
#include "locus/engine/disk_prefix_worker.hpp"

using locus::engine::DiskKey;
using locus::engine::DiskPrefixStore;
using locus::engine::DiskPrefixWorker;
using locus::tok::TokenId;
namespace fs = std::filesystem;

namespace {

constexpr std::size_t kBlockBytes = 256;

fs::path temp_dir(const std::string& name) {
    const fs::path d = fs::temp_directory_path() /
                       (name + "-" + std::to_string(::getpid()));
    fs::remove_all(d);
    return d;
}

/** Removes the directory when the test ends, pass or fail. */
struct DirGuard {
    fs::path dir;
    ~DirGuard() {
        std::error_code ec;
        fs::remove_all(dir, ec);
    }
};

DiskKey key() {
    DiskKey k;
    k.model_hash = 0x1234;
    k.model_size = 1000;
    k.backend = "cpu";
    k.block_tokens = 4;
    k.kv_dim = 8;
    k.n_layers = 2;
    return k;
}

/** `n` blocks of kBlockBytes, each byte a function of (seed, block,
 *  offset). */
std::vector<std::vector<std::uint8_t>> blocks(std::uint32_t n,
                                              std::uint8_t seed) {
    std::vector<std::vector<std::uint8_t>> b(
        n, std::vector<std::uint8_t>(kBlockBytes));
    for (std::uint32_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < kBlockBytes; ++j) {
            b[i][j] = static_cast<std::uint8_t>(seed + 31 * i + j);
        }
    }
    return b;
}

std::vector<const std::uint8_t*> srcs(
    const std::vector<std::vector<std::uint8_t>>& b) {
    std::vector<const std::uint8_t*> p;
    for (const auto& x : b) {
        p.push_back(x.data());
    }
    return p;
}

std::vector<std::uint8_t*> dsts(std::vector<std::vector<std::uint8_t>>& b) {
    std::vector<std::uint8_t*> p;
    for (auto& x : b) {
        p.push_back(x.data());
    }
    return p;
}

/** Flips one byte of `path` at `off`. */
void flip(const fs::path& path, std::streamoff off) {
    std::fstream f(path, std::ios::in | std::ios::out | std::ios::binary);
    f.seekg(off);
    char c = 0;
    f.read(&c, 1);
    c = static_cast<char>(c ^ 0x40);
    f.seekp(off);
    f.write(&c, 1);
}

const std::vector<TokenId> kPrompt{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13};

}  // namespace

TEST_CASE("DiskPrefixStore reads back what it wrote and after a reopen",
          "[disk_prefix]") {
    DirGuard g{temp_dir("locus-dps-roundtrip")};
    const auto in = blocks(3, 7);
    {
        DiskPrefixStore s(g.dir, key(), kBlockBytes, 1 << 20);
        REQUIRE(s.find(kPrompt) == 0);
        REQUIRE(s.write(kPrompt, 3, srcs(in)));
        REQUIRE(s.find(kPrompt) == 3);
        REQUIRE(s.used_bytes() == fs::file_size(s.path_for(kPrompt, 3)));
        auto out = blocks(3, 0);
        REQUIRE(s.read(kPrompt, 3, dsts(out)));
        REQUIRE(out == in);
    }
    // A new store on the same directory: a server restart.
    DiskPrefixStore s(g.dir, key(), kBlockBytes, 1 << 20);
    REQUIRE(s.used_bytes() == fs::file_size(s.path_for(kPrompt, 3)));
    std::vector<TokenId> longer = kPrompt;
    longer.push_back(99);
    REQUIRE(s.find(longer) == 3);
    auto out = blocks(3, 0);
    REQUIRE(s.read(longer, 3, dsts(out)));
    REQUIRE(out == in);

    SECTION("a prompt that differs in the cached blocks misses") {
        std::vector<TokenId> other = kPrompt;
        other[5] = 42;
        REQUIRE(s.find(other) == 0);
        REQUIRE_FALSE(s.read(other, 3, dsts(out)));
    }
    SECTION("a shorter prefix of the stored one is not stored") {
        REQUIRE(s.find(std::vector<TokenId>(kPrompt.begin(),
                                            kPrompt.begin() + 8)) == 0);
    }
    SECTION("writing the same prefix again keeps one file") {
        const auto before = s.used_bytes();
        REQUIRE(s.write(kPrompt, 3, srcs(in)));
        REQUIRE(s.used_bytes() == before);
    }
}

// i#1748: a file written under a scope is found and read only under that
// scope, also after a restart; scope 0 keeps the unscoped name and
// layout (so files written before scopes stay valid). A scope-7 file
// renamed to scope 8's name still misses: the scope is in the header,
// not only in the name.
TEST_CASE("DiskPrefixStore: a file belongs to one scope",
          "[disk_prefix]") {
    DirGuard g{temp_dir("locus-dps-scope")};
    const auto in = blocks(3, 9);
    {
        DiskPrefixStore s(g.dir, key(), kBlockBytes, 1 << 20);
        CHECK(s.path_for(kPrompt, 3, 0) == s.path_for(kPrompt, 3));
        CHECK(s.path_for(kPrompt, 3, 7) != s.path_for(kPrompt, 3));
        REQUIRE(s.write(kPrompt, 3, srcs(in), 7));
        CHECK(s.find(kPrompt, 7) == 3);
        CHECK(s.find(kPrompt, 8) == 0);
        CHECK(s.find(kPrompt) == 0);
    }
    DiskPrefixStore s(g.dir, key(), kBlockBytes, 1 << 20);  // a restart
    CHECK(s.find(kPrompt, 7) == 3);
    CHECK(s.find(kPrompt, 8) == 0);
    auto out = blocks(3, 0);
    REQUIRE(s.read(kPrompt, 3, dsts(out), 7));
    CHECK(out == in);
    CHECK_FALSE(s.read(kPrompt, 3, dsts(out), 8));
    // The scope-7 file under scope 8's name: the header check refuses it.
    fs::copy_file(s.path_for(kPrompt, 3, 7), s.path_for(kPrompt, 3, 8));
    DiskPrefixStore s2(g.dir, key(), kBlockBytes, 1 << 20);
    REQUIRE(s2.find(kPrompt, 8) == 3);  // the name is there
    CHECK_FALSE(s2.read(kPrompt, 3, dsts(out), 8));
}

TEST_CASE("DiskPrefixStore: every key field is part of the match",
          "[disk_prefix]") {
    DirGuard g{temp_dir("locus-dps-key")};
    const auto in = blocks(2, 3);
    const DiskKey base = key();
    {
        DiskPrefixStore s(g.dir, base, kBlockBytes, 1 << 20);
        REQUIRE(s.write(kPrompt, 2, srcs(in)));
    }
    std::vector<DiskKey> others(10, base);
    others[0].model_hash ^= 1;
    others[1].model_size += 1;  // the model file changed, same name
    others[2].backend = "vulkan";
    others[3].kv_type = locus::kv::KvType::kQ8;
    others[4].kv_dim = 16;
    others[5].n_layers = 3;
    others[6].layer_base = 1;
    others[7].overrides = 5;
    others[8].block_tokens = 2;
    others[9].prefill_budget = 16;  // i#1189: folded into overrides
    for (std::size_t i = 0; i < others.size(); ++i) {
        CAPTURE(i);
        DiskPrefixStore s(g.dir, others[i], kBlockBytes, 1 << 20);
        REQUIRE(s.find(kPrompt) == 0);
    }
    // block_bytes is in the key too.
    DiskPrefixStore wide(g.dir, base, 2 * kBlockBytes, 1 << 20);
    REQUIRE(wide.find(kPrompt) == 0);
}

// i#1180: the backend field carries a digest of the sources that
// computed the KV, so another build's entries (and those of a binary
// from before the digest, the plain name) miss, and the same build's hit.
TEST_CASE("DiskPrefixStore: another build's kernels are a miss",
          "[disk_prefix]") {
    DirGuard g{temp_dir("locus-dps-digest")};
    const auto in = blocks(2, 3);
    DiskKey old = key();
    old.backend = "metal";  // before i#1180
    DiskKey now = key();
    now.backend = "metal:532d9ddc";
    DiskKey other = now;
    other.backend = "metal:8cc17d54";
    {
        DiskPrefixStore s(g.dir, old, kBlockBytes, 1 << 20);
        REQUIRE(s.write(kPrompt, 2, srcs(in)));
    }
    {
        DiskPrefixStore s(g.dir, now, kBlockBytes, 1 << 20);
        REQUIRE(s.find(kPrompt) == 0);
        REQUIRE(s.write(kPrompt, 2, srcs(in)));
    }
    DiskPrefixStore same(g.dir, now, kBlockBytes, 1 << 20);
    REQUIRE(same.find(kPrompt) == 2);
    DiskPrefixStore later(g.dir, other, kBlockBytes, 1 << 20);
    REQUIRE(later.find(kPrompt) == 0);
}

TEST_CASE("DiskPrefixStore: device attention is part of the match",
          "[disk_prefix]") {
    DirGuard g{temp_dir("locus-dps-devattn")};
    const auto in = blocks(2, 6);
    DiskPrefixStore s(g.dir, key(), kBlockBytes, 1 << 20);
    const fs::path host = s.path_for(kPrompt, 2);
    s.set_device_attention(true);
    REQUIRE(s.key().device_attention);
    REQUIRE(s.path_for(kPrompt, 2) != host);
    REQUIRE(s.write(kPrompt, 2, srcs(in)));
    REQUIRE(s.find(kPrompt) == 2);
    s.set_device_attention(false);
    REQUIRE(s.find(kPrompt) == 0);  // the other path's file
}

TEST_CASE("DiskPrefixStore: the expert route is part of the match",
          "[disk_prefix]") {
    DirGuard g{temp_dir("locus-dps-experts")};
    const auto in = blocks(2, 6);
    DiskPrefixStore s(g.dir, key(), kBlockBytes, 1 << 20);
    const fs::path host = s.path_for(kPrompt, 2);
    s.set_experts_on_gpu(true);
    REQUIRE(s.key().experts_on_gpu);
    REQUIRE(s.path_for(kPrompt, 2) != host);
    REQUIRE(s.write(kPrompt, 2, srcs(in)));
    REQUIRE(s.find(kPrompt) == 2);
    s.set_experts_on_gpu(false);
    REQUIRE(s.find(kPrompt) == 0);  // the other route's file
}

// i#1179: routed on the host, CPU picks (i#1174) and GPU picks give other
// K/V bits, so they never share a file; a GPU-picks store keeps the
// header value (0) every binary before i#1174 wrote, so its files hit.
TEST_CASE("DiskPrefixStore: host-routed CPU picks are part of the match",
          "[disk_prefix]") {
    DirGuard g{temp_dir("locus-dps-cpu-picks")};
    const auto in = blocks(2, 6);
    DiskPrefixStore s(g.dir, key(), kBlockBytes, 1 << 20);
    const fs::path gpu_picks = s.path_for(kPrompt, 2);
    REQUIRE(s.write(kPrompt, 2, srcs(in)));  // as an older binary would
    s.set_experts_on_host_cpu(true);
    REQUIRE(s.key().experts_on_host_cpu);
    const fs::path cpu_picks = s.path_for(kPrompt, 2);
    REQUIRE(cpu_picks != gpu_picks);
    REQUIRE(s.find(kPrompt) == 0);  // the GPU picks' file is not read
    REQUIRE(s.write(kPrompt, 2, srcs(in)));
    REQUIRE(s.find(kPrompt) == 2);
    // The GPU route is a third key.
    s.set_experts_on_host_cpu(false);
    s.set_experts_on_gpu(true);
    REQUIRE(s.path_for(kPrompt, 2) != cpu_picks);
    REQUIRE(s.path_for(kPrompt, 2) != gpu_picks);
    // Back to GPU picks: the same name and file as before.
    s.set_experts_on_gpu(false);
    REQUIRE(s.path_for(kPrompt, 2) == gpu_picks);
    REQUIRE(s.find(kPrompt) == 2);
}

TEST_CASE("DiskPrefixStore: a file under another file's name is a miss",
          "[disk_prefix]") {
    // A digest collision, or a file of another key under this key's
    // name: the header is compared in full, so the read misses and
    // removes the file.
    DirGuard g{temp_dir("locus-dps-collide")};
    const auto in = blocks(2, 9);
    std::vector<TokenId> other = kPrompt;
    other[0] = 77;
    fs::path stored;
    fs::path wanted;
    {
        DiskPrefixStore s(g.dir, key(), kBlockBytes, 1 << 20);
        REQUIRE(s.write(other, 2, srcs(in)));
        stored = s.path_for(other, 2);
        wanted = s.path_for(kPrompt, 2);
    }
    SECTION("other tokens") {
        fs::rename(stored, wanted);
    }
    SECTION("another key") {
        DiskKey k = key();
        k.backend = "vulkan";
        DiskPrefixStore v(g.dir, k, kBlockBytes, 1 << 20);
        fs::remove(stored);
        REQUIRE(v.write(kPrompt, 2, srcs(in)));
        fs::rename(v.path_for(kPrompt, 2), wanted);
    }
    DiskPrefixStore s(g.dir, key(), kBlockBytes, 1 << 20);
    REQUIRE(s.find(kPrompt) == 2);
    auto out = blocks(2, 0);
    REQUIRE_FALSE(s.read(kPrompt, 2, dsts(out)));
    REQUIRE_FALSE(fs::exists(wanted));
    REQUIRE(s.find(kPrompt) == 0);
    REQUIRE(s.used_bytes() == 0);
}

TEST_CASE("DiskPrefixStore: a torn or corrupted file is a miss",
          "[disk_prefix]") {
    DirGuard g{temp_dir("locus-dps-torn")};
    const auto in = blocks(3, 5);
    DiskPrefixStore s(g.dir, key(), kBlockBytes, 1 << 20);
    REQUIRE(s.write(kPrompt, 3, srcs(in)));
    const fs::path p = s.path_for(kPrompt, 3);
    const auto size = static_cast<std::streamoff>(fs::file_size(p));

    SECTION("truncated") {
        fs::resize_file(p, static_cast<std::uintmax_t>(size - 1));
    }
    SECTION("a bit flipped in the last block") {
        flip(p, size - 1);
    }
    SECTION("a bit flipped in the first block") {
        flip(p, size - 3 * static_cast<std::streamoff>(kBlockBytes));
    }
    SECTION("a bit flipped in the header") {
        flip(p, 9);
    }
    SECTION("a bit flipped in a stored block checksum") {
        // header, 3 block checksums, the header checksum, the blocks
        flip(p, size - 3 * static_cast<std::streamoff>(kBlockBytes) - 8 -
                    3 * 8);
    }
    SECTION("longer than its header says") {
        fs::resize_file(p, static_cast<std::uintmax_t>(size + 1));
    }
    SECTION("removed behind the store's back") {
        fs::remove(p);
    }
    auto out = blocks(3, 0);
    REQUIRE_FALSE(s.read(kPrompt, 3, dsts(out)));
    REQUIRE_FALSE(fs::exists(p));
    REQUIRE(s.find(kPrompt) == 0);
    REQUIRE(s.used_bytes() == 0);
}

TEST_CASE("DiskPrefixStore evicts the least recently used file to fit "
          "its cap",
          "[disk_prefix]") {
    DirGuard g{temp_dir("locus-dps-cap")};
    const auto in = blocks(2, 1);
    std::vector<TokenId> a = kPrompt;
    std::vector<TokenId> b = kPrompt;
    std::vector<TokenId> c = kPrompt;
    b[0] = 50;
    c[0] = 60;
    std::uint64_t one;
    {
        DiskPrefixStore probe(g.dir, key(), kBlockBytes, 1 << 20);
        REQUIRE(probe.write(a, 2, srcs(in)));
        one = probe.used_bytes();
        fs::remove(probe.path_for(a, 2));
    }
    // Room for two files.
    DiskPrefixStore s(g.dir, key(), kBlockBytes, 2 * one + one / 2);
    REQUIRE(s.used_bytes() == 0);
    REQUIRE(s.write(a, 2, srcs(in)));
    REQUIRE(s.write(b, 2, srcs(in)));
    auto out = blocks(2, 0);
    REQUIRE(s.read(a, 2, dsts(out)));  // a is now newer than b
    REQUIRE(s.write(c, 2, srcs(in)));
    REQUIRE(s.find(a) == 2);
    REQUIRE(s.find(b) == 0);
    REQUIRE_FALSE(fs::exists(s.path_for(b, 2)));
    REQUIRE(s.find(c) == 2);
    REQUIRE(s.used_bytes() == 2 * one);

    SECTION("writing a stored prefix again refreshes it") {
        REQUIRE(s.write(a, 2, srcs(in)));  // a is now newer than c
        std::vector<TokenId> d = kPrompt;
        d[0] = 70;
        REQUIRE(s.write(d, 2, srcs(in)));
        REQUIRE(s.find(a) == 2);
        REQUIRE(s.find(c) == 0);
        REQUIRE(s.find(d) == 2);
    }
    SECTION("the order survives a reopen through file mtimes") {
        const auto now = fs::file_time_type::clock::now();
        fs::last_write_time(s.path_for(a, 2), now - std::chrono::hours(2));
        fs::last_write_time(s.path_for(c, 2), now - std::chrono::hours(1));
        DiskPrefixStore r(g.dir, key(), kBlockBytes, 2 * one + one / 2);
        REQUIRE(r.used_bytes() == 2 * one);
        REQUIRE(r.write(b, 2, srcs(in)));
        REQUIRE(r.find(a) == 0);  // the oldest mtime went first
        REQUIRE(r.find(c) == 2);
        REQUIRE(r.find(b) == 2);
    }
    SECTION("a file larger than the cap is not written") {
        const auto big = blocks(8, 2);
        std::vector<TokenId> longp(32, 3);
        REQUIRE_FALSE(s.write(longp, 8, srcs(big)));
        REQUIRE(s.find(longp) == 0);
        REQUIRE(s.used_bytes() == 2 * one);  // nothing evicted for it
    }
}

TEST_CASE("DiskPrefixStore keeps its files and new directory owner only",
          "[disk_prefix]") {
    DirGuard g{temp_dir("locus-dps-mode")};
    const auto in = blocks(1, 1);
    DiskPrefixStore s(g.dir / "cache", key(), kBlockBytes, 1 << 20);
    REQUIRE(s.write(kPrompt, 1, srcs(in)));
    struct stat st {};
    REQUIRE(::stat(s.path_for(kPrompt, 1).c_str(), &st) == 0);
    REQUIRE((st.st_mode & 077) == 0);
    REQUIRE(::stat((g.dir / "cache").c_str(), &st) == 0);
    REQUIRE((st.st_mode & 077) == 0);
}

// i#625 F11: whoever can write the directory could plant KV for a known
// prefix, or a symlink that redirects a write.
TEST_CASE("DiskPrefixStore refuses a directory others can write",
          "[disk_prefix]") {
    DirGuard g{temp_dir("locus-dps-shared")};
    fs::create_directories(g.dir);
    fs::permissions(g.dir, fs::perms::owner_all | fs::perms::group_all,
                    fs::perm_options::replace);
    REQUIRE_THROWS_AS(DiskPrefixStore(g.dir, key(), kBlockBytes, 1 << 20),
                      std::runtime_error);
    fs::permissions(g.dir, fs::perms::owner_all | fs::perms::others_write,
                    fs::perm_options::replace);
    REQUIRE_THROWS_AS(DiskPrefixStore(g.dir, key(), kBlockBytes, 1 << 20),
                      std::runtime_error);
    // Read and search for group and others are fine.
    fs::permissions(g.dir,
                    fs::perms::owner_all | fs::perms::group_read |
                        fs::perms::group_exec | fs::perms::others_read |
                        fs::perms::others_exec,
                    fs::perm_options::replace);
    DiskPrefixStore s(g.dir, key(), kBlockBytes, 1 << 20);
    // A regular file is not a directory.
    std::ofstream(g.dir / "f") << "x";
    REQUIRE_THROWS(DiskPrefixStore(g.dir / "f", key(), kBlockBytes, 1 << 20));
}

TEST_CASE("DiskPrefixStore never follows a symlink in its directory",
          "[disk_prefix]") {
    DirGuard g{temp_dir("locus-dps-link")};
    const fs::path victim = temp_dir("locus-dps-victim");
    DirGuard gv{victim};
    fs::create_directories(victim);
    const fs::path target = victim / "target";
    std::ofstream(target) << "keep me";
    const auto in = blocks(1, 3);
    {
        DiskPrefixStore s(g.dir, key(), kBlockBytes, 1 << 20);
        // The first write of a fresh store uses temp name ".1.tmp": a
        // symlink there fails the write and leaves the target alone.
        const fs::path path = s.path_for(kPrompt, 1);
        fs::create_symlink(target, path.string() + ".1.tmp");
        REQUIRE_FALSE(s.write(kPrompt, 1, srcs(in)));
        REQUIRE_FALSE(fs::exists(path));
    }
    {
        std::ifstream f(target);
        std::string text;
        std::getline(f, text);
        REQUIRE(text == "keep me");
    }
    // A good file copied out, then linked back at a cache name: a
    // reopen does not index it, so it is never read.
    fs::path copy;
    {
        DiskPrefixStore s(g.dir, key(), kBlockBytes, 1 << 20);
        REQUIRE(s.write(kPrompt, 1, srcs(in)));
        const fs::path path = s.path_for(kPrompt, 1);
        copy = victim / "good.lkv";
        fs::rename(path, copy);
        fs::create_symlink(copy, path);
    }
    DiskPrefixStore s(g.dir, key(), kBlockBytes, 1 << 20);
    REQUIRE(s.find(kPrompt) == 0);
    REQUIRE(s.used_bytes() == 0);
}

// i#830: with a key, each file ends with an HMAC of its bytes, so a file
// written without the key (or with another) is a miss, however well its
// checksums match.
TEST_CASE("DiskPrefixStore with a key reads only files signed with it",
          "[disk_prefix]") {
    DirGuard g{temp_dir("locus-dps-mac")};
    const auto in = blocks(2, 9);
    const std::string k1(32, 'a');
    const std::string k2(32, 'b');
    fs::path keyed_path;
    {
        DiskPrefixStore s(g.dir, key(), kBlockBytes, 1 << 20);
        s.set_mac_key(k1);
        REQUIRE(s.write(kPrompt, 2, srcs(in)));
        keyed_path = s.path_for(kPrompt, 2);
        auto out = blocks(2, 0);
        REQUIRE(s.read(kPrompt, 2, dsts(out)));
        REQUIRE(out == in);
        // The tag adds 32 bytes to the unkeyed file.
        DirGuard gp{temp_dir("locus-dps-mac-plain")};
        DiskPrefixStore plain(gp.dir, key(), kBlockBytes, 1 << 20);
        REQUIRE(plain.write(kPrompt, 2, srcs(in)));
        REQUIRE(fs::file_size(keyed_path) ==
                fs::file_size(plain.path_for(kPrompt, 2)) + 32);
    }
    {
        // Another key names its files apart: no hit, and the first
        // key's file is left alone (two keyed stores do not evict each
        // other's files as mismatches).
        DiskPrefixStore s(g.dir, key(), kBlockBytes, 1 << 20);
        s.set_mac_key(k2);
        REQUIRE(s.find(kPrompt) == 0);
        REQUIRE(s.path_for(kPrompt, 2) != keyed_path);
        REQUIRE(fs::exists(keyed_path));
    }
    {
        // A file at the keyed name with a forged tag (another key's
        // bytes copied there) is a miss, and removed.
        DiskPrefixStore other(g.dir, key(), kBlockBytes, 1 << 20);
        other.set_mac_key(k2);
        REQUIRE(other.write(kPrompt, 2, srcs(in)));
        fs::copy_file(other.path_for(kPrompt, 2), keyed_path,
                      fs::copy_options::overwrite_existing);
        DiskPrefixStore s(g.dir, key(), kBlockBytes, 1 << 20);
        s.set_mac_key(k1);
        auto out = blocks(2, 0);
        REQUIRE_FALSE(s.read(kPrompt, 2, dsts(out)));
        REQUIRE_FALSE(fs::exists(keyed_path));
    }
    {
        // An unkeyed store names keyed files apart: none is a hit.
        DiskPrefixStore a(g.dir, key(), kBlockBytes, 1 << 20);
        a.set_mac_key(k1);
        REQUIRE(a.write(kPrompt, 2, srcs(in)));
        DiskPrefixStore b(g.dir, key(), kBlockBytes, 1 << 20);
        REQUIRE(b.find(kPrompt) == 0);
    }
    {
        // One flipped byte of the tag is a miss.
        DiskPrefixStore s(g.dir, key(), kBlockBytes, 1 << 20);
        s.set_mac_key(k1);
        const fs::path p = s.path_for(kPrompt, 2);
        REQUIRE(fs::exists(p));
        flip(p, static_cast<std::streamoff>(fs::file_size(p) - 1));
        auto out = blocks(2, 0);
        REQUIRE_FALSE(s.read(kPrompt, 2, dsts(out)));
    }
}

TEST_CASE("DiskPrefixStore resolves a symlinked directory once",
          "[disk_prefix]") {
    // DIR given as a symlink: the store uses the real directory, so
    // repointing the link after startup does not move its files.
    DirGuard g{temp_dir("locus-dps-dirlink")};
    // 0700, as a deployment would make them: the runner's umask (0002
    // on Ubuntu) could leave them group-writable, which the store refuses.
    for (const char* d : {"real", "other"}) {
        fs::create_directories(g.dir / d);
        fs::permissions(g.dir / d, fs::perms::owner_all,
                        fs::perm_options::replace);
    }
    const fs::path link = g.dir / "link";
    fs::create_symlink(g.dir / "real", link);
    DiskPrefixStore s(link, key(), kBlockBytes, 1 << 20);
    fs::remove(link);
    fs::create_symlink(g.dir / "other", link);
    const auto in = blocks(1, 5);
    REQUIRE(s.write(kPrompt, 1, srcs(in)));
    const std::string name = s.path_for(kPrompt, 1).filename().string();
    REQUIRE(fs::exists(g.dir / "real" / name));
    REQUIRE_FALSE(fs::exists(g.dir / "other" / name));
}

TEST_CASE("DiskPrefixStore removes a crash's temporary files on open",
          "[disk_prefix]") {
    DirGuard g{temp_dir("locus-dps-tmp")};
    fs::create_directories(g.dir);
    fs::permissions(g.dir, fs::perms::owner_all,
                    fs::perm_options::replace);  // whatever the umask
    const fs::path tmp = g.dir / "0123456789abcdef.lkv.tmp";
    const fs::path other = g.dir / "notes.txt";
    std::ofstream(tmp) << "half a file";
    std::ofstream(other) << "not ours";
    DiskPrefixStore s(g.dir, key(), kBlockBytes, 1 << 20);
    REQUIRE_FALSE(fs::exists(tmp));
    REQUIRE(fs::exists(other));  // files it does not own are left alone
    REQUIRE(s.used_bytes() == 0);
}

TEST_CASE("DiskPrefixStore rejects bad arguments", "[disk_prefix]") {
    DirGuard g{temp_dir("locus-dps-args")};
    DiskKey k = key();
    k.backend = std::string(33, 'x');
    REQUIRE_THROWS_AS(DiskPrefixStore(g.dir, k, kBlockBytes, 1 << 20),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(DiskPrefixStore(g.dir, key(), 0, 1 << 20),
                      std::invalid_argument);
    k = key();
    k.block_tokens = 0;
    REQUIRE_THROWS_AS(DiskPrefixStore(g.dir, k, kBlockBytes, 1 << 20),
                      std::invalid_argument);

    DiskPrefixStore s(g.dir, key(), kBlockBytes, 1 << 20);
    const auto in = blocks(3, 1);
    auto out = blocks(3, 0);
    // More blocks than the prompt covers, fewer buffers, or none.
    REQUIRE_FALSE(s.write(kPrompt, 4, srcs(blocks(4, 1))));
    const auto src = srcs(in);
    REQUIRE_FALSE(s.write(kPrompt, 3, std::span(src).first(2)));
    REQUIRE_FALSE(s.write(kPrompt, 0, srcs(in)));
    REQUIRE_FALSE(s.read(kPrompt, 4, dsts(out)));
    REQUIRE(s.used_bytes() == 0);
    REQUIRE(s.path_for(kPrompt, 4).empty());
}

TEST_CASE("DiskPrefixStore stores a prefix again after its file was "
          "removed",
          "[disk_prefix]") {
    DirGuard g{temp_dir("locus-dps-again")};
    const auto in = blocks(2, 4);
    DiskPrefixStore s(g.dir, key(), kBlockBytes, 1 << 20);
    REQUIRE(s.write(kPrompt, 2, srcs(in)));
    const auto one = s.used_bytes();
    fs::remove(s.path_for(kPrompt, 2));
    REQUIRE(s.write(kPrompt, 2, srcs(in)));
    REQUIRE(fs::exists(s.path_for(kPrompt, 2)));
    REQUIRE(s.used_bytes() == one);
    auto out = blocks(2, 0);
    REQUIRE(s.read(kPrompt, 2, dsts(out)));
    REQUIRE(out == in);
}

TEST_CASE("DiskPrefixStore: concurrent finds and reads and writes agree",
          "[disk_prefix]") {
    DirGuard g{temp_dir("locus-dps-threads")};
    DiskPrefixStore s(g.dir, key(), kBlockBytes, 1 << 20);
    constexpr int kThreads = 4;
    constexpr int kRounds = 50;
    std::atomic<int> bad{0};
    {
        std::vector<std::jthread> threads;
        for (int t = 0; t < kThreads; ++t) {
            threads.emplace_back([&, t] {
                // Each thread has its own prompt and also writes one
                // prompt they all share.
                std::vector<TokenId> own = kPrompt;
                own[0] = 100 + t;
                const auto mine = blocks(3, static_cast<std::uint8_t>(t));
                const auto shared = blocks(3, 200);
                auto out = blocks(3, 0);
                for (int r = 0; r < kRounds; ++r) {
                    if (!s.write(own, 3, srcs(mine)) ||
                        !s.write(kPrompt, 3, srcs(shared))) {
                        ++bad;
                    }
                    if (s.find(own) != 3 || !s.read(own, 3, dsts(out)) ||
                        out != mine) {
                        ++bad;
                    }
                    if (s.read(kPrompt, 3, dsts(out)) && out != shared) {
                        ++bad;
                    }
                }
            });
        }
    }
    REQUIRE(bad == 0);
    std::uint64_t on_disk = 0;
    std::size_t files = 0;
    for (const auto& e : fs::directory_iterator(g.dir)) {
        on_disk += e.file_size();
        ++files;
    }
    REQUIRE(files == kThreads + 1);  // no temporary file left behind
    REQUIRE(s.used_bytes() == on_disk);
}

namespace {

/** A store whose writes wait until `open`: the write the worker runs
 *  stays running, and the writes after it stay queued. */
struct GatedStore : DiskPrefixStore {
    using DiskPrefixStore::DiskPrefixStore;
    std::atomic<bool> open{false};
    std::atomic<int> writes{0};
    bool write(std::span<const TokenId> prompt, std::uint32_t n_blocks,
               std::span<const std::uint8_t* const> src,
               std::uint64_t scope = 0) override {
        ++writes;
        while (!open) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        return DiskPrefixStore::write(prompt, n_blocks, src, scope);
    }
};

std::vector<std::uint8_t> flat(
    const std::vector<std::vector<std::uint8_t>>& b) {
    std::vector<std::uint8_t> f;
    for (const auto& x : b) {
        f.insert(f.end(), x.begin(), x.end());
    }
    return f;
}

}  // namespace

// i#675: a preempted sequence readmitted before the worker wrote its
// blocks. The worker runs reads before writes, so a read of a queued
// write's blocks would miss on disk; the queue serves it instead, and
// a running write finishes before the read runs.
TEST_CASE("DiskPrefixWorker reads blocks of a write not yet on disk",
          "[disk_prefix]") {
    const DirGuard g{temp_dir("locus-dpw-queued")};
    auto s = std::make_shared<GatedStore>(g.dir, key(), kBlockBytes,
                                          1u << 20);
    DiskPrefixWorker w(s, 1u << 20);
    // Opens the gate before ~DiskPrefixWorker joins, even on a failure.
    struct Opener {
        GatedStore& s;
        ~Opener() { s.open = true; }
    } opener{*s};
    const std::vector<TokenId> ta(kPrompt.begin(), kPrompt.begin() + 8);
    const std::vector<TokenId> tb{21, 22, 23, 24, 25, 26,
                                  27, 28, 29, 30, 31, 32};
    const auto a = blocks(2, 7), b = blocks(3, 11);
    REQUIRE(w.write(ta, 2, flat(a)));
    while (s->writes == 0) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    REQUIRE(w.write(tb, 3, flat(b)));  // queued behind the running one

    REQUIRE(s->find(tb) == 0);
    REQUIRE(w.queued_blocks(tb) == 3);
    std::vector<TokenId> longer = tb;
    longer.push_back(99);
    REQUIRE(w.queued_blocks(longer) == 3);
    REQUIRE(w.queued_blocks(ta) == 2);  // the running write
    const std::vector<TokenId> shorter(tb.begin(), tb.end() - 1);
    REQUIRE(w.queued_blocks(shorter) == 0);

    // The queued write serves the read at once, its first 2 blocks.
    auto got = blocks(2, 0);
    w.read(1, std::vector<TokenId>(tb.begin(), tb.begin() + 8), 2,
           dsts(got));
    auto done = w.take_done();
    REQUIRE(done.size() == 1);
    REQUIRE(done[0].id == 1);
    REQUIRE(done[0].ok);
    REQUIRE(got[0] == b[0]);
    REQUIRE(got[1] == b[1]);

    // The running write's blocks: read from disk once it finishes.
    auto got_a = blocks(2, 0);
    w.read(2, ta, 2, dsts(got_a));
    REQUIRE_FALSE(w.has_done());
    s->open = true;
    w.drain();
    done = w.take_done();
    REQUIRE(done.size() == 1);
    REQUIRE(done[0].id == 2);
    REQUIRE(done[0].ok);
    REQUIRE(got_a == a);
    REQUIRE(s->find(tb) == 3);  // the served write still reached disk
    REQUIRE(w.queued_blocks(tb) == 0);
}

// i#1180: a file's header gives back its store's key hash, and
// clean_disk_prefix removes the files of every key not kept (several
// servers can share a directory), never through a symlink, leaving
// files it cannot read and other names alone.
TEST_CASE("clean_disk_prefix keeps the files of the keys given",
          "[disk_prefix]") {
    DirGuard g{temp_dir("locus-dps-clean")};
    const fs::path victim = temp_dir("locus-dps-clean-victim");
    DirGuard gv{victim};
    fs::create_directories(victim);
    const auto in = blocks(2, 5);
    DiskKey a = key();
    a.backend = "metal:11111111";
    DiskKey b = key();
    b.backend = "vulkan:11111111";
    DiskKey old = key();
    old.backend = "metal:22222222";  // another build
    std::uint64_t ka = 0, kb = 0, kold = 0;
    fs::path pa, pb, pold, pold2;
    {
        DiskPrefixStore s(g.dir, a, kBlockBytes, 1 << 20);
        REQUIRE(s.write(kPrompt, 2, srcs(in)));
        ka = s.key_hash();
        pa = s.path_for(kPrompt, 2);
    }
    {
        DiskPrefixStore s(g.dir, b, kBlockBytes, 1 << 20);
        REQUIRE(s.write(kPrompt, 2, srcs(in)));
        kb = s.key_hash();
        pb = s.path_for(kPrompt, 2);
    }
    {
        DiskPrefixStore s(g.dir, old, kBlockBytes, 1 << 20);
        REQUIRE(s.write(kPrompt, 2, srcs(in)));
        REQUIRE(s.write(kPrompt, 1, srcs(in)));
        kold = s.key_hash();
        pold = s.path_for(kPrompt, 2);
        pold2 = s.path_for(kPrompt, 1);
    }
    REQUIRE(ka != kb);
    REQUIRE(ka != kold);
    // The header names its key, whatever the prompt's length.
    CHECK(locus::engine::disk_prefix_file_key(pa) == ka);
    CHECK(locus::engine::disk_prefix_file_key(pb) == kb);
    CHECK(locus::engine::disk_prefix_file_key(pold) == kold);
    CHECK(locus::engine::disk_prefix_file_key(pold2) == kold);
    // A MAC key moves the hash too.
    {
        DiskPrefixStore s(g.dir, a, kBlockBytes, 1 << 20);
        s.set_mac_key("a shared secret");
        CHECK(s.key_hash() != ka);
    }

    // A store-named file that is not a store file, a short one, another
    // name, and a store-named symlink to a file of the old key outside.
    const fs::path junk = g.dir / "00000000000000aa.lkv";
    std::ofstream(junk) << "not a cache file";
    const fs::path other = g.dir / "notes.txt";
    std::ofstream(other) << "keep";
    const fs::path outside = victim / "old.lkv";
    fs::copy_file(pold, outside);
    const fs::path link = g.dir / "00000000000000bb.lkv";
    fs::create_symlink(outside, link);
    CHECK_FALSE(locus::engine::disk_prefix_file_key(junk));
    CHECK_FALSE(locus::engine::disk_prefix_file_key(link));

    const std::uint64_t keep[] = {ka, kb};
    SECTION("a dry run removes nothing") {
        std::vector<fs::path> gone;
        const auto r =
            locus::engine::clean_disk_prefix(g.dir, keep, true, &gone);
        CHECK(r.removed == 2);
        CHECK(r.kept == 2);
        CHECK(r.skipped == 1);
        CHECK(gone.size() == 2);
        CHECK(fs::exists(pold));
        CHECK(fs::exists(pold2));
    }
    SECTION("the old build's files go, the rest stay") {
        const auto r = locus::engine::clean_disk_prefix(g.dir, keep, false);
        CHECK(r.removed == 2);
        CHECK(r.removed_bytes > 0);
        CHECK(r.kept == 2);
        CHECK(r.skipped == 1);
        CHECK_FALSE(fs::exists(pold));
        CHECK_FALSE(fs::exists(pold2));
        CHECK(fs::exists(pa));
        CHECK(fs::exists(pb));
        CHECK(fs::exists(junk));
        CHECK(fs::exists(other));
        CHECK(fs::is_symlink(link));
        CHECK(fs::exists(outside));  // never reached through the link
        // The kept store still reads its file.
        DiskPrefixStore s(g.dir, a, kBlockBytes, 1 << 20);
        REQUIRE(s.find(kPrompt) == 2);
    }
    SECTION("keeping one key removes the other's files") {
        const std::uint64_t only[] = {ka};
        const auto r = locus::engine::clean_disk_prefix(g.dir, only, false);
        CHECK(r.removed == 3);
        CHECK_FALSE(fs::exists(pb));
        CHECK(fs::exists(pa));
    }
    SECTION("no key to keep, or a symlinked directory, is refused") {
        CHECK_THROWS_AS(locus::engine::clean_disk_prefix(
                            g.dir, std::span<const std::uint64_t>{}, false),
                        std::invalid_argument);
        const fs::path dlink = victim / "dirlink";
        fs::create_symlink(g.dir, dlink);
        CHECK_THROWS_AS(
            locus::engine::clean_disk_prefix(dlink, keep, false),
            std::runtime_error);
        CHECK(fs::exists(pold));
    }
    SECTION("a directory group or others can write is refused") {
        fs::permissions(g.dir, fs::perms::group_write, fs::perm_options::add);
        CHECK_THROWS_AS(locus::engine::clean_disk_prefix(g.dir, keep, false),
                        std::runtime_error);
        fs::permissions(g.dir, fs::perms::group_write,
                        fs::perm_options::remove);
        CHECK(fs::exists(pold));
    }
}
