#include "locus/backend/repack.hpp"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <memory>
#include <mutex>
#include <vector>

namespace locus::backend {

namespace {

constexpr std::size_t kBlkQ8 = 34;  // f16 scale + 32 int8
constexpr std::size_t kBlkQ4 = 18;  // f16 scale + 16 bytes of nibbles
constexpr std::size_t kBlkQ5 = 22;  // f16 scale, 32 high bits, nibbles
constexpr std::size_t kBlkQ4K = 144;  // d, dmin, 12 B of scales, 128 B
constexpr std::size_t kBlkQ6K = 210;  // ql 128, qh 64, scales 16, d

/** One registered matrix: its mapped rows and their packed copy. */
struct Entry {
    const std::byte* src;
    std::size_t src_bytes;
    std::size_t row_bytes;
    std::size_t quad_bytes;  // packed bytes per quad of rows
    gguf::TensorType type;
    const std::byte* packed;
};

/** An immutable list of the registered matrices, sorted by src. */
using Snapshot = std::vector<Entry>;

/**
 * The registry: find_packed runs on every matvec call of every thread,
 * so it takes no lock (a shared_mutex there cost the M2 Pro 9% of its
 * neon decode, i#1243): it loads `current` and searches it. A register
 * or unregister of a set (a model's load, its use_backend or its
 * teardown) builds one new snapshot under `writer` and swaps it in;
 * the old ones stay alive to the end, so a search never reads freed
 * memory: 48 bytes an entry, about 5.4 KB a snapshot for Llama 3.2 1B's
 * 113 matrices, one snapshot each load and teardown. Never destroyed,
 * so no exit-order race.
 */
struct Registry {
    std::atomic<const Snapshot*> current{nullptr};
    std::mutex writer;
    std::vector<std::unique_ptr<Snapshot>> all;

    /** Swaps in edit(copy of the current list); callers hold writer. */
    template <typename Edit>
    void publish(Edit&& edit) {
        const Snapshot* cur = current.load(std::memory_order_relaxed);
        auto next = std::make_unique<Snapshot>(cur ? *cur : Snapshot{});
        edit(*next);
        current.store(next->empty() ? nullptr : next.get(),
                      std::memory_order_release);
        all.push_back(std::move(next));
    }
};

Registry& registry() {
    static Registry* r = new Registry;
    return *r;
}

/** The four rows r0 .. r0 + 3 (a row past the last repeats the last). */
void quad_rows(const Mat& w, std::uint32_t r0, std::size_t row_bytes,
               const std::byte* rows[4]) {
    for (std::uint32_t j = 0; j < 4; ++j) {
        const std::uint32_t r = std::min(r0 + j, w.rows - 1);
        rows[j] = w.data + std::size_t{r} * row_bytes;
    }
}

}  // namespace

bool packs_block32(const Mat& w) {
    if (w.data == nullptr || w.rows == 0 || w.cols == 0) {
        return false;
    }
    if (w.type == gguf::TensorType::kQ4_K ||
        w.type == gguf::TensorType::kQ6_K) {
        return w.cols % 256 == 0;
    }
    return (w.type == gguf::TensorType::kQ8_0 ||
            w.type == gguf::TensorType::kQ4_0 ||
            w.type == gguf::TensorType::kIQ4_NL ||
            w.type == gguf::TensorType::kQ5_0) &&
           w.cols % 32 == 0;
}

namespace {

/** Packed bytes per quad of w's rows. */
std::size_t quad_bytes_of(const Mat& w) {
    if (w.type == gguf::TensorType::kQ4_K) {
        return std::size_t{w.cols} / 256 * kPackedQ4KBlock;
    }
    if (w.type == gguf::TensorType::kQ6_K) {
        return std::size_t{w.cols} / 256 * kPackedQ6KBlock;
    }
    return 4 * mat_row_bytes(w);  // block-32 types: the source's size
}

}  // namespace

std::size_t packed_size(const Mat& w) {
    return std::size_t{(w.rows + 3) / 4} * quad_bytes_of(w);
}

void pack_q8_0_quad(const Mat& w, std::uint32_t r0, std::byte* out) {
    const std::size_t nb = w.cols / 32;
    const std::byte* rows[4];
    quad_rows(w, r0, nb * kBlkQ8, rows);
    for (std::size_t b = 0; b < nb; ++b) {
        std::byte* o = out + b * kPackedQ8_0Block;
        for (std::size_t j = 0; j < 4; ++j) {
            std::memcpy(o + 2 * j, rows[j] + b * kBlkQ8, 2);
        }
        for (std::size_t k = 0; k < 8; ++k) {
            for (std::size_t j = 0; j < 4; ++j) {
                std::memcpy(o + 8 + 16 * k + 4 * j,
                            rows[j] + b * kBlkQ8 + 2 + 4 * k, 4);
            }
        }
    }
}

namespace {

/** pack_q4_0_quad's layout for 18-byte nibble blocks, each byte xor x. */
void pack_nibble_quad(const Mat& w, std::uint32_t r0, std::byte* out,
                      std::byte x) {
    const std::size_t nb = w.cols / 32;
    const std::byte* rows[4];
    quad_rows(w, r0, nb * kBlkQ4, rows);
    for (std::size_t b = 0; b < nb; ++b) {
        std::byte* o = out + b * kPackedQ4_0Block;
        for (std::size_t j = 0; j < 4; ++j) {
            std::memcpy(o + 2 * j, rows[j] + b * kBlkQ4, 2);
        }
        for (std::size_t k = 0; k < 4; ++k) {
            for (std::size_t j = 0; j < 4; ++j) {
                for (std::size_t i = 0; i < 4; ++i) {
                    o[8 + 16 * k + 4 * j + i] =
                        rows[j][b * kBlkQ4 + 2 + 4 * k + i] ^ x;
                }
            }
        }
    }
}

}  // namespace

void pack_q4_0_quad(const Mat& w, std::uint32_t r0, std::byte* out) {
    pack_nibble_quad(w, r0, out, std::byte{0x88});
}

void pack_iq4_nl_quad(const Mat& w, std::uint32_t r0, std::byte* out) {
    pack_nibble_quad(w, r0, out, std::byte{0});
}

void pack_q5_0_quad(const Mat& w, std::uint32_t r0, std::byte* out) {
    const std::size_t nb = w.cols / 32;
    const std::byte* rows[4];
    quad_rows(w, r0, nb * kBlkQ5, rows);
    for (std::size_t b = 0; b < nb; ++b) {
        std::byte* o = out + b * kPackedQ5_0Block;
        for (std::size_t j = 0; j < 4; ++j) {
            // d, 32 high bits (bit e: weight e), 16 nibble bytes (byte
            // i: weights i and 16 + i).
            const std::byte* blk = rows[j] + b * kBlkQ5;
            std::memcpy(o + 2 * j, blk, 2);
            std::uint32_t qh;
            std::memcpy(&qh, blk + 2, 4);
            for (std::size_t k = 0; k < 4; ++k) {
                std::memcpy(o + 8 + 16 * k + 4 * j, blk + 6 + 4 * k, 4);
            }
            for (std::size_t i = 0; i < 4; ++i) {
                unsigned h = 0;
                for (std::size_t k = 0; k < 4; ++k) {
                    h |= ((qh >> (4 * k + i)) & 1u) << k;
                    h |= ((qh >> (16 + 4 * k + i)) & 1u) << (4 + k);
                }
                o[72 + 4 * j + i] = static_cast<std::byte>(h);
            }
        }
    }
}

void pack_q4_k_quad(const Mat& w, std::uint32_t r0, std::byte* out) {
    const std::size_t nb = w.cols / 256;
    const std::byte* rows[4];
    quad_rows(w, r0, nb * kBlkQ4K, rows);
    for (std::size_t b = 0; b < nb; ++b) {
        std::byte* o = out + b * kPackedQ4KBlock;
        for (std::size_t j = 0; j < 4; ++j) {
            const std::byte* blk = rows[j] + b * kBlkQ4K;
            std::uint16_t h[2];
            std::memcpy(h, blk, 4);
            const float d = f16_to_f32(h[0]), dmin = f16_to_f32(h[1]);
            std::memcpy(o + 4 * j, &d, 4);
            std::memcpy(o + 16 + 4 * j, &dmin, 4);
            // The 12 bytes of 6-bit scales and mins, as the kernels
            // decode them (ggml's get_scale_min_k4).
            constexpr std::uint32_t kmask1 = 0x3f3f3f3f,
                                    kmask2 = 0x0f0f0f0f,
                                    kmask3 = 0x03030303;
            std::uint32_t utmp[4];
            std::memcpy(utmp, blk + 4, 12);
            utmp[3] = ((utmp[2] >> 4) & kmask2) |
                      (((utmp[1] >> 6) & kmask3) << 4);
            const std::uint32_t uaux = utmp[1] & kmask1;
            utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
            utmp[2] = uaux;
            utmp[0] &= kmask1;
            std::uint8_t sm[16];  // 8 scales, then 8 mins
            std::memcpy(sm, utmp, 16);
            for (std::size_t s = 0; s < 8; ++s) {
                o[32 + 4 * s + j] = std::byte{sm[s]};
                o[64 + 4 * s + j] = std::byte{sm[8 + s]};
            }
            for (std::size_t v = 0; v < 32; ++v) {
                std::memcpy(o + 96 + 16 * v + 4 * j, blk + 16 + 4 * v, 4);
            }
        }
    }
}

void pack_q6_k_quad(const Mat& w, std::uint32_t r0, std::byte* out) {
    const std::size_t nb = w.cols / 256;
    const std::byte* rows[4];
    quad_rows(w, r0, nb * kBlkQ6K, rows);
    for (std::size_t b = 0; b < nb; ++b) {
        std::byte* o = out + b * kPackedQ6KBlock;
        for (std::size_t j = 0; j < 4; ++j) {
            const std::byte* blk = rows[j] + b * kBlkQ6K;
            std::uint16_t h;
            std::memcpy(&h, blk + 208, 2);
            const float d = f16_to_f32(h);
            std::memcpy(o + 4 * j, &d, 4);
            for (std::size_t g = 0; g < 16; ++g) {
                o[16 + 4 * g + j] = blk[192 + g];
            }
            for (std::size_t v = 0; v < 32; ++v) {
                std::memcpy(o + 80 + 16 * v + 4 * j, blk + 4 * v, 4);
            }
            for (std::size_t u = 0; u < 16; ++u) {
                std::memcpy(o + 592 + 16 * u + 4 * j, blk + 128 + 4 * u, 4);
            }
        }
    }
}

PackedBlock32::PackedBlock32(const Mat& w)
    : type_(w.type),
      src_(w.data),
      src_bytes_(std::size_t{w.rows} * mat_row_bytes(w)),
      row_bytes_(mat_row_bytes(w)),
      quad_bytes_(quad_bytes_of(w)) {
    const std::uint32_t quads = (w.rows + 3) / 4;
    bytes_.resize(packed_size(w));
    for (std::uint32_t q = 0; q < quads; ++q) {
        std::byte* out = bytes_.data() + std::size_t{q} * quad_bytes_;
        if (w.type == gguf::TensorType::kQ8_0) {
            pack_q8_0_quad(w, 4 * q, out);
        } else if (w.type == gguf::TensorType::kQ4_0) {
            pack_q4_0_quad(w, 4 * q, out);
        } else if (w.type == gguf::TensorType::kIQ4_NL) {
            pack_iq4_nl_quad(w, 4 * q, out);
        } else if (w.type == gguf::TensorType::kQ5_0) {
            pack_q5_0_quad(w, 4 * q, out);
        } else if (w.type == gguf::TensorType::kQ4_K) {
            pack_q4_k_quad(w, 4 * q, out);
        } else {
            pack_q6_k_quad(w, 4 * q, out);
        }
    }
}

PackedBlock32::~PackedBlock32() {
    if (registered_) {
        PackedBlock32* self = this;
        unregister_packed({&self, 1});
    }
}

void register_packed(std::span<PackedBlock32* const> set) {
    Registry& r = registry();
    std::lock_guard lk(r.writer);
    r.publish([&](Snapshot& s) {
        for (PackedBlock32* p : set) {
            if (p->registered_) {
                continue;
            }
            p->registered_ = true;
            s.push_back({p->src_, p->src_bytes_, p->row_bytes_,
                         p->quad_bytes_, p->type_, p->bytes_.data()});
        }
        std::sort(s.begin(), s.end(), [](const Entry& a, const Entry& b) {
            return a.src < b.src;
        });
    });
}

void unregister_packed(std::span<PackedBlock32* const> set) {
    Registry& r = registry();
    std::lock_guard lk(r.writer);
    r.publish([&](Snapshot& s) {
        for (PackedBlock32* p : set) {
            if (!p->registered_) {
                continue;
            }
            p->registered_ = false;
            std::erase_if(s, [&](const Entry& e) {
                return e.packed == p->bytes_.data();
            });
        }
    });
}

const std::byte* find_packed(const Mat& w) {
    if (!packs_block32(w)) {
        return nullptr;
    }
    const Snapshot* s =
        registry().current.load(std::memory_order_acquire);
    if (s == nullptr) {
        return nullptr;  // no copy registered: one load, no search
    }
    // The last entry starting at or before w.data.
    auto it = std::upper_bound(
        s->begin(), s->end(), w.data,
        [](const std::byte* p, const Entry& e) { return p < e.src; });
    if (it == s->begin()) {
        return nullptr;
    }
    const Entry& e = *--it;
    const auto off = static_cast<std::size_t>(w.data - e.src);
    const std::size_t row_bytes = mat_row_bytes(w);
    if (w.type != e.type || row_bytes != e.row_bytes ||
        off % (4 * row_bytes) != 0 ||
        off + std::size_t{w.rows} * row_bytes > e.src_bytes) {
        return nullptr;
    }
    // Quad q of the source starts at q * 4 * row_bytes, of the copy at
    // q * quad_bytes (the same for the block-32 types).
    return e.packed + off / (4 * row_bytes) * e.quad_bytes;
}

}  // namespace locus::backend
