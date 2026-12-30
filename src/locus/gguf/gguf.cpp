#include "locus/gguf/gguf.hpp"

#include <cstdio>
#include <cstring>
#include <memory>
#include <unordered_set>

namespace locus::gguf {

namespace {

constexpr std::uint32_t kMagic = 0x46554747;  // "GGUF" little-endian
constexpr int kMaxArrayDepth = 8;
// Every metadata-array element is materialized as a Value (about 100
// bytes resident) whatever its wire size, so a 1-byte uint8 or bool
// element costs about 100x its file bytes. ParseLimits caps each array
// and, since many capped arrays still added up (i#1700), all arrays of
// the file together: the default 4M elements is about 400 MB.

/** Per-tensor-type block geometry; {0, 0} marks unsupported ids. */
struct TypeTraits {
    std::uint32_t block_elems;
    std::uint32_t block_bytes;
};

TypeTraits traits(TensorType t) {
    switch (t) {
        case TensorType::kF32: return {1, 4};
        case TensorType::kF16: return {1, 2};
        case TensorType::kBF16: return {1, 2};
        case TensorType::kQ4_0: return {32, 18};
        case TensorType::kQ4_1: return {32, 20};
        case TensorType::kQ5_0: return {32, 22};
        case TensorType::kQ5_1: return {32, 24};
        case TensorType::kQ8_0: return {32, 34};
        case TensorType::kIQ4_NL: return {32, 18};
        case TensorType::kQ8_1: return {32, 36};
        case TensorType::kQ2_K: return {256, 84};
        case TensorType::kQ3_K: return {256, 110};
        case TensorType::kQ4_K: return {256, 144};
        case TensorType::kQ5_K: return {256, 176};
        case TensorType::kQ6_K: return {256, 210};
        case TensorType::kQ8_K: return {256, 292};
        // IQ family: sizes for loading/validation; dequant
        // kernels are separate work.
        case TensorType::kIQ2_XXS: return {256, 66};
        case TensorType::kIQ2_XS: return {256, 74};
        case TensorType::kIQ2_S: return {256, 82};
        case TensorType::kIQ3_S: return {256, 110};
        case TensorType::kIQ3_XXS: return {256, 98};
        case TensorType::kIQ1_S: return {256, 50};
        case TensorType::kIQ4_XS: return {256, 136};
        case TensorType::kIQ1_M: return {256, 56};
        // Ternary (BitNet b1.58); dequant kernels in cpu_ops.
        case TensorType::kTQ1_0: return {256, 54};
        case TensorType::kTQ2_0: return {256, 66};
        case TensorType::kMXFP4: return {32, 17};
    }
    return {0, 0};
}

std::uint64_t checked_mul(std::uint64_t a, std::uint64_t b) {
    std::uint64_t r = 0;
    if (__builtin_mul_overflow(a, b, &r)) {
        throw Error("integer overflow in size computation");
    }
    return r;
}

std::uint64_t checked_add(std::uint64_t a, std::uint64_t b) {
    std::uint64_t r = 0;
    if (__builtin_add_overflow(a, b, &r)) {
        throw Error("integer overflow in offset computation");
    }
    return r;
}

/**
 * Bounds-checked sequential reader over the file image. Every read
 * validates the requested length against the bytes remaining, so
 * truncated or hostile inputs surface as Error, never as OOB reads.
 */
class Reader {
  public:
    explicit Reader(std::span<const std::byte> buf) : buf_(buf) {}

    std::size_t offset() const { return off_; }
    std::size_t remaining() const { return buf_.size() - off_; }

    template <typename T>
    T scalar() {
        static_assert(std::is_trivially_copyable_v<T>);
        need(sizeof(T));
        T v;
        std::memcpy(&v, buf_.data() + off_, sizeof(T));
        off_ += sizeof(T);
        return v;
    }

    std::string str() {
        std::uint64_t len = scalar<std::uint64_t>();
        if (len > remaining()) {
            throw Error("string length exceeds file size");
        }
        std::string s(reinterpret_cast<const char*>(buf_.data() + off_),
                      static_cast<std::size_t>(len));
        off_ += static_cast<std::size_t>(len);
        return s;
    }

  private:
    void need(std::size_t n) {
        if (n > remaining()) {
            throw Error("unexpected end of file");
        }
    }

    std::span<const std::byte> buf_;
    std::size_t off_ = 0;
};

/** Parses one metadata value; `total` counts the file's array elements
 *  so far, against lim.total_array_elems. */
Value parse_value(Reader& r, ValueType type, int depth,
                  const ParseLimits& lim, std::uint64_t& total) {
    Value v;
    v.type = type;
    switch (type) {
        case ValueType::kUint8: v.u = r.scalar<std::uint8_t>(); break;
        case ValueType::kUint16: v.u = r.scalar<std::uint16_t>(); break;
        case ValueType::kUint32: v.u = r.scalar<std::uint32_t>(); break;
        case ValueType::kUint64: v.u = r.scalar<std::uint64_t>(); break;
        case ValueType::kInt8: v.i = r.scalar<std::int8_t>(); break;
        case ValueType::kInt16: v.i = r.scalar<std::int16_t>(); break;
        case ValueType::kInt32: v.i = r.scalar<std::int32_t>(); break;
        case ValueType::kInt64: v.i = r.scalar<std::int64_t>(); break;
        case ValueType::kFloat32: v.f = r.scalar<float>(); break;
        case ValueType::kFloat64: v.f = r.scalar<double>(); break;
        case ValueType::kBool: v.b = r.scalar<std::uint8_t>() != 0; break;
        case ValueType::kString: v.s = r.str(); break;
        case ValueType::kArray: {
            if (depth >= kMaxArrayDepth) {
                throw Error("array nesting too deep");
            }
            v.elem = static_cast<ValueType>(r.scalar<std::uint32_t>());
            const std::uint64_t count = r.scalar<std::uint64_t>();
            // Reject an implausible count without allocating: each
            // element is >=1 byte on the wire (so count can't exceed
            // the bytes left), and each becomes a heavyweight Value
            // (so a large primitive array would amplify file bytes
            // into GBs of RAM -- cap it, see ParseLimits).
            if (count > r.remaining() || count > lim.array_elems) {
                throw Error("array element count too large");
            }
            if (total > lim.total_array_elems ||
                count > lim.total_array_elems - total) {
                throw Error("metadata arrays hold too many elements in all");
            }
            total += count;
            for (std::uint64_t k = 0; k < count; ++k) {
                v.arr.push_back(
                    parse_value(r, v.elem, depth + 1, lim, total));
            }
            break;
        }
        default:
            throw Error("unknown metadata value type");
    }
    return v;
}

}  // namespace

GgufFile GgufFile::open(const std::string& path) {
    GgufFile g;
    g.file_ = sys::MappedFile(path);
    g.buf_ = g.file_.bytes();
    g.parse_buffer();
    if (g.get_uint("split.no").value_or(0) == 0 &&
        g.get_uint("split.count").value_or(1) > 1) {
        g.open_shards(path);
    }
    return g;
}

void GgufFile::open_shards(const std::string& path) {
    // Shards follow "<base>-NNNNN-of-MMMMM.gguf"; this file is
    // shard 1. Derive the siblings by substituting the index.
    const std::size_t count = static_cast<std::size_t>(
        get_uint("split.count").value_or(1));
    const std::string suffix = "-of-";
    const std::size_t of = path.rfind(suffix);
    const std::size_t num = path.rfind('-', of - 1);
    if (of == std::string::npos || num == std::string::npos ||
        of - num != 6) {
        throw Error(
            "split model file name lacks -NNNNN-of-MMMMM: " +
            path);
    }
    for (std::size_t i = 2; i <= count; ++i) {
        char idx[8];
        std::snprintf(idx, sizeof(idx), "%05zu", i);
        std::string sib = path;
        sib.replace(num + 1, 5, idx);
        // make_unique cannot reach the private constructor.
        std::unique_ptr<GgufFile> shard(new GgufFile());
        shard->file_ = sys::MappedFile(sib);
        shard->buf_ = shard->file_.bytes();
        shard->parse_buffer();
        shards_.push_back(std::move(shard));
    }
}

GgufFile GgufFile::parse(std::span<const std::byte> buf,
                         const ParseLimits& lim) {
    GgufFile g;
    g.buf_ = buf;
    g.parse_buffer(lim);
    // After the parse: a hostile image that throws registers nothing.
    g.claim_ = backend::PoolClaim(buf.data(), buf.size());
    return g;
}

void GgufFile::parse_buffer(const ParseLimits& lim) {
    Reader r(buf_);
    if (r.scalar<std::uint32_t>() != kMagic) {
        throw Error("not a GGUF file (bad magic)");
    }
    version_ = r.scalar<std::uint32_t>();
    if (version_ != 2 && version_ != 3) {
        throw Error("unsupported GGUF version");
    }
    std::uint64_t n_tensors = r.scalar<std::uint64_t>();
    std::uint64_t n_kv = r.scalar<std::uint64_t>();

    std::uint64_t array_elems = 0;
    for (std::uint64_t k = 0; k < n_kv; ++k) {
        std::string key = r.str();
        auto type = static_cast<ValueType>(r.scalar<std::uint32_t>());
        Value v = parse_value(r, type, 0, lim, array_elems);
        if (!metadata_.emplace(std::move(key), std::move(v)).second) {
            throw Error("duplicate metadata key");
        }
    }

    if (auto a = get_uint("general.alignment")) {
        if (*a == 0 || (*a & (*a - 1)) != 0 || *a > (1u << 20)) {
            throw Error("alignment is not a power of two");
        }
        alignment_ = static_cast<std::uint32_t>(*a);
    }

    std::unordered_set<std::string_view> names;
    for (std::uint64_t k = 0; k < n_tensors; ++k) {
        TensorInfo t;
        t.name = r.str();
        t.n_dims = r.scalar<std::uint32_t>();
        if (t.n_dims < 1 || t.n_dims > 4) {
            throw Error("tensor rank out of range");
        }
        std::uint64_t nelems = 1;
        for (std::uint32_t d = 0; d < t.n_dims; ++d) {
            t.ne[d] = r.scalar<std::uint64_t>();
            if (t.ne[d] == 0) {
                throw Error("tensor dimension is zero");
            }
            nelems = checked_mul(nelems, t.ne[d]);
        }
        t.type = static_cast<TensorType>(r.scalar<std::uint32_t>());
        t.offset = r.scalar<std::uint64_t>();

        auto tt = traits(t.type);
        if (tt.block_elems == 0) {
            throw Error("unsupported tensor data type");
        }
        if (t.ne[0] % tt.block_elems != 0) {
            throw Error("row size not a multiple of the block size");
        }
        t.nbytes = checked_mul(nelems / t.ne[0],
                               checked_mul(t.ne[0] / tt.block_elems,
                                           tt.block_bytes));
        if (t.offset % alignment_ != 0) {
            throw Error("tensor offset not aligned");
        }
        tensors_.push_back(std::move(t));
    }
    for (const TensorInfo& t : tensors_) {
        if (!names.insert(t.name).second) {
            throw Error("duplicate tensor name");
        }
    }

    std::uint64_t data_start =
        checked_add(r.offset(), alignment_ - 1) / alignment_ * alignment_;
    if (data_start > buf_.size()) {
        if (!tensors_.empty()) {
            throw Error("data section past end of file");
        }
        data_start = buf_.size();
    }
    data_ = buf_.subspan(static_cast<std::size_t>(data_start));

    for (const TensorInfo& t : tensors_) {
        if (checked_add(t.offset, t.nbytes) > data_.size()) {
            throw Error("tensor extends past end of file");
        }
    }
}

const Value* GgufFile::find(std::string_view key) const {
    auto it = metadata_.find(key);
    return it == metadata_.end() ? nullptr : &it->second;
}

std::optional<std::string_view> GgufFile::get_string(
    std::string_view key) const {
    const Value* v = find(key);
    if (v == nullptr || v->type != ValueType::kString) {
        return std::nullopt;
    }
    return std::string_view(v->s);
}

std::optional<std::uint64_t> GgufFile::get_uint(std::string_view key) const {
    const Value* v = find(key);
    if (v == nullptr) {
        return std::nullopt;
    }
    switch (v->type) {
        case ValueType::kUint8:
        case ValueType::kUint16:
        case ValueType::kUint32:
        case ValueType::kUint64:
            return v->u;
        case ValueType::kInt8:
        case ValueType::kInt16:
        case ValueType::kInt32:
        case ValueType::kInt64:
            if (v->i < 0) {
                return std::nullopt;
            }
            return static_cast<std::uint64_t>(v->i);
        default:
            return std::nullopt;
    }
}

std::uint32_t GgufFile::need_u32(std::string_view key, std::uint32_t lo,
                                 std::uint32_t hi) const {
    const auto v = get_uint(key);
    if (!v) {
        throw Error("missing metadata: " + std::string(key));
    }
    if (*v < lo || *v > hi) {
        throw Error("metadata " + std::string(key) + " is " +
                    std::to_string(*v) + ", outside [" + std::to_string(lo) +
                    ", " + std::to_string(hi) + "]");
    }
    return static_cast<std::uint32_t>(*v);
}

std::optional<bool> GgufFile::get_bool(std::string_view key) const {
    const Value* v = find(key);
    if (v == nullptr || v->type != ValueType::kBool) {
        return std::nullopt;
    }
    return v->b;
}

const std::vector<Value>* GgufFile::get_array(std::string_view key) const {
    const Value* v = find(key);
    if (v == nullptr || v->type != ValueType::kArray) {
        return nullptr;
    }
    return &v->arr;
}

const TensorInfo* GgufFile::find_tensor(std::string_view name) const {
    for (const TensorInfo& t : tensors_) {
        if (t.name == name) {
            return &t;
        }
    }
    for (const auto& s : shards_) {
        if (const TensorInfo* t = s->find_tensor(name)) {
            return t;
        }
    }
    return nullptr;
}

std::size_t GgufFile::total_tensor_count() const {
    std::size_t n = tensors_.size();
    for (const auto& s : shards_) {
        n += s->total_tensor_count();
    }
    return n;
}

bool GgufFile::owns(const TensorInfo& info) const {
    return !tensors_.empty() && &info >= tensors_.data() &&
           &info < tensors_.data() + tensors_.size();
}

std::span<const std::byte> GgufFile::tensor_data(
    const TensorInfo& info) const {
    if (!owns(info)) {
        for (const auto& s : shards_) {
            if (s->owns(info)) {
                return s->tensor_data(info);
            }
        }
        throw Error("tensor descriptor not from this file");
    }
    // Re-validated here so a corrupted TensorInfo from elsewhere
    // cannot produce an out-of-bounds span.
    if (checked_add(info.offset, info.nbytes) > data_.size()) {
        throw Error("tensor extends past end of file");
    }
    return data_.subspan(static_cast<std::size_t>(info.offset),
                         static_cast<std::size_t>(info.nbytes));
}

std::string_view tensor_type_name(TensorType t) {
    switch (t) {
        case TensorType::kF32: return "f32";
        case TensorType::kF16: return "f16";
        case TensorType::kBF16: return "bf16";
        case TensorType::kQ4_0: return "q4_0";
        case TensorType::kQ4_1: return "q4_1";
        case TensorType::kQ5_0: return "q5_0";
        case TensorType::kQ5_1: return "q5_1";
        case TensorType::kQ8_0: return "q8_0";
        case TensorType::kQ8_1: return "q8_1";
        case TensorType::kQ2_K: return "q2_k";
        case TensorType::kQ3_K: return "q3_k";
        case TensorType::kQ4_K: return "q4_k";
        case TensorType::kQ5_K: return "q5_k";
        case TensorType::kQ6_K: return "q6_k";
        case TensorType::kQ8_K: return "q8_k";
        case TensorType::kIQ2_XXS: return "iq2_xxs";
        case TensorType::kIQ2_XS: return "iq2_xs";
        case TensorType::kIQ3_XXS: return "iq3_xxs";
        case TensorType::kIQ1_S: return "iq1_s";
        case TensorType::kIQ4_NL: return "iq4_nl";
        case TensorType::kIQ3_S: return "iq3_s";
        case TensorType::kIQ2_S: return "iq2_s";
        case TensorType::kIQ4_XS: return "iq4_xs";
        case TensorType::kIQ1_M: return "iq1_m";
        case TensorType::kTQ1_0: return "tq1_0";
        case TensorType::kTQ2_0: return "tq2_0";
        case TensorType::kMXFP4: return "mxfp4";
    }
    return "unknown";
}

TensorType main_tensor_type(const GgufFile& g) {
    std::map<TensorType, std::uint64_t> bytes;
    g.for_each_file([&](const GgufFile& f) {
        for (const TensorInfo& t : f.tensors()) {
            bytes[t.type] += t.nbytes;
        }
    });
    TensorType best = TensorType::kF32;
    std::uint64_t most = 0;
    for (const auto& [type, n] : bytes) {
        if (n > most) {
            best = type;
            most = n;
        }
    }
    return best;
}

}  // namespace locus::gguf
