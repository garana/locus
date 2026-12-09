#include "locus/sys/pprof.hpp"

#include <map>

namespace locus::sys {
namespace {

// Protobuf wire types.
constexpr std::uint32_t kVarint = 0;
constexpr std::uint32_t kLen = 2;

void put_varint(std::string& out, std::uint64_t v) {
    while (v >= 0x80) {
        out.push_back(static_cast<char>((v & 0x7f) | 0x80));
        v >>= 7;
    }
    out.push_back(static_cast<char>(v));
}

void put_tag(std::string& out, std::uint32_t field, std::uint32_t wire) {
    put_varint(out, (std::uint64_t{field} << 3) | wire);
}

/** A varint field (int64 values are sent as their two's complement). */
void put_uint(std::string& out, std::uint32_t field, std::uint64_t v) {
    put_tag(out, field, kVarint);
    put_varint(out, v);
}

/** A length-delimited field: a string or an embedded message. */
void put_bytes(std::string& out, std::uint32_t field, std::string_view b) {
    put_tag(out, field, kLen);
    put_varint(out, b.size());
    out.append(b);
}

/** ValueType { int64 type = 1; int64 unit = 2; } (string indices). */
std::string value_type(std::int64_t type, std::int64_t unit) {
    std::string m;
    put_uint(m, 1, static_cast<std::uint64_t>(type));
    put_uint(m, 2, static_cast<std::uint64_t>(unit));
    return m;
}

}  // namespace

std::string encode_pprof(const std::vector<PprofSample>& samples,
                         std::string_view type, std::string_view unit,
                         std::int64_t time_nanos,
                         std::int64_t duration_nanos) {
    // The string table: entry 0 must be "".
    std::vector<std::string_view> strings{""};
    std::map<std::string_view, std::int64_t> string_id{{"", 0}};
    const auto intern = [&](std::string_view s) {
        const auto [it, added] = string_id.try_emplace(
            s, static_cast<std::int64_t>(strings.size()));
        if (added) {
            strings.push_back(s);
        }
        return it->second;
    };
    const std::int64_t type_id = intern(type);
    const std::int64_t unit_id = intern(unit);

    // One function and one location per frame name; ids start at 1.
    std::map<std::string_view, std::uint64_t> location_id;
    std::vector<std::string_view> location_name;
    const auto locate = [&](std::string_view name) {
        const auto [it, added] =
            location_id.try_emplace(name, location_name.size() + 1);
        if (added) {
            location_name.push_back(name);
        }
        return it->second;
    };

    std::string out;
    put_bytes(out, 1, value_type(type_id, unit_id));  // sample_type
    for (const PprofSample& s : samples) {
        // Sample { repeated uint64 location_id = 1; repeated int64
        // value = 2; }, both packed, the leaf location first.
        std::string ids;
        for (auto f = s.frames.rbegin(); f != s.frames.rend(); ++f) {
            put_varint(ids, locate(*f));
        }
        std::string values;
        put_varint(values, static_cast<std::uint64_t>(s.value));
        std::string m;
        put_bytes(m, 1, ids);
        put_bytes(m, 2, values);
        put_bytes(out, 2, m);
    }
    for (std::size_t i = 0; i < location_name.size(); ++i) {
        const std::uint64_t id = i + 1;
        // Location { uint64 id = 1; repeated Line line = 4; } with
        // Line { uint64 function_id = 1; }: function i + 1.
        std::string line;
        put_uint(line, 1, id);
        std::string loc;
        put_uint(loc, 1, id);
        put_bytes(loc, 4, line);
        put_bytes(out, 4, loc);
    }
    for (std::size_t i = 0; i < location_name.size(); ++i) {
        // Function { uint64 id = 1; int64 name = 2; int64 system_name =
        // 3; }
        const std::int64_t name = intern(location_name[i]);
        std::string fn;
        put_uint(fn, 1, i + 1);
        put_uint(fn, 2, static_cast<std::uint64_t>(name));
        put_uint(fn, 3, static_cast<std::uint64_t>(name));
        put_bytes(out, 5, fn);
    }
    for (std::string_view s : strings) {
        put_bytes(out, 6, s);  // string_table
    }
    put_uint(out, 9, static_cast<std::uint64_t>(time_nanos));
    put_uint(out, 10, static_cast<std::uint64_t>(duration_nanos));
    put_bytes(out, 11, value_type(type_id, unit_id));  // period_type
    put_uint(out, 12, 1);                              // period
    return out;
}

}  // namespace locus::sys
