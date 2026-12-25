#include "locus/image/part_dir.hpp"

#include <algorithm>
#include <filesystem>
#include <system_error>

namespace locus::image {

namespace {

/** "a x" or "an x", by x's first letter. */
std::string with_article(std::string_view x) {
    const bool vowel =
        !x.empty() && std::string_view("aeiou").find(x.front()) !=
                          std::string_view::npos;
    return (vowel ? "an " : "a ") + std::string(x);
}

/** The part's name in the missing-part error. */
std::string label_of(const PartSpec& s) {
    if (!s.label.empty()) return std::string(s.label);
    if (s.alt.empty()) return std::string(s.arch);
    return std::string(s.arch) + " or " + std::string(s.alt);
}

}  // namespace

Parts find_parts(const std::string& dir, std::span<const PartSpec> specs,
                 std::string_view who, std::string_view hint) {
    namespace fs = std::filesystem;
    const std::string w(who);
    std::vector<fs::path> list;
    std::error_code ec;
    for (const auto& e : fs::directory_iterator(dir, ec)) {
        if (e.is_regular_file() && e.path().extension() == ".gguf") {
            list.push_back(e.path());
        }
    }
    if (ec) {
        throw gguf::Error(w + ": cannot list " + dir + ": " + ec.message());
    }
    std::sort(list.begin(), list.end());
    Parts p;
    p.slot.assign(specs.size(), nullptr);
    for (const auto& path : list) {
        auto g = std::make_unique<gguf::GgufFile>(
            gguf::GgufFile::open(path.string()));
        const auto arch = g->get_string("general.architecture");
        if (!arch) continue;  // not a part; g closes here
        const auto it =
            std::find_if(specs.begin(), specs.end(), [&](const PartSpec& s) {
                return *arch == s.arch || (!s.alt.empty() && *arch == s.alt);
            });
        if (it == specs.end() || it->skip) continue;
        const gguf::GgufFile*& slot =
            p.slot[static_cast<std::size_t>(it - specs.begin())];
        if (slot != nullptr) {
            throw gguf::Error(w + ": two " + std::string(*arch) +
                              " GGUFs in " + dir);
        }
        slot = g.get();
        p.files.push_back(std::move(g));
        p.paths.push_back(path.string());
    }
    std::vector<std::string> need;
    bool missing = false;
    for (std::size_t i = 0; i < specs.size(); ++i) {
        if (specs[i].skip) continue;
        need.push_back(with_article(label_of(specs[i])));
        missing = missing || p.slot[i] == nullptr;
    }
    if (missing) {
        std::string list_text;
        for (std::size_t i = 0; i < need.size(); ++i) {
            if (i > 0) list_text += i + 1 == need.size() ? " and " : ", ";
            list_text += need[i];
        }
        throw gguf::Error(w + ": " + dir + " needs " + list_text + " GGUF" +
                          std::string(hint));
    }
    return p;
}

}  // namespace locus::image
