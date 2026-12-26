#include "locus/pipeline/text_encoder_client.hpp"

#include <unistd.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>

#include "locus/image/qwen_image_pipeline.hpp"
#include "locus/pipeline/handshake.hpp"
#include "locus/pipeline/net.hpp"

namespace locus::pipeline {

static_assert(static_cast<std::uint32_t>(image::T5Prompt::kPixArt) ==
              static_cast<std::uint32_t>(TextRule::kPixArt));
static_assert(static_cast<std::uint32_t>(image::T5Prompt::kFlux1) ==
              static_cast<std::uint32_t>(TextRule::kFlux1));

namespace {

/** Closes a socket when it leaves scope. */
struct FdCloser {
    int fd;
    ~FdCloser() {
        if (fd >= 0) ::close(fd);
    }
};

/** @returns What a failed read means, for an error message. */
const char* read_failure(ReadResult r) {
    switch (r) {
        case ReadResult::kEof:
            return "closed the connection (a bad request or an encoder "
                   "error; see its log)";
        case ReadResult::kTimeout:
            return "did not answer in time";
        default:
            return "sent a broken or oversized reply";
    }
}

/** Appends bytes packed 4 a u32, little-endian, the last zero-padded. */
void pack_bytes(std::span<const std::uint8_t> bytes,
                std::vector<std::uint32_t>& ids) {
    for (std::size_t i = 0; i < bytes.size(); i += 4) {
        std::uint32_t w = 0;
        for (std::size_t b = 0; b < 4 && i + b < bytes.size(); ++b) {
            w |= std::uint32_t{bytes[i + b]} << (8 * b);
        }
        ids.push_back(w);
    }
}

/** Unpacks n bytes from ids starting at word `at`. */
void unpack_bytes(const std::vector<std::uint32_t>& ids, std::size_t at,
                  std::uint8_t* out, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) {
        out[i] = static_cast<std::uint8_t>((ids[at + i / 4] >> (8 * (i % 4))) &
                                           0xff);
    }
}

/** @returns The words n bytes take, packed 4 a u32. */
std::uint64_t words_of(std::uint64_t n) { return (n + 3) / 4; }

}  // namespace

Message make_text_info(const TextInfo& info) {
    Message m;
    m.type = MsgType::kTextInfo;
    m.ids = {kTextInfoVersion, static_cast<std::uint32_t>(info.kind),
             info.n_embd,      info.n_layers,
             info.pad,         info.vision ? 1u : 0u};
    m.token = static_cast<tok::TokenId>(m.ids.size());
    return m;
}

std::optional<TextInfo> parse_text_info(const Message& m) {
    if (m.type != MsgType::kTextInfo || !m.data.empty() ||
        m.ids.size() != 6 || m.ids[0] != kTextInfoVersion ||
        m.ids[1] > static_cast<std::uint32_t>(TextKind::kQwenImage) ||
        m.ids[2] == 0 || m.ids[3] == 0 || m.ids[5] > 1) {
        return std::nullopt;
    }
    return TextInfo{static_cast<TextKind>(m.ids[1]), m.ids[2], m.ids[3],
                    m.ids[4], m.ids[5] == 1};
}

std::uint32_t chunk_rows(std::uint64_t row_floats) {
    if (row_floats == 0) return 0;
    // 64 bytes cover the frame's header fields (24).
    return static_cast<std::uint32_t>(
        (std::uint64_t{max_frame_bytes()} - 64) / (row_floats * sizeof(float)));
}

// The local Qwen-Image 2.1 encoder caps a prompt as this link does
// (i#1674).
static_assert(image::kQwenImage21MaxPromptBytes == kMaxPromptBytes);
static_assert(image::kQwenImage21MaxTextRows == kMaxTextLength);

std::uint32_t edit_rows_cap(std::uint32_t n_embd) {
    // 64 bytes cover the frame's header fields (24); a row takes n_embd
    // floats and at most one pad id.
    return static_cast<std::uint32_t>(
        (std::uint64_t{max_frame_bytes()} - 64) /
        ((std::uint64_t{n_embd} + 1) * sizeof(float)));
}

std::uint64_t text_encode_edit_ids(const TextEditRequest& r) {
    std::uint64_t n = 3 + 2 * std::uint64_t{r.images.size()} +
                      words_of(r.prompt.size());
    if (r.rule == TextRule::kQwenEdit) {
        // plus, has_negative, the negative's length and bytes.
        n += 3 + (r.negative ? words_of(r.negative->size()) : 0);
    }
    for (const image::Rgb8& img : r.images) {
        n += words_of(std::uint64_t{img.h} * img.w * 3);
    }
    return n;
}

Message make_text_encode_edit(const TextEditRequest& r) {
    if (r.prompt.size() > kMaxPromptBytes ||
        (r.negative && r.negative->size() > kMaxPromptBytes)) {
        throw std::invalid_argument("text encoder: a prompt over 1 MiB");
    }
    const bool qe = r.rule == TextRule::kQwenEdit;
    const std::uint64_t n = text_encode_edit_ids(r);
    if (n * 4 + 64 > max_frame_bytes()) {
        throw std::invalid_argument(
            "text encoder: the edit's images (" +
            std::to_string(n * 4 / (1024 * 1024)) +
            " MiB) exceed a pipeline frame");
    }
    for (const image::Rgb8& img : r.images) {
        if (img.rgb.size() != std::uint64_t{img.h} * img.w * 3) {
            throw std::invalid_argument(
                "text encoder: an edit image's bytes are not h x w x 3");
        }
    }
    Message m;
    m.type = MsgType::kTextEncodeEdit;
    m.position = r.max_length;
    m.ids.reserve(static_cast<std::size_t>(n));
    m.ids.push_back(static_cast<std::uint32_t>(r.rule));
    m.ids.push_back(static_cast<std::uint32_t>(r.images.size()));
    for (const image::Rgb8& img : r.images) {
        m.ids.push_back(img.h);
        m.ids.push_back(img.w);
    }
    if (qe) {
        m.ids.push_back(r.plus ? 1u : 0u);
        m.ids.push_back(r.negative ? 1u : 0u);
    }
    m.ids.push_back(static_cast<std::uint32_t>(r.prompt.size()));
    if (qe) {
        m.ids.push_back(
            static_cast<std::uint32_t>(r.negative ? r.negative->size() : 0));
    }
    pack_bytes({reinterpret_cast<const std::uint8_t*>(r.prompt.data()),
                r.prompt.size()},
               m.ids);
    if (qe && r.negative) {
        pack_bytes({reinterpret_cast<const std::uint8_t*>(r.negative->data()),
                    r.negative->size()},
                   m.ids);
    }
    for (const image::Rgb8& img : r.images) pack_bytes(img.rgb, m.ids);
    m.token = static_cast<tok::TokenId>(m.ids.size());
    return m;
}

std::optional<TextEditRequest> parse_text_encode_edit(const Message& m) {
    if (m.type != MsgType::kTextEncodeEdit || !m.data.empty() ||
        m.ids.size() < 3 || m.position < 1 ||
        m.position > edit_rows_cap(1) ||
        (m.ids[0] != static_cast<std::uint32_t>(TextRule::kQwenImage21Edit) &&
         m.ids[0] != static_cast<std::uint32_t>(TextRule::kQwenEdit))) {
        return std::nullopt;
    }
    // Qwen-Image-Edit: one image (a later multi-reference rule gets its
    // own number), and plus, has_negative and the negative's length.
    const bool qe = m.ids[0] == static_cast<std::uint32_t>(TextRule::kQwenEdit);
    const std::uint32_t n = m.ids[1];
    const std::size_t head = 3 + 2 * std::size_t{n} + (qe ? 3 : 0);
    if (n == 0 || (qe ? n != 1 : n > image::kQwenImage21MaxRefs) ||
        m.ids.size() < head) {
        return std::nullopt;
    }
    TextEditRequest r;
    r.rule = static_cast<TextRule>(m.ids[0]);
    r.max_length = m.position;
    r.images.resize(n);
    std::uint64_t words = head;
    for (std::uint32_t i = 0; i < n; ++i) {
        r.images[i].h = m.ids[2 + 2 * i];
        r.images[i].w = m.ids[3 + 2 * i];
        try {
            if (qe) {
                image::check_qwen_edit_image(r.images[i].h, r.images[i].w);
            } else {
                image::check_edit_image(r.images[i].h, r.images[i].w);
            }
        } catch (const std::invalid_argument&) {
            return std::nullopt;
        }
        // In u64: a huge side cannot wrap the product.
        words += words_of(std::uint64_t{r.images[i].h} * r.images[i].w * 3);
    }
    std::size_t at = 2 + 2 * std::size_t{n};
    std::uint32_t has_neg = 0, nb_neg = 0;
    if (qe) {
        if (m.ids[at] > 1 || m.ids[at + 1] > 1) return std::nullopt;
        r.plus = m.ids[at] == 1;
        has_neg = m.ids[at + 1];
        at += 2;
    }
    const std::uint32_t nb = m.ids[at++];
    if (qe) {
        nb_neg = m.ids[at++];
        if (has_neg == 0 && nb_neg != 0) return std::nullopt;
    }
    if (nb > kMaxPromptBytes || nb_neg > kMaxPromptBytes) {
        return std::nullopt;
    }
    words += words_of(nb) + words_of(nb_neg);
    if (words != m.ids.size()) return std::nullopt;
    r.prompt.resize(nb);
    unpack_bytes(m.ids, at, reinterpret_cast<std::uint8_t*>(r.prompt.data()),
                 nb);
    at += static_cast<std::size_t>(words_of(nb));
    if (has_neg == 1) {
        r.negative.emplace(nb_neg, '\0');
        unpack_bytes(m.ids, at,
                     reinterpret_cast<std::uint8_t*>(r.negative->data()),
                     nb_neg);
        at += static_cast<std::size_t>(words_of(nb_neg));
    }
    for (image::Rgb8& img : r.images) {
        const std::size_t bytes = std::size_t{img.h} * img.w * 3;
        img.rgb.resize(bytes);
        unpack_bytes(m.ids, at, img.rgb.data(), bytes);
        at += static_cast<std::size_t>(words_of(bytes));
    }
    return r;
}

bool text_rows_fit(std::uint32_t max_length, std::uint64_t row_floats) {
    // 64 bytes cover the frame's header fields (24).
    const std::uint64_t bytes =
        std::uint64_t{max_length} * row_floats * sizeof(float) + 64;
    return bytes <= max_frame_bytes();
}

Message make_text_encode(const TextRequest& r) {
    Message m;
    m.type = MsgType::kTextEncode;
    m.position = r.max_length;
    m.ids.push_back(static_cast<std::uint32_t>(r.rule));
    m.ids.push_back(static_cast<std::uint32_t>(r.taps.size()));
    for (const std::uint32_t t : r.taps) m.ids.push_back(t);
    m.ids.push_back(static_cast<std::uint32_t>(r.prompt.size()));
    for (std::size_t i = 0; i < r.prompt.size(); i += 4) {
        std::uint32_t w = 0;
        for (std::size_t b = 0; b < 4 && i + b < r.prompt.size(); ++b) {
            w |= std::uint32_t{static_cast<unsigned char>(r.prompt[i + b])}
                 << (8 * b);
        }
        m.ids.push_back(w);
    }
    m.token = static_cast<tok::TokenId>(m.ids.size());
    return m;
}

Message make_text_encode(std::string_view prompt, std::uint32_t max_length,
                         std::span<const std::uint32_t> taps) {
    TextRequest r;
    r.prompt = std::string(prompt);
    r.max_length = max_length;
    r.taps.assign(taps.begin(), taps.end());
    return make_text_encode(r);
}

std::optional<TextRequest> parse_text_encode(const Message& m) {
    if (m.type != MsgType::kTextEncode || !m.data.empty() ||
        m.ids.size() < 3 || m.position < 1 ||
        m.position > kMaxTextLength ||
        m.ids[0] > static_cast<std::uint32_t>(TextRule::kQwenImage) ||
        m.ids[0] == static_cast<std::uint32_t>(TextRule::kQwenImage21Edit)) {
        return std::nullopt;  // the edit rules ride kTextEncodeEdit only
    }
    const std::uint32_t k = m.ids[1];
    if (k > kMaxTextTaps || m.ids.size() < std::size_t{k} + 3) {
        return std::nullopt;
    }
    const std::uint32_t n = m.ids[k + 2];
    if (n > kMaxPromptBytes ||
        m.ids.size() != std::size_t{k} + 3 + (std::size_t{n} + 3) / 4) {
        return std::nullopt;
    }
    TextRequest r;
    r.rule = static_cast<TextRule>(m.ids[0]);
    r.max_length = m.position;
    r.taps.assign(m.ids.begin() + 2, m.ids.begin() + 2 + k);
    r.prompt.resize(n);
    for (std::uint32_t i = 0; i < n; ++i) {
        r.prompt[i] = static_cast<char>(
            (m.ids[k + 3 + i / 4] >> (8 * (i % 4))) & 0xff);
    }
    // FLUX.2's rule needs taps and 2 rows (its pipeline's minimum), and
    // Ideogram's taps; the others take none.
    const bool flux2 = r.rule == TextRule::kFlux2;
    if (needs_taps(r.rule) != !r.taps.empty() ||
        (flux2 && r.max_length < 2)) {
        return std::nullopt;
    }
    return r;
}

TextEncoderLink::TextEncoderLink(std::string host, int port,
                                 std::string key, int timeout_ms)
    : host_(std::move(host)),
      key_(std::move(key)),
      port_(port),
      timeout_ms_(timeout_ms) {
    addr_ = host_ + ":" + std::to_string(port_);
    const FdCloser c{dial()};
    Message probe;
    probe.type = MsgType::kTextInfo;
    if (!write_message(c.fd, probe)) {
        throw std::runtime_error("text encoder at " + addr_ +
                                 ": cannot send the metadata probe");
    }
    Message in;
    const auto r = read_message(c.fd, in, 64);
    if (r != ReadResult::kOk) {
        throw std::runtime_error("text encoder at " + addr_ + " " +
                                 read_failure(r));
    }
    const auto info = parse_text_info(in);
    if (!info) {
        throw std::runtime_error("text encoder at " + addr_ +
                                 ": no valid metadata (another locus "
                                 "version?)");
    }
    info_ = *info;
}

int TextEncoderLink::dial() const {
    const int fd = connect_to(host_, port_, timeout_ms_);
    if (fd < 0) {
        throw std::runtime_error("text encoder at " + addr_ +
                                 ": cannot connect");
    }
    // The encode deadline, not kHandshakeTimeoutMs: while the encoder
    // serves another image server and its queue of authenticated peers
    // is full, this connection waits in its listen backlog, and the
    // encoder's hello comes only once it accepts.
    if (!key_.empty() && !handshake_connect(fd, key_, timeout_ms_)) {
        ::close(fd);
        throw std::runtime_error("text encoder at " + addr_ +
                                 ": the key handshake failed");
    }
    set_recv_timeout(fd, timeout_ms_);
    return fd;
}

std::vector<std::vector<float>> TextEncoderLink::request(
    std::span<const TextRequest> requests, std::uint64_t row_floats) const {
    for (const TextRequest& q : requests) {
        // A chunked reply needs one row to fit a frame; any other, all.
        if (chunked(q.rule) ? chunk_rows(row_floats) == 0
                            : !text_rows_fit(q.max_length, row_floats)) {
            throw std::invalid_argument(
                "text encoder: the reply would exceed a pipeline frame");
        }
    }
    const FdCloser c{dial()};
    std::vector<std::vector<float>> out;
    for (const TextRequest& q : requests) {
        if (!write_message(c.fd, make_text_encode(q))) {
            throw std::runtime_error("text encoder at " + addr_ +
                                     ": cannot send the prompt");
        }
        // Chunks until token (the rows still to come) is 0; one chunk
        // for the unchunked rules. Each read is capped at one chunk and
        // the total at max_length, so a longer frame is refused unread
        // (i#850).
        const std::uint32_t per_chunk =
            chunked(q.rule) ? chunk_rows(row_floats) : q.max_length;
        std::vector<float> rows;
        std::uint32_t got = 0;
        std::int64_t left = -1;  // unknown until the first chunk
        do {
            const std::uint32_t most = std::min(per_chunk, q.max_length - got);
            Message in;
            const auto r = read_message(
                c.fd, in, static_cast<std::uint32_t>(most * row_floats));
            if (r != ReadResult::kOk) {
                throw std::runtime_error("text encoder at " + addr_ + " " +
                                         read_failure(r));
            }
            const std::int64_t to_come = in.token;
            const bool ok =
                in.type == MsgType::kTextRows && in.position >= 1 &&
                in.position <= most &&
                in.data.size() == in.position * row_floats && to_come >= 0 &&
                (chunked(q.rule) || to_come == 0) &&
                (left < 0 ? got + in.position + to_come <= q.max_length
                          : to_come == left - in.position);
            if (!ok) {
                throw std::runtime_error(
                    "text encoder at " + addr_ +
                    ": a reply of the wrong kind or size");
            }
            got += in.position;
            left = to_come;
            if (rows.empty()) {
                rows = std::move(in.data);
                rows.reserve(std::size_t{got + static_cast<std::uint32_t>(
                                                   left)} *
                             row_floats);
            } else {
                rows.insert(rows.end(), in.data.begin(), in.data.end());
            }
        } while (left > 0);
        out.push_back(std::move(rows));
    }
    return out;
}

image::QwenImage21EditRows TextEncoderLink::request_edit(
    TextEditRequest r) const {
    const std::uint32_t n_embd = info_.n_embd;
    r.max_length = edit_rows_cap(n_embd);
    // The pads the reply must hold: each image's merged vision tokens.
    std::uint64_t want_pads = 0;
    for (const image::Rgb8& img : r.images) {
        want_pads += std::uint64_t{img.h / image::kQwenImage21EditUnit} *
                     (img.w / image::kQwenImage21EditUnit);
    }
    const Message req = make_text_encode_edit(r);  // throws past a frame
    const FdCloser c{dial()};
    if (!write_message(c.fd, req)) {
        throw std::runtime_error("text encoder at " + addr_ +
                                 ": cannot send the edit");
    }
    // At most max_length rows and a pad id each; a longer frame is
    // refused unread (i#850).
    const std::uint64_t cap =
        std::uint64_t{r.max_length} * (std::uint64_t{n_embd} + 1);
    Message in;
    const auto res = read_message(c.fd, in, static_cast<std::uint32_t>(cap));
    if (res != ReadResult::kOk) {
        throw std::runtime_error("text encoder at " + addr_ + " " +
                                 read_failure(res));
    }
    bool ok = in.type == MsgType::kTextRowsEdit && in.position >= 1 &&
              in.position <= r.max_length &&
              in.data.size() == std::uint64_t{in.position} * n_embd &&
              in.ids.size() == want_pads;
    for (std::size_t i = 0; ok && i < in.ids.size(); ++i) {
        ok = in.ids[i] < in.position && (i == 0 || in.ids[i - 1] < in.ids[i]);
    }
    if (!ok) {
        throw std::runtime_error("text encoder at " + addr_ +
                                 ": an edit reply of the wrong kind or size");
    }
    return {std::move(in.data), std::move(in.ids)};
}

image::QwenEditRows TextEncoderLink::request_qwen_edit(
    TextEditRequest r) const {
    const std::uint32_t n_embd = info_.n_embd;
    r.rule = TextRule::kQwenEdit;
    r.max_length = edit_rows_cap(n_embd);
    const Message req = make_text_encode_edit(r);  // throws past a frame
    const FdCloser c{dial()};
    if (!write_message(c.fd, req)) {
        throw std::runtime_error("text encoder at " + addr_ +
                                 ": cannot send the edit");
    }
    // At most max_length rows and two counts; a longer frame is refused
    // unread (i#850).
    const std::uint64_t cap = std::uint64_t{r.max_length} * n_embd + 2;
    Message in;
    const auto res = read_message(c.fd, in, static_cast<std::uint32_t>(cap));
    if (res != ReadResult::kOk) {
        throw std::runtime_error("text encoder at " + addr_ + " " +
                                 read_failure(res));
    }
    const bool ok =
        in.type == MsgType::kTextRowsEdit && in.position >= 1 &&
        in.position <= r.max_length &&
        in.data.size() == std::uint64_t{in.position} * n_embd &&
        in.ids.size() == 2 && in.ids[0] >= 1 &&
        (r.negative ? in.ids[1] >= 1 : in.ids[1] == 0) &&
        std::uint64_t{in.ids[0]} + in.ids[1] == in.position;
    if (!ok) {
        throw std::runtime_error("text encoder at " + addr_ +
                                 ": an edit reply of the wrong kind or size");
    }
    image::QwenEditRows out;
    out.n_pos = in.ids[0];
    out.n_neg = in.ids[1];
    const auto split = in.data.begin() +
                       static_cast<std::ptrdiff_t>(std::size_t{out.n_pos} *
                                                   n_embd);
    out.neg.assign(split, in.data.end());
    in.data.erase(split, in.data.end());
    out.pos = std::move(in.data);
    return out;
}

RemoteQwenImageEncoder::RemoteQwenImageEncoder(std::string host, int port,
                                               std::string key,
                                               int timeout_ms)
    : link_(std::move(host), port, std::move(key), timeout_ms) {
    if (link_.info().kind != TextKind::kQwenImage) {
        throw std::runtime_error("text encoder at " + link_.address() +
                                 " does not serve Qwen-Image's text "
                                 "encoder");
    }
}

std::vector<float> RemoteQwenImageEncoder::encode(
    const std::string& prompt, std::uint32_t max_rows) const {
    if (max_rows == 0 || max_rows > image::kImageTokenizerMax ||
        prompt.size() > kMaxPromptBytes) {
        throw std::invalid_argument(
            "qwen image: max_sequence_length 1 to 1024 and a prompt up to "
            "1 MiB");
    }
    TextRequest q;
    q.rule = TextRule::kQwenImage;
    q.prompt = prompt;
    q.max_length = max_rows;
    auto rows = link_.request({&q, 1}, n_embd());
    return std::move(rows[0]);
}

image::QwenEditRows RemoteQwenImageEncoder::encode_edit(
    const std::string& prompt, const std::optional<std::string>& negative,
    const image::Rgb8& image, bool plus, const backend::Ops& /*op*/) const {
    if (!has_vision()) {
        throw std::invalid_argument(
            "qwen edit: the text encoder at " + address() +
            " has no vision tower, so it does not edit");
    }
    image::check_qwen_edit_image(image.h, image.w);
    TextEditRequest r;
    r.prompt = prompt;
    r.negative = negative;
    r.plus = plus;
    r.images.push_back(image);
    return link_.request_qwen_edit(std::move(r));
}

RemoteTextEncoder::RemoteTextEncoder(std::string host, int port,
                                     std::string key, int timeout_ms)
    : link_(std::move(host), port, std::move(key), timeout_ms) {
    const TextKind kind = link_.info().kind;
    if (kind != TextKind::kFlux2Klein && kind != TextKind::kFlux2Dev) {
        throw std::runtime_error("text encoder at " + link_.address() +
                                 " does not serve a FLUX.2 encoder");
    }
}

bool RemoteTextEncoder::is_dev() const {
    return link_.info().kind == TextKind::kFlux2Dev;
}

std::vector<float> RemoteTextEncoder::encode(
    std::string_view prompt, std::uint32_t max_length,
    std::span<const std::uint32_t> taps) const {
    if (max_length < 2 || max_length > kMaxTextLength || taps.empty() ||
        taps.size() > kMaxTextTaps || prompt.size() > kMaxPromptBytes) {
        throw std::invalid_argument(
            "flux2 text: max_length 2 to 4096, 1 to 16 taps, a prompt up "
            "to 1 MiB");
    }
    for (std::size_t i = 0; i < taps.size(); ++i) {
        if (taps[i] == 0 || taps[i] > n_layers() ||
            (i > 0 && taps[i] < taps[i - 1])) {
            throw std::invalid_argument(
                "flux2 text: taps must be non-decreasing layer counts from 1 "
                "to the encoder's layers");
        }
    }
    TextRequest q;
    q.prompt = std::string(prompt);
    q.max_length = max_length;
    q.taps.assign(taps.begin(), taps.end());
    auto rows = link_.request({&q, 1}, std::uint64_t{taps.size()} * n_embd());
    // FLUX.2 pads to max_length.
    if (rows[0].size() != std::size_t{max_length} * taps.size() * n_embd()) {
        throw std::runtime_error("text encoder at " + address() +
                                 ": a reply of the wrong size");
    }
    return std::move(rows[0]);
}

RemoteQwenImage21Encoder::RemoteQwenImage21Encoder(std::string host,
                                                   int port, std::string key,
                                                   int timeout_ms)
    : link_(std::move(host), port, std::move(key), timeout_ms) {
    if (link_.info().kind != TextKind::kQwenImage21) {
        throw std::runtime_error("text encoder at " + link_.address() +
                                 " does not serve Qwen-Image 2.1's text "
                                 "encoder");
    }
}

std::vector<float> RemoteQwenImage21Encoder::encode(
    std::string_view prompt) const {
    if (prompt.size() > kMaxPromptBytes) {
        throw std::invalid_argument("qwen image 21: a prompt over 1 MiB");
    }
    TextRequest q;
    q.rule = TextRule::kQwenImage21;
    q.prompt = std::string(prompt);
    q.max_length = kMaxTextLength;
    auto rows = link_.request({&q, 1}, n_embd());
    return std::move(rows[0]);
}

image::QwenImage21EditRows RemoteQwenImage21Encoder::encode_edit(
    std::string_view prompt, std::span<const image::Rgb8> images,
    const backend::Ops& /*op*/) const {
    if (!has_vision()) {
        throw std::invalid_argument(
            "qwen image 21: the text encoder at " + address() +
            " has no vision tower, so it does not edit");
    }
    if (images.empty() || images.size() > image::kQwenImage21MaxRefs) {
        throw std::invalid_argument(
            "qwen image 21: an edit takes 1 to 10 images");
    }
    for (const image::Rgb8& img : images) {
        image::check_edit_image(img.h, img.w);
    }
    if (prompt.size() > kMaxPromptBytes) {
        throw std::invalid_argument("qwen image 21: a prompt over 1 MiB");
    }
    TextEditRequest r;
    r.prompt = std::string(prompt);
    r.images.assign(images.begin(), images.end());
    return link_.request_edit(std::move(r));
}

RemoteIdeogram46Encoder::RemoteIdeogram46Encoder(std::string host, int port,
                                                 std::string key,
                                                 int timeout_ms)
    : link_(std::move(host), port, std::move(key), timeout_ms) {
    if (link_.info().kind != TextKind::kIdeogram46) {
        throw std::runtime_error("text encoder at " + link_.address() +
                                 " does not serve Ideogram 4.6's text "
                                 "encoder");
    }
}

std::vector<float> RemoteIdeogram46Encoder::encode(
    const std::string& prompt, bool generation_prompt,
    std::span<const std::uint32_t> taps) const {
    // embed's checks, here, so a bad request fails with its reason.
    if (taps.empty() || taps.size() > kMaxTextTaps || taps.front() == 0 ||
        taps.back() > n_layers() || !std::is_sorted(taps.begin(), taps.end())) {
        throw std::invalid_argument(
            "ideogram46 text: 1 to 16 non-decreasing taps from 1 to the "
            "model's layers");
    }
    if (prompt.empty()) {
        throw std::invalid_argument("ideogram46: an empty prompt");
    }
    if (prompt.size() > kMaxPromptBytes) {
        throw std::invalid_argument("ideogram46: a prompt over 1 MiB");
    }
    TextRequest q;
    q.rule = generation_prompt ? TextRule::kIdeogram46
                               : TextRule::kIdeogram46Refs;
    q.prompt = prompt;
    q.max_length = image::kIdeogram46MaxTokens;
    q.taps.assign(taps.begin(), taps.end());
    auto rows = link_.request({&q, 1}, std::uint64_t{taps.size()} * n_embd());
    return std::move(rows[0]);
}

RemoteT5Encoder::RemoteT5Encoder(std::string host, int port, std::string key,
                                 int timeout_ms)
    : link_(std::move(host), port, std::move(key), timeout_ms) {
    if (link_.info().kind != TextKind::kT5) {
        throw std::runtime_error("text encoder at " + link_.address() +
                                 " serves a FLUX.2 encoder, not T5");
    }
}

std::vector<std::vector<float>> RemoteT5Encoder::encode(
    std::span<const std::string> prompts, image::T5Prompt rule,
    std::uint32_t max_length, const backend::Ops& /*op*/) const {
    if (max_length == 0 || max_length > kMaxTextLength) {
        throw std::invalid_argument("t5: max_length 1 to 4096");
    }
    std::vector<TextRequest> qs;
    for (const std::string& p : prompts) {
        if (p.size() > kMaxPromptBytes) {
            throw std::invalid_argument("t5: a prompt over 1 MiB");
        }
        TextRequest q;
        q.rule = static_cast<TextRule>(rule);
        q.prompt = p;
        q.max_length = max_length;
        qs.push_back(std::move(q));
    }
    return link_.request(qs, width());
}

}  // namespace locus::pipeline
