#include "locus/pipeline/text_encoder_client.hpp"

#include <unistd.h>

#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>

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

}  // namespace

Message make_text_info(const TextInfo& info) {
    Message m;
    m.type = MsgType::kTextInfo;
    m.ids = {kTextInfoVersion, static_cast<std::uint32_t>(info.kind),
             info.n_embd, info.n_layers, info.pad};
    m.token = static_cast<tok::TokenId>(m.ids.size());
    return m;
}

std::optional<TextInfo> parse_text_info(const Message& m) {
    if (m.type != MsgType::kTextInfo || !m.data.empty() ||
        m.ids.size() != 5 || m.ids[0] != kTextInfoVersion ||
        m.ids[1] > static_cast<std::uint32_t>(TextKind::kQwenImage21) ||
        m.ids[2] == 0 || m.ids[3] == 0) {
        return std::nullopt;
    }
    return TextInfo{static_cast<TextKind>(m.ids[1]), m.ids[2], m.ids[3],
                    m.ids[4]};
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
        m.ids[0] > static_cast<std::uint32_t>(TextRule::kQwenImage21)) {
        return std::nullopt;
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
    // FLUX.2's rule needs taps and 2 rows (its pipeline's minimum); the
    // others take none.
    const bool flux2 = r.rule == TextRule::kFlux2;
    if (flux2 != !r.taps.empty() || (flux2 && r.max_length < 2)) {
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
    // serves another image server, this connection waits in its listen
    // backlog, and the encoder's hello comes only once it accepts.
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
        if (!text_rows_fit(q.max_length, row_floats)) {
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
        // At most max_length rows; a longer frame is refused unread
        // (i#850).
        const std::uint64_t cap = q.max_length * row_floats;
        Message in;
        const auto r =
            read_message(c.fd, in, static_cast<std::uint32_t>(cap));
        if (r != ReadResult::kOk) {
            throw std::runtime_error("text encoder at " + addr_ + " " +
                                     read_failure(r));
        }
        if (in.type != MsgType::kTextRows || in.position == 0 ||
            in.position > q.max_length ||
            in.data.size() != in.position * row_floats) {
            throw std::runtime_error("text encoder at " + addr_ +
                                     ": a reply of the wrong kind or size");
        }
        out.push_back(std::move(in.data));
    }
    return out;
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
