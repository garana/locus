#include "locus/pipeline/text_encoder_client.hpp"

#include <unistd.h>

#include <cstddef>
#include <stdexcept>
#include <utility>

#include "locus/pipeline/handshake.hpp"
#include "locus/pipeline/net.hpp"

namespace locus::pipeline {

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
    m.ids = {kTextInfoVersion, info.dev ? 1u : 0u, info.n_embd,
             info.n_layers, info.pad};
    m.token = static_cast<tok::TokenId>(m.ids.size());
    return m;
}

std::optional<TextInfo> parse_text_info(const Message& m) {
    if (m.type != MsgType::kTextInfo || !m.data.empty() ||
        m.ids.size() != 5 || m.ids[0] != kTextInfoVersion || m.ids[1] > 1 ||
        m.ids[2] == 0 || m.ids[3] == 0) {
        return std::nullopt;
    }
    return TextInfo{m.ids[1] == 1, m.ids[2], m.ids[3], m.ids[4]};
}

bool text_rows_fit(std::uint32_t max_length, std::uint32_t n_taps,
                   std::uint32_t n_embd) {
    // 64 bytes cover the frame's header fields.
    const std::uint64_t bytes =
        std::uint64_t{max_length} * n_taps * n_embd * sizeof(float) + 64;
    return bytes <= max_frame_bytes();
}

Message make_text_encode(std::string_view prompt, std::uint32_t max_length,
                         std::span<const std::uint32_t> taps) {
    Message m;
    m.type = MsgType::kTextEncode;
    m.position = max_length;
    m.ids.push_back(static_cast<std::uint32_t>(taps.size()));
    for (const std::uint32_t t : taps) m.ids.push_back(t);
    m.ids.push_back(static_cast<std::uint32_t>(prompt.size()));
    for (std::size_t i = 0; i < prompt.size(); i += 4) {
        std::uint32_t w = 0;
        for (std::size_t b = 0; b < 4 && i + b < prompt.size(); ++b) {
            w |= std::uint32_t{static_cast<unsigned char>(prompt[i + b])}
                 << (8 * b);
        }
        m.ids.push_back(w);
    }
    m.token = static_cast<tok::TokenId>(m.ids.size());
    return m;
}

std::optional<TextRequest> parse_text_encode(const Message& m) {
    if (m.type != MsgType::kTextEncode || !m.data.empty() ||
        m.ids.empty() || m.position < 2 || m.position > kMaxTextLength) {
        return std::nullopt;
    }
    const std::uint32_t k = m.ids[0];
    if (k == 0 || k > kMaxTextTaps || m.ids.size() < std::size_t{k} + 2) {
        return std::nullopt;
    }
    const std::uint32_t n = m.ids[k + 1];
    if (n > kMaxPromptBytes ||
        m.ids.size() != std::size_t{k} + 2 + (std::size_t{n} + 3) / 4) {
        return std::nullopt;
    }
    TextRequest r;
    r.max_length = m.position;
    r.taps.assign(m.ids.begin() + 1, m.ids.begin() + 1 + k);
    r.prompt.resize(n);
    for (std::uint32_t i = 0; i < n; ++i) {
        r.prompt[i] = static_cast<char>(
            (m.ids[k + 2 + i / 4] >> (8 * (i % 4))) & 0xff);
    }
    return r;
}

RemoteTextEncoder::RemoteTextEncoder(std::string host, int port,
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

int RemoteTextEncoder::dial() const {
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
        if (taps[i] == 0 || taps[i] > info_.n_layers ||
            (i > 0 && taps[i] < taps[i - 1])) {
            throw std::invalid_argument(
                "flux2 text: taps must be non-decreasing layer counts from 1 "
                "to the encoder's layers");
        }
    }
    if (!text_rows_fit(max_length, static_cast<std::uint32_t>(taps.size()),
                       info_.n_embd)) {
        throw std::invalid_argument(
            "flux2 text: max_length x taps x n_embd floats exceed a "
            "pipeline frame");
    }
    const FdCloser c{dial()};
    if (!write_message(c.fd, make_text_encode(prompt, max_length, taps))) {
        throw std::runtime_error("text encoder at " + addr_ +
                                 ": cannot send the prompt");
    }
    // The reply is max_length x taps x n_embd floats; a longer frame is
    // refused unread (i#850).
    const std::size_t want =
        std::size_t{max_length} * taps.size() * info_.n_embd;
    Message in;
    const auto r =
        read_message(c.fd, in, static_cast<std::uint32_t>(want));
    if (r != ReadResult::kOk) {
        throw std::runtime_error("text encoder at " + addr_ + " " +
                                 read_failure(r));
    }
    if (in.type != MsgType::kTextRows || in.position != max_length ||
        in.data.size() != want) {
        throw std::runtime_error("text encoder at " + addr_ +
                                 ": a reply of the wrong kind or size");
    }
    return std::move(in.data);
}

}  // namespace locus::pipeline
