#include "locus/pipeline/message.hpp"

#include <unistd.h>

#include <sys/socket.h>

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <utility>

namespace locus::pipeline {

namespace {

// Header bytes after the frame_len field: type(2) + flags(2) +
// request_id(8) + position(4) + token(4) + n_floats(4).
constexpr std::uint32_t kHeaderBytes = 2 + 2 + 8 + 4 + 4 + 4;
// Cap a single frame so a desynced/hostile length prefix cannot make us
// allocate unbounded memory. 256 MiB covers any realistic n_vocab.
constexpr std::uint32_t kMaxFrameBytes = 256u * 1024 * 1024;

bool valid_type(std::uint16_t t) {
    return t == static_cast<std::uint16_t>(MsgType::kToken) ||
           t == static_cast<std::uint16_t>(MsgType::kActivation) ||
           t == static_cast<std::uint16_t>(MsgType::kLogits) ||
           t == static_cast<std::uint16_t>(MsgType::kSessionEnd) ||
           t == static_cast<std::uint16_t>(MsgType::kExpertCall) ||
           t == static_cast<std::uint16_t>(MsgType::kExpertOut) ||
           t == static_cast<std::uint16_t>(MsgType::kExpertCallBatch) ||
           t == static_cast<std::uint16_t>(MsgType::kExpertOutBatch) ||
           t == static_cast<std::uint16_t>(MsgType::kTextInfo) ||
           t == static_cast<std::uint16_t>(MsgType::kTextEncode) ||
           t == static_cast<std::uint16_t>(MsgType::kTextRows) ||
           t == static_cast<std::uint16_t>(MsgType::kTextEncodeEdit) ||
           t == static_cast<std::uint16_t>(MsgType::kTextRowsEdit);
}

// The kinds that carry `token` u32 ids after their floats.
bool carries_ids(std::uint16_t t) {
    return t == static_cast<std::uint16_t>(MsgType::kExpertCallBatch) ||
           t == static_cast<std::uint16_t>(MsgType::kTextInfo) ||
           t == static_cast<std::uint16_t>(MsgType::kTextEncode) ||
           t == static_cast<std::uint16_t>(MsgType::kTextEncodeEdit) ||
           t == static_cast<std::uint16_t>(MsgType::kTextRowsEdit);
}

// Little-endian integer append helpers (portable regardless of host
// endianness; the wire is defined little-endian).
void put_u16(std::string& out, std::uint16_t v) {
    out.push_back(static_cast<char>(v & 0xff));
    out.push_back(static_cast<char>((v >> 8) & 0xff));
}
void put_u32(std::string& out, std::uint32_t v) {
    for (int i = 0; i < 4; ++i) {
        out.push_back(static_cast<char>((v >> (8 * i)) & 0xff));
    }
}
void put_u64(std::string& out, std::uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        out.push_back(static_cast<char>((v >> (8 * i)) & 0xff));
    }
}
std::uint16_t get_u16(const char* p) {
    return static_cast<std::uint16_t>(
        (static_cast<std::uint8_t>(p[0])) |
        (static_cast<std::uint8_t>(p[1]) << 8));
}
std::uint32_t get_u32(const char* p) {
    std::uint32_t v = 0;
    for (int i = 0; i < 4; ++i) {
        v |= static_cast<std::uint32_t>(
                 static_cast<std::uint8_t>(p[i]))
             << (8 * i);
    }
    return v;
}
std::uint64_t get_u64(const char* p) {
    std::uint64_t v = 0;
    for (int i = 0; i < 8; ++i) {
        v |= static_cast<std::uint64_t>(
                 static_cast<std::uint8_t>(p[i]))
             << (8 * i);
    }
    return v;
}

// Parses the frame payload (everything after frame_len) into `out`.
// Returns false on any inconsistency (bad type, size mismatch).
bool parse_payload(const char* p, std::uint32_t len, Message& out) {
    if (len < kHeaderBytes) {
        return false;
    }
    const std::uint16_t type = get_u16(p);
    if (!valid_type(type)) {
        return false;
    }
    // p[2..3] flags, currently ignored.
    const std::uint64_t req = get_u64(p + 4);
    const std::uint32_t pos = get_u32(p + 12);
    const std::int32_t token =
        static_cast<std::int32_t>(get_u32(p + 16));
    const std::uint32_t nf = get_u32(p + 20);
    // A kExpertCallBatch, kTextInfo, kTextEncode, kTextEncodeEdit or
    // kTextRowsEdit carries token u32 ids after its floats.
    const bool with_ids = carries_ids(type);
    const std::uint64_t ni =
        with_ids ? static_cast<std::uint32_t>(token) : 0u;
    if (static_cast<std::uint64_t>(nf) * 4u + ni * 4u + kHeaderBytes !=
        len) {
        return false;
    }
    out.type = static_cast<MsgType>(type);
    out.request_id = req;
    out.position = pos;
    out.token = token;
    out.data.resize(nf);
    if (nf > 0) {
        std::memcpy(out.data.data(), p + kHeaderBytes,
                    static_cast<std::size_t>(nf) * 4u);
    }
    out.ids.resize(static_cast<std::size_t>(ni));
    for (std::size_t i = 0; i < out.ids.size(); ++i) {
        out.ids[i] = get_u32(p + kHeaderBytes + std::size_t{nf} * 4u + 4 * i);
    }
    return true;
}

// Reads up to n bytes into p, retrying EINTR. Returns the count read
// (n on success, less on EOF, -1 on error).
ssize_t read_some(int fd, char* p, std::size_t n) {
    std::size_t got = 0;
    while (got < n) {
        const ssize_t r = ::read(fd, p + got, n - got);
        if (r < 0) {
            if (errno == EINTR) {
                continue;
            }
            return -1;
        }
        if (r == 0) {
            break;  // EOF
        }
        got += static_cast<std::size_t>(r);
    }
    return static_cast<ssize_t>(got);
}

}  // namespace

Message make_token(std::uint64_t request_id, std::uint32_t position,
                   tok::TokenId token) {
    Message m;
    m.type = MsgType::kToken;
    m.request_id = request_id;
    m.position = position;
    m.token = token;
    return m;
}

Message make_activation(std::uint64_t request_id,
                        std::uint32_t position,
                        std::vector<float> hidden) {
    Message m;
    m.type = MsgType::kActivation;
    m.request_id = request_id;
    m.position = position;
    m.data = std::move(hidden);
    return m;
}

Message make_logits(std::uint64_t request_id, std::uint32_t position,
                    std::vector<float> logits) {
    Message m;
    m.type = MsgType::kLogits;
    m.request_id = request_id;
    m.position = position;
    m.data = std::move(logits);
    return m;
}

Message make_session_end(std::uint64_t request_id) {
    Message m;
    m.type = MsgType::kSessionEnd;
    m.request_id = request_id;
    return m;  // no position/token/data
}

namespace {

/** An expert message: layer in position, expert id in token. */
Message expert_message(MsgType type, std::uint64_t request_id,
                       std::uint32_t layer, std::uint32_t expert,
                       std::vector<float> data) {
    Message m;
    m.type = type;
    m.request_id = request_id;
    m.position = layer;
    m.token = static_cast<tok::TokenId>(expert);
    m.data = std::move(data);
    return m;
}

}  // namespace

Message make_expert_call(std::uint64_t request_id, std::uint32_t layer,
                         std::uint32_t expert, std::vector<float> xb) {
    return expert_message(MsgType::kExpertCall, request_id, layer, expert,
                          std::move(xb));
}

Message make_expert_out(std::uint64_t request_id, std::uint32_t layer,
                        std::uint32_t expert, std::vector<float> d) {
    return expert_message(MsgType::kExpertOut, request_id, layer, expert,
                          std::move(d));
}

Message make_expert_call_batch(std::uint64_t request_id,
                               std::uint32_t layer,
                               std::span<const std::uint32_t> experts,
                               std::span<const float> xs) {
    Message m = expert_message(MsgType::kExpertCallBatch, request_id, layer,
                               static_cast<std::uint32_t>(experts.size()),
                               std::vector<float>(xs.begin(), xs.end()));
    m.ids.assign(experts.begin(), experts.end());
    return m;
}

Message make_expert_out_batch(std::uint64_t request_id, std::uint32_t layer,
                              std::uint32_t n, std::vector<float> ds) {
    return expert_message(MsgType::kExpertOutBatch, request_id, layer, n,
                          std::move(ds));
}

void encode(const Message& m, std::string& out) {
    const std::uint32_t nf = static_cast<std::uint32_t>(m.data.size());
    // A kExpertCallBatch's ids follow its floats as u32 (i#1186), as do
    // a kTextInfo's and a kTextEncode's (i#1621) and the edit kinds'
    // (i#1626); its token holds their count, so the frame length says
    // where they end.
    const bool with_ids = carries_ids(static_cast<std::uint16_t>(m.type));
    const std::uint32_t ni =
        with_ids ? static_cast<std::uint32_t>(m.ids.size()) : 0u;
    const std::uint32_t frame_len = kHeaderBytes + nf * 4u + ni * 4u;
    put_u32(out, frame_len);
    put_u16(out, static_cast<std::uint16_t>(m.type));
    put_u16(out, 0);  // flags
    put_u64(out, m.request_id);
    put_u32(out, m.position);
    put_u32(out, with_ids ? ni : static_cast<std::uint32_t>(m.token));
    put_u32(out, nf);
    if (nf > 0) {
        out.append(reinterpret_cast<const char*>(m.data.data()),
                   static_cast<std::size_t>(nf) * 4u);
    }
    for (const std::uint32_t id : with_ids ? std::span(m.ids)
                                           : std::span<const std::uint32_t>()) {
        put_u32(out, id);
    }
}

Decode decode(std::string& buf, Message& out, std::string& err) {
    return decode(buf, out, err,
                  (kMaxFrameBytes - kHeaderBytes) / sizeof(float));
}

Decode decode(std::string& buf, Message& out, std::string& err,
              std::uint32_t max_floats) {
    const std::uint64_t cap = std::min<std::uint64_t>(
        kMaxFrameBytes,
        kHeaderBytes + std::uint64_t{max_floats} * sizeof(float));
    if (buf.size() < 4) {
        return Decode::kIncomplete;
    }
    const std::uint32_t frame_len = get_u32(buf.data());
    if (frame_len < kHeaderBytes || frame_len > cap) {
        err = "pipeline: bad frame length";
        return Decode::kError;
    }
    if (buf.size() < 4u + frame_len) {
        return Decode::kIncomplete;
    }
    if (!parse_payload(buf.data() + 4, frame_len, out)) {
        err = "pipeline: malformed frame";
        return Decode::kError;
    }
    buf.erase(0, 4u + frame_len);
    return Decode::kComplete;
}

std::uint32_t max_frame_bytes() { return kMaxFrameBytes; }

bool write_all(int fd, std::span<const char> bytes) {
    std::size_t off = 0;
    while (off < bytes.size()) {
        int flags = 0;
#ifdef MSG_NOSIGNAL
        flags = MSG_NOSIGNAL;
#endif
        const ssize_t w =
            ::send(fd, bytes.data() + off, bytes.size() - off, flags);
        if (w < 0) {
            if (errno == EINTR) {
                continue;
            }
            return false;
        }
        if (w == 0) {
            return false;
        }
        off += static_cast<std::size_t>(w);
    }
    return true;
}

bool write_message(int fd, const Message& m) {
    std::string frame;
    encode(m, frame);
    return write_all(fd, std::span<const char>(frame.data(),
                                               frame.size()));
}

ReadResult read_message(int fd, Message& out) {
    return read_message(fd, out,
                        (kMaxFrameBytes - kHeaderBytes) / sizeof(float));
}

ReadResult read_message(int fd, Message& out, std::uint32_t max_floats) {
    const std::uint64_t cap = std::min<std::uint64_t>(
        kMaxFrameBytes,
        kHeaderBytes + std::uint64_t{max_floats} * sizeof(float));
    char lenb[4];
    const ssize_t g = read_some(fd, lenb, 4);
    if (g == 0) {
        return ReadResult::kEof;  // clean close at a frame boundary
    }
    if (g < 0) {
        // A recv timeout (SO_RCVTIMEO) surfaces as EAGAIN/EWOULDBLOCK;
        // report it distinctly (kTimeout) so a caller can tell a stalled
        // peer from a broken one. Both are terminal for the connection:
        // a partial frame may have been consumed, so the caller must
        // reconnect, not re-read.
        return (errno == EAGAIN || errno == EWOULDBLOCK)
                   ? ReadResult::kTimeout
                   : ReadResult::kError;
    }
    if (g != 4) {
        return ReadResult::kError;  // truncated length prefix
    }
    const std::uint32_t frame_len = get_u32(lenb);
    if (frame_len < kHeaderBytes || frame_len > cap) {
        return ReadResult::kError;
    }
    std::string payload(frame_len, '\0');
    const ssize_t p = read_some(fd, payload.data(), frame_len);
    if (p != static_cast<ssize_t>(frame_len)) {
        if (p < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            return ReadResult::kTimeout;
        }
        return ReadResult::kError;  // close mid-frame is an error
    }
    if (!parse_payload(payload.data(), frame_len, out)) {
        return ReadResult::kError;
    }
    return ReadResult::kOk;
}

}  // namespace locus::pipeline
