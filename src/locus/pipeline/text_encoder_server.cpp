#include "locus/pipeline/text_encoder_server.hpp"

#include <cstddef>
#include <cstdio>
#include <exception>

#include "locus/pipeline/message.hpp"
#include "locus/pipeline/text_encoder_client.hpp"

namespace locus::pipeline {

std::uint64_t serve_text_encode(const image::LocalTextEncoder& enc, int fd) {
    const TextInfo info{enc.is_dev(), enc.n_embd(), enc.n_layers(),
                        static_cast<std::uint32_t>(enc.pad())};
    // A request holds its taps and the prompt packed 4 bytes a u32: a
    // longer frame is refused unread (i#850).
    const std::uint32_t max_in = 2 + kMaxTextTaps + kMaxPromptBytes / 4 + 1;
    std::uint64_t served = 0;
    for (;;) {
        Message in;
        if (read_message(fd, in, max_in) != ReadResult::kOk) {
            return served;  // closed, timed out, or a broken frame
        }
        if (in.type == MsgType::kTextInfo && in.ids.empty() &&
            in.data.empty()) {
            if (!write_message(fd, make_text_info(info))) return served;
            continue;
        }
        auto req = parse_text_encode(in);
        if (req && !text_rows_fit(req->max_length,
                                  static_cast<std::uint32_t>(req->taps.size()),
                                  info.n_embd)) {
            req.reset();  // its reply would not fit a frame
        }
        if (!req) {
            std::fprintf(stderr,
                         "serve_text_encode: bad request (type %u, %zu "
                         "ids): closing\n",
                         static_cast<unsigned>(in.type), in.ids.size());
            return served;
        }
        Message out;
        out.type = MsgType::kTextRows;
        out.request_id = in.request_id;
        out.position = req->max_length;
        try {
            out.data = enc.encode(req->prompt, req->max_length, req->taps);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "serve_text_encode: %s: closing\n",
                         e.what());
            return served;
        }
        if (!write_message(fd, out)) return served;
        ++served;
    }
}

}  // namespace locus::pipeline
