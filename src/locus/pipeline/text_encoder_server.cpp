#include "locus/pipeline/text_encoder_server.hpp"

#include <cstddef>
#include <cstdio>
#include <exception>
#include <stdexcept>
#include <string>
#include <utility>

#include "locus/pipeline/message.hpp"

namespace locus::pipeline {

namespace {

class Flux2Service final : public TextEncodeService {
  public:
    explicit Flux2Service(const image::LocalTextEncoder& enc) : enc_(enc) {}
    TextInfo info() const override {
        return {enc_.is_dev() ? TextKind::kFlux2Dev : TextKind::kFlux2Klein,
                enc_.n_embd(), enc_.n_layers(),
                static_cast<std::uint32_t>(enc_.pad()), false};
    }
    std::uint64_t row_floats(const TextRequest& r) const override {
        return r.rule == TextRule::kFlux2
                   ? std::uint64_t{r.taps.size()} * enc_.n_embd()
                   : 0;
    }
    std::vector<float> encode(const TextRequest& r) const override {
        return enc_.encode(r.prompt, r.max_length, r.taps);
    }

  private:
    const image::LocalTextEncoder& enc_;
};

class T5Service final : public TextEncodeService {
  public:
    T5Service(const image::LocalT5Encoder& enc, const backend::Ops& op)
        : enc_(enc), op_(op) {}
    TextInfo info() const override {
        return {TextKind::kT5, enc_.width(), enc_.layers(), 0, false};
    }
    std::uint64_t row_floats(const TextRequest& r) const override {
        return r.rule == TextRule::kPixArt || r.rule == TextRule::kFlux1
                   ? enc_.width()
                   : 0;
    }
    std::vector<float> encode(const TextRequest& r) const override {
        auto rows = enc_.encode({&r.prompt, 1},
                                static_cast<image::T5Prompt>(r.rule),
                                r.max_length, op_);
        return std::move(rows[0]);
    }

  private:
    const image::LocalT5Encoder& enc_;
    const backend::Ops& op_;
};

class QwenImage21Service final : public TextEncodeService {
  public:
    QwenImage21Service(const image::LocalQwenImage21Encoder& enc,
                       const backend::Ops& op)
        : enc_(enc), op_(op) {}
    TextInfo info() const override {
        return {TextKind::kQwenImage21, enc_.n_embd(), enc_.n_layers(), 0,
                enc_.has_vision()};
    }
    image::QwenImage21EditRows encode_edit(
        const TextEditRequest& r) const override {
        // Refused after tokenizing, before the tower or the LM runs.
        return enc_.encode_edit(r.prompt, r.images, op_, r.max_length);
    }
    std::uint64_t row_floats(const TextRequest& r) const override {
        return r.rule == TextRule::kQwenImage21 ? enc_.n_embd() : 0;
    }
    std::vector<float> encode(const TextRequest& r) const override {
        // Refused after tokenizing, before the LM runs (i#1626).
        return enc_.encode(r.prompt, r.max_length);
    }

  private:
    const image::LocalQwenImage21Encoder& enc_;
    const backend::Ops& op_;
};

/** Answers one kTextEncodeEdit. @returns false when the connection
 *  ends (the reason on stderr). */
bool serve_edit(const TextEncodeService& svc, const TextInfo& info, int fd,
                const Message& in) {
    const auto req = parse_text_encode_edit(in);
    if (!info.vision || !req ||
        req->max_length > edit_rows_cap(info.n_embd)) {
        std::fprintf(stderr,
                     "serve_text_encode: bad edit request (%zu ids; no "
                     "vision tower here, bad sizes, or rows past a "
                     "frame): closing\n",
                     in.ids.size());
        return false;
    }
    Message out;
    out.type = MsgType::kTextRowsEdit;
    out.request_id = in.request_id;
    try {
        auto rows = svc.encode_edit(*req);
        out.data = std::move(rows.rows);
        out.ids = std::move(rows.pads);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "serve_text_encode: %s: closing\n", e.what());
        return false;
    }
    out.position = static_cast<std::uint32_t>(out.data.size() / info.n_embd);
    if (out.data.size() % info.n_embd != 0 || out.position == 0 ||
        out.position > req->max_length) {
        std::fprintf(stderr,
                     "serve_text_encode: the edit gave %zu floats, not 1 "
                     "to %u rows of %u: closing\n",
                     out.data.size(), static_cast<unsigned>(req->max_length),
                     static_cast<unsigned>(info.n_embd));
        return false;
    }
    out.token = static_cast<tok::TokenId>(out.ids.size());
    return write_message(fd, out);
}

}  // namespace

image::QwenImage21EditRows TextEncodeService::encode_edit(
    const TextEditRequest& /*r*/) const {
    throw std::invalid_argument("this text encoder does not edit");
}

std::unique_ptr<TextEncodeService> qwen_image_21_service(
    const image::LocalQwenImage21Encoder& enc, const backend::Ops& op) {
    return std::make_unique<QwenImage21Service>(enc, op);
}

std::unique_ptr<TextEncodeService> flux2_service(
    const image::LocalTextEncoder& enc) {
    return std::make_unique<Flux2Service>(enc);
}

std::unique_ptr<TextEncodeService> t5_service(const image::LocalT5Encoder& enc,
                                              const backend::Ops& op) {
    return std::make_unique<T5Service>(enc, op);
}

std::uint64_t serve_text_encode(const TextEncodeService& svc, int fd) {
    const TextInfo info = svc.info();
    // A request holds its rule, its taps and the prompt packed 4 bytes a
    // u32: a longer frame is refused unread (i#850). An encoder that
    // edits also takes the images' bytes, up to a whole frame.
    const std::uint32_t max_in =
        info.vision ? max_frame_bytes() / 4
                    : 3 + kMaxTextTaps + kMaxPromptBytes / 4 + 1;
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
        if (in.type == MsgType::kTextEncodeEdit) {
            if (!serve_edit(svc, info, fd, in)) return served;
            ++served;
            continue;
        }
        auto req = parse_text_encode(in);
        const std::uint64_t per_row = req ? svc.row_floats(*req) : 0;
        if (!req || per_row == 0 || !text_rows_fit(req->max_length, per_row)) {
            std::fprintf(stderr,
                         "serve_text_encode: bad request (type %u, %zu "
                         "ids; another rule, or rows past a frame): "
                         "closing\n",
                         static_cast<unsigned>(in.type), in.ids.size());
            return served;
        }
        Message out;
        out.type = MsgType::kTextRows;
        out.request_id = in.request_id;
        try {
            out.data = svc.encode(*req);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "serve_text_encode: %s: closing\n",
                         e.what());
            return served;
        }
        out.position = static_cast<std::uint32_t>(out.data.size() / per_row);
        if (out.data.size() % per_row != 0 || out.position == 0 ||
            out.position > req->max_length) {
            std::fprintf(stderr,
                         "serve_text_encode: the encoder gave %zu floats, "
                         "not 1 to %u rows of %llu: closing\n",
                         out.data.size(),
                         static_cast<unsigned>(req->max_length),
                         static_cast<unsigned long long>(per_row));
            return served;
        }
        if (!write_message(fd, out)) return served;
        ++served;
    }
}

std::uint64_t serve_text_encode(const image::LocalTextEncoder& enc, int fd) {
    return serve_text_encode(*flux2_service(enc), fd);
}

}  // namespace locus::pipeline
