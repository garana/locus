#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "locus/image/flux2_text_encoder.hpp"
#include "locus/image/qwen_image_21_text_encoder.hpp"
#include "locus/image/t5_text_encoder.hpp"
#include "locus/pipeline/message.hpp"

namespace locus::pipeline {

/** Which text encoder a locus-text-encoder serves. */
enum class TextKind : std::uint32_t {
    kFlux2Klein = 0,  ///< FLUX.2 klein's Qwen3 (i#1621)
    kFlux2Dev = 1,    ///< FLUX.2 dev's Mistral (i#1621)
    kT5 = 2,          ///< T5-XXL, for PixArt and FLUX.1 (i#1626)
    /** Qwen-Image 2.1's Qwen3-VL language model (i#1626), by its GGUF's
     *  general.name (image::kQwenImage21TextName). */
    kQwenImage21 = 3,
};

/** Which prompt rule a kTextEncode asks for. */
enum class TextRule : std::uint32_t {
    kFlux2 = 0,   ///< the FLUX.2 encoder's own template, with taps
    kPixArt = 1,  ///< image::T5Prompt::kPixArt
    kFlux1 = 2,   ///< image::T5Prompt::kFlux1
    /** Qwen-Image 2.1's text to image: one row per id after the system
     *  part, unpadded (at most max_length). */
    kQwenImage21 = 3,
};

/**
 * A remote image text encoder's metadata (i#1621), sent at connect so
 * the image server runs its load checks without the text GGUF. On the
 * wire, a kTextInfo's ids: kTextInfoVersion, kind, n_embd, n_layers,
 * pad id (0 for T5).
 */
struct TextInfo {
    TextKind kind = TextKind::kFlux2Klein;
    std::uint32_t n_embd = 0;
    std::uint32_t n_layers = 0;
    std::uint32_t pad = 0;
};

/** The kTextInfo layout this build speaks: 2 added the kind (and T5),
 *  the request's rule and the reply's row count (i#1626). */
inline constexpr std::uint32_t kTextInfoVersion = 2;
/** The longest prompt a kTextEncode carries, in bytes. */
inline constexpr std::uint32_t kMaxPromptBytes = 1u << 20;
/** The most taps a kTextEncode carries. */
inline constexpr std::uint32_t kMaxTextTaps = 16;
/** The longest max_length a kTextEncode asks for. */
inline constexpr std::uint32_t kMaxTextLength = 4096;

/** @returns The encoder's kTextInfo reply. */
Message make_text_info(const TextInfo& info);
/** @returns info from a kTextInfo reply, or nullopt when malformed or
 *  of another version. */
std::optional<TextInfo> parse_text_info(const Message& m);

/** A decoded kTextEncode. */
struct TextRequest {
    TextRule rule = TextRule::kFlux2;
    std::string prompt;
    std::uint32_t max_length = 0;
    std::vector<std::uint32_t> taps;  ///< empty for the T5 rules
};

/** @returns Whether a kTextRows of max_length rows of row_floats floats
 *  fits in one frame (max_frame_bytes). */
bool text_rows_fit(std::uint32_t max_length, std::uint64_t row_floats);

/** @returns Whether max_length x n_taps x n_embd floats fit one frame;
 *  4096 x 16 x 5120 does not. */
inline bool text_rows_fit(std::uint32_t max_length, std::uint32_t n_taps,
                          std::uint32_t n_embd) {
    return text_rows_fit(max_length, std::uint64_t{n_taps} * n_embd);
}

/**
 * @returns A kTextEncode: position = max_length, ids = rule, tap count
 *     k, k taps, the prompt's byte length, its UTF-8 bytes packed 4 a
 *     u32 LE.
 */
Message make_text_encode(const TextRequest& r);
/** As make_text_encode, with rule kFlux2. */
Message make_text_encode(std::string_view prompt, std::uint32_t max_length,
                         std::span<const std::uint32_t> taps);
/** @returns The request in a kTextEncode, or nullopt when malformed or
 *  over the k* limits above. */
std::optional<TextRequest> parse_text_encode(const Message& m);

/**
 * A link to a locus-text-encoder (i#1621): its metadata, read once at
 * construction, and requests. Each request connects, runs the key
 * handshake when a key is set, sends its prompts, reads one kTextRows
 * per prompt and closes, so several image servers can share one
 * encoder (it serves them one at a time) and a lost encoder fails only
 * the requests that need it.
 */
class TextEncoderLink {
  public:
    /**
     * Connects once to read the encoder's metadata.
     *
     * @param key The shared key (read_key_file), or empty for none.
     * @param timeout_ms How long one request may take before it fails
     *     (the connect, the key handshake, which waits while the
     *     encoder serves others, then each read).
     * @throws std::runtime_error when the encoder cannot be reached or
     *     answers with no valid metadata.
     */
    TextEncoderLink(std::string host, int port, std::string key,
                    int timeout_ms);

    const TextInfo& info() const { return info_; }
    /** @returns "host:port", for messages. */
    const std::string& address() const { return addr_; }

    /**
     * Sends the requests on one connection, in order.
     *
     * @param row_floats Each reply row's floats.
     * @returns Each request's rows (at most its max_length rows).
     * @throws std::invalid_argument when a reply could not fit a frame,
     *     std::runtime_error on a failed or wrong reply.
     */
    std::vector<std::vector<float>> request(
        std::span<const TextRequest> requests,
        std::uint64_t row_floats) const;

  private:
    /** @returns A connected socket past the handshake; throws
     *  std::runtime_error. */
    int dial() const;

    std::string host_, key_, addr_;
    int port_ = 0;
    int timeout_ms_ = 0;
    TextInfo info_;
};

/** FLUX.2's text encoder on another host (i#1621). */
class RemoteTextEncoder final : public image::Flux2TextEncoder {
  public:
    /** As TextEncoderLink's; also throws std::runtime_error when the
     *  encoder is not a FLUX.2 one. */
    RemoteTextEncoder(std::string host, int port, std::string key,
                      int timeout_ms);

    bool is_dev() const override;
    std::uint32_t n_embd() const override { return link_.info().n_embd; }
    std::uint32_t n_layers() const override {
        return link_.info().n_layers;
    }
    const std::string& address() const { return link_.address(); }

    std::vector<float> encode(std::string_view prompt,
                              std::uint32_t max_length,
                              std::span<const std::uint32_t> taps)
        const override;

  private:
    TextEncoderLink link_;
};

/** Qwen-Image 2.1's text encoder on another host, for text to image
 *  (i#1626). */
class RemoteQwenImage21Encoder final : public image::QwenImage21TextEncoder {
  public:
    /** As TextEncoderLink's; also throws std::runtime_error when the
     *  encoder is not Qwen-Image 2.1's. */
    RemoteQwenImage21Encoder(std::string host, int port, std::string key,
                             int timeout_ms);

    std::uint32_t n_embd() const override { return link_.info().n_embd; }
    const std::string& address() const { return link_.address(); }

    /** At most kMaxTextLength rows. */
    std::vector<float> encode(std::string_view prompt) const override;

  private:
    TextEncoderLink link_;
};

/** T5-XXL on another host, for PixArt and FLUX.1 (i#1626). */
class RemoteT5Encoder final : public image::T5TextEncoder {
  public:
    /** As TextEncoderLink's; also throws std::runtime_error when the
     *  encoder is not a T5 one. */
    RemoteT5Encoder(std::string host, int port, std::string key,
                    int timeout_ms);

    std::uint32_t width() const override { return link_.info().n_embd; }
    const std::string& address() const { return link_.address(); }

    /** All the prompts go on one connection, so a pair (PixArt's
     *  negative prompt) is encoded in one turn of the encoder. */
    std::vector<std::vector<float>> encode(
        std::span<const std::string> prompts, image::T5Prompt rule,
        std::uint32_t max_length, const backend::Ops& op) const override;

  private:
    TextEncoderLink link_;
};

}  // namespace locus::pipeline
