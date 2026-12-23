#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "locus/image/flux2_text_encoder.hpp"
#include "locus/pipeline/message.hpp"

namespace locus::pipeline {

/**
 * A remote image text encoder's metadata (i#1621), sent at connect so
 * the image server runs its load checks without the text GGUF. On the
 * wire, a kTextInfo's ids: kTextInfoVersion, dev (1) or klein (0),
 * n_embd, n_layers, pad id.
 */
struct TextInfo {
    bool dev = false;
    std::uint32_t n_embd = 0;
    std::uint32_t n_layers = 0;
    std::uint32_t pad = 0;
};

/** The kTextInfo layout this build speaks. */
inline constexpr std::uint32_t kTextInfoVersion = 1;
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
    std::string prompt;
    std::uint32_t max_length = 0;
    std::vector<std::uint32_t> taps;
};

/** @returns Whether a kTextRows of max_length x n_taps x n_embd floats
 *  fits in one frame (max_frame_bytes); 4096 x 16 x 5120 does not. */
bool text_rows_fit(std::uint32_t max_length, std::uint32_t n_taps,
                   std::uint32_t n_embd);

/** @returns A kTextEncode for one prompt. */
Message make_text_encode(std::string_view prompt, std::uint32_t max_length,
                         std::span<const std::uint32_t> taps);
/** @returns The request in a kTextEncode, or nullopt when malformed or
 *  over the k* limits above. */
std::optional<TextRequest> parse_text_encode(const Message& m);

/**
 * FLUX.2's text encoder on another host: a locus-text-encoder
 * (i#1621). Each encode connects, runs the key handshake when a key is
 * set, sends the prompt, reads the rows and closes, so several image
 * servers can share one encoder (it serves them one at a time) and a
 * lost encoder fails only the requests that need it.
 */
class RemoteTextEncoder final : public image::Flux2TextEncoder {
  public:
    /**
     * Connects once to read the encoder's metadata.
     *
     * @param key The shared key (read_key_file), or empty for none.
     * @param timeout_ms How long one encode may take before it fails
     *     (the connect, the key handshake, which waits while the
     *     encoder serves others, then each read).
     * @throws std::runtime_error when the encoder cannot be reached or
     *     answers with no valid metadata.
     */
    RemoteTextEncoder(std::string host, int port, std::string key,
                      int timeout_ms);

    bool is_dev() const override { return info_.dev; }
    std::uint32_t n_embd() const override { return info_.n_embd; }
    std::uint32_t n_layers() const override { return info_.n_layers; }
    /** @returns "host:port", for messages. */
    const std::string& address() const { return addr_; }

    std::vector<float> encode(std::string_view prompt,
                              std::uint32_t max_length,
                              std::span<const std::uint32_t> taps)
        const override;

  private:
    /** @returns A connected socket past the handshake; throws
     *  std::runtime_error. */
    int dial() const;

    std::string host_, key_, addr_;
    int port_ = 0;
    int timeout_ms_ = 0;
    TextInfo info_;
};

}  // namespace locus::pipeline
