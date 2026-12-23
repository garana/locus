#pragma once

#include <cstdint>

#include "locus/image/flux2_text_encoder.hpp"

namespace locus::pipeline {

/**
 * Serves a remote image text encoder's connection (i#1621) until the
 * peer closes it: a kTextInfo probe gets the encoder's metadata; a
 * kTextEncode gets a kTextRows with the prompt's rows, as
 * enc.encode gives them. Requests are answered one at a time, in order.
 *
 * Anything else ends the connection: another message kind, a malformed
 * request, one whose rows would not fit a frame (text_rows_fit), or one
 * the encoder refuses (taps past its layers, say; the
 * reason goes to stderr).
 *
 * @param fd A connected socket; the caller closes it.
 * @returns The number of prompts encoded.
 */
std::uint64_t serve_text_encode(const image::LocalTextEncoder& enc, int fd);

}  // namespace locus::pipeline
