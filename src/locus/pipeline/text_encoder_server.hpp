#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "locus/backend/registry.hpp"
#include "locus/image/flux2_text_encoder.hpp"
#include "locus/image/ideogram46_text_encoder.hpp"
#include "locus/image/qwen_image_21_text_encoder.hpp"
#include "locus/image/qwen_image_text_encoder.hpp"
#include "locus/image/t5_text_encoder.hpp"
#include "locus/pipeline/text_encoder_client.hpp"

namespace locus::pipeline {

/** The text encoder a locus-text-encoder serves. */
class TextEncodeService {
  public:
    virtual ~TextEncodeService() = default;
    /** @returns The metadata kTextInfo sends. */
    virtual TextInfo info() const = 0;
    /** @returns The floats of each reply row for r (taps x n_embd for
     *  FLUX.2, n_embd for T5), or 0 when this encoder refuses r's rule
     *  (T5's for a FLUX.2 encoder, say). */
    virtual std::uint64_t row_floats(const TextRequest& r) const = 0;
    /** @returns r's rows, at most r.max_length of row_floats(r) floats.
     *  @throws std::exception when the model refuses r. */
    virtual std::vector<float> encode(const TextRequest& r) const = 0;
    /** @returns An edit's rows (at most r.max_length) and image rows;
     *  called only when info().vision. The default throws
     *  std::invalid_argument. */
    virtual image::QwenImage21EditRows encode_edit(
        const TextEditRequest& r) const;
    /** @returns A Qwen-Image-Edit request's rows (rule kQwenEdit, at
     *  most r.max_length in all); called only when info().vision. The
     *  default throws std::invalid_argument. */
    virtual image::QwenEditRows encode_qwen_edit(
        const TextEditRequest& r) const;
    /** @returns The most rows one kTextRows chunk carries for a
     *  chunked rule (pipeline::chunk_rows; tests may force fewer). */
    virtual std::uint32_t chunk_rows(std::uint64_t row_floats) const;
};

/** @returns A service over a FLUX.2 encoder that must outlive it. */
std::unique_ptr<TextEncodeService> flux2_service(
    const image::LocalTextEncoder& enc);
/** @returns A service over T5 (outliving it), on the backend ops op. */
std::unique_ptr<TextEncodeService> t5_service(const image::LocalT5Encoder& enc,
                                              const backend::Ops& op);
/** @returns A service over Qwen-Image 2.1's text encoder (outliving
 *  it), for text to image and, with its vision tower, edits (the tower
 *  on the backend ops op). */
std::unique_ptr<TextEncodeService> qwen_image_21_service(
    const image::LocalQwenImage21Encoder& enc, const backend::Ops& op);
/** @returns A service over Qwen-Image's text encoder (outliving it),
 *  for text to image and, with its vision tower, Qwen-Image-Edit (the
 *  tower on the backend ops op). */
std::unique_ptr<TextEncodeService> qwen_image_service(
    const image::LocalQwenImageEncoder& enc, const backend::Ops& op);
/** @returns A service over Ideogram 4.6's text encoder (outliving it);
 *  chunk > 0 caps its reply chunks at chunk rows (tests). */
std::unique_ptr<TextEncodeService> ideogram46_service(
    const image::LocalIdeogram46Encoder& enc, std::uint32_t chunk = 0);

/**
 * Serves a remote image text encoder's connection (i#1621) until the
 * peer closes it: a kTextInfo probe gets the encoder's metadata; a
 * kTextEncode gets a kTextRows (position = its row count) with the
 * prompt's rows, as svc.encode gives them (for a chunked rule, as
 * several, each with token = the rows still to come); when
 * info().vision, a
 * kTextEncodeEdit gets a kTextRowsEdit (the rows and the image rows,
 * from svc.encode_edit). Requests are answered one at a time, in order.
 *
 * Anything else ends the connection: another message kind, a malformed
 * request, one of a rule this encoder does not serve, one whose rows
 * would not fit a frame (text_rows_fit), one the encoder refuses (taps
 * past its layers, say), or an encode that gives no rows or more than
 * max_length (the reason goes to stderr).
 *
 * @param fd A connected socket; the caller closes it.
 * @returns The number of prompts encoded.
 */
std::uint64_t serve_text_encode(const TextEncodeService& svc, int fd);

/** As serve_text_encode, over flux2_service(enc). */
std::uint64_t serve_text_encode(const image::LocalTextEncoder& enc, int fd);

}  // namespace locus::pipeline
