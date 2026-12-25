#pragma once

#include <string_view>

namespace locus::server {

/** The model a /v1/images/generations request runs on (i#1759). */
enum class ImageModel {
    kNone,       ///< no image model loaded, or none takes it: a 503
    kNotLoaded,  ///< the request names a model that is not loaded: a 400
    kIdeogram46,
    kQwen21,
    kFlux2,
    kHidream,
    kQwenImage,
    kFlux,
    kPixart,
    kJanus,
};

/** Which generation pipelines are loaded. */
struct ImageLoaded {
    bool ideogram46 = false;
    bool qwen21 = false;
    bool flux2 = false;
    bool hidream = false;
    bool qwen_image = false;
    bool flux = false;
    bool pixart = false;
    bool janus = false;  ///< Janus-Pro with its VQ16 image decoder
};

/**
 * Picks the generation model. A `model` that starts with a model's
 * prefix names it (the first match in priority order, so
 * "qwen-image-2.1" names Qwen-Image 2.1, not Qwen-Image): that model,
 * or kNotLoaded when it is not loaded (i#1793). Any other name, or
 * none, goes to the first loaded model that takes unnamed requests
 * (most do when Janus is not loaded; HiDream-O1 only when no other
 * image model is).
 *
 * @param model The request's `model`, or "" when it has none or the
 *     body is not JSON.
 * @returns The model; kNone (a 503) when none is loaded or none takes
 *     it; kNotLoaded (a 400).
 */
ImageModel pick_image_model(std::string_view model, const ImageLoaded& on);

/** The model a /v1/images/edits request runs on (i#1759). */
enum class EditModel {
    kNone,       ///< no edit model loaded, or none takes it: a 503
    kNotLoaded,  ///< the request names a model that is not loaded: a 400
    kIdeogram46,
    kFlux2,
    kQwen21,
    kHidream,
    kQwenEdit,
    kFluxKontext,
};

/** Which edit pipelines are loaded (each able to edit). */
struct EditLoaded {
    bool ideogram46 = false;    ///< Ideogram 4.6 with its VAE encoder
    bool flux2 = false;         ///< FLUX.2 klein with its VAE encoder
    bool qwen21 = false;        ///< Qwen-Image 2.1 with its vision tower
    bool hidream = false;       ///< HiDream-O1 with its vision tower
    bool qwen_edit = false;     ///< Qwen-Image-Edit
    bool flux_kontext = false;  ///< FLUX.1 Kontext
};

/**
 * Picks the edit model, by the same rules: a named model first in
 * priority order, else the first that takes unnamed edits (the first
 * three when HiDream-O1's tower is not loaded; HiDream-O1 when no
 * other edit model is; then Qwen-Image-Edit, then FLUX.1 Kontext).
 *
 * Qwen-Image-Edit and FLUX.1 Kontext have no prefix: no name picks
 * them, and they take what is left.
 *
 * @param model The request's `model`, or "" (none, or not JSON).
 * @returns The model; kNone (a 503) when none is loaded or none takes
 *     it; kNotLoaded (a 400) for a named model that cannot edit here.
 */
EditModel pick_edit_model(std::string_view model, const EditLoaded& on);

}  // namespace locus::server
