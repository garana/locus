#include <string>
#include <vector>

#include "catch_amalgamated.hpp"
#include "locus/server/image_routes.hpp"

using locus::server::EditLoaded;
using locus::server::EditModel;
using locus::server::ImageLoaded;
using locus::server::ImageModel;

namespace {

// The reference: the dispatch blocks of handle_images and handle_edits
// in src/locus/server/server.cpp at main 08e801a1, copied as they were
// (the parse in each block became `model`, a loaded pipeline a flag).
// A routing change must edit this copy on purpose.

bool starts(const std::string& m, const char* p) {
    return m.rfind(p, 0) == 0;
}

ImageModel reference_image(const std::string& model, const ImageLoaded& on) {
    const bool ideogram46_ = on.ideogram46, qwen21_ = on.qwen21,
               flux2_ = on.flux2, hidream_ = on.hidream,
               qwen_image_ = on.qwen_image, flux_ = on.flux,
               pixart_ = on.pixart;
    const bool vq16_ = on.janus, janus_ = on.janus;
    if (ideogram46_) {
        const bool named = starts(model, "ideogram");
        if (named || !vq16_ || !janus_) return ImageModel::kIdeogram46;
    }
    if (qwen21_) {
        const bool named = starts(model, "qwen-image-2.1");
        if (named || !vq16_ || !janus_) return ImageModel::kQwen21;
    }
    if (flux2_) {
        const bool named = starts(model, "flux2");
        if (named || !vq16_ || !janus_) return ImageModel::kFlux2;
    }
    if (hidream_) {
        const bool named = starts(model, "hidream");
        if (named || (!qwen_image_ && !flux_ && !flux2_ && !qwen21_ &&
                      !ideogram46_ && !pixart_ && !(vq16_ && janus_))) {
            return ImageModel::kHidream;
        }
    }
    if (qwen_image_) {
        const bool named = starts(model, "qwen");
        if (named || !vq16_ || !janus_) return ImageModel::kQwenImage;
    }
    if (flux_) {
        const bool named = starts(model, "flux");
        if (named || !vq16_ || !janus_) return ImageModel::kFlux;
    }
    if (pixart_) {
        const bool named = starts(model, "pixart");
        if (named || !vq16_ || !janus_) return ImageModel::kPixart;
    }
    if (!vq16_ || !janus_) return ImageModel::kNone;  // the 503
    return ImageModel::kJanus;
}

EditModel reference_edit(const std::string& model, const EditLoaded& on) {
    const bool ideogram46_edits = on.ideogram46;
    const bool flux2_edits = on.flux2;
    const bool qwen21_edits = on.qwen21;
    const bool hidream_vision_ = on.hidream;
    const bool qwen_edit_ = on.qwen_edit;
    const bool flux_may_edit = on.flux_kontext;  // flux_ && may_edit()
    if (ideogram46_edits) {
        const bool named = starts(model, "ideogram");
        if (named || !hidream_vision_) return EditModel::kIdeogram46;
    }
    if (flux2_edits) {
        const bool named = starts(model, "flux2");
        if (named || !hidream_vision_) return EditModel::kFlux2;
    }
    if (qwen21_edits) {
        const bool named = starts(model, "qwen-image-2.1");
        if (named || !hidream_vision_) return EditModel::kQwen21;
    }
    if (hidream_vision_) {
        const bool named = starts(model, "hidream");
        if (named || (!qwen_edit_ && !flux_may_edit && !qwen21_edits &&
                      !flux2_edits && !ideogram46_edits)) {
            return EditModel::kHidream;
        }
    }
    if (qwen_edit_) return EditModel::kQwenEdit;
    if (!flux_may_edit) return EditModel::kNone;  // the 503
    return EditModel::kFluxKontext;
}

// Every prefix a route reads, names that hold one prefix inside another
// ("qwen-image-2.1" starts with "qwen", "flux2" with "flux"), an
// unknown name and none ("": no model, or a body that is not JSON).
const std::vector<std::string> kNames = {
    "",           "ideogram-4.6", "qwen-image-2.1", "qwen-image",
    "qwen",       "flux2-klein",  "flux1-dev",      "flux",
    "hidream-o1", "pixart-sigma", "janus-pro",      "other"};

}  // namespace

TEST_CASE("image routes: the generation table equals main's blocks",
          "[server][image_routes]") {
    for (unsigned bits = 0; bits < (1u << 8); ++bits) {
        ImageLoaded on;
        on.ideogram46 = bits & 1u;
        on.qwen21 = bits & 2u;
        on.flux2 = bits & 4u;
        on.hidream = bits & 8u;
        on.qwen_image = bits & 16u;
        on.flux = bits & 32u;
        on.pixart = bits & 64u;
        on.janus = bits & 128u;
        for (const auto& name : kNames) {
            CAPTURE(bits, name);
            CHECK(locus::server::pick_image_model(name, on) ==
                  reference_image(name, on));
        }
    }
}

TEST_CASE("image routes: the edit table equals main's blocks",
          "[server][image_routes]") {
    for (unsigned bits = 0; bits < (1u << 6); ++bits) {
        EditLoaded on;
        on.ideogram46 = bits & 1u;
        on.flux2 = bits & 2u;
        on.qwen21 = bits & 4u;
        on.hidream = bits & 8u;
        on.qwen_edit = bits & 16u;
        on.flux_kontext = bits & 32u;
        for (const auto& name : kNames) {
            CAPTURE(bits, name);
            CHECK(locus::server::pick_edit_model(name, on) ==
                  reference_edit(name, on));
        }
    }
}

TEST_CASE("image routes: a few picks by hand", "[server][image_routes]") {
    ImageLoaded both;
    both.qwen21 = true;
    both.qwen_image = true;
    both.janus = true;
    // The longer prefix wins where one holds the other.
    CHECK(locus::server::pick_image_model("qwen-image-2.1", both) ==
          ImageModel::kQwen21);
    CHECK(locus::server::pick_image_model("qwen-image", both) ==
          ImageModel::kQwenImage);
    // With Janus loaded an unnamed request goes to Janus.
    CHECK(locus::server::pick_image_model("", both) == ImageModel::kJanus);
    // Nothing loaded: the 503.
    CHECK(locus::server::pick_image_model("flux", ImageLoaded{}) ==
          ImageModel::kNone);
    CHECK(locus::server::pick_edit_model("", EditLoaded{}) ==
          EditModel::kNone);
}
