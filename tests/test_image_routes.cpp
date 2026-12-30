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

// i#1793 changes main's rule for named requests only: with any model
// loaded, a name that starts with a known prefix (the first in main's
// order) picks that model, or kNotLoaded when it is not loaded, never
// another one. Other names and "" go where main sent an unnamed request
// (main's blocks with model "", above).

ImageModel expected_image(const std::string& model, const ImageLoaded& on) {
    using M = ImageModel;
    const bool any = on.ideogram46 || on.qwen21 || on.flux2 || on.hidream ||
                     on.qwen_image || on.flux || on.pixart || on.janus;
    if (!any) return M::kNone;
    const struct {
        const char* prefix;
        bool loaded;
        M model;
    } named[] = {{"ideogram", on.ideogram46, M::kIdeogram46},
                 {"qwen-image-2.1", on.qwen21, M::kQwen21},
                 {"flux2", on.flux2, M::kFlux2},
                 {"hidream", on.hidream, M::kHidream},
                 {"qwen", on.qwen_image, M::kQwenImage},
                 {"flux", on.flux, M::kFlux},
                 {"pixart", on.pixart, M::kPixart}};
    for (const auto& n : named) {
        if (starts(model, n.prefix)) return n.loaded ? n.model : M::kNotLoaded;
    }
    // i#1816: with a model loaded, main's 503 becomes kNeedsName.
    const M r = reference_image("", on);
    return r == M::kNone ? M::kNeedsName : r;
}

EditModel expected_edit(const std::string& model, const EditLoaded& on) {
    using M = EditModel;
    const bool any = on.ideogram46 || on.flux2 || on.qwen21 || on.hidream ||
                     on.qwen_edit || on.flux_kontext;
    if (!any) return M::kNone;
    const struct {
        const char* prefix;
        bool loaded;
        M model;
    } named[] = {{"ideogram", on.ideogram46, M::kIdeogram46},
                 {"flux2", on.flux2, M::kFlux2},
                 {"qwen-image-2.1", on.qwen21, M::kQwen21},
                 {"hidream", on.hidream, M::kHidream}};
    for (const auto& n : named) {
        if (starts(model, n.prefix)) return n.loaded ? n.model : M::kNotLoaded;
    }
    // i#1816: with a model loaded, main's 503 becomes kNeedsName.
    const M r = reference_edit("", on);
    return r == M::kNone ? M::kNeedsName : r;
}

// Every prefix a route reads, names that hold one prefix inside another
// ("qwen-image-2.1" starts with "qwen", "flux2" with "flux"), an
// unknown name and none ("": no model, or a body that is not JSON).
const std::vector<std::string> kNames = {
    "",           "ideogram-4.6", "qwen-image-2.1", "qwen-image",
    "qwen",       "flux2-klein",  "flux1-dev",      "flux",
    "hidream-o1", "pixart-sigma", "janus-pro",      "other",
    "flux2-dev",  "qwen-image-edit"};

}  // namespace

TEST_CASE("image routes: the generation table follows main and i#1793",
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
            const ImageModel got = locus::server::pick_image_model(name, on);
            CHECK(got == expected_image(name, on));
            // Janus or a named row always takes an unnamed request.
            CHECK(got != ImageModel::kNeedsName);
        }
        for (const auto& n : locus::server::image_model_names(on)) {
            CAPTURE(bits);
            CHECK(!n.empty());
        }
    }
}

TEST_CASE("image routes: the edit table follows main and i#1793",
          "[server][image_routes]") {
    for (unsigned bits = 0; bits < (1u << 6); ++bits) {
        EditLoaded on;
        on.ideogram46 = bits & 1u;
        on.flux2 = bits & 2u;
        on.qwen21 = bits & 4u;
        on.hidream = bits & 8u;
        on.qwen_edit = bits & 16u;
        on.flux_kontext = bits & 32u;
        // kNeedsName exactly when HiDream-O1 and one of the first three
        // are loaded and neither Qwen-Image-Edit nor Kontext is.
        const bool needs = on.hidream &&
                           (on.ideogram46 || on.flux2 || on.qwen21) &&
                           !on.qwen_edit && !on.flux_kontext;
        for (const auto& name : kNames) {
            CAPTURE(bits, name);
            CHECK(locus::server::pick_edit_model(name, on) ==
                  expected_edit(name, on));
        }
        CAPTURE(bits);
        CHECK((locus::server::pick_edit_model("", on) ==
               EditModel::kNeedsName) == needs);
        const auto names = locus::server::edit_model_names(on);
        for (const auto& n : names) {
            CHECK(!n.empty());
        }
        if (needs) {
            CHECK(names.size() >= 2);
        }
    }
}

TEST_CASE("image routes: the needs-a-name 400 lists the loaded names",
          "[server][image_routes]") {
    using locus::server::edit_model_names;
    using locus::server::name_one_of;
    using locus::server::pick_edit_model;
    // i#1816: HiDream-O1 and FLUX.2 klein, no Qwen-Image-Edit or
    // Kontext: an unnamed edit is a 400 that lists both, a named one
    // runs.
    EditLoaded on;
    on.hidream = true;
    on.flux2 = true;
    CHECK(pick_edit_model("", on) == EditModel::kNeedsName);
    CHECK(pick_edit_model("dall-e-2", on) == EditModel::kNeedsName);
    CHECK(pick_edit_model("flux2-klein", on) == EditModel::kFlux2);
    CHECK(pick_edit_model("hidream-o1", on) == EditModel::kHidream);
    CHECK(name_one_of(edit_model_names(on)) ==
          R"(send a name that starts with "flux2" or "hidream")");
    // Three loaded: commas, then "or"; Qwen-Image-Edit, which has no
    // name, never shows.
    on.ideogram46 = true;
    CHECK(name_one_of(edit_model_names(on)) ==
          R"(send a name that starts with "ideogram", "flux2" or "hidream")");
    on.qwen_edit = true;
    CHECK(pick_edit_model("", on) == EditModel::kQwenEdit);
    CHECK(edit_model_names(on).size() == 3);
    CHECK(name_one_of({"flux"}) == R"(send a name that starts with "flux")");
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

TEST_CASE("image routes: a named model runs only on itself (i#1793)",
          "[server][image_routes]") {
    using locus::server::pick_edit_model;
    using locus::server::pick_image_model;
    // FLUX.2 and Ideogram 4.6, no Janus: both take unnamed requests, so
    // on main "flux2-klein" ran on Ideogram (the earlier row).
    ImageLoaded two;
    two.flux2 = true;
    two.ideogram46 = true;
    CHECK(pick_image_model("flux2-klein", two) == ImageModel::kFlux2);
    CHECK(pick_image_model("", two) == ImageModel::kIdeogram46);
    CHECK(pick_image_model("dall-e-3", two) == ImageModel::kIdeogram46);
    // A name whose model is not loaded is a 400, not a shorter prefix's
    // model: "qwen-image-2.1" with only Qwen-Image (main ran it on
    // Qwen-Image), "flux2-klein" with only FLUX.1, "hidream-o1".
    ImageLoaded qwen;
    qwen.qwen_image = true;
    CHECK(pick_image_model("qwen-image-2.1", qwen) == ImageModel::kNotLoaded);
    CHECK(pick_image_model("qwen-image", qwen) == ImageModel::kQwenImage);
    ImageLoaded flux;
    flux.flux = true;
    CHECK(pick_image_model("flux2-klein", flux) == ImageModel::kNotLoaded);
    CHECK(pick_image_model("flux1-dev", flux) == ImageModel::kFlux);
    CHECK(pick_image_model("hidream-o1", flux) == ImageModel::kNotLoaded);
    // Nothing loaded stays the 503, named or not.
    CHECK(pick_image_model("flux2-klein", ImageLoaded{}) == ImageModel::kNone);
    // Edits: FLUX.2 and Qwen-Image 2.1, no HiDream-O1 tower.
    EditLoaded edits;
    edits.flux2 = true;
    edits.qwen21 = true;
    CHECK(pick_edit_model("qwen-image-2.1", edits) == EditModel::kQwen21);
    CHECK(pick_edit_model("", edits) == EditModel::kFlux2);
    CHECK(pick_edit_model("ideogram-4.6", edits) == EditModel::kNotLoaded);
    // Qwen-Image-Edit has no prefix: its name is unnamed, and goes to
    // the first model that takes unnamed edits.
    CHECK(pick_edit_model("qwen-image-edit", edits) == EditModel::kFlux2);
}

// i#1890: a request that names --image-model-name picks as the family
// id that name replaced in /v1/models.
TEST_CASE("image routes: a renamed image model picks as its family",
          "[server][image_routes]") {
    using locus::server::pick_edit_model;
    using locus::server::pick_image_model;
    using locus::server::pick_name;
    CHECK(pick_name("flux-klein", "flux-klein", "flux2-klein") ==
          "flux2-klein");
    CHECK(pick_name("pixart", "flux-klein", "flux2-klein") == "pixart");
    // No flag: every name passes as it is, the empty one too.
    CHECK(pick_name("x", "", "flux2-klein") == "x");
    CHECK(pick_name("", "", "flux2-klein").empty());
    // a: FLUX.2 named "flux-klein". The name alone hits FLUX.1's "flux"
    // row, which is not loaded: a 400. Mapped, it runs on FLUX.2.
    ImageLoaded flux2;
    flux2.flux2 = true;
    CHECK(pick_image_model("flux-klein", flux2) == ImageModel::kNotLoaded);
    CHECK(pick_image_model(pick_name("flux-klein", "flux-klein",
                                     "flux2-klein"),
                           flux2) == ImageModel::kFlux2);
    EditLoaded flux2_edit;
    flux2_edit.flux2 = true;
    CHECK(pick_edit_model(pick_name("flux-klein", "flux-klein",
                                    "flux2-klein"),
                          flux2_edit) == EditModel::kFlux2);
    // b: Janus-Pro and PixArt, PixArt named "turbo". The name alone has
    // no prefix and goes to Janus (with a 200); mapped, it runs on PixArt.
    ImageLoaded janus_pixart;
    janus_pixart.janus = true;
    janus_pixart.pixart = true;
    CHECK(pick_image_model("turbo", janus_pixart) == ImageModel::kJanus);
    CHECK(pick_image_model(pick_name("turbo", "turbo", "pixart"),
                           janus_pixart) == ImageModel::kPixart);
}
