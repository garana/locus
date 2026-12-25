#include "locus/server/image_routes.hpp"

#include <array>
#include <cstddef>
#include <string_view>

namespace locus::server {

namespace {

/** One route: the model, whether it is loaded, the prefix that names
 *  it, and whether it takes a request that names no loaded model. */
template <typename Model>
struct Route {
    Model model;
    bool loaded;
    std::string_view prefix;
    bool takes_unnamed;
};

/**
 * Nothing loaded: none (a 503). Else a name that starts with a row's
 * prefix picks the first such row, loaded or not (i#1793): a row that
 * is not loaded gives not_loaded (a 400), never another model. Else
 * the first loaded row that takes unnamed requests, or none.
 */
template <typename Model, std::size_t N>
Model pick(std::string_view name, const std::array<Route<Model>, N>& table,
           Model none, Model not_loaded) {
    bool any = false;
    for (const auto& r : table) {
        any = any || r.loaded;
    }
    if (!any) {
        return none;
    }
    for (const auto& r : table) {
        // An empty prefix (Janus, Qwen-Image-Edit, Kontext) names no one.
        if (!r.prefix.empty() && name.starts_with(r.prefix)) {
            return r.loaded ? r.model : not_loaded;
        }
    }
    for (const auto& r : table) {
        if (r.loaded && r.takes_unnamed) {
            return r.model;
        }
    }
    return none;
}

}  // namespace

ImageModel pick_image_model(std::string_view model, const ImageLoaded& on) {
    // Most take every request when Janus is not loaded; HiDream-O1 only
    // when no other image model is. A longer prefix comes first where
    // one holds another ("qwen-image-2.1" before "qwen", "flux2" before
    // "flux").
    const bool others = on.qwen_image || on.flux || on.flux2 || on.qwen21 ||
                        on.ideogram46 || on.pixart || on.janus;
    using M = ImageModel;
    const std::array<Route<M>, 8> table{{
        {M::kIdeogram46, on.ideogram46, "ideogram", !on.janus},
        {M::kQwen21, on.qwen21, "qwen-image-2.1", !on.janus},
        {M::kFlux2, on.flux2, "flux2", !on.janus},
        {M::kHidream, on.hidream, "hidream", !others},
        {M::kQwenImage, on.qwen_image, "qwen", !on.janus},
        {M::kFlux, on.flux, "flux", !on.janus},
        {M::kPixart, on.pixart, "pixart", !on.janus},
        {M::kJanus, on.janus, "", true},
    }};
    return pick(model, table, M::kNone, M::kNotLoaded);
}

EditModel pick_edit_model(std::string_view model, const EditLoaded& on) {
    // The first three take every edit when HiDream-O1's tower is not
    // loaded; HiDream-O1 when no other edit model is; then
    // Qwen-Image-Edit and FLUX.1 Kontext take what is left.
    const bool others = on.qwen_edit || on.flux_kontext || on.qwen21 ||
                        on.flux2 || on.ideogram46;
    using M = EditModel;
    const std::array<Route<M>, 6> table{{
        {M::kIdeogram46, on.ideogram46, "ideogram", !on.hidream},
        {M::kFlux2, on.flux2, "flux2", !on.hidream},
        {M::kQwen21, on.qwen21, "qwen-image-2.1", !on.hidream},
        {M::kHidream, on.hidream, "hidream", !others},
        {M::kQwenEdit, on.qwen_edit, "", true},
        {M::kFluxKontext, on.flux_kontext, "", true},
    }};
    return pick(model, table, M::kNone, M::kNotLoaded);
}

}  // namespace locus::server
