#include <cstdlib>
#include <string>

#include "catch_amalgamated.hpp"
#include "locus/backend/metal/matvec.hpp"
#include "locus/backend/variants.hpp"
#include "locus/image/seq_dispatch.hpp"

using locus::backend::Ops;
using locus::backend::SeqKind;
using locus::image::with_seq;

namespace {

/** A fake Seq: `on` says whether its device is present. */
template <int Id>
struct Fake {
    static inline bool on = true;
    static bool available() { return on; }
    static constexpr int id = Id;
};
using Vk = Fake<1>;
using Mt = Fake<2>;
using Cu = Fake<3>;

/** @returns the id of the Seq with_seq picked, or 0 for none. */
int pick(SeqKind kind, const char* env) {
    Ops op{};
    op.seq = kind;
    return with_seq<Vk, Mt, Cu>(op, env, []<class Seq>() {
               return Seq::id;
           }).value_or(0);
}

}  // namespace

TEST_CASE("with_seq picks the Seq the ops tag names", "[seq-dispatch]") {
    CHECK(pick(SeqKind::kNone, nullptr) == 0);
    CHECK(pick(SeqKind::kVulkan, nullptr) == 1);
    CHECK(pick(SeqKind::kMetal, nullptr) == 2);
    CHECK(pick(SeqKind::kCuda, nullptr) == 3);
}

TEST_CASE("with_seq stays per op when the device is absent",
          "[seq-dispatch]") {
    Mt::on = false;
    CHECK(pick(SeqKind::kMetal, nullptr) == 0);
    CHECK(pick(SeqKind::kCuda, nullptr) == 3);
    Mt::on = true;
}

TEST_CASE("a model's GPU switch affects only that model",
          "[seq-dispatch]") {
    ::setenv("LOCUS_TEST_A_GPU", "0", 1);
    ::unsetenv("LOCUS_TEST_B_GPU");
    CHECK(pick(SeqKind::kMetal, "LOCUS_TEST_A_GPU") == 0);
    CHECK(pick(SeqKind::kMetal, "LOCUS_TEST_B_GPU") == 2);
    CHECK(pick(SeqKind::kMetal, nullptr) == 2);
    ::setenv("LOCUS_TEST_A_GPU", "1", 1);
    CHECK(pick(SeqKind::kMetal, "LOCUS_TEST_A_GPU") == 2);
    ::unsetenv("LOCUS_TEST_A_GPU");
}

TEST_CASE("the image ops tables carry their Seq tag", "[seq-dispatch]") {
    CHECK(locus::backend::vulkan_image_ops().seq == SeqKind::kVulkan);
    CHECK(locus::backend::metal::image_ops().seq == SeqKind::kMetal);
    CHECK(locus::backend::cuda_image_ops().seq == SeqKind::kCuda);
}
