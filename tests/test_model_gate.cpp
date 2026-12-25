#include <atomic>
#include <chrono>
#include <functional>
#include <thread>
#include <vector>

#include "catch_amalgamated.hpp"
#include "locus/server/model_gate.hpp"

using locus::server::GateBudget;
using locus::server::ModelGate;
using Outcome = locus::server::ModelGate::Outcome;
using namespace std::chrono_literals;

namespace {

/** Spins until pred() holds, failing after 5 s. */
void wait_until(const std::function<bool()>& pred) {
    const auto end = std::chrono::steady_clock::now() + 5s;
    while (!pred()) {
        REQUIRE(std::chrono::steady_clock::now() < end);
        std::this_thread::sleep_for(1ms);
    }
}

}  // namespace

TEST_CASE("model gate: no waiters is a try-lock", "[server][model_gate]") {
    GateBudget budget(8);
    ModelGate gate(0, budget);
    Outcome out = Outcome::kGone;
    auto a = gate.acquire({}, out);
    CHECK(out == Outcome::kHeld);
    CHECK(a.held());
    auto b = gate.acquire({}, out);
    CHECK(out == Outcome::kBusy);
    CHECK_FALSE(b.held());
    CHECK(budget.used() == 1);  // the busy one gave its worker back
    a.reset();
    CHECK(budget.used() == 0);
    auto c = gate.acquire({}, out);
    CHECK(out == Outcome::kHeld);
}

TEST_CASE("model gate: N waiters wait, the next is busy",
          "[server][model_gate]") {
    GateBudget budget(8);
    ModelGate gate(2, budget);
    auto held = gate.hold();  // outside the budget, as the test seam
    std::atomic<int> served{0};
    std::vector<std::thread> waiters;
    for (int i = 0; i < 2; ++i) {
        waiters.emplace_back([&] {
            Outcome out = Outcome::kGone;
            auto l = gate.acquire({}, out, 5ms);
            if (out == Outcome::kHeld && l.held()) ++served;
        });
    }
    wait_until([&] { return gate.waiters() == 2; });
    CHECK(budget.used() == 2);
    Outcome out = Outcome::kHeld;
    auto third = gate.acquire({}, out);
    CHECK(out == Outcome::kBusy);
    CHECK_FALSE(third.held());
    CHECK(budget.used() == 2);
    held.reset();
    for (auto& t : waiters) t.join();
    CHECK(served == 2);  // one after the other
    CHECK(gate.waiters() == 0);
    CHECK(budget.used() == 0);
}

TEST_CASE("model gate: a waiter whose client left gives up",
          "[server][model_gate]") {
    GateBudget budget(8);
    ModelGate gate(2, budget);
    auto held = gate.hold();
    std::atomic<bool> alive{true};
    Outcome out = Outcome::kHeld;
    std::thread t([&] {
        auto l = gate.acquire([&] { return alive.load(); }, out, 5ms);
        CHECK_FALSE(l.held());
    });
    wait_until([&] { return gate.waiters() == 1; });
    alive = false;
    t.join();
    CHECK(out == Outcome::kGone);
    CHECK(gate.waiters() == 0);
    CHECK(budget.used() == 0);
}

// kub's review: the waiter caps are per model, so the budget bounds the
// workers all gates take together.
TEST_CASE("model gate: one budget bounds every gate",
          "[server][model_gate]") {
    GateBudget budget(3);
    ModelGate a(5, budget);
    ModelGate b(5, budget);
    Outcome out = Outcome::kGone;
    auto la = a.acquire({}, out);
    REQUIRE(out == Outcome::kHeld);
    std::thread waiter([&] {
        Outcome o = Outcome::kGone;
        auto l = a.acquire({}, o, 5ms);
        CHECK(o == Outcome::kHeld);
    });
    wait_until([&] { return a.waiters() == 1; });
    auto lb = b.acquire({}, out);
    REQUIRE(out == Outcome::kHeld);
    CHECK(budget.used() == 3);
    // Both gates have waiter room; the budget is spent.
    auto x = b.acquire({}, out);
    CHECK(out == Outcome::kBusy);
    auto y = a.acquire({}, out);
    CHECK(out == Outcome::kBusy);
    la.reset();
    waiter.join();
    lb.reset();
    CHECK(budget.used() == 0);
}

TEST_CASE("model gate: the budget leaves two workers",
          "[server][model_gate]") {
    CHECK(GateBudget::for_workers(8) == 6);
    CHECK(GateBudget::for_workers(3) == 1);
    CHECK(GateBudget::for_workers(1) == 1);
}
