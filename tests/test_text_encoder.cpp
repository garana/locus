// The remote image text encoder (i#1621): its messages, and a
// locus-text-encoder's serve loop against the in-process encoder over
// loopback TCP.

#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "catch_amalgamated.hpp"
#include "locus/backend/registry.hpp"
#include "locus/gguf/gguf.hpp"
#include "locus/image/flux2_pipeline.hpp"
#include "locus/image/flux2_text_encoder.hpp"
#include "locus/pipeline/handshake.hpp"
#include "locus/pipeline/message.hpp"
#include "locus/pipeline/net.hpp"
#include "locus/pipeline/text_encoder_client.hpp"
#include "locus/pipeline/text_encoder_server.hpp"

namespace {

namespace lp = locus::pipeline;
using locus::image::Flux2Pipeline;
using locus::image::LocalTextEncoder;

const std::string kDir = std::string(LOCUS_SOURCE_DIR) + "/tests/";

/**
 * A locus-text-encoder in a thread: it accepts on 127.0.0.1, runs the
 * key handshake when a key is set, and serves one connection at a time,
 * as tools/text_encoder_main.cpp does.
 */
class EncoderHost {
  public:
    EncoderHost(const LocalTextEncoder& enc, std::string key = {})
        : enc_(enc), key_(std::move(key)) {
        lfd_ = lp::listen_on("127.0.0.1", 0, &port_);
        REQUIRE(lfd_ >= 0);
        th_ = std::thread([this] { run(); });
    }
    ~EncoderHost() {
        stop_ = true;
        th_.join();
        ::close(lfd_);
    }
    int port() const { return port_; }
    /** @returns The connections served so far. */
    int served() const { return served_; }
    /** The next connection waits ms after its handshake, as a long
     *  encode would, while later ones queue in the backlog. */
    void busy_once(int ms) { busy_ms_ = ms; }

  private:
    void run() {
        while (!stop_) {
            const int fd = lp::accept_one(lfd_, nullptr, 50);
            if (fd < 0) continue;
            if (key_.empty() ||
                lp::handshake_accept(fd, key_, lp::kHandshakeTimeoutMs)) {
                if (const int ms = busy_ms_.exchange(0); ms > 0) {
                    std::this_thread::sleep_for(
                        std::chrono::milliseconds(ms));
                }
                lp::serve_text_encode(enc_, fd);
                ++served_;
            }
            ::close(fd);
        }
    }

    const LocalTextEncoder& enc_;
    std::string key_;
    int lfd_ = -1, port_ = 0;
    std::atomic<bool> stop_{false};
    std::atomic<int> served_{0}, busy_ms_{0};
    std::thread th_;
};

/** One encode in a thread; an exception lands in err, so a failure is a
 *  failed check, not a terminate. */
std::thread encode_async(const lp::RemoteTextEncoder& r, std::string prompt,
                         std::vector<std::uint32_t> taps,
                         std::vector<float>& out, std::string& err) {
    return std::thread([&r, prompt = std::move(prompt),
                        taps = std::move(taps), &out, &err] {
        try {
            out = r.encode(prompt, 32, taps);
        } catch (const std::exception& e) {
            err = e.what();
        }
    });
}

}  // namespace

TEST_CASE("text encoder messages round-trip", "[pipeline][text_encoder]") {
    const std::uint32_t taps[3] = {3, 6, 9};
    // Every byte count mod 4, a multi-byte UTF-8 prompt and an empty one.
    for (const std::string& prompt :
         {std::string(), std::string("a"), std::string("ab"),
          std::string("abc"), std::string("abcd"),
          std::string("Un zorro rojo en la nieve, \xc3\xb1" "and\xc3\xba")}) {
        int fds[2];
        REQUIRE(::socketpair(AF_UNIX, SOCK_STREAM, 0, fds) == 0);
        REQUIRE(lp::write_message(fds[0],
                                  lp::make_text_encode(prompt, 32, taps)));
        lp::Message in;
        REQUIRE(lp::read_message(fds[1], in) == lp::ReadResult::kOk);
        const auto r = lp::parse_text_encode(in);
        REQUIRE(r);
        CHECK(r->prompt == prompt);
        CHECK(r->max_length == 32);
        CHECK(r->taps == std::vector<std::uint32_t>{3, 6, 9});
        ::close(fds[0]);
        ::close(fds[1]);
    }
    const lp::TextInfo info{true, 5120, 40, 11};
    const auto got = lp::parse_text_info(lp::make_text_info(info));
    REQUIRE(got);
    CHECK(got->dev);
    CHECK(got->n_embd == 5120);
    CHECK(got->n_layers == 40);
    CHECK(got->pad == 11);

    SECTION("malformed requests are refused") {
        auto m = lp::make_text_encode("hello", 32, taps);
        m.ids.pop_back();  // the prompt's last word gone
        CHECK_FALSE(lp::parse_text_encode(m));
        m = lp::make_text_encode("hello", 1, taps);  // max_length < 2
        CHECK_FALSE(lp::parse_text_encode(m));
        m = lp::make_text_encode("hello", 32, {});  // no taps
        CHECK_FALSE(lp::parse_text_encode(m));
        m = lp::make_text_encode("hello", 32, taps);
        m.ids[0] = 100;  // more taps than ids
        CHECK_FALSE(lp::parse_text_encode(m));
        m = lp::make_text_info(info);
        m.ids[0] = lp::kTextInfoVersion + 1;
        CHECK_FALSE(lp::parse_text_info(m));
    }
}

// The remote rows are the local ones, bit for bit: the same code runs on
// the same weights, and the floats cross the wire as they are.
TEST_CASE("remote text encoder equals the local one",
          "[pipeline][text_encoder][flux2][e2e]") {
    const std::string klein_p = kDir + "models/flux2-klein-text-10l-bf16.gguf";
    const std::string dev_p = kDir + "models/flux2-dev-text-3l-q8_0.gguf";
    if (!std::filesystem::exists(klein_p) || !std::filesystem::exists(dev_p)) {
        SKIP("the flux2 klein and dev text GGUFs are absent; see "
             "scripts/image/convert-flux2.py --text-out");
    }
    const std::string prompt =
        "A red fox sitting in fresh snow, morning light";
    for (const bool dev : {false, true}) {
        const auto g = locus::gguf::GgufFile::open(dev ? dev_p : klein_p);
        const LocalTextEncoder local(g);
        const EncoderHost host(local, "a shared test key 0123456789abcdef");
        const lp::RemoteTextEncoder remote(
            "127.0.0.1", host.port(), "a shared test key 0123456789abcdef",
            60000);
        CHECK(remote.is_dev() == dev);
        CHECK(remote.n_embd() == local.n_embd());
        CHECK(remote.n_layers() == local.n_layers());
        const std::vector<std::uint32_t> taps =
            dev ? std::vector<std::uint32_t>{1, 2, 2}
                : std::vector<std::uint32_t>{3, 6, 9};
        const auto want = local.encode(prompt, 32, taps);
        const auto got = remote.encode(prompt, 32, taps);
        REQUIRE(got.size() == want.size());
        CHECK(got == want);

        SECTION("an encoder refusal fails the request, not the client") {
            // Taps past the encoder's layers: the client checks them.
            const std::vector<std::uint32_t> bad = {1, local.n_layers() + 1};
            CHECK_THROWS_AS(remote.encode(prompt, 32, bad),
                            std::invalid_argument);
            CHECK(remote.encode(prompt, 32, taps) == want);
        }
        SECTION("two clients at once are served one after the other") {
            std::vector<float> a, b;
            std::string err_a, err_b;
            auto ta = encode_async(remote, prompt, taps, a, err_a);
            auto tb =
                encode_async(remote, "a lighthouse at dusk", taps, b, err_b);
            ta.join();
            tb.join();
            CHECK(err_a.empty());
            CHECK(err_b.empty());
            CHECK(a == want);
            CHECK(b == local.encode("a lighthouse at dusk", 32, taps));
        }
    }
}

TEST_CASE("remote text encoder failures are clear errors",
          "[pipeline][text_encoder][flux2][e2e]") {
    const std::string path = kDir + "models/flux2-dev-text-3l-q8_0.gguf";
    if (!std::filesystem::exists(path)) {
        SKIP("flux2-dev-text-3l-q8_0.gguf absent; see scripts/image/"
             "convert-flux2.py --text-out --text-layers 3");
    }
    const auto g = locus::gguf::GgufFile::open(path);
    const LocalTextEncoder local(g);

    SECTION("nobody listening") {
        int port = 0;
        const int l = lp::listen_on("127.0.0.1", 0, &port);
        REQUIRE(l >= 0);
        ::close(l);  // a free port, now closed
        CHECK_THROWS_AS(lp::RemoteTextEncoder("127.0.0.1", port, "", 2000),
                        std::runtime_error);
    }
    SECTION("a wrong key") {
        const EncoderHost host(local, "the encoder's key 0123456789abcdef");
        CHECK_THROWS_AS(lp::RemoteTextEncoder("127.0.0.1", host.port(),
                                              "another key 0123456789abcdef",
                                              2000),
                        std::runtime_error);
    }
    SECTION("an encoder gone after connect") {
        auto host = std::make_unique<EncoderHost>(local);
        const lp::RemoteTextEncoder remote("127.0.0.1", host->port(), "",
                                           2000);
        host.reset();
        const std::uint32_t taps[2] = {1, 2};
        CHECK_THROWS_AS(remote.encode("a fox", 32, taps), std::runtime_error);
    }
    SECTION("a keyed request queued behind a long encode waits for it") {
        // Past the 5 s handshake deadline (kHandshakeTimeoutMs): the
        // queued client's handshake runs under its encode deadline.
        const std::string key = "the encoder's key 0123456789abcdef";
        EncoderHost host(local, key);
        const lp::RemoteTextEncoder remote("127.0.0.1", host.port(), key,
                                           30000);
        const std::vector<std::uint32_t> taps = {1, 2};
        const auto want = local.encode("a fox", 32, taps);
        host.busy_once(lp::kHandshakeTimeoutMs + 1000);
        std::vector<float> a, b;
        std::string err_a, err_b;
        auto ta = encode_async(remote, "a fox", taps, a, err_a);
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
        auto tb = encode_async(remote, "a fox", taps, b, err_b);
        // An image server starting now: its metadata probe queues too.
        std::string err_probe;
        try {
            const lp::RemoteTextEncoder late("127.0.0.1", host.port(), key,
                                             30000);
            CHECK(late.n_layers() == local.n_layers());
        } catch (const std::exception& e) {
            err_probe = e.what();
        }
        ta.join();
        tb.join();
        CHECK(err_a.empty());
        CHECK(err_b.empty());
        CHECK(err_probe.empty());
        CHECK(a == want);
        CHECK(b == want);
    }
    SECTION("rows past a frame are refused before the encode") {
        CHECK_FALSE(lp::text_rows_fit(4096, 16, 5120));
        CHECK(lp::text_rows_fit(512, 3, 5120));
        const EncoderHost host(local);
        const int fd = lp::connect_to("127.0.0.1", host.port(), 2000);
        REQUIRE(fd >= 0);
        lp::set_recv_timeout(fd, 5000);
        const std::uint32_t taps[16] = {1, 1, 1, 1, 1, 1, 1, 1,
                                        2, 2, 2, 2, 2, 2, 2, 2};
        REQUIRE(lp::write_message(fd, lp::make_text_encode("a", 4096, taps)));
        lp::Message in;
        CHECK(lp::read_message(fd, in) == lp::ReadResult::kEof);
        ::close(fd);
    }
    SECTION("a bad request ends the connection") {
        const EncoderHost host(local);
        const int fd = lp::connect_to("127.0.0.1", host.port(), 2000);
        REQUIRE(fd >= 0);
        lp::set_recv_timeout(fd, 5000);
        lp::Message bad;
        bad.type = lp::MsgType::kTextRows;  // a reply kind, as a request
        REQUIRE(lp::write_message(fd, bad));
        lp::Message in;
        CHECK(lp::read_message(fd, in) == lp::ReadResult::kEof);
        ::close(fd);
    }
}

// The image server's load checks run on the remote metadata: klein's
// encoder does not go with dev's DiT; the image with a remote encoder is
// the image with the local one.
TEST_CASE("flux2 pipeline with a remote text encoder",
          "[pipeline][text_encoder][flux2][e2e]") {
    const std::string text_p = kDir + "models/flux2-klein-text-10l-bf16.gguf";
    const std::string dit_p = kDir + "models/flux2-klein-1x1-bf16.gguf";
    const std::string vae_p = kDir + "models/flux2-klein-vae.gguf";
    const std::string dev_dit_p = kDir + "models/flux2-dev-1x1-q8_0.gguf";
    const std::string dev_vae_p = kDir + "models/flux2-dev-vae.gguf";
    for (const auto& p : {text_p, dit_p, vae_p, dev_dit_p, dev_vae_p}) {
        if (!std::filesystem::exists(p)) {
            SKIP(p + " absent; see scripts/image/convert-flux2.py");
        }
    }
    const auto tg = locus::gguf::GgufFile::open(text_p);
    const auto dg = locus::gguf::GgufFile::open(dit_p);
    const auto vg = locus::gguf::GgufFile::open(vae_p);
    const LocalTextEncoder local(tg);
    const EncoderHost host(local);
    const auto remote = [&] {
        return std::make_unique<lp::RemoteTextEncoder>("127.0.0.1",
                                                       host.port(), "", 60000);
    };

    const auto dev_dg = locus::gguf::GgufFile::open(dev_dit_p);
    const auto dev_vg = locus::gguf::GgufFile::open(dev_vae_p);
    CHECK_THROWS_AS(Flux2Pipeline::from_parts(remote(), dev_dg, dev_vg),
                    locus::gguf::Error);

    const auto lp_local = Flux2Pipeline::from_parts(tg, dg, vg);
    const auto lp_remote = Flux2Pipeline::from_parts(remote(), dg, vg);
    Flux2Pipeline::Request req;
    req.prompt = "A red fox sitting in fresh snow, morning light";
    req.width = 32;
    req.height = 32;
    req.steps = 1;
    req.max_sequence_length = 32;
    req.text_taps = {3, 6, 9};
    std::vector<float> noise(std::size_t{4} * lp_local->channels(), 0.25f);
    const auto& ops = locus::backend::best_backend().ops;
    CHECK(lp_remote->generate_from(noise, req, ops, {}) ==
          lp_local->generate_from(noise, req, ops, {}));
}
