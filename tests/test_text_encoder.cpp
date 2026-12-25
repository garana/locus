// The remote image text encoder (i#1621): its messages, and a
// locus-text-encoder's serve loop against the in-process encoder over
// loopback TCP.

#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "catch_amalgamated.hpp"
#include "json.hpp"
#include "locus/backend/registry.hpp"
#include "locus/gguf/gguf.hpp"
#include "locus/image/flux2_pipeline.hpp"
#include "locus/image/flux2_text_encoder.hpp"
#include "locus/image/flux_pipeline.hpp"
#include "locus/image/ideogram46_pipeline.hpp"
#include "locus/image/ideogram46_text_encoder.hpp"
#include "locus/image/pixart_pipeline.hpp"
#include "locus/image/qwen_image_21_pipeline.hpp"
#include "locus/image/qwen_image_21_text_encoder.hpp"
#include "locus/image/qwen_edit_pipeline.hpp"
#include "locus/image/qwen_image_pipeline.hpp"
#include "locus/image/qwen_image_text_encoder.hpp"
#include "locus/image/t5_text_encoder.hpp"
#include "locus/pipeline/handshake.hpp"
#include "locus/pipeline/handshake_gate.hpp"
#include "locus/pipeline/message.hpp"
#include "locus/pipeline/net.hpp"
#include "locus/pipeline/text_encoder_client.hpp"
#include "locus/pipeline/text_encoder_server.hpp"
#include "qwen_tiny.hpp"

namespace {

namespace lp = locus::pipeline;
using locus::image::Flux2Pipeline;
using locus::image::LocalTextEncoder;

const std::string kDir = std::string(LOCUS_SOURCE_DIR) + "/tests/";

std::vector<float> read_floats(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    REQUIRE(f.good());
    f.seekg(0, std::ios::end);
    std::vector<float> v(static_cast<std::size_t>(f.tellg()) / sizeof(float));
    f.seekg(0);
    f.read(reinterpret_cast<char*>(v.data()),
           static_cast<std::streamsize>(v.size() * sizeof(float)));
    return v;
}

/**
 * A locus-text-encoder in a thread: it accepts on 127.0.0.1 through a
 * HandshakeGate (the key handshake when a key is set) and serves one
 * connection at a time, as tools/text_encoder_main.cpp does.
 */
class EncoderHost {
  public:
    EncoderHost(const LocalTextEncoder& enc, std::string key = {})
        : EncoderHost(lp::flux2_service(enc), std::move(key)) {}
    EncoderHost(std::unique_ptr<lp::TextEncodeService> svc,
                std::string key = {})
        : svc_(std::move(svc)) {
        lfd_ = lp::listen_on("127.0.0.1", 0, &port_);
        REQUIRE(lfd_ >= 0);
        lp::HandshakeGateConfig cfg;
        cfg.key = std::move(key);
        cfg.name = "test encoder";
        gate_ = std::make_unique<lp::HandshakeGate>(lfd_, std::move(cfg));
        th_ = std::thread([this] { run(); });
    }
    ~EncoderHost() {
        stop_ = true;
        th_.join();
        gate_.reset();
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
            const int fd = gate_->pop(nullptr, 50);
            if (fd < 0) continue;
            if (const int ms = busy_ms_.exchange(0); ms > 0) {
                std::this_thread::sleep_for(std::chrono::milliseconds(ms));
            }
            lp::serve_text_encode(*svc_, fd);
            ++served_;
            ::close(fd);
        }
    }

    std::unique_ptr<lp::TextEncodeService> svc_;
    std::unique_ptr<lp::HandshakeGate> gate_;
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
    const lp::TextInfo info{lp::TextKind::kFlux2Dev, 5120, 40, 11, false};
    const auto got = lp::parse_text_info(lp::make_text_info(info));
    REQUIRE(got);
    CHECK(got->kind == lp::TextKind::kFlux2Dev);
    CHECK(got->n_embd == 5120);
    CHECK(got->n_layers == 40);
    CHECK(got->pad == 11);
    CHECK_FALSE(got->vision);

    // A T5 request: its rule, no taps, max_length 1 allowed.
    lp::TextRequest t5q;
    t5q.rule = lp::TextRule::kPixArt;
    t5q.prompt = "a fox";
    t5q.max_length = 120;
    const auto t5r = lp::parse_text_encode(lp::make_text_encode(t5q));
    REQUIRE(t5r);
    CHECK(t5r->rule == lp::TextRule::kPixArt);
    CHECK(t5r->prompt == "a fox");
    CHECK(t5r->max_length == 120);
    CHECK(t5r->taps.empty());

    SECTION("malformed requests are refused") {
        auto m = lp::make_text_encode("hello", 32, taps);
        m.ids.pop_back();  // the prompt's last word gone
        CHECK_FALSE(lp::parse_text_encode(m));
        m = lp::make_text_encode("hello", 1, taps);  // max_length < 2
        CHECK_FALSE(lp::parse_text_encode(m));
        m = lp::make_text_encode("hello", 32, {});  // FLUX.2 with no taps
        CHECK_FALSE(lp::parse_text_encode(m));
        m = lp::make_text_encode("hello", 32, taps);
        m.ids[1] = 100;  // more taps than ids
        CHECK_FALSE(lp::parse_text_encode(m));
        m = lp::make_text_encode("hello", 32, taps);
        m.ids[0] = 7;  // no such rule
        CHECK_FALSE(lp::parse_text_encode(m));
        lp::TextRequest t5_taps = t5q;
        t5_taps.taps = {1};  // a T5 rule with taps
        CHECK_FALSE(lp::parse_text_encode(lp::make_text_encode(t5_taps)));
        m = lp::make_text_info(info);
        m.ids[0] = lp::kTextInfoVersion + 1;
        CHECK_FALSE(lp::parse_text_info(m));
        m = lp::make_text_info(info);
        m.ids[1] = 6;  // no such kind
        CHECK_FALSE(lp::parse_text_info(m));
        lp::TextRequest qq;
        qq.rule = lp::TextRule::kQwenImage21;
        qq.prompt = "a fox";
        qq.max_length = 64;
        qq.taps = {1};  // Qwen-Image 2.1's rule with taps
        CHECK_FALSE(lp::parse_text_encode(lp::make_text_encode(qq)));
        // Ideogram's rules need taps; the edit rule rides only
        // kTextEncodeEdit; rule 9 does not exist.
        qq.rule = lp::TextRule::kIdeogram46Refs;
        const auto ideo = lp::parse_text_encode(lp::make_text_encode(qq));
        REQUIRE(ideo);
        CHECK(ideo->rule == lp::TextRule::kIdeogram46Refs);
        qq.taps.clear();
        CHECK_FALSE(lp::parse_text_encode(lp::make_text_encode(qq)));
        qq.rule = lp::TextRule::kQwenImage21Edit;
        CHECK_FALSE(lp::parse_text_encode(lp::make_text_encode(qq)));
        m = lp::make_text_encode(qq);
        m.ids[0] = 9;  // no such rule
        CHECK_FALSE(lp::parse_text_encode(m));
        CHECK(lp::chunk_rows(13 * 4096) == 1260);
        // Qwen-Image's rule: no taps; its edit rule only in an edit.
        qq.rule = lp::TextRule::kQwenImage;
        qq.taps.clear();
        CHECK(lp::parse_text_encode(lp::make_text_encode(qq)));
        qq.rule = lp::TextRule::kQwenEdit;
        CHECK_FALSE(lp::parse_text_encode(lp::make_text_encode(qq)));
    }

    SECTION("a Qwen-Image-Edit request round-trips, and bad ones are "
            "refused") {
        lp::TextEditRequest e;
        e.rule = lp::TextRule::kQwenEdit;
        e.prompt = "Make the sky purple.";
        e.negative = " ";
        e.plus = true;
        e.max_length = 3000;
        locus::image::Rgb8 img{56, 84, {}};
        img.rgb.resize(std::size_t{56} * 84 * 3);
        for (std::size_t i = 0; i < img.rgb.size(); ++i) {
            img.rgb[i] = static_cast<std::uint8_t>((i * 31 + 7) % 256);
        }
        e.images.push_back(img);
        const auto m = lp::make_text_encode_edit(e);
        CHECK(m.ids.size() == lp::text_encode_edit_ids(e));
        const auto back = lp::parse_text_encode_edit(m);
        REQUIRE(back);
        CHECK(back->rule == lp::TextRule::kQwenEdit);
        CHECK(back->prompt == e.prompt);
        REQUIRE(back->negative);
        CHECK(*back->negative == " ");
        CHECK(back->plus);
        CHECK(back->max_length == 3000);
        REQUIRE(back->images.size() == 1);
        CHECK(back->images[0].w == 56);
        CHECK(back->images[0].h == 84);
        CHECK(back->images[0].rgb == img.rgb);
        // No negative prompt, the plain template.
        e.negative.reset();
        e.plus = false;
        const auto plain = lp::parse_text_encode_edit(
            lp::make_text_encode_edit(e));
        REQUIRE(plain);
        CHECK_FALSE(plain->negative);
        CHECK_FALSE(plain->plus);
        // The layout: rule, n, h, w, plus, has_negative, two lengths.
        auto bad = lp::make_text_encode_edit(e);
        bad.ids[4] = 2;  // plus is 0 or 1
        CHECK_FALSE(lp::parse_text_encode_edit(bad));
        bad = lp::make_text_encode_edit(e);
        bad.ids[5] = 2;  // has_negative is 0 or 1
        CHECK_FALSE(lp::parse_text_encode_edit(bad));
        bad = lp::make_text_encode_edit(e);
        bad.ids[7] = 4;  // negative bytes without a negative prompt
        bad.ids.push_back(0);
        CHECK_FALSE(lp::parse_text_encode_edit(bad));
        bad = lp::make_text_encode_edit(e);
        bad.ids[2] = 85;  // h not a multiple of 28
        CHECK_FALSE(lp::parse_text_encode_edit(bad));
        bad = lp::make_text_encode_edit(e);
        bad.ids[2] = 28 * 4096;  // past 12845056 pixels
        CHECK_FALSE(lp::parse_text_encode_edit(bad));
        bad = lp::make_text_encode_edit(e);
        bad.ids.pop_back();  // a word short
        CHECK_FALSE(lp::parse_text_encode_edit(bad));
        // One image only.
        e.images.push_back(img);
        CHECK_FALSE(lp::parse_text_encode_edit(lp::make_text_encode_edit(e)));
    }

    SECTION("an edit request round-trips, and bad ones are refused") {
        lp::TextEditRequest e;
        e.prompt = "Make the sky purple";  // 19 bytes: a padded word
        e.max_length = 2000;
        for (const auto& [w, h] : {std::pair{256u, 288u}, {320u, 224u}}) {
            locus::image::Rgb8 img{w, h, {}};
            img.rgb.resize(std::size_t{w} * h * 3);
            for (std::size_t i = 0; i < img.rgb.size(); ++i) {
                img.rgb[i] = static_cast<std::uint8_t>((i * 97 + 5) % 256);
            }
            e.images.push_back(img);
        }
        int fds[2];
        REQUIRE(::socketpair(AF_UNIX, SOCK_STREAM, 0, fds) == 0);
        std::thread writer([&] {
            CHECK(lp::write_message(fds[0], lp::make_text_encode_edit(e)));
        });
        lp::Message in;
        REQUIRE(lp::read_message(fds[1], in) == lp::ReadResult::kOk);
        writer.join();
        ::close(fds[0]);
        ::close(fds[1]);
        const auto r = lp::parse_text_encode_edit(in);
        REQUIRE(r);
        CHECK(r->prompt == e.prompt);
        CHECK(r->max_length == 2000);
        REQUIRE(r->images.size() == 2);
        for (std::size_t i = 0; i < 2; ++i) {
            CHECK(r->images[i].w == e.images[i].w);
            CHECK(r->images[i].h == e.images[i].h);
            CHECK(r->images[i].rgb == e.images[i].rgb);
        }
        CHECK(in.ids.size() == lp::text_encode_edit_ids(e));

        auto m = lp::make_text_encode_edit(e);
        m.ids.pop_back();  // a word short
        CHECK_FALSE(lp::parse_text_encode_edit(m));
        m = lp::make_text_encode_edit(e);
        m.ids[2] = 290;  // h not a multiple of 32
        CHECK_FALSE(lp::parse_text_encode_edit(m));
        m = lp::make_text_encode_edit(e);
        m.ids[2] = 0x10000000;  // a huge side: the u64 sum disagrees
        m.ids[3] = 0x10000000;
        CHECK_FALSE(lp::parse_text_encode_edit(m));
        m = lp::make_text_encode_edit(e);
        m.ids[0] = static_cast<std::uint32_t>(lp::TextRule::kQwenImage21);
        CHECK_FALSE(lp::parse_text_encode_edit(m));  // another rule
        m = lp::make_text_encode_edit(e);
        m.ids[1] = 0;  // no images
        CHECK_FALSE(lp::parse_text_encode_edit(m));
        m = lp::make_text_encode_edit(e);
        m.position = 0;  // max_length 0
        CHECK_FALSE(lp::parse_text_encode_edit(m));
        // The plain kTextEncode refuses the edit rule.
        lp::TextRequest er;
        er.rule = lp::TextRule::kQwenImage21Edit;
        er.prompt = "x";
        er.max_length = 8;
        CHECK_FALSE(lp::parse_text_encode(lp::make_text_encode(er)));
        // Too big for a frame (10 x 3200 x 3200 x 3 B, 293 MiB): refused
        // from the sizes, before the bytes are looked at.
        lp::TextEditRequest huge;
        huge.prompt = "x";
        huge.images.resize(10);
        for (auto& img : huge.images) img.w = img.h = 3200;
        CHECK_THROWS_AS(lp::make_text_encode_edit(huge),
                        std::invalid_argument);
    }

    SECTION("Qwen-Image 2.1's kind and rule") {
        const lp::TextInfo qi{lp::TextKind::kQwenImage21, 4096, 36, 0, true};
        const auto q = lp::parse_text_info(lp::make_text_info(qi));
        REQUIRE(q);
        CHECK(q->kind == lp::TextKind::kQwenImage21);
        CHECK(q->vision);
        auto m = lp::make_text_info(qi);
        m.ids[5] = 2;  // the vision flag is 0 or 1
        CHECK_FALSE(lp::parse_text_info(m));
        lp::TextRequest qq;
        qq.rule = lp::TextRule::kQwenImage21;
        qq.prompt = "a fox";
        qq.max_length = lp::kMaxTextLength;
        const auto r = lp::parse_text_encode(lp::make_text_encode(qq));
        REQUIRE(r);
        CHECK(r->rule == lp::TextRule::kQwenImage21);
        CHECK(r->max_length == lp::kMaxTextLength);
        CHECK(r->taps.empty());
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
        // queued client waits under its encode deadline.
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
    SECTION("a silent peer does not hold a keyed client (i#1709)") {
        const std::string key = "the encoder's key 0123456789abcdef";
        EncoderHost host(local, key);
        const int silent = lp::connect_to("127.0.0.1", host.port(), 2000);
        REQUIRE(silent >= 0);
        const auto t0 = std::chrono::steady_clock::now();
        const lp::RemoteTextEncoder remote("127.0.0.1", host.port(), key,
                                           10000);
        // Served well under the silent peer's 5 s handshake deadline.
        CHECK(std::chrono::steady_clock::now() - t0 <
              std::chrono::milliseconds(2000));
        CHECK(remote.n_layers() == local.n_layers());
        ::close(silent);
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

// The remote T5 tests' deadline: one T5-XXL f16 encode takes about 85 s
// warm (185 s cold) on a 4-core SSE4 host, so 10 minutes, as the
// server's kTextEncoderTimeoutMs.
constexpr int kT5DeadlineMs = 600000;

// T5 for PixArt and FLUX.1 (i#1626): the remote rows are the local
// ones, bit for bit, for both prompt rules; PixArt's pair goes on one
// connection; a FLUX.2 encoder and a T5 one refuse each other's
// clients.
TEST_CASE("remote T5 equals the local one",
          "[pipeline][text_encoder][pixart][flux][e2e]") {
    const std::string t5_p = kDir + "models/t5-xxl-enc-f16.gguf";
    const std::string dev_p = kDir + "models/flux2-dev-text-3l-q8_0.gguf";
    if (!std::filesystem::exists(t5_p) || !std::filesystem::exists(dev_p)) {
        SKIP("t5-xxl-enc-f16.gguf or flux2-dev-text-3l-q8_0.gguf absent");
    }
    const auto g = locus::gguf::GgufFile::open(t5_p);
    const locus::image::LocalT5Encoder local(g);
    const auto& ops = locus::backend::best_backend().ops;
    const EncoderHost host(lp::t5_service(local, ops),
                           "a shared test key 0123456789abcdef");
    const lp::RemoteT5Encoder remote("127.0.0.1", host.port(),
                                     "a shared test key 0123456789abcdef",
                                     kT5DeadlineMs);
    CHECK(remote.width() == local.width());
    using locus::image::T5Prompt;

    // PixArt: unpadded rows; the prompt and the (empty) negative one.
    const std::string pair[2] = {"A Red Fox in fresh snow, morning light",
                                 ""};
    const auto want = local.encode(pair, T5Prompt::kPixArt, 120, ops);
    const auto got = remote.encode(pair, T5Prompt::kPixArt, 120, ops);
    REQUIRE(got.size() == 2);
    CHECK(got[0] == want[0]);
    CHECK(got[1] == want[1]);
    // PixArt's ids, as the pipeline gives them.
    CHECK(want[0].size() ==
          locus::image::PixArtPipeline::prompt_ids(local.tokenizer(), pair[0])
                  .size() *
              local.width());

    // FLUX.1: padded to max_length.
    const std::string one[1] = {"A red fox sitting in fresh snow"};
    const auto want1 = local.encode(one, T5Prompt::kFlux1, 24, ops);
    const auto got1 = remote.encode(one, T5Prompt::kFlux1, 24, ops);
    REQUIRE(got1.size() == 1);
    CHECK(got1[0].size() == std::size_t{24} * local.width());
    CHECK(got1[0] == want1[0]);

    SECTION("encoders refuse the other kind's clients") {
        CHECK_THROWS_AS(
            lp::RemoteTextEncoder("127.0.0.1", host.port(),
                                  "a shared test key 0123456789abcdef", 2000),
            std::runtime_error);
        const auto dg = locus::gguf::GgufFile::open(dev_p);
        const LocalTextEncoder dev(dg);
        const EncoderHost dev_host(dev);
        CHECK_THROWS_AS(
            lp::RemoteT5Encoder("127.0.0.1", dev_host.port(), "", 2000),
            std::runtime_error);
        // A T5 rule sent to the FLUX.2 encoder ends the connection.
        const int fd = lp::connect_to("127.0.0.1", dev_host.port(), 2000);
        REQUIRE(fd >= 0);
        lp::set_recv_timeout(fd, 5000);
        lp::TextRequest q;
        q.rule = lp::TextRule::kFlux1;
        q.prompt = "a fox";
        q.max_length = 8;
        REQUIRE(lp::write_message(fd, lp::make_text_encode(q)));
        lp::Message in;
        CHECK(lp::read_message(fd, in) == lp::ReadResult::kEof);
        ::close(fd);
    }
}

// PixArt's whole image with a remote T5 is the image with the local one,
// and the folder's t5encoder GGUF is skipped. One 512 x 512 step.
TEST_CASE("pixart pipeline with a remote T5",
          "[pipeline][text_encoder][pixart][e2e]") {
    namespace fs = std::filesystem;
    const fs::path models = kDir + "models";
    const char* parts[] = {"t5-xxl-enc-f16.gguf", "pixart-xl-2-512-f32.gguf",
                           "sd-vae-f32.gguf"};
    for (const char* p : parts) {
        if (!fs::exists(models / p)) {
            SKIP(std::string(p) + " absent");
        }
    }
    if (std::getenv("LOCUS_HEAVY_TESTS") == nullptr) {
        SKIP("two PixArt steps and VAE decodes at 512 x 512; set "
             "LOCUS_HEAVY_TESTS=1");
    }
    const fs::path d = fs::temp_directory_path() / "locus_pixart_remote_t5";
    fs::remove_all(d);
    fs::create_directories(d);
    for (const char* p : parts) {
        fs::create_symlink(fs::absolute(models / p), d / p);
    }
    const auto g = locus::gguf::GgufFile::open((models / parts[0]).string());
    const locus::image::LocalT5Encoder t5(g);
    const auto& ops = locus::backend::best_backend().ops;
    const EncoderHost host(lp::t5_service(t5, ops));
    const auto local = locus::image::PixArtPipeline::load_dir(d.string());
    const auto remote = locus::image::PixArtPipeline::load_dir(
        d.string(), std::make_unique<lp::RemoteT5Encoder>(
                        "127.0.0.1", host.port(), "", kT5DeadlineMs));
    CHECK(local->file_paths().size() == 3);
    CHECK(remote->file_paths().size() == 2);  // no t5encoder
    locus::image::PixArtPipeline::Request req;
    req.prompt = "A red fox sitting in fresh snow, morning light";
    req.negative_prompt = "blurry";
    req.steps = 1;
    req.seed = 7;
    CHECK(remote->generate(req, ops, {}) == local->generate(req, ops, {}));
    fs::remove_all(d);
}

// FLUX.1's golden (test_flux_pipeline.cpp's "flux pipeline matches
// diffusers") with a remote T5 is the local run's image, bit for bit;
// CLIP stays local. The two pipelines run one after the other, so the
// 12B DiT is loaded once at a time.
TEST_CASE("flux pipeline with a remote T5",
          "[pipeline][text_encoder][flux][e2e]") {
    namespace fs = std::filesystem;
    const fs::path models = kDir + "models/flux";
    for (const char* p : {"t5-xxl-enc-bf16.gguf", "clip-l.gguf",
                          "flux-kontext-dev-bf16.gguf", "flux-vae.gguf"}) {
        if (!fs::exists(models / p)) {
            SKIP(std::string(p) + " absent in " + models.string());
        }
    }
    if (std::getenv("LOCUS_HEAVY_TESTS") == nullptr) {
        SKIP("two FLUX.1 runs of the 12B DiT; set LOCUS_HEAVY_TESTS=1");
    }
    std::ifstream f(kDir + "golden/flux/pipeline.json");
    REQUIRE(f.good());
    const auto j = nlohmann::json::parse(f);
    locus::image::FluxPipeline::Request req;
    req.prompt = j["prompt"];
    req.width = j["width"];
    req.height = j["height"];
    req.steps = j["steps"];
    req.guidance = j["guidance"];
    req.max_sequence_length = j["max_sequence_length"];
    const auto latent = read_floats(kDir + "golden/flux/pipeline_in.f32");
    const auto& ops = locus::backend::best_backend().ops;
    std::vector<float> want;
    {
        const auto local = locus::image::FluxPipeline::load_dir(models);
        want = local->generate_from(latent, req, ops, nullptr);
    }
    const auto g =
        locus::gguf::GgufFile::open((models / "t5-xxl-enc-bf16.gguf").string());
    const locus::image::LocalT5Encoder t5(g);
    const EncoderHost host(lp::t5_service(t5, ops));
    const auto remote = locus::image::FluxPipeline::load_dir(
        models, std::make_unique<lp::RemoteT5Encoder>(
                    "127.0.0.1", host.port(), "", kT5DeadlineMs));
    CHECK(remote->file_paths().size() == 3);  // no t5encoder
    CHECK_THROWS_AS(remote->t5_ids(req.prompt, 8), std::logic_error);
    CHECK(remote->generate_from(latent, req, ops, nullptr) == want);
}

// Qwen-Image 2.1's text to image with a remote text encoder: the rows
// and the image are the local ones, bit for bit, on the small parts of
// test_qwen_image_21.cpp's golden (the encoder cut to 2 layers, the
// transformer to 2 blocks); the folder's qwen3vl GGUF is skipped, and
// the pipeline does not edit.
TEST_CASE("qwen image 21 with a remote text encoder",
          "[pipeline][text_encoder][qwen-image-21][e2e]") {
    namespace fs = std::filesystem;
    const fs::path models = kDir + "models";
    const char* parts[] = {"qwen-image-21-text-2l-bf16.gguf",
                           "qwen-image-21-2b-bf16.gguf",
                           "qwen-image-21-vae.gguf"};
    for (const char* p : parts) {
        if (!fs::exists(models / p)) {
            SKIP(std::string(p) + " absent");
        }
    }
    const auto tg = locus::gguf::GgufFile::open((models / parts[0]).string());
    const locus::image::LocalQwenImage21Encoder enc(tg);
    const auto& ops = locus::backend::best_backend().ops;
    const EncoderHost host(lp::qwen_image_21_service(enc, ops),
                           "a shared test key 0123456789abcdef");
    const lp::RemoteQwenImage21Encoder remote(
        "127.0.0.1", host.port(), "a shared test key 0123456789abcdef",
        60000);
    CHECK(remote.n_embd() == enc.n_embd());
    CHECK(remote.has_vision() == enc.has_vision());
    for (const char* prompt :
         {"A red fox in fresh snow, morning light", "", "a"}) {
        const auto want = enc.encode(prompt);
        CHECK(want.size() % enc.n_embd() == 0);
        CHECK(remote.encode(prompt) == want);
    }

    SECTION("the local encode caps a prompt as the remote link does") {
        // i#1674: the uncapped overload (the pipeline's) refuses over
        // 1 MiB before the tokenizer, and over 4096 rows before a layer.
        const std::string huge((1u << 20) + 1, 'a');
        CHECK_THROWS_WITH(enc.encode(huge),
                          Catch::Matchers::ContainsSubstring("over 1 MiB"));
        std::string many;
        for (int i = 0; i < 5000; ++i) many += " fox";
        CHECK_THROWS_WITH(
            enc.encode(many),
            Catch::Matchers::ContainsSubstring("past the limit of 4096"));
    }

    SECTION("a prompt past max_length is refused before the encode") {
        const std::string prompt = "A red fox in fresh snow, morning light";
        const std::size_t rows = enc.encode(prompt).size() / enc.n_embd();
        REQUIRE(rows > 3);
        CHECK_NOTHROW(enc.encode(prompt, static_cast<std::uint32_t>(rows)));
        // The refusal comes from the row count of prompt_ids, before
        // embed runs a layer.
        CHECK_THROWS_WITH(
            enc.encode(prompt, 3),
            Catch::Matchers::ContainsSubstring("past the limit of 3"));
        // Over the wire: the encoder closes the connection.
        const int fd = lp::connect_to("127.0.0.1", host.port(), 2000);
        REQUIRE(fd >= 0);
        lp::set_recv_timeout(fd, 5000);
        REQUIRE(lp::handshake_connect(fd, "a shared test key 0123456789abcdef",
                                      5000));
        lp::TextRequest q;
        q.rule = lp::TextRule::kQwenImage21;
        q.prompt = prompt;
        q.max_length = 3;
        REQUIRE(lp::write_message(fd, lp::make_text_encode(q)));
        lp::Message in;
        CHECK(lp::read_message(fd, in) == lp::ReadResult::kEof);
        ::close(fd);
        // The next client is served.
        CHECK(remote.encode("a") == enc.encode("a"));
    }

    SECTION("the pipeline's image") {
        const fs::path d =
            fs::temp_directory_path() / "locus_qwen21_remote_text";
        fs::remove_all(d);
        fs::create_directories(d);
        for (const char* p : parts) {
            fs::create_symlink(fs::absolute(models / p), d / p);
        }
        using locus::image::QwenImage21Pipeline;
        const auto local = QwenImage21Pipeline::load_dir(d.string());
        const auto far = QwenImage21Pipeline::load_dir(
            d.string(), std::make_unique<lp::RemoteQwenImage21Encoder>(
                            "127.0.0.1", host.port(),
                            "a shared test key 0123456789abcdef", 60000));
        CHECK(local->file_paths().size() == 3);
        CHECK(far->file_paths().size() == 2);  // no qwen3vl
        CHECK(far->may_edit() == local->may_edit());
        QwenImage21Pipeline::Request r;
        r.prompt = "A red fox in fresh snow, morning light";
        r.width = 96;
        r.height = 64;
        r.steps = 2;
        std::vector<float> noise(std::size_t{4} * 6 * 64);
        for (std::size_t i = 0; i < noise.size(); ++i) {
            noise[i] = static_cast<float>(static_cast<int>(i % 17) - 8) / 4.0f;
        }
        const auto& op = locus::backend::best_backend().ops;
        const auto want = local->generate_from(noise, r, op, {});
        REQUIRE(want.size() == std::size_t{4} * 64 * 96);
        CHECK(far->generate_from(noise, r, op, {}) == want);

        // Edits: the edit golden's inputs (test_qwen_image_21.cpp), two
        // references; the resized pixels cross the wire.
        if (local->may_edit()) {
            r.prompt = "Make the sky purple";
            const auto reference = [](std::uint32_t k, std::uint32_t side) {
                locus::image::Rgb8 im{side, side, {}};
                im.rgb.resize(std::size_t{side} * side * 3);
                for (std::uint32_t y = 0; y < side; ++y) {
                    for (std::uint32_t x = 0; x < side; ++x) {
                        for (std::uint32_t c = 0; c < 3; ++c) {
                            im.rgb[(std::size_t{y} * side + x) * 3 + c] =
                                static_cast<std::uint8_t>(
                                    (y * 7 + x * 13 + c * 61 + k * 37) %
                                    256);
                        }
                    }
                }
                return im;
            };
            const std::vector<locus::image::Rgb8> refs = {reference(1, 300),
                                                          reference(2, 270)};
            const auto want_edit = local->edit_from(noise, r, refs, 256, op,
                                                    {});
            REQUIRE(want_edit.size() == std::size_t{4} * 64 * 96);
            CHECK(far->edit_from(noise, r, refs, 256, op, {}) == want_edit);
        }
        fs::remove_all(d);
    }

    SECTION("edit rows equal the local ones, and bad edits are refused") {
        if (!enc.has_vision()) SKIP("the text GGUF has no vision tower");
        locus::image::Rgb8 img{256, 288, {}};  // w 256, h 288
        img.rgb.resize(std::size_t{256} * 288 * 3);
        for (std::size_t i = 0; i < img.rgb.size(); ++i) {
            img.rgb[i] = static_cast<std::uint8_t>((i * 31) % 251);
        }
        const std::vector<locus::image::Rgb8> one = {img};
        const auto want = enc.encode_edit("Make it red", one, ops);
        const auto got = remote.encode_edit("Make it red", one, ops);
        CHECK(got.rows == want.rows);
        CHECK(got.pads == want.pads);
        CHECK(got.pads.size() == std::size_t{(288 / 32) * (256 / 32)});
        // Before the tower: a too-long prompt for max_length.
        CHECK_THROWS_WITH(
            enc.encode_edit("Make it red", one, ops, 3),
            Catch::Matchers::ContainsSubstring("past the limit of 3"));
        // The client refuses what the tower would (sides not multiples
        // of 32, too few pixels, no images, more than 10).
        locus::image::Rgb8 odd{250, 288, {}};
        odd.rgb.resize(std::size_t{250} * 288 * 3);
        const std::vector<locus::image::Rgb8> bad = {odd};
        CHECK_THROWS_AS(remote.encode_edit("x", bad, ops),
                        std::invalid_argument);
        CHECK_THROWS_AS(remote.encode_edit("x", {}, ops),
                        std::invalid_argument);
        const std::vector<locus::image::Rgb8> eleven(11, img);
        CHECK_THROWS_AS(remote.encode_edit("x", eleven, ops),
                        std::invalid_argument);
        // A raw request whose sizes disagree with its bytes: the
        // encoder closes before decoding a pixel, then serves the next.
        lp::TextEditRequest q;
        q.prompt = "Make it red";
        q.max_length = 1000;
        q.images = one;
        auto m = lp::make_text_encode_edit(q);
        m.ids[2] = 320;  // h 320, but the bytes are for 288
        const int fd = lp::connect_to("127.0.0.1", host.port(), 2000);
        REQUIRE(fd >= 0);
        lp::set_recv_timeout(fd, 5000);
        REQUIRE(lp::handshake_connect(
            fd, "a shared test key 0123456789abcdef", 5000));
        REQUIRE(lp::write_message(fd, m));
        lp::Message in;
        CHECK(lp::read_message(fd, in) == lp::ReadResult::kEof);
        ::close(fd);
        CHECK(remote.encode_edit("Make it red", one, ops).rows == want.rows);
    }

    SECTION("encoders refuse the other kind's clients") {
        CHECK_THROWS_AS(
            lp::RemoteT5Encoder("127.0.0.1", host.port(),
                                "a shared test key 0123456789abcdef", 2000),
            std::runtime_error);
        CHECK_THROWS_AS(
            lp::RemoteTextEncoder("127.0.0.1", host.port(),
                                  "a shared test key 0123456789abcdef", 2000),
            std::runtime_error);
        const std::string dev_p =
            kDir + "models/flux2-dev-text-3l-q8_0.gguf";
        if (!fs::exists(dev_p)) {
            SKIP("flux2-dev-text-3l-q8_0.gguf absent");
        }
        const auto dg = locus::gguf::GgufFile::open(dev_p);
        const LocalTextEncoder dev(dg);
        const EncoderHost dev_host(dev);
        CHECK_THROWS_AS(lp::RemoteQwenImage21Encoder(
                            "127.0.0.1", dev_host.port(), "", 2000),
                        std::runtime_error);
        // Qwen-Image 2.1's rule sent to the FLUX.2 encoder ends the
        // connection.
        const int fd = lp::connect_to("127.0.0.1", dev_host.port(), 2000);
        REQUIRE(fd >= 0);
        lp::set_recv_timeout(fd, 5000);
        lp::TextRequest q;
        q.rule = lp::TextRule::kQwenImage21;
        q.prompt = "a fox";
        q.max_length = 8;
        REQUIRE(lp::write_message(fd, lp::make_text_encode(q)));
        lp::Message in;
        CHECK(lp::read_message(fd, in) == lp::ReadResult::kEof);
        ::close(fd);
    }
}

namespace {

/**
 * A fake Ideogram 4.6 encoder in a thread: it answers the probe with
 * its metadata (n_embd 8, 4 layers), then answers one encode with the
 * given chunks (row counts and their tokens), each row of taps x 8
 * zeros. For the client's chunk checks.
 */
class FakeChunker {
  public:
    struct Chunk {
        std::uint32_t rows;
        std::int32_t to_come;
    };
    explicit FakeChunker(std::vector<Chunk> chunks)
        : chunks_(std::move(chunks)) {
        lfd_ = lp::listen_on("127.0.0.1", 0, &port_);
        REQUIRE(lfd_ >= 0);
        th_ = std::thread([this] { run(); });
    }
    ~FakeChunker() {
        stop_ = true;
        th_.join();
        ::close(lfd_);
    }
    int port() const { return port_; }

  private:
    void run() {
        while (!stop_) {
            const int fd = lp::accept_one(lfd_, nullptr, 50);
            if (fd < 0) continue;
            lp::set_recv_timeout(fd, 5000);
            lp::Message in;
            while (lp::read_message(fd, in, 1u << 20) ==
                   lp::ReadResult::kOk) {
                if (in.type == lp::MsgType::kTextInfo) {
                    lp::write_message(
                        fd, lp::make_text_info({lp::TextKind::kIdeogram46, 8,
                                                4, 0, false}));
                    continue;
                }
                const auto q = lp::parse_text_encode(in);
                if (!q) break;
                for (const Chunk& c : chunks_) {
                    lp::Message out;
                    out.type = lp::MsgType::kTextRows;
                    out.position = c.rows;
                    out.token = c.to_come;
                    out.data.assign(std::size_t{c.rows} * q->taps.size() * 8,
                                    0.0f);
                    if (!lp::write_message(fd, out)) break;
                }
            }
            ::close(fd);
        }
    }

    std::vector<Chunk> chunks_;
    int lfd_ = -1, port_ = 0;
    std::atomic<bool> stop_{false};
    std::thread th_;
};

}  // namespace

// Ideogram 4.6 with a remote text encoder: rows of 13 taps come in
// chunks (forced to 4 rows here, so a prompt takes several); the rows
// and the images, with and without a reference, are the local ones,
// bit for bit, on the small parts of test_ideogram46_pipeline.cpp's
// golden (the encoder cut to 4 layers, the DiT to 2 blocks).
TEST_CASE("ideogram46 with a remote text encoder",
          "[pipeline][text_encoder][ideogram46][e2e]") {
    namespace fs = std::filesystem;
    const fs::path models = kDir + "models";
    const char* parts[] = {"ideogram46-text-4l-bf16.gguf",
                           "ideogram46-2b-bf16.gguf", "ideogram46-vae.gguf"};
    for (const char* p : parts) {
        if (!fs::exists(models / p)) {
            SKIP(std::string(p) + " absent");
        }
    }
    const auto tg = locus::gguf::GgufFile::open((models / parts[0]).string());
    const locus::image::LocalIdeogram46Encoder enc(tg);
    const EncoderHost host(lp::ideogram46_service(enc, 4),
                           "a shared test key 0123456789abcdef");
    const lp::RemoteIdeogram46Encoder remote(
        "127.0.0.1", host.port(), "a shared test key 0123456789abcdef",
        60000);
    CHECK(remote.n_embd() == enc.n_embd());
    CHECK(remote.n_layers() == enc.n_layers());
    const std::vector<std::uint32_t> taps = {1, 1, 1, 2, 2, 2, 3,
                                             3, 3, 4, 4, 4, 4};
    const std::string prompt =
        "A red fox reading a map, poster with the word ATLAS";
    for (const bool gen : {true, false}) {
        const auto want = enc.encode(prompt, gen, taps);
        const std::size_t rows = want.size() / (taps.size() * enc.n_embd());
        REQUIRE(rows > 8);  // three chunks of 4 or more
        CHECK(remote.encode(prompt, gen, taps) == want);
    }
    // A prompt of fewer rows than a chunk: one frame.
    CHECK(remote.encode("a", true, taps) == enc.encode("a", true, taps));

    SECTION("the pipeline's images") {
        const fs::path d = fs::temp_directory_path() / "locus_ideo_remote";
        fs::remove_all(d);
        fs::create_directories(d);
        for (const char* p : parts) {
            fs::create_symlink(fs::absolute(models / p), d / p);
        }
        using locus::image::Ideogram46Pipeline;
        const auto local = Ideogram46Pipeline::load_dir(d.string());
        const auto far = Ideogram46Pipeline::load_dir(
            d.string(), std::make_unique<lp::RemoteIdeogram46Encoder>(
                            "127.0.0.1", host.port(),
                            "a shared test key 0123456789abcdef", 60000));
        CHECK(local->file_paths().size() == 3);
        CHECK(far->file_paths().size() == 2);  // no qwen3vl
        Ideogram46Pipeline::Request req;
        req.prompt = prompt;
        req.width = 256;
        req.height = 256;
        req.steps = 2;
        req.text_taps = taps;
        std::vector<float> noise(std::size_t{16} * 16 * local->channels());
        std::uint32_t s = 4646;
        for (float& x : noise) {
            s = s * 1664525u + 1013904223u;
            x = (static_cast<float>(s >> 8) / 16777216.0f - 0.5f) * 2.0f;
        }
        const auto& op = locus::backend::best_backend().ops;
        const auto want = local->generate_from(noise, req, op, {});
        REQUIRE(want.size() == std::size_t{3} * 256 * 256);
        CHECK(far->generate_from(noise, req, op, {}) == want);
        if (local->may_edit()) {
            locus::image::Rgb8 img{256, 288, {}};
            img.rgb.resize(std::size_t{256} * 288 * 3);
            for (std::size_t i = 0; i < img.rgb.size(); ++i) {
                img.rgb[i] = static_cast<std::uint8_t>((i * 7 + 3) % 256);
            }
            const std::vector<Ideogram46Pipeline::Reference> refs = {
                local->encode_reference(img, op)};
            const auto want_edit = local->edit_from(noise, req, refs, op, {});
            CHECK(far->edit_from(noise, req, refs, op, {}) == want_edit);
        }
        fs::remove_all(d);
    }

    SECTION("bad requests are refused") {
        // Taps the model cannot give: refused by the client.
        const std::vector<std::uint32_t> past = {1, 5};
        const std::vector<std::uint32_t> down = {2, 1};
        CHECK_THROWS_AS(remote.encode(prompt, true, past),
                        std::invalid_argument);
        CHECK_THROWS_AS(remote.encode(prompt, true, down),
                        std::invalid_argument);
        CHECK_THROWS_AS(remote.encode("", true, taps), std::invalid_argument);
        // Past max_length: refused after tokenizing, before a layer.
        CHECK_THROWS_WITH(
            enc.encode(prompt, true, taps, 3),
            Catch::Matchers::ContainsSubstring("past the limit of 3"));
        const int fd = lp::connect_to("127.0.0.1", host.port(), 2000);
        REQUIRE(fd >= 0);
        lp::set_recv_timeout(fd, 5000);
        REQUIRE(lp::handshake_connect(
            fd, "a shared test key 0123456789abcdef", 5000));
        lp::TextRequest q;
        q.rule = lp::TextRule::kIdeogram46;
        q.prompt = prompt;
        q.max_length = 3;
        q.taps = taps;
        REQUIRE(lp::write_message(fd, lp::make_text_encode(q)));
        lp::Message in;
        CHECK(lp::read_message(fd, in) == lp::ReadResult::kEof);
        ::close(fd);
        CHECK(remote.encode("a", true, taps) == enc.encode("a", true, taps));
    }

    SECTION("the client checks the chunks") {
        const std::vector<std::uint32_t> two = {1, 4};
        {
            // Well-formed: 2 + 2 + 1 rows.
            const FakeChunker ok({{2, 3}, {2, 1}, {1, 0}});
            const lp::RemoteIdeogram46Encoder r("127.0.0.1", ok.port(), "",
                                                5000);
            CHECK(r.encode("x", true, two).size() == std::size_t{5} * 2 * 8);
        }
        {
            // The second chunk's token does not drop by its rows.
            const FakeChunker bad({{2, 3}, {2, 2}, {2, 0}});
            const lp::RemoteIdeogram46Encoder r("127.0.0.1", bad.port(), "",
                                                5000);
            CHECK_THROWS_AS(r.encode("x", true, two), std::runtime_error);
        }
        {
            // The first chunk announces more than max_length rows.
            const FakeChunker big({{2, 2047}});
            const lp::RemoteIdeogram46Encoder r("127.0.0.1", big.port(), "",
                                                5000);
            CHECK_THROWS_AS(r.encode("x", true, two), std::runtime_error);
        }
        {
            // A negative token.
            const FakeChunker neg({{2, -1}});
            const lp::RemoteIdeogram46Encoder r("127.0.0.1", neg.port(), "",
                                                5000);
            CHECK_THROWS_AS(r.encode("x", true, two), std::runtime_error);
        }
    }
}

// An unchunked rule's reply must say no more rows come (token 0).
TEST_CASE("an unchunked reply with rows to come is refused",
          "[pipeline][text_encoder]") {
    int lfd_port = 0;
    const int lfd = lp::listen_on("127.0.0.1", 0, &lfd_port);
    REQUIRE(lfd >= 0);
    std::thread srv([lfd] {
        for (int k = 0; k < 2; ++k) {
            const int fd = lp::accept_one(lfd, nullptr, 5000);
            if (fd < 0) return;
            lp::Message in;
            while (lp::read_message(fd, in, 1u << 20) ==
                   lp::ReadResult::kOk) {
                if (in.type == lp::MsgType::kTextInfo) {
                    lp::write_message(
                        fd, lp::make_text_info({lp::TextKind::kQwenImage21,
                                                8, 2, 0, false}));
                    continue;
                }
                lp::Message out;
                out.type = lp::MsgType::kTextRows;
                out.position = 2;
                out.token = 1;  // "1 more row": not for this rule
                out.data.assign(16, 0.0f);
                lp::write_message(fd, out);
            }
            ::close(fd);
        }
    });
    {
        const lp::RemoteQwenImage21Encoder r("127.0.0.1", lfd_port, "", 5000);
        CHECK_THROWS_AS(r.encode("x"), std::runtime_error);
    }
    srv.join();
    ::close(lfd);
}

namespace {

const std::string kQwenTok =
    kDir + "models/qwen2.5-0.5b-instruct-q8_0.gguf";

/** test_qwen_edit_pipeline.cpp's LCG reference image, 80 x 56. */
locus::image::Rgb8 qwen_reference() {
    std::uint32_t state = 777;
    const auto v = qwen_tiny::lcg(state, std::size_t{80} * 56 * 3);
    locus::image::Rgb8 img{80, 56, {}};
    img.rgb.resize(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) {
        const float x = std::clamp((v[i] + 0.25f) * 510.0f, 0.0f, 255.0f);
        img.rgb[i] = static_cast<std::uint8_t>(x);
    }
    return img;
}

/**
 * A fake Qwen-Image encoder with the vision tower (n_embd 8): it
 * answers the probe, then each edit with a kTextRowsEdit of `rows` rows
 * and the given ids. For the client's checks of the two counts.
 */
class FakeQwenEdit {
  public:
    FakeQwenEdit(std::uint32_t rows, std::vector<std::uint32_t> ids)
        : rows_(rows), ids_(std::move(ids)) {
        lfd_ = lp::listen_on("127.0.0.1", 0, &port_);
        REQUIRE(lfd_ >= 0);
        th_ = std::thread([this] { run(); });
    }
    ~FakeQwenEdit() {
        stop_ = true;
        th_.join();
        ::close(lfd_);
    }
    int port() const { return port_; }

  private:
    void run() {
        while (!stop_) {
            const int fd = lp::accept_one(lfd_, nullptr, 50);
            if (fd < 0) continue;
            lp::set_recv_timeout(fd, 5000);
            lp::Message in;
            while (lp::read_message(fd, in, 1u << 22) ==
                   lp::ReadResult::kOk) {
                if (in.type == lp::MsgType::kTextInfo) {
                    lp::write_message(
                        fd, lp::make_text_info({lp::TextKind::kQwenImage, 8,
                                                2, 0, true}));
                    continue;
                }
                lp::Message out;
                out.type = lp::MsgType::kTextRowsEdit;
                out.position = rows_;
                out.data.assign(std::size_t{rows_} * 8, 0.0f);
                out.ids = ids_;
                out.token = static_cast<locus::tok::TokenId>(ids_.size());
                if (!lp::write_message(fd, out)) break;
            }
            ::close(fd);
        }
    }

    std::uint32_t rows_;
    std::vector<std::uint32_t> ids_;
    int lfd_ = -1, port_ = 0;
    std::atomic<bool> stop_{false};
    std::thread th_;
};

}  // namespace

// Qwen-Image and Qwen-Image-Edit (plain and Plus) with a remote text
// encoder, on test_qwen_image_pipeline.cpp's and
// test_qwen_edit_pipeline.cpp's tiny parts: the rows and the images are
// the local ones, bit for bit.
TEST_CASE("qwen image with a remote text encoder",
          "[pipeline][text_encoder][qwen-image]") {
    if (!std::filesystem::exists(kQwenTok)) {
        SKIP("qwen2.5-0.5b-instruct-q8_0.gguf absent (its tokenizer)");
    }
    using locus::image::QwenEditPipeline;
    using locus::image::QwenImagePipeline;
    const auto tok_g = locus::gguf::GgufFile::open(kQwenTok);
    const auto lm_img = qwen_tiny::lm("qwen2vl", 151936);
    const auto lm_g = locus::gguf::GgufFile::parse(lm_img);
    const auto v_img =
        qwen_tiny::mmproj(qwen_tiny::kE, "qwen2.5vl_merger", true);
    const auto v_g = locus::gguf::GgufFile::parse(v_img);
    const auto dit_g =
        locus::gguf::GgufFile::open(kDir + "golden/qwen_image_dit_synth.gguf");
    const auto plus_g = locus::gguf::GgufFile::open(
        kDir + "golden/qwen_image_dit_synth_plus.gguf");
    const auto vae_g =
        locus::gguf::GgufFile::open(kDir + "golden/qwen_vae_synth.gguf");
    const auto& op = locus::backend::best_backend().ops;
    const locus::image::LocalQwenImageEncoder enc(lm_g, &v_g, tok_g);
    const EncoderHost host(lp::qwen_image_service(enc, op));
    const auto remote = [&] {
        return std::make_unique<lp::RemoteQwenImageEncoder>(
            "127.0.0.1", host.port(), "", 60000);
    };
    const auto far = remote();
    CHECK(far->n_embd() == enc.n_embd());
    CHECK(far->has_vision());

    SECTION("text to image") {
        const std::string prompt = "A red fox in fresh snow.";
        CHECK(far->encode(prompt, 1024) == enc.encode(prompt, 1024));
        // Cut to max_sequence_length, as the pipeline cuts.
        const auto cut = far->encode(prompt, 3);
        CHECK(cut.size() == std::size_t{3} * enc.n_embd());
        CHECK(cut == enc.encode(prompt, 3));
        CHECK_THROWS_AS(far->encode(prompt, 1025), std::invalid_argument);
        CHECK_THROWS_AS(far->encode(prompt, 0), std::invalid_argument);

        const auto local =
            QwenImagePipeline::from_parts(lm_g, dit_g, vae_g, tok_g);
        const auto distant =
            QwenImagePipeline::from_parts(remote(), dit_g, vae_g);
        QwenImagePipeline::Request req;
        req.prompt = prompt;
        req.negative_prompt = " ";
        req.width = 96;
        req.height = 80;
        req.steps = 2;
        req.true_cfg_scale = 4.0f;
        const std::uint32_t s = local->vae_scale();
        std::uint32_t state = 31337;
        auto noise = qwen_tiny::lcg(
            state, std::size_t{80 / s / 2} * (96 / s / 2) * local->channels());
        for (float& x : noise) x *= 4.0f;
        const auto want = local->generate_from(noise, req, op, {});
        REQUIRE_FALSE(want.empty());
        CHECK(distant->generate_from(noise, req, op, {}) == want);
    }

    SECTION("edits, plain and Plus") {
        QwenEditPipeline::Request req;
        req.prompt = "Make the sky purple.";
        req.negative_prompt = " ";
        req.reference = qwen_reference();
        req.steps = 2;
        req.true_cfg_scale = 4.0f;
        req.area = 96 * 96;
        req.vision_area = 64 * 64;
        for (const auto* d : {&dit_g, &plus_g}) {
            const auto local =
                QwenEditPipeline::from_parts(lm_g, v_g, *d, vae_g, tok_g);
            const auto distant =
                QwenEditPipeline::from_parts(remote(), *d, vae_g);
            const auto [w, h] = local->output_size(req);
            const std::uint32_t s = local->vae_scale();
            std::uint32_t state = 31337;
            auto noise = qwen_tiny::lcg(
                state, std::size_t{h / s / 2} * (w / s / 2) *
                           local->channels());
            for (float& x : noise) x *= 4.0f;
            const auto want = local->edit_from(noise, req, op, {});
            REQUIRE_FALSE(want.empty());
            CHECK(distant->edit_from(noise, req, op, {}) == want);
            // Without true CFG, no negative prompt is encoded.
            auto one = req;
            one.true_cfg_scale = 1.0f;
            CHECK(distant->edit_from(noise, one, op, {}) ==
                  local->edit_from(noise, one, op, {}));
        }
    }

    SECTION("a folder without the text encoder loads with it") {
        namespace fs = std::filesystem;
        const fs::path d = fs::temp_directory_path() / "locus_qwen_remote";
        fs::remove_all(d);
        fs::create_directories(d);
        fs::create_symlink(kDir + "golden/qwen_image_dit_synth.gguf",
                           d / "dit.gguf");
        fs::create_symlink(kDir + "golden/qwen_vae_synth.gguf",
                           d / "vae.gguf");
        CHECK(QwenImagePipeline::load_dir(d.string(), remote())
                  ->file_paths()
                  .size() == 2);
        CHECK(QwenEditPipeline::load_dir(d.string(), remote())
                  ->file_paths()
                  .size() == 2);
        CHECK_THROWS_AS(QwenImagePipeline::load_dir(d.string()),
                        locus::gguf::Error);
        fs::remove_all(d);
    }

    SECTION("bad edits are refused") {
        // Past the row limit: refused after tokenizing, before the tower.
        locus::image::Rgb8 img{56, 56, {}};
        img.rgb.assign(std::size_t{56} * 56 * 3, 128);
        CHECK_THROWS_WITH(
            enc.encode_edit("Make the sky purple.", std::nullopt, img, false,
                            op, 3),
            Catch::Matchers::ContainsSubstring("past the limit of 3"));
        const int fd = lp::connect_to("127.0.0.1", host.port(), 2000);
        REQUIRE(fd >= 0);
        lp::set_recv_timeout(fd, 5000);
        lp::TextEditRequest e;
        e.rule = lp::TextRule::kQwenEdit;
        e.prompt = "Make the sky purple.";
        e.max_length = 3;
        e.images.push_back(img);
        REQUIRE(lp::write_message(fd, lp::make_text_encode_edit(e)));
        lp::Message in;
        CHECK(lp::read_message(fd, in) == lp::ReadResult::kEof);
        ::close(fd);
        // The next client is served; a side that is not a multiple of
        // 28 is refused by the client.
        CHECK(far->encode_edit("a", std::nullopt, img, false, op).n_pos > 0);
        locus::image::Rgb8 odd{50, 56, {}};
        odd.rgb.assign(std::size_t{50} * 56 * 3, 0);
        CHECK_THROWS_AS(far->encode_edit("a", std::nullopt, odd, false, op),
                        std::invalid_argument);
        // An encoder without the tower serves text to image only.
        const locus::image::LocalQwenImageEncoder text_only(lm_g, nullptr,
                                                            tok_g);
        const EncoderHost host2(lp::qwen_image_service(text_only, op));
        auto bare = std::make_unique<lp::RemoteQwenImageEncoder>(
            "127.0.0.1", host2.port(), "", 60000);
        CHECK_FALSE(bare->has_vision());
        CHECK_THROWS_AS(bare->encode_edit("a", std::nullopt, img, false, op),
                        std::invalid_argument);
        CHECK_THROWS_AS(QwenEditPipeline::from_parts(std::move(bare), dit_g,
                                                     vae_g),
                        locus::gguf::Error);
    }

    SECTION("the client checks the two counts") {
        locus::image::Rgb8 img{28, 28, {}};
        img.rgb.assign(std::size_t{28} * 28 * 3, 9);
        const auto try_reply = [&](std::uint32_t rows,
                                   std::vector<std::uint32_t> ids,
                                   bool negative) {
            const FakeQwenEdit fake(rows, std::move(ids));
            const lp::RemoteQwenImageEncoder r("127.0.0.1", fake.port(), "",
                                               5000);
            const std::optional<std::string> neg =
                negative ? std::optional<std::string>(" ") : std::nullopt;
            return r.encode_edit("x", neg, img, false, op);
        };
        const auto ok = try_reply(5, {3, 2}, true);
        CHECK(ok.n_pos == 3);
        CHECK(ok.n_neg == 2);
        CHECK(ok.pos.size() == std::size_t{3} * 8);
        CHECK(ok.neg.size() == std::size_t{2} * 8);
        CHECK(try_reply(4, {4, 0}, false).n_neg == 0);
        // Counts that do not add up, a missing or unasked negative block,
        // an empty prompt block, one count only.
        CHECK_THROWS_AS(try_reply(5, {3, 3}, true), std::runtime_error);
        CHECK_THROWS_AS(try_reply(5, {5, 0}, true), std::runtime_error);
        CHECK_THROWS_AS(try_reply(5, {3, 2}, false), std::runtime_error);
        CHECK_THROWS_AS(try_reply(5, {0, 5}, true), std::runtime_error);
        CHECK_THROWS_AS(try_reply(5, {5}, false), std::runtime_error);
    }
}
