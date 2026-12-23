// locus-text-encoder: serves an image model's text encoder (i#1621).
//
//   locus-text-encoder --model <text.gguf> [--vision <clip.gguf>]
//                      --listen HOST:PORT [--allow CIDR]... [--key-file F]
//                      [--idle-timeout MS]

#include <unistd.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "locus/backend/registry.hpp"
#include "locus/gguf/gguf.hpp"
#include "locus/image/flux2_text_encoder.hpp"
#include "locus/image/ideogram46_text_encoder.hpp"
#include "locus/image/qwen_image_21_text_encoder.hpp"
#include "locus/image/qwen_image_text_encoder.hpp"
#include "locus/image/t5_text_encoder.hpp"
#include "locus/pipeline/handshake.hpp"
#include "locus/pipeline/net.hpp"
#include "locus/pipeline/text_encoder_server.hpp"

namespace {

const char* kUsage = R"(usage: locus-text-encoder --model <text.gguf>
       [--vision <clip.gguf>] --listen HOST:PORT [--allow CIDR]...
       [--key-file F] [--idle-timeout MS]

Serves an image model's text encoder for a locus-server started with
--text-encoder HOST:PORT: FLUX.2's (klein's Qwen3 or dev's Mistral
GGUF, as convert-flux2.py --text-out writes it), T5-XXL (a t5encoder
GGUF, for PixArt and FLUX.1; it runs on the best backend here),
Qwen-Image 2.1's (convert-qwen-image-21.py --text-out; edits too when
the GGUF has the vision tower, which runs on the best backend here),
Ideogram 4.6's (convert-ideogram46.py --text-out) or Qwen-Image's
Qwen2.5-VL (the qwen2vl GGUF of a Qwen-Image or Qwen-Image-Edit
folder). A peer sends a prompt, and gets the encoder's rows back. It
tokenizes too, so the image server needs no text GGUF.
One connection is served at a time; the others wait in arrival order.

  --vision F         Qwen-Image only: the clip (mmproj) GGUF of a
                     Qwen-Image-Edit folder, so the encoder serves its
                     edits too (the tower runs on the best backend here)

  --allow CIDR       peers allowed to connect (repeatable); without it
                     only loopback (127.0.0.0/8, ::1), since the port
                     runs compute for any peer it accepts and, without
                     --key-file, has no authentication
  --key-file F       shared key: a peer must prove it holds it before
                     any request (locus-server's
                     --text-encoder-key-file; make one with
                     `umask 077; head -c 32 /dev/urandom > te.key`)
  --idle-timeout MS  close a connection that sends nothing for MS
                     milliseconds, so a silent peer does not hold the
                     one slot (default 60000; 0 = never)
)";

}  // namespace

int main(int argc, char** argv) {
    std::string model_path, vision_path, listen, key_file;
    int idle_ms = 60000;
    std::vector<std::string> allow_str;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        const auto next = [&]() -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "%s needs a value\n%s", a.c_str(),
                             kUsage);
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--model") {
            model_path = next();
        } else if (a == "--vision") {
            vision_path = next();
        } else if (a == "--listen") {
            listen = next();
        } else if (a == "--allow") {
            allow_str.push_back(next());
        } else if (a == "--key-file") {
            key_file = next();
        } else if (a == "--idle-timeout") {
            const std::string v = next();
            char* end = nullptr;
            const long ms = std::strtol(v.c_str(), &end, 10);
            if (*end != '\0' || ms < 0 || ms > 86400000) {
                std::fprintf(stderr, "bad --idle-timeout %s\n", v.c_str());
                return 2;
            }
            idle_ms = static_cast<int>(ms);
        } else if (a == "--help" || a == "-h") {
            std::printf("%s", kUsage);
            return 0;
        } else {
            std::fprintf(stderr, "unknown arg: %s\n%s", a.c_str(), kUsage);
            return 2;
        }
    }
    std::string host;
    int port = 0;
    if (model_path.empty() ||
        !locus::pipeline::parse_hostport(listen, host, port)) {
        std::fprintf(stderr, "%s", kUsage);
        return 2;
    }
    if (allow_str.empty()) {
        allow_str = {"127.0.0.0/8", "::1"};
    }
    std::vector<locus::pipeline::Cidr> allow;
    for (const auto& s : allow_str) {
        const auto c = locus::pipeline::Cidr::parse(s);
        if (!c) {
            std::fprintf(stderr, "bad --allow %s\n", s.c_str());
            return 2;
        }
        allow.push_back(*c);
    }
    std::string key;  // empty: no handshake
    if (!key_file.empty()) {
        try {
            key = locus::pipeline::read_key_file(key_file);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "bad --key-file: %s\n", e.what());
            return 2;
        }
    }
    try {
        const auto g = locus::gguf::GgufFile::open(model_path);
        // FLUX.2's encoder (qwen3 or llama) or T5 (t5encoder, for PixArt
        // and FLUX.1), by the GGUF's arch.
        std::unique_ptr<locus::image::LocalTextEncoder> flux2;
        std::unique_ptr<locus::image::LocalT5Encoder> t5;
        std::unique_ptr<locus::pipeline::TextEncodeService> svc;
        std::unique_ptr<locus::image::LocalQwenImage21Encoder> qwen21;
        std::unique_ptr<locus::image::LocalIdeogram46Encoder> ideogram46;
        std::unique_ptr<locus::image::LocalQwenImageEncoder> qwen;
        std::unique_ptr<locus::gguf::GgufFile> vision;
        const char* what = "";
        const auto arch = g.get_string("general.architecture");
        const auto name = g.get_string("general.name");
        if (!vision_path.empty() && arch != "qwen2vl") {
            throw locus::gguf::Error(
                "--vision is for Qwen-Image's qwen2vl text encoder only");
        }
        if (arch == "qwen2vl") {
            // Qwen-Image's Qwen2.5-VL, with the edit tower when given.
            if (!vision_path.empty()) {
                vision = std::make_unique<locus::gguf::GgufFile>(
                    locus::gguf::GgufFile::open(vision_path));
                if (vision->get_string("general.architecture") != "clip") {
                    throw locus::gguf::Error(
                        "--vision needs the clip (mmproj) GGUF");
                }
            }
            qwen = std::make_unique<locus::image::LocalQwenImageEncoder>(
                g, vision.get(), g);
            const auto& be = locus::backend::best_backend();
            svc = locus::pipeline::qwen_image_service(*qwen, be.ops);
            what = qwen->has_vision()
                       ? "Qwen-Image, with edits (the vision tower)"
                       : "Qwen-Image (no vision tower: no edits)";
            if (qwen->has_vision()) {
                std::fprintf(stderr,
                             "locus-text-encoder: the vision tower on the "
                             "%.*s backend\n",
                             static_cast<int>(be.name.size()),
                             be.name.data());
            }
        } else if (arch == "qwen3vl" &&
                   name == locus::image::kIdeogram46TextName) {
            // Ideogram 4.6's: its rows may come in several frames.
            ideogram46 =
                std::make_unique<locus::image::LocalIdeogram46Encoder>(g);
            svc = locus::pipeline::ideogram46_service(*ideogram46);
            what = "Ideogram 4.6";
        } else if (arch == "qwen3vl") {
            // Qwen-Image 2.1's, by its general.name.
            if (name != locus::image::kQwenImage21TextName) {
                throw locus::gguf::Error(
                    "this qwen3vl GGUF is neither Qwen-Image 2.1's nor "
                    "Ideogram 4.6's text encoder");
            }
            qwen21 = std::make_unique<locus::image::LocalQwenImage21Encoder>(g);
            const auto& be = locus::backend::best_backend();
            svc = locus::pipeline::qwen_image_21_service(*qwen21, be.ops);
            what = qwen21->has_vision()
                       ? "Qwen-Image 2.1, with edits (the vision tower)"
                       : "Qwen-Image 2.1 (no vision tower: no edits)";
            if (qwen21->has_vision()) {
                std::fprintf(stderr,
                             "locus-text-encoder: the vision tower on the "
                             "%.*s backend\n",
                             static_cast<int>(be.name.size()),
                             be.name.data());
            }
        } else if (arch == "t5encoder") {
            t5 = std::make_unique<locus::image::LocalT5Encoder>(g);
            const auto& be = locus::backend::best_backend();
            svc = locus::pipeline::t5_service(*t5, be.ops);
            std::fprintf(stderr, "locus-text-encoder: T5 on the %.*s "
                                 "backend\n",
                         static_cast<int>(be.name.size()), be.name.data());
            what = "T5 (PixArt, FLUX.1)";
        } else {
            flux2 = std::make_unique<locus::image::LocalTextEncoder>(g);
            svc = locus::pipeline::flux2_service(*flux2);
            what = flux2->is_dev() ? "FLUX.2 dev" : "FLUX.2 klein";
        }
        const auto info = svc->info();
        int bound = 0;
        const int lfd = locus::pipeline::listen_on(host, port, &bound);
        if (lfd < 0) {
            std::fprintf(stderr, "listen on %s failed\n", listen.c_str());
            return 1;
        }
        if (!locus::pipeline::attach_allow_filter(lfd, allow)) {
            std::fprintf(stderr, "locus-text-encoder: --allow applies at "
                                 "accept only (the kernel refused the "
                                 "filter)\n");
        }
        std::fprintf(stderr,
                     "locus-text-encoder: %s (%u layers, width %u) on :%d\n",
                     what, info.n_layers, info.n_embd, bound);
        int failures = 0;
        for (;;) {
            std::string peer;
            const int fd = locus::pipeline::accept_one(lfd, &peer);
            if (fd < 0) {
                // A lasting failure (out of fds, say) would spin: back
                // off, and give up after 100 in a row.
                if (++failures >= 100) {
                    std::fprintf(stderr, "locus-text-encoder: accept keeps "
                                         "failing; exiting\n");
                    return 1;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
                continue;
            }
            failures = 0;
            if (idle_ms > 0) {
                // read_message then returns kTimeout, which ends the
                // connection in serve_text_encode.
                locus::pipeline::set_recv_timeout(fd, idle_ms);
            }
            if (!locus::pipeline::ip_allowed(peer, allow)) {
                std::fprintf(stderr, "locus-text-encoder: refused %s\n",
                             peer.c_str());
                ::close(fd);
                continue;
            }
            if (!key.empty() &&
                !locus::pipeline::handshake_accept(
                    fd, key, locus::pipeline::kHandshakeTimeoutMs)) {
                std::fprintf(stderr,
                             "locus-text-encoder: refused %s (failed the "
                             "key handshake)\n",
                             peer.c_str());
                ::close(fd);
                continue;
            }
            const auto t0 = std::chrono::steady_clock::now();
            const auto n = locus::pipeline::serve_text_encode(*svc, fd);
            const double s = std::chrono::duration<double>(
                                 std::chrono::steady_clock::now() - t0)
                                 .count();
            if (n > 0) {
                std::fprintf(stderr, "locus-text-encoder: %s: %llu "
                                     "prompt(s), %.2f s\n",
                             peer.c_str(), static_cast<unsigned long long>(n),
                             s);
            }
            ::close(fd);
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "locus-text-encoder: %s\n", e.what());
        return 1;
    }
}
