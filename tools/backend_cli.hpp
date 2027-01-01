#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "locus/backend/metal/context.hpp"
#include "locus/backend/registry.hpp"
#include "locus/backend/variants.hpp"
#include "locus/gguf/gguf.hpp"
#include "locus/kv/kv_quant.hpp"
#include "locus/model/arch.hpp"
#include "locus/model/transformer.hpp"
#include "locus/pipeline/net.hpp"
#include "locus/sys/env.hpp"
#include "locus/sys/features.hpp"

#include "cli_spec.hpp"

namespace locus_tools {

/** Why a compiled backend is unavailable on THIS machine (empty when
 * available), derived from the detected CPU/GPU features. */
inline std::string backend_unavail_reason(std::string_view name) {
    const locus::sys::Features f = locus::sys::detect();
    if (name == "neon") {
        return f.neon ? "" : "not an ARM/NEON CPU";
    }
    if (name == "sse4") {
        return f.sse4 ? "" : "CPU lacks SSE4 (not on this arch)";
    }
    if (name == "avx2") {
        return f.avx2 ? "" : "CPU lacks AVX2 (not on this arch)";
    }
    if (name == "vulkan") {
        return f.vulkan ? "Vulkan device unusable"
                        : "no Vulkan loader on this machine";
    }
    if (name == "cuda") {
        return "no CUDA device or non-CUDA build";
    }
    if (name == "metal") {
        return "no Metal device or non-Apple build";
    }
    return "unavailable on this machine";
}

/**
 * Public model id to advertise for a model file: the path's basename,
 * never the full on-disk path. /v1/models and /metrics echo this to
 * unauthenticated clients, so the absolute path (which leaks the
 * server's filesystem layout and username) must not become the model
 * id. Falls back to "locus" when the basename would be empty.
 * @param model_path Path passed on the command line.
 * @returns The basename, or "locus" when it would be empty.
 */
inline std::string public_model_id(const std::string& model_path) {
    const std::string name =
        std::filesystem::path(model_path).filename().string();
    return name.empty() ? "locus" : name;
}

/** Prints the supported model architectures. */
inline void print_archs() {
    std::printf("architectures:\n");
    for (const auto& a : locus::model::archs()) {
        std::printf("  %-10s %s\n",
                    std::string(a.name).c_str(),
                    std::string(a.description).c_str());
    }
}

/** Prints the backend registry, marking the auto-pick with '*'.
 * Compiled-but-unavailable backends are shown (not hidden) with the
 * reason they are inactive on this machine. */
inline void print_backends() {
    const auto& best = locus::backend::best_backend();
    std::printf("backends (best first):\n");
    for (const auto& b : locus::backend::backends()) {
        std::string note;
        if (!b.available) {
            note = "  [unavailable: " +
                   backend_unavail_reason(b.name) + "]";
        } else if (!b.selectable) {
            note = "  [not selectable]";
        } else if (&b == &best) {
            note = "  [default]";
        }
        std::printf("%c %-8s %s%s\n", &b == &best ? '*' : ' ',
                    std::string(b.name).c_str(),
                    std::string(b.description).c_str(), note.c_str());
    }
    // The Vulkan devices --device N picks from (i#572).
    const auto vk = locus::backend::vulkan_devices();
    for (std::size_t i = 0; i < vk.size(); ++i) {
        std::printf("  vulkan device %zu: %s (%s)%s\n", i,
                    vk[i].name.c_str(), vk[i].type.c_str(),
                    i == 0 ? "  [default]" : "");
    }
    // Variants compiled out for this architecture (e.g. the x86 SSE4/
    // AVX2 backends on an ARM build) are absent from the registry;
    // list them too so the operator sees the full matrix.
    for (const char* n : {"scalar", "neon", "sse4", "avx2", "vulkan",
                          "cuda", "metal"}) {
        if (locus::backend::find_backend(n) == nullptr) {
            std::printf(
                "  %-8s [unavailable: not built for this "
                "architecture]\n",
                n);
        }
    }
}

/** Prints the quantization / tensor types locus can load. */
inline void print_quants() {
    using T = locus::gguf::TensorType;
    struct Q {
        T type;
        const char* name;
        const char* group;
    };
    static constexpr Q kQuants[] = {
        {T::kF32, "F32", "float"},
        {T::kF16, "F16", "float"},
        {T::kBF16, "BF16", "float"},
        {T::kQ4_0, "Q4_0", "legacy"},
        {T::kQ4_1, "Q4_1", "legacy"},
        {T::kQ5_0, "Q5_0", "legacy"},
        {T::kQ5_1, "Q5_1", "legacy"},
        {T::kQ8_0, "Q8_0", "legacy"},
        {T::kQ8_1, "Q8_1", "legacy"},
        {T::kQ2_K, "Q2_K", "k-quant"},
        {T::kQ3_K, "Q3_K", "k-quant"},
        {T::kQ4_K, "Q4_K", "k-quant"},
        {T::kQ5_K, "Q5_K", "k-quant"},
        {T::kQ6_K, "Q6_K", "k-quant"},
        {T::kQ8_K, "Q8_K", "k-quant"},
        {T::kIQ2_XXS, "IQ2_XXS", "iq"},
        {T::kIQ2_XS, "IQ2_XS", "iq"},
        {T::kIQ2_S, "IQ2_S", "iq"},
        {T::kIQ3_XXS, "IQ3_XXS", "iq"},
        {T::kIQ3_S, "IQ3_S", "iq"},
        {T::kIQ1_S, "IQ1_S", "iq"},
        {T::kIQ1_M, "IQ1_M", "iq"},
        {T::kIQ4_NL, "IQ4_NL", "iq"},
        {T::kIQ4_XS, "IQ4_XS", "iq"},
        {T::kTQ1_0, "TQ1_0", "ternary/BitNet"},
        {T::kTQ2_0, "TQ2_0", "ternary/BitNet"},
        {T::kMXFP4, "MXFP4", "microscaling fp4"},
    };
    std::printf("quantization types (loadable weight formats):\n");
    for (const Q& q : kQuants) {
        std::printf("  %-9s %s\n", q.name, q.group);
    }
}

/** Prints the tokenizer families locus understands. */
inline void print_tokenizers() {
    std::printf("tokenizers (by tokenizer.ggml.model):\n");
    std::printf(
        "  spm       SentencePiece unigram (model=llama)\n");
    std::printf(
        "  bpe       byte-level BPE (model=gpt2); "
        "pretokenizers: gpt2, llama3, qwen2\n");
    std::printf(
        "  ugm       T5 unigram (model=t5)\n"
        "  wpm       BERT WordPiece (model=bert)\n");
}

/** Prints the full capability matrix: archs, backends, quants,
 * tokenizers. */
inline void print_capabilities() {
    print_archs();
    std::printf("\n");
    print_backends();
    std::printf("\n");
    print_quants();
    std::printf("\n");
    print_tokenizers();
}

/** Flag lines shared by every tool's --help output. */
inline constexpr const char* kCommonHelp =
    "options:\n"
    "  --backend NAME   select the math backend (see --backends)\n"
    "  --backends       list available backends and exit\n"
    "  --archs          list supported architectures and exit\n"
    "  --quants         list loadable quant types and exit\n"
    "  --tokenizers     list tokenizer families and exit\n"
    "  --capabilities   list archs+backends+quants+tokenizers, "
    "exit\n"
    "  --ctx N          cap the KV pool at N tokens (bounds the\n"
    "                   dirty memory a run can allocate; default\n"
    "                   min(model context, 4096))\n"
    "  --concurrent N   locus-run: submit the prompt N times and\n"
    "                   report aggregate tok/s (bench mode)\n"
    "  --metrics-path P locus-server: serve Prometheus metrics at\n"
    "                   path P (default /metrics)\n"
    "  --host H         locus-server: listen on address H (default\n"
    "                   127.0.0.1); '*' listens on every interface\n"
    "  --auth-helper P  locus-server: check client keys with the auth\n"
    "                   helper P (locus-auth-helper is a reference one):\n"
    "                   every request but /health needs a key it allows;\n"
    "                   P is a binary or a script that starts with #!\n"
    "  --auth-helper-arg A locus-server: an argument for the helper\n"
    "                   (repeatable)\n"
    "  --max-conns-per-ip N locus-server: open connections one client\n"
    "                   address (not network: an IPv6 /64 has many) may\n"
    "                   hold; past it a new one is closed\n"
    "                   (default 0: no cap; a router in front reaches\n"
    "                   the server from one address)\n"
    "  --tcp-keepalive IDLE[,INTVL,COUNT] locus-server: TCP keepalive\n"
    "                   on client sockets, so a client whose host died\n"
    "                   is found and its generation stops (default\n"
    "                   30,10,3: about a minute; 0 = off)\n"
    "  --sse-keepalive S locus-server: a stream silent for S seconds\n"
    "                   sends an SSE comment (default 15; 0 = off)\n"
    "  --audio-decoder P locus-server: enable /v1/audio/speech with\n"
    "                   the neural-codec decoder GGUF at path P\n"
    "  --embedding-model P locus-server: serve /v1/embeddings with the\n"
    "                   BERT embedding GGUF at path P, listed in\n"
    "                   /v1/models by its file name\n"
    "  --mmproj P       locus-server: image input in chat for a\n"
    "                   Qwen2.5-VL model, with its vision tower GGUF at\n"
    "                   path P (llama.cpp's mmproj; the model on a CPU\n"
    "                   backend)\n"
    "  --chat-template NAME\n"
    "                   locus-server: render chats with this template\n"
    "                   instead of the GGUF's (for a GGUF that has\n"
    "                   none, as older Llama 2 conversions, or one\n"
    "                   read as another family): plain, llama2,\n"
    "                   llama2-sys, llama2-sys-bos, llama2-sys-strip,\n"
    "                   mistral-v1, mistral-v3, mistral-v3-tekken,\n"
    "                   mistral-v7, mistral-v7-tekken, llama3, chatml,\n"
    "                   zephyr, deepseek, deepseek2, deepseek-coder\n"
    "                   (llama.cpp's names)\n"
    "  --image-classifier P locus-server: serve /v1/classify, and\n"
    "                   image inputs to /v1/embeddings under its name,\n"
    "                   with the CNN GGUF at path P (ResNet or\n"
    "                   Inception, from scripts/image/convert-cnn.py; CPU)\n"
    "  --guard-model P  locus-server: check each chat and completion\n"
    "                   request with the Llama Guard 3 GGUF at path P\n"
    "                   first; a flagged one gets a 400 and never\n"
    "                   reaches the chat model\n"
    "  --guard-categories S1,S9  locus-server: only these guard\n"
    "                   categories reject (default: all)\n"
    "  --guard SPEC     locus-server: one more guard, repeatable:\n"
    "                   kind=llama-guard,model=P[,name=N][,labels=S1:S9]\n"
    "                   or kind=qwen3-guard,model=P[,labels=Violent:PII]\n"
    "                   [,controversial=reject|allow] (Qwen3Guard-Gen;\n"
    "                   Controversial rejects by default, whatever\n"
    "                   labels= names), or\n"
    "                   kind=granite-guardian,model=P[,risk=R] (Granite\n"
    "                   Guardian 3.1 or 3.3; R one of harm (default),\n"
    "                   social_bias, jailbreak, profanity,\n"
    "                   sexual_content, unethical_behavior, violence),\n"
    "                   kind=gpt-oss-safeguard,model=P,policy=FILE\n"
    "                   [,reasoning=low|medium|high] (a violation of\n"
    "                   the policy in FILE rejects), or\n"
    "                   kind=prompt-guard,model=P,labels=L@T:L2\n"
    "                   [,threshold=T] (a DeBERTa classifier; a label\n"
    "                   rejects from its score T, default 0.5), or\n"
    "                   kind=classifier the same way (a BERT, XLM-R or\n"
    "                   nomic-bert classifier), or kind=linear-head,\n"
    "                   model=HEAD,embedding=EMBED (a linear head from\n"
    "                   scripts/text/train-linear-head.py on that\n"
    "                   embedding model); max_windows=N caps a\n"
    "                   classifier's windows per request (64);\n"
    "                   guards run in order, any one can reject\n"
    "  --rerank-model P locus-server: serve /v1/rerank with the\n"
    "                   reranker GGUF at path P (from\n"
    "                   scripts/text/convert-xlmr-reranker.py); both run on\n"
    "                   the CPU, a large request on Vulkan on Apple\n"
    "                   GPUs\n"
    "  --max-tokens N   locus-server: cap one request's output at N\n"
    "                   tokens (default 1024); also the length of a\n"
    "                   /v1/responses reply that sets no\n"
    "                   max_output_tokens (Codex sets none)\n"
    "  --audio-max-tokens N locus-server: cap one /v1/audio/speech\n"
    "                   request at N audio tokens (7 per 85 ms\n"
    "                   frame; default 1024)\n"
    "  --max-embedding-tokens N locus-server: cap one chat-model\n"
    "                   /v1/embeddings request at N tokens over all\n"
    "                   its inputs (default 65536; 0 = no cap)\n"
    "  --image-decoder P locus-server: enable /v1/images/generations\n"
    "                   (Janus-Pro models) with the VQ-16 decoder\n"
    "                   GGUF at path P\n"
    "  --image-model D  locus-server: enable /v1/images/generations\n"
    "                   with the image pipeline in directory D: FLUX.1\n"
    "                   (flux, t5encoder, clip_text and autoencoder_kl\n"
    "                   GGUFs) or PixArt-alpha (pixart, t5encoder and\n"
    "                   autoencoder_kl)\n"
    "  --image-model-name NAME locus-server: the id /v1/models lists\n"
    "                   for the image model, which locus-router picks\n"
    "                   by (default: its family name, e.g. pixart)\n"
    "  --text-encoder HOST:PORT locus-server: the text encoder of\n"
    "                   FLUX.2, Qwen-Image or Qwen-Image 2.1 (edits\n"
    "                   too) or Ideogram 4.6, or T5 for FLUX.1 and\n"
    "                   PixArt,\n"
    "                   on a locus-text-encoder there, not from\n"
    "                   --image-model's text GGUF (left unmapped)\n"
    "  --text-encoder-key-file F locus-server: the key that\n"
    "                   locus-text-encoder's --key-file holds\n"
    "  --lora-dir D     locus-server: FLUX.1 LoRAs (flux_lora GGUFs\n"
    "                   from scripts/image/convert-lora.py) for the image\n"
    "                   requests' lora field, each named by its file\n"
    "                   name; needs a FLUX.1 --image-model\n"
    "  --register URL   locus-server: register with the locus-router\n"
    "                   at URL (http://HOST:PORT) once listening, and\n"
    "                   again every 10 s; needs --register-as and\n"
    "                   --register-key-file\n"
    "  --register-as A  locus-server: the HOST:PORT the router reaches\n"
    "                   this server at\n"
    "  --register-key-file F locus-server: a file holding the router's\n"
    "                   registration key\n"
    "  --video-model D  locus-server: enable /v1/videos with the\n"
    "                   LTX-Video pipeline in directory D (t5encoder,\n"
    "                   ltxv and ltxv_vae GGUFs)\n"
    "  --ffmpeg P       locus-server: the ffmpeg that encodes the\n"
    "                   videos' MP4 (default: ffmpeg on PATH)\n"
    "  --prefill-f16    Vulkan: stage prefill matmul operands in\n"
    "                   f16 (faster prompt ingestion; opt-in, the\n"
    "                   f32 default is exact)\n"
    "  --event-loop     locus-server: serve every connection from one\n"
    "                   I/O thread, handlers on a job pool (idle and\n"
    "                   slow clients then hold no thread)\n"
    "  --model-queue N  locus-server: requests that may wait for a busy\n"
    "                   embedding, rerank or image classifier model\n"
    "                   (default 2); more get a 503 with Retry-After.\n"
    "                   Speech and image chat never wait\n"
    "  --speculative   prompt-lookup speculative decoding: draft\n"
    "                   tokens from n-grams already in the context,\n"
    "                   verified in one batched forward (greedy,\n"
    "                   same output; wins when output repeats input)\n"
    "  --spec-draft N   most draft tokens per verify (default 8); the\n"
    "                   length adapts to how many drafts pass\n"
    "  --spec-fixed     always draft --spec-draft tokens\n"
    "  --device N       the GPU to run on with --backend vulkan or\n"
    "                   cuda (--backends lists the Vulkan devices);\n"
    "                   locus-server on Vulkan: repeat it, one per\n"
    "                   engine\n"
    "  --engines N      locus-server: N engines over one model, each\n"
    "                   its own KV pool (--ctx each): N shares of the\n"
    "                   CPU cores, or one --device each on Vulkan;\n"
    "                   each has its own prefix cache, so a prompt goes\n"
    "                   to the engine its longest prefix last went to\n"
    "                   (unless that one is busier)\n"
    "  --kv-type T      KV cache precision: f32 (the default, but on\n"
    "                   Metal on an M2 or later and on the ARM CPU\n"
    "                   backend for GQA models), f16 (half the cache\n"
    "                   and attention reads; the default there), q8, q4\n"
    "  --prefix-cache-dir DIR  keep evicted prompt-prefix KV in DIR and\n"
    "                   read it back on a later match, also after a\n"
    "                   restart (off unless set; use fast storage)\n"
    "  --prefix-cache-disk-mib N  disk cap for DIR (default 4096)\n"
    "  --prefix-cache-helper PATH  keep that KV through this helper\n"
    "                   process instead of DIR (locus-prefix-helper\n"
    "                   is a reference one); a prefix over the cap\n"
    "                   is not sent. The helper is a binary or a\n"
    "                   script that starts with #!\n"
    "  --prefix-cache-helper-arg A  an argument for it (repeatable)\n"
    "  --prefix-cache-key-file P  sign the disk tier's files with the\n"
    "                   key in P (an HMAC-SHA-256 per file), so one\n"
    "                   planted or changed without the key is a miss;\n"
    "                   for a shared or remote store. It costs a hash\n"
    "                   of each file's bytes per read and write (a few\n"
    "                   hundred MB/s per core). Make a key file:\n"
    "                     umask 077; head -c 32 /dev/urandom > cache.key\n"
    "  --prefix-cache-scope S  identity (the default): each caller reuses\n"
    "                   only its own cached prefixes, so no caller can\n"
    "                   tell from its cached tokens what another sent;\n"
    "                   it needs an auth helper that names callers (with\n"
    "                   auth off every caller shares one scope); a long\n"
    "                   system prompt is then cached once per caller.\n"
    "                   global: one cache for all callers (one tenant)\n"
    "  --trust-caller-from ID  locus-server: requests whose key resolves\n"
    "                   to identity ID (a locus-router's key) name their\n"
    "                   caller in X-Locus-Caller, so the cache scope and\n"
    "                   the logs are per client behind the router;\n"
    "                   repeatable; other callers' X-Locus-Caller is\n"
    "                   ignored\n"
    "  --no-prompt-cache  turn the RAM prompt-prefix cache off\n"
    "  --batch-decode   enable R10 cross-sequence batched decode\n"
    "  --no-batch-prefill  force per-token prompt ingestion\n"
    "  --remote-experts H:P=LO:HI  locus-run: MoE experts LO..HI-1 of\n"
    "                   every layer run on the locus-experts at H:P\n"
    "                   (expert parallelism; repeatable). Decode and\n"
    "                   a batched prefill both send their picks there\n"
    "                   (prefill as batched calls). A lost host ends\n"
    "                   the run (exit 1); locus-experts drops a\n"
    "                   connection idle past its --idle-timeout, so a\n"
    "                   long prefill here wants --idle-timeout 0 there\n"
    "  --remote-experts-key-file P  locus-run: prove to each expert\n"
    "                   host that this run holds the key in P (the\n"
    "                   hosts' locus-experts --key-file). Make one:\n"
    "                     umask 077; head -c 32 /dev/urandom > ep.key\n"
    "  --timing         locus-run: print prefill and decode\n"
    "                   tok/s to stderr\n"
    "  --warmup         locus-run: run the prompt reversed as a\n"
    "                   throwaway request first (weight uploads,\n"
    "                   pipeline warm-up) so --timing excludes them;\n"
    "                   with a disk prefix tier, its first token\n"
    "                   only, so nothing of it is written there\n"
    "  -h, --help       show this help and exit\n"
    "\n"
    "environment:\n"
    "  LOCUS_BACKEND           backend when --backend absent;\n"
    "                          same names as --backends\n"
    "  LOCUS_IMAGE_ENGINE=cpu|vulkan|cuda\n"
    "                          locus-server: where the diffusion\n"
    "                          models run (default: unified-memory\n"
    "                          Vulkan, else CUDA for a quantized\n"
    "                          DiT, else the CPU; the FLUX.1,\n"
    "                          PixArt and Ideogram 4.6 DiTs on\n"
    "                          Metal where usable, unless this is\n"
    "                          set)\n"
    "  LOCUS_IMAGE_VAE_ENGINE=cpu|vulkan|cuda\n"
    "                          locus-server: where the diffusion\n"
    "                          models' VAEs (and text encoders that\n"
    "                          take one) run (default: as the DiT;\n"
    "                          the CPU when the DiT took CUDA by\n"
    "                          default)\n"
    "  LOCUS_MOE_STATS=1       print expert-routing telemetry\n"
    "                          at exit (R8 working-set data)\n"
    "  LOCUS_MOE_DISK_BYTES=1  count each picked expert's bytes\n"
    "                          not in RAM (mincore) for /metrics;\n"
    "                          off by default, it slows decode\n"
    "  LOCUS_MOE_HYBRID=0|1    CUDA MoE: hot experts on the GPU,\n"
    "                          the rest on the CPU; default on\n"
    "                          when the weights do not fit the\n"
    "                          GPU pool\n"
    "  LOCUS_VK_PROFILE=1      print per-token Vulkan batch,\n"
    "                          host, wait and GPU time at exit\n"
    "                          (=2 also splits GPU time per\n"
    "                          kernel)\n"
    "  LOCUS_VK_BARRIERS=1     Vulkan: keep the barrier between\n"
    "                          dispatches even on MoltenVK\n"
    "                          (whose serial encoders make it\n"
    "                          redundant; skipped by default)\n"
    "  LOCUS_VK_SPIN_WAIT=0|1  Vulkan: wait for each batch by polling\n"
    "                          its fence (default on MoltenVK, whose\n"
    "                          blocking wait wakes late) or block\n"
    "  LOCUS_VK_MATMUL_PREFETCH=0|1\n"
    "                          Vulkan: quantized prefill matmuls\n"
    "                          prefetch the next stage (default on,\n"
    "                          off on V3D; the same results either way)\n"
    "  LOCUS_VK_SPLIT=N        Vulkan: record a grid of more than N\n"
    "                          workgroups as several dispatches\n"
    "                          (default on V3D, whose kernel driver\n"
    "                          can reset a long job and drop its last\n"
    "                          workgroups: 32, and 128 to 1024 for the\n"
    "                          matvec kernels; 0 elsewhere). N sets one\n"
    "                          budget for every kernel; 0 turns it off\n"
    "  LOCUS_VK_CPU_ROUTE=1    Vulkan: route MoE experts on the\n"
    "                          host (default routes on the GPU\n"
    "                          when all experts fit unbudgeted)\n"
    "  LOCUS_VK_HOST_WEIGHTS=1 Vulkan on a discrete GPU: keep the\n"
    "                          weights in mappable host memory (the\n"
    "                          default puts them in the GPU's own)\n"
    "  LOCUS_FLUX_GPU=0        FLUX on Vulkan: run the DiT per\n"
    "                          op instead of a resident GPU step\n"
    "  LOCUS_PIXART_GPU=0      PixArt on Vulkan: the same for its\n"
    "                          DiT\n"
    "  LOCUS_IDEOGRAM_METAL=0  Ideogram 4.6 on Apple: its DiT on\n"
    "                          the VAE's engine, not Metal\n"
    "  LOCUS_VK_BATCH_INVARIANT=1|0 Vulkan decode: a lone request\n"
    "                          takes the multi-sequence kernels (1:\n"
    "                          text bit-identical alone or batched)\n"
    "                          or the single-sequence ones (0, faster\n"
    "                          alone); default 1 on Apple, V3D and\n"
    "                          NVIDIA GPUs (except Q4_K / Q6_K\n"
    "                          models), else 0\n"
    "  LOCUS_VK_TRACE=1        Vulkan: print a vk-trace line per\n"
    "                          forward step to stderr (path, batch\n"
    "                          size, kernels, weight uploads, a hash\n"
    "                          of each sequence's output)\n"
    "  LOCUS_BATCH_DEQUANT=1   in batched forward, dequant each\n"
    "                          weight row once then dot all N\n"
    "                          tokens (token-exact, not byte-\n"
    "                          identical to the fused matvec)\n"
    "  LOCUS_CPU_FAST=1        CPU: kernels with a new float order\n"
    "                          (every softmax: attention, MoE\n"
    "                          routing, image encoders; one-token\n"
    "                          Q4_K and Q6_K rows on x86 CPUs with AVX\n"
    "                          but not AVX2); faster,\n"
    "                          close to but not bit-identical to\n"
    "                          the default\n"
    "  LOCUS_NO_READAHEAD=1    disable the default madvise\n"
    "                          readahead of upcoming weights\n"
    "                          (routed experts + next layer)\n"
    "  LOCUS_THREADS=N         cap the matvec thread fan-out\n"
    "                          (default: hardware cores; 1\n"
    "                          runs single-threaded)\n"
    "  LOCUS_PIN_STATIC=1      mlock non-expert weights at\n"
    "                          load (streaming models; R9)\n"
    "  LOCUS_WEIGHT_WINDOW=1   drop routed-expert pages right\n"
    "                          after use (madvise DONTNEED) so\n"
    "                          streamed models never build up\n"
    "                          memory pressure\n";

/** Backend flags peeled off argv; the rest stays positional. */
struct BackendArgs {
    std::vector<std::string> positional;
    /** From --backend NAME or --backend=NAME; empty if absent. */
    std::string choice;
    /** From --ctx N: KV pool cap in tokens (0 = default). */
    std::uint32_t ctx = 0;
    /** From --metrics-path P: locus-server metrics route (empty =
     * default /metrics). */
    std::string metrics_path;
    /** From --host H: locus-server's listen address. Loopback unless
     *  asked (i#625 F7); "--host '*'" gives empty: every interface,
     *  IPv6 and IPv4. */
    std::string host = "127.0.0.1";
    /** From --auth-helper PATH and --auth-helper-arg A: locus-server
     *  checks client keys with this helper (empty = no key check). */
    std::vector<std::string> auth_helper;
    std::vector<std::string> auth_helper_args;
    /** From --sse-keepalive S: seconds of silence before a stream
     *  sends an SSE comment (0 = off). */
    std::uint32_t sse_keepalive = 15;
    /** From --max-conns-per-ip N: open connections one client address
     *  may hold on locus-server (i#625 F21); 0 = no cap. */
    std::uint32_t max_conns_per_ip = 0;
    /** From --tcp-keepalive IDLE[,INTVL,COUNT]: TCP keepalive on each
     *  client socket of locus-server (i#994; idle 0 = off). */
    int tcp_keepalive_idle = 30;
    int tcp_keepalive_intvl = 10;
    int tcp_keepalive_count = 3;
    /** From --audio-decoder P: path to the neural-codec decoder GGUF
     * (arch "snac") enabling locus-server's /v1/audio/speech; empty =
     * the endpoint is disabled (503). */
    std::string audio_decoder;
    /** From --embedding-model P: path to a BERT embedding GGUF for
     * locus-server's /v1/embeddings; empty = the chat model embeds. */
    std::string embedding_model;
    /** From --rerank-model P: path to a reranker GGUF for
     * locus-server's /v1/rerank; empty = the endpoint answers 503. */
    std::string rerank_model;
    /** From --guard-model P: a Llama Guard 3 GGUF that checks
     * locus-server's chat requests; empty = off. */
    std::string guard_model;
    /** From --guard-categories S1,S9: the categories that reject;
     * empty = all. */
    std::vector<std::string> guard_categories;
    /** From each --guard SPEC, in order (parsed by locus-server). */
    std::vector<std::string> guards;
    /** From each --trust-caller-from IDENTITY: callers (a router's key)
     * whose X-Locus-Caller header names the real caller (i#1791). */
    std::vector<std::string> trust_caller_from;
    /** From --image-classifier P: path to a CNN GGUF for locus-server's
     * /v1/classify; empty = the endpoint answers 503. */
    std::string image_classifier;
    /** From --mmproj P: path to a Qwen2.5-VL vision tower GGUF for
     * image input in chat (i#1092); empty = none. */
    std::string mmproj;
    /** From --chat-template NAME: the chat template to use instead of
     * the GGUF's (one of chat::ChatTemplate::names(), i#1152); empty =
     * the GGUF's. */
    std::string chat_template;
    /** From --max-tokens N: per-request output-token cap (0 = the
     * server default). */
    std::uint32_t max_tokens = 0;
    /** From --audio-max-tokens N: per-request audio-token cap for
     * /v1/audio/speech (0 = the server default). */
    std::uint32_t audio_max_tokens = 0;
    /** From --max-embedding-tokens N: the token cap of one chat-model
     * /v1/embeddings request over all its inputs (0 = no cap;
     * UINT32_MAX = not given, the server default). */
    std::uint32_t max_embedding_tokens = UINT32_MAX;
    /** From --image-decoder P: path to the VQ-16 decoder GGUF (arch
     * "vq16") enabling locus-server's /v1/images/generations; empty =
     * the endpoint is disabled (503). */
    std::string image_decoder;
    /** From --image-model D: directory of the PixArt-alpha pipeline's
     * GGUFs, enabling locus-server's /v1/images/generations for it;
     * empty = off. */
    std::string image_model;
    /** From --image-model-name NAME: the image model's id in
     * /v1/models (i#1890); empty = its family name. */
    std::string image_model_name;
    /** From --text-encoder HOST:PORT and --text-encoder-key-file F:
     * FLUX.2's text encoder on a locus-text-encoder (i#1621); empty =
     * the one in image_model. */
    std::string text_encoder, text_encoder_key_file;
    /** From --lora-dir D: directory of FLUX.1 LoRA GGUFs for the image
     * requests' lora field; empty = no LoRAs. */
    std::string lora_dir;
    /** From --register URL, --register-as A, --register-key-file F:
     * register with a locus-router (empty: do not). */
    std::string register_url, register_as, register_key_file;
    /** From --video-model D: directory of the LTX-Video pipeline's
     * GGUFs, enabling locus-server's /v1/videos; empty = off. */
    std::string video_model;
    /** From --ffmpeg P: the ffmpeg that encodes videos (default: the
     * one on PATH). */
    std::string ffmpeg = "ffmpeg";
    /** From --concurrent N: submit the prompt N times and report
     * aggregate throughput (bench mode; default 1 = normal run). */
    std::uint32_t concurrent = 1;
    /** --prefill-f16: f16 operand staging in Vulkan prefill. */
    bool prefill_f16 = false;
    /** --speculative: prompt-lookup speculative decoding. */
    bool speculative = false;
    /** --event-loop: locus-server on http::LoopServer (i#931). */
    bool event_loop = false;
    /** From --model-queue N: requests that may wait for a busy
     * embedding, rerank or classifier model (i#1745). */
    std::uint32_t model_queue = 2;
    /** From --spec-draft N: most draft tokens per verify (0 = the
     * engine default). */
    std::uint32_t spec_draft = 0;
    /** --spec-fixed: draft spec_draft tokens every time. */
    bool spec_fixed = false;
    /** From --kv-type T: KV cache precision (kv_type_ok false when
     * T names no type; kv_type_name keeps it for the error). */
    locus::kv::KvType kv_type = locus::kv::KvType::kF32;
    /** Whether --kv-type was given; else default_kv_type() picks. */
    bool kv_type_set = false;
    bool kv_type_ok = true;
    std::string kv_type_name;
    /** From --prefix-cache-dir DIR: the disk tier of the prefix cache
     * (i#416; empty = off). */
    std::string prefix_cache_dir;
    /** From --prefix-cache-scope: "identity" (per caller, the default)
     *  or "global" (i#1748). */
    std::string prefix_cache_scope = "identity";
    /** From --no-prompt-cache: the RAM prompt-prefix cache off. */
    bool no_prompt_cache = false;
    /** From --prefix-cache-disk-mib N: its cap in MiB. */
    std::uint32_t prefix_cache_disk_mib = 4096;
    /** From --prefix-cache-helper PATH and --prefix-cache-helper-arg:
     *  the helper that keeps that tier instead of a directory (i#655;
     *  empty = none). */
    std::vector<std::string> prefix_cache_helper;
    /** --prefix-cache-helper-arg values, before PATH is known. */
    std::vector<std::string> prefix_cache_helper_args;
    /** From --prefix-cache-key-file PATH: sign the tier's files with
     *  the key in PATH (i#830; empty = unsigned). */
    std::string prefix_cache_key_file;
    /** From --device N: the GPU for --backend vulkan / cuda (i#572);
     *  unset means the backend's first device. */
    std::uint32_t device = 0;
    bool device_set = false;
    /** Every --device, in order (locus-server: one per engine, i#929);
     *  `device` is the last. */
    std::vector<std::uint32_t> devices;
    /** From --engines N: locus-server's engine count (0 = one, or one
     *  per --device). */
    std::uint32_t engines = 0;
    /** --batch-decode: enable R10 cross-sequence batched decode. */
    bool batch_decode = false;
    /** --no-batch-prefill: force per-token prompt ingestion. */
    bool no_batch_prefill = false;
    /** --remote-experts H:P=LO:HI (repeatable): expert hosts, as given;
     *  locus-run parses them (parse_remote_experts). */
    std::vector<std::string> remote_experts;
    /** --remote-experts-key-file P: the expert hosts' shared key (i#850;
     *  empty = no handshake). */
    std::string remote_experts_key_file;
    /** --timing: locus-run prints prefill/decode rates. */
    bool timing = false;
    /** --warmup: locus-run runs a throwaway request first. */
    bool warmup = false;
    /** --backends was given: list and exit. */
    bool list = false;
    /** --archs was given: list architectures and exit. */
    bool list_archs = false;
    /** --quants: list loadable quant types and exit. */
    bool list_quants = false;
    /** --tokenizers: list tokenizer families and exit. */
    bool list_tokenizers = false;
    /** --capabilities: dump archs+backends+quants+tokenizers. */
    bool list_capabilities = false;
    /** --help / -h was given: print usage and exit. */
    bool help = false;
    /** The first numeric flag (--ctx, --concurrent, --audio-max-tokens)
     * whose value is not an integer in [0, INT_MAX], e.g. "--ctx"; empty
     * when all parsed. bad_number_value keeps the value for the error. */
    std::string bad_number_flag;
    std::string bad_number_value;
    /** The first argument the parser refused (an unknown "--" flag, a
     * value flag with no value, a value on a switch), as a message;
     * empty when none was (i#1694). */
    std::string error;
};

/**
 * The KV cache type without --kv-type (i#1245): f16 on Metal from Apple
 * family 8 (the M4 Max: decode at 2101 positions +5% Q8_0, +6.5%
 * Q4_K_M; the M2 Pro, i#1400: prefill +0.6% to +4.4%, decode level),
 * f32 below it (the M1, not measured). On the
 * neon backend f16 for a model whose attention reads the stored halves
 * (TransformerModel::f16_kv_rows), i#1365: decode level at 29 tokens,
 * up to 1.35 times f32's at 2120 (M2 Pro CPU; 1.3 to 1.4 times on a
 * Pi 5 at 2048), prefill the same or faster. f32 elsewhere.
 * @param backend The backend picked for the model.
 * @param apple_family The Metal GPU's Apple family (0 if none).
 * @param f16_kv_rows The model's f16_kv_rows().
 * @returns The KV type.
 */
inline locus::kv::KvType default_kv_type(std::string_view backend,
                                         int apple_family,
                                         bool f16_kv_rows = false) {
    if (backend == "metal" && apple_family >= 8) {
        return locus::kv::KvType::kF16;
    }
    if (backend == "neon" && f16_kv_rows) {
        return locus::kv::KvType::kF16;
    }
    return locus::kv::KvType::kF32;
}

/** default_kv_type for the backend picked and the model, reading the
 *  Metal GPU's family when it is Metal. */
inline locus::kv::KvType default_kv_type(
    std::string_view backend, const locus::model::TransformerModel& model) {
    return default_kv_type(
        backend,
        backend == "metal"
            ? locus::backend::metal::Context::get().apple_family()
            : 0,
        model.f16_kv_rows());
}

/**
 * Parses a --kv-type value.
 * @param name f32, f16, q8 or q4.
 * @param out Set to the type when name is valid.
 * @returns Whether name is valid.
 */
inline bool parse_kv_type(std::string_view name, locus::kv::KvType& out) {
    using locus::kv::KvType;
    if (name == "f32") {
        out = KvType::kF32;
    } else if (name == "f16") {
        out = KvType::kF16;
    } else if (name == "q8") {
        out = KvType::kQ8;
    } else if (name == "q4") {
        out = KvType::kQ4;
    } else {
        return false;
    }
    return true;
}

/** One --remote-experts value: the expert host and the experts it
 *  serves, [lo, hi). */
struct RemoteExpertsSpec {
    std::string host;
    int port = 0;
    std::uint32_t lo = 0;
    std::uint32_t hi = 0;
};

/**
 * Parses a --remote-experts value, "HOST:PORT=LO:HI" (HOST may be a
 * bracketed IPv6 literal, as parse_hostport takes it).
 *
 * @returns false when it is malformed, the port is 0, or LO >= HI.
 */
inline bool parse_remote_experts(const std::string& s,
                                 RemoteExpertsSpec& out) {
    const auto eq = s.rfind('=');
    if (eq == std::string::npos) {
        return false;
    }
    RemoteExpertsSpec r;
    if (!locus::pipeline::parse_hostport(s.substr(0, eq), r.host, r.port) ||
        r.host.empty() || r.port == 0) {
        return false;
    }
    const std::string range = s.substr(eq + 1);
    const auto colon = range.find(':');
    int lo = 0, hi = 0;
    if (colon == std::string::npos ||
        !parse_nonneg_int(range.substr(0, colon), lo) ||
        !parse_nonneg_int(range.substr(colon + 1), hi) || lo >= hi) {
        return false;
    }
    r.lo = static_cast<std::uint32_t>(lo);
    r.hi = static_cast<std::uint32_t>(hi);
    out = std::move(r);
    return true;
}

namespace detail {

/**
 * Sets `dst` from `v` through parse_nonneg_int, so "-1" is an error
 * instead of wrapping to 4294967295 on the cast to uint32_t (i#176).
 * The first bad value is kept for the error.
 */
inline void set_number(BackendArgs& o, std::string_view flag,
                       const std::string& v, std::uint32_t& dst) {
    int n = 0;
    if (parse_nonneg_int(v, n)) {
        dst = static_cast<std::uint32_t>(n);
    } else if (o.bad_number_flag.empty()) {
        o.bad_number_flag = std::string(flag);
        o.bad_number_value = v;
    }
}

/** A flag that takes a value, as "--name VALUE" or "--name=VALUE". */
struct ValueFlag {
    std::string_view name;
    void (*set)(BackendArgs&, const std::string&);
    /** The value goes to a helper as is, so the space form may take a
     *  value that starts with "--" (--auth-helper-arg --verbose). */
    bool raw = false;
};

/** A flag that takes no value. */
struct SwitchFlag {
    std::string_view name;
    bool BackendArgs::*field;
};

/** @returns the switch named `name`, or nullptr. */
inline const SwitchFlag* find_switch_flag(std::string_view name) {
    static constexpr SwitchFlag kFlags[] = {
        {"--backends", &BackendArgs::list},
        {"--archs", &BackendArgs::list_archs},
        {"--quants", &BackendArgs::list_quants},
        {"--tokenizers", &BackendArgs::list_tokenizers},
        {"--capabilities", &BackendArgs::list_capabilities},
        {"--help", &BackendArgs::help},
        {"--prefill-f16", &BackendArgs::prefill_f16},
        {"--speculative", &BackendArgs::speculative},
        {"--event-loop", &BackendArgs::event_loop},
        {"--spec-fixed", &BackendArgs::spec_fixed},
        {"--batch-decode", &BackendArgs::batch_decode},
        {"--no-batch-prefill", &BackendArgs::no_batch_prefill},
        {"--timing", &BackendArgs::timing},
        {"--warmup", &BackendArgs::warmup},
        {"--no-prompt-cache", &BackendArgs::no_prompt_cache},
    };
    for (const SwitchFlag& f : kFlags) {
        if (f.name == name) return &f;
    }
    return nullptr;
}

/** @returns the value flag named `name`, or nullptr. */
inline const ValueFlag* find_value_flag(std::string_view name) {
    using A = BackendArgs;
    using S = const std::string&;
    static constexpr ValueFlag kFlags[] = {
        {"--backend", [](A& o, S v) { o.choice = v; }},
        {"--ctx", [](A& o, S v) { set_number(o, "--ctx", v, o.ctx); }},
        {"--metrics-path", [](A& o, S v) { o.metrics_path = v; }},
        {"--host",
         [](A& o, S v) {
             // "*" binds every interface (kAnyHost).
             o.host = v == "*" ? std::string() : v;
         }},
        {"--auth-helper", [](A& o, S v) { o.auth_helper = {v}; }},
        {"--auth-helper-arg",
         [](A& o, S v) { o.auth_helper_args.push_back(v); }, true},
        {"--max-conns-per-ip",
         [](A& o, S v) {
             set_number(o, "--max-conns-per-ip", v, o.max_conns_per_ip);
         }},
        {"--tcp-keepalive",
         [](A& o, S v) {
             if (!parse_tcp_keepalive(v, o.tcp_keepalive_idle,
                                      o.tcp_keepalive_intvl,
                                      o.tcp_keepalive_count) &&
                 o.bad_number_flag.empty()) {
                 o.bad_number_flag = "--tcp-keepalive";
                 o.bad_number_value = v;
             }
         }},
        {"--sse-keepalive",
         [](A& o, S v) {
             set_number(o, "--sse-keepalive", v, o.sse_keepalive);
         }},
        {"--audio-decoder", [](A& o, S v) { o.audio_decoder = v; }},
        {"--embedding-model", [](A& o, S v) { o.embedding_model = v; }},
        {"--rerank-model", [](A& o, S v) { o.rerank_model = v; }},
        {"--guard", [](A& o, S v) { o.guards.push_back(v); }},
        {"--trust-caller-from",
         [](A& o, S v) {
             // An empty identity is a request with no credential: never
             // a trusted router (i#1791).
             if (!v.empty()) {
                 o.trust_caller_from.push_back(v);
             } else if (o.error.empty()) {
                 o.error = "--trust-caller-from needs a non-empty identity";
             }
         }},
        {"--guard-model", [](A& o, S v) { o.guard_model = v; }},
        {"--guard-categories",
         [](A& o, S v) {
             o.guard_categories.clear();
             std::size_t at = 0;
             while (at <= v.size()) {
                 const std::size_t comma = v.find(',', at);
                 const std::string c = v.substr(
                     at, comma == std::string::npos ? std::string::npos
                                                    : comma - at);
                 if (!c.empty()) o.guard_categories.push_back(c);
                 if (comma == std::string::npos) break;
                 at = comma + 1;
             }
         }},
        {"--image-classifier", [](A& o, S v) { o.image_classifier = v; }},
        {"--mmproj", [](A& o, S v) { o.mmproj = v; }},
        {"--chat-template", [](A& o, S v) { o.chat_template = v; }},
        {"--max-tokens",
         [](A& o, S v) { set_number(o, "--max-tokens", v, o.max_tokens); }},
        {"--audio-max-tokens",
         [](A& o, S v) {
             set_number(o, "--audio-max-tokens", v, o.audio_max_tokens);
         }},
        {"--max-embedding-tokens",
         [](A& o, S v) {
             set_number(o, "--max-embedding-tokens", v,
                        o.max_embedding_tokens);
         }},
        {"--image-decoder", [](A& o, S v) { o.image_decoder = v; }},
        {"--image-model", [](A& o, S v) { o.image_model = v; }},
        {"--image-model-name", [](A& o, S v) { o.image_model_name = v; }},
        {"--text-encoder", [](A& o, S v) { o.text_encoder = v; }},
        {"--text-encoder-key-file",
         [](A& o, S v) { o.text_encoder_key_file = v; }},
        {"--lora-dir", [](A& o, S v) { o.lora_dir = v; }},
        {"--register", [](A& o, S v) { o.register_url = v; }},
        {"--register-as", [](A& o, S v) { o.register_as = v; }},
        {"--register-key-file", [](A& o, S v) { o.register_key_file = v; }},
        {"--video-model", [](A& o, S v) { o.video_model = v; }},
        {"--ffmpeg", [](A& o, S v) { o.ffmpeg = v; }},
        {"--concurrent",
         [](A& o, S v) { set_number(o, "--concurrent", v, o.concurrent); }},
        {"--spec-draft",
         [](A& o, S v) { set_number(o, "--spec-draft", v, o.spec_draft); }},
        {"--model-queue",
         [](A& o, S v) {
             set_number(o, "--model-queue", v, o.model_queue);
         }},
        {"--kv-type",
         [](A& o, S v) {
             o.kv_type_name = v;
             o.kv_type_ok = parse_kv_type(v, o.kv_type);
             o.kv_type_set = true;
         }},
        {"--prefix-cache-dir", [](A& o, S v) { o.prefix_cache_dir = v; }},
        {"--prefix-cache-scope",
         [](A& o, S v) { o.prefix_cache_scope = v; }},
        {"--prefix-cache-helper",
         [](A& o, S v) { o.prefix_cache_helper = {v}; }},
        {"--prefix-cache-helper-arg",
         [](A& o, S v) { o.prefix_cache_helper_args.push_back(v); }, true},
        {"--prefix-cache-key-file",
         [](A& o, S v) { o.prefix_cache_key_file = v; }},
        {"--prefix-cache-disk-mib",
         [](A& o, S v) {
             set_number(o, "--prefix-cache-disk-mib", v,
                        o.prefix_cache_disk_mib);
         }},
        {"--device",
         [](A& o, S v) {
             set_number(o, "--device", v, o.device);
             o.device_set = true;
             o.devices.push_back(o.device);
         }},
        {"--engines",
         [](A& o, S v) { set_number(o, "--engines", v, o.engines); }},
        {"--remote-experts",
         [](A& o, S v) { o.remote_experts.push_back(v); }},
        {"--remote-experts-key-file",
         [](A& o, S v) { o.remote_experts_key_file = v; }},
    };
    for (const ValueFlag& f : kFlags) {
        if (f.name == name) return &f;
    }
    return nullptr;
}

}  // namespace detail

/**
 * Parses the flags locus-server and locus-run share (i#1694: strict).
 * Every value flag takes "--name VALUE" and "--name=VALUE". An argument
 * that does not start with "--" is positional (so a locus-run prompt
 * may start with "-"), as is every argument after "--". Refused, with
 * the first one kept in BackendArgs::error: a "--" flag that names no
 * flag, a value flag with no value (the space form takes no value that
 * starts with "--", except for the *-arg flags), and "=VALUE" on a
 * switch.
 *
 * @param argc As main's.
 * @param argv As main's.
 * @returns The parsed flags; check `error` and `bad_number_flag` first.
 */
inline BackendArgs parse_backend_args(int argc, char** argv) {
    BackendArgs out;
    const auto fail = [&out](std::string msg) {
        if (out.error.empty()) out.error = std::move(msg);
    };
    bool options = true;
    for (int i = 1; i < argc; ++i) {
        const std::string_view a = argv[i];
        if (!options || a.rfind("--", 0) != 0) {
            if (options && a == "-h") {
                out.help = true;
            } else {
                out.positional.emplace_back(a);
            }
            continue;
        }
        if (a == "--") {
            options = false;  // the rest is positional
            continue;
        }
        const std::size_t eq = a.find('=');
        const std::string_view name = a.substr(0, eq);
        if (const detail::SwitchFlag* s = detail::find_switch_flag(name)) {
            if (eq != std::string_view::npos) {
                fail(std::string(name) + " takes no value");
            } else {
                out.*(s->field) = true;
            }
            continue;
        }
        const detail::ValueFlag* f = detail::find_value_flag(name);
        if (f == nullptr) {
            fail("unknown flag " + std::string(name));
            continue;
        }
        if (eq != std::string_view::npos) {
            f->set(out, std::string(a.substr(eq + 1)));
        } else if (i + 1 < argc &&
                   (f->raw ||
                    std::string_view(argv[i + 1]).rfind("--", 0) != 0)) {
            f->set(out, argv[++i]);
        } else {
            fail(std::string(name) + " needs a value");
        }
    }
    if (!out.prefix_cache_helper.empty()) {
        out.prefix_cache_helper.insert(out.prefix_cache_helper.end(),
                                       out.prefix_cache_helper_args.begin(),
                                       out.prefix_cache_helper_args.end());
    }
    if (!out.auth_helper.empty()) {
        out.auth_helper.insert(out.auth_helper.end(),
                               out.auth_helper_args.begin(),
                               out.auth_helper_args.end());
    }
    return out;
}

/**
 * @param a The parsed flags.
 * @param max The positional arguments the tool takes (2 for
 *     locus-server, 3 for locus-run).
 * @returns An error naming the first positional argument past `max`,
 *     or an empty string when there is none (i#1694).
 */
inline std::string positional_error(const BackendArgs& a, std::size_t max) {
    if (a.positional.size() <= max) return {};
    return "unexpected argument '" + a.positional[max] + "' (at most " +
           std::to_string(max) + " arguments besides the flags)";
}

/** @returns what is wrong with the disk prefix tier flags, or an
 *  empty string when nothing is. */
inline std::string prefix_cache_error(const BackendArgs& a) {
    if (a.prefix_cache_scope != "identity" &&
        a.prefix_cache_scope != "global") {
        return "--prefix-cache-scope takes identity or global, not '" +
               a.prefix_cache_scope + "'";
    }
    const bool helper = !a.prefix_cache_helper.empty();
    if (!a.prefix_cache_helper_args.empty() && !helper) {
        return "--prefix-cache-helper-arg needs --prefix-cache-helper";
    }
    if (helper && !a.prefix_cache_dir.empty()) {
        return "--prefix-cache-dir and --prefix-cache-helper exclude "
               "each other";
    }
    if ((helper || !a.prefix_cache_dir.empty()) &&
        a.prefix_cache_disk_mib == 0) {
        return "--prefix-cache-disk-mib must be > 0";
    }
    if (!a.prefix_cache_key_file.empty() && !helper &&
        a.prefix_cache_dir.empty()) {
        return "--prefix-cache-key-file needs --prefix-cache-dir or "
               "--prefix-cache-helper";
    }
    return {};
}

/**
 * locus-run's --warmup request. It is the prompt reversed: the same
 * length, so the same prefill path, and no prefix the timed run could
 * reuse. With a disk prefix tier it is the first token alone, so no
 * full block of it enters the cache and is written to disk at exit.
 * @param ids The prompt's tokens.
 * @param a The parsed flags (the disk tier's).
 * @returns The tokens to submit as the warmup (empty for an empty
 *     prompt).
 */
template <typename T>
std::vector<T> warmup_prompt(const std::vector<T>& ids,
                             const BackendArgs& a) {
    if (ids.empty()) {
        return {};
    }
    if (!a.prefix_cache_dir.empty() || !a.prefix_cache_helper.empty()) {
        return {ids.front()};
    }
    return std::vector<T>(ids.rbegin(), ids.rend());
}

/**
 * Applies --device (i#572): binds the chosen GPU before the model loads,
 * so its weights and KV pool land there.
 * @returns "" (applied, or no --device), or an error for --device
 *     without a GPU backend.
 * @throws std::out_of_range / std::runtime_error from the backend for
 *     a device it does not have.
 */
inline std::string apply_device(const BackendArgs& a) {
    if (!a.device_set) {
        return "";
    }
    // --backend, else LOCUS_BACKEND, as the registry picks.
    std::string be = a.choice;
    if (be.empty()) {
        if (auto env = locus::sys::env_str("LOCUS_BACKEND")) {
            be = std::move(*env);
        }
    }
    if (a.devices.size() > 1) {
        // One engine per device (locus-server, i#929): each engine binds
        // its own thread, so no process device is set here.
        return be == "vulkan"
                   ? ""
                   : "several --device entries need --backend vulkan";
    }
    if (be == "vulkan") {
        locus::backend::vulkan_set_device(static_cast<int>(a.device));
        return "";
    }
    if (be == "cuda") {
        locus::backend::cuda_set_device(static_cast<int>(a.device));
        return "";
    }
    return "--device requires --backend vulkan or --backend cuda";
}

/**
 * locus-server's startup warnings about its listen address (i#1780).
 * Loopback is pipeline::is_loopback_host (localhost, ::1, 127.0.0.0/8),
 * as locus-stage, the driver and locus-router decide it.
 * @param host The --host value ("" is every interface; "*" is "" here).
 * @param has_auth_helper Whether --auth-helper is set.
 * @param registers Whether --register names a router.
 * @returns The lines to print, each without a newline; none when the
 *     address needs no warning.
 */
inline std::vector<std::string> listen_warnings(const std::string& host,
                                                bool has_auth_helper,
                                                bool registers) {
    std::vector<std::string> out;
    const bool loopback = locus::pipeline::is_loopback_host(host);
    if (!loopback && !has_auth_helper) {
        out.push_back(
            "warning: not loopback and no --auth-helper: anyone who can "
            "reach this server can use it");
    }
    if (loopback && registers) {
        out.push_back("warning: listening on " + host +
                      ", loopback only (the default); a router on "
                      "another machine cannot reach this server: pass "
                      "--host with its address, or --host '*'");
    }
    return out;
}

}  // namespace locus_tools
