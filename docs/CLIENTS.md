# Clients and endpoints

locus speaks the OpenAI and the Anthropic HTTP protocols, so a tool
that talks either can use it as a local model server. Client
environment-variable names change; check them against the client's
own docs.

## Endpoints

| Method and path               | Protocol  | Notes                                       |
|-------------------------------|-----------|---------------------------------------------|
| POST /v1/completions          | OpenAI    | text completion, SSE stream                 |
| POST /v1/chat/completions     | OpenAI    | chat, SSE stream, tools, image input        |
| POST /v1/embeddings           | OpenAI    | string or array input; CPU and CUDA only    |
| POST /v1/classify             | HF-style  | image labels; needs `--image-classifier`    |
| GET  /v1/models (and /{id})   | OpenAI    | model discovery                             |
| POST /v1/audio/speech         | OpenAI    | Orpheus-TTS; needs `--audio-decoder`        |
| POST /v1/images/generations   | OpenAI    | Janus, PixArt, FLUX, Qwen-Image, HiDream    |
| POST /v1/images/edits         | OpenAI    | Qwen-Image-Edit, FLUX, HiDream; JSON        |
| POST /v1/videos               | OpenAI    | LTX-Video job; see Video output             |
| GET  /v1/videos/{id}          | OpenAI    | the job: status, progress, error            |
| GET  /v1/videos/{id}/content  | OpenAI    | the MP4 of a completed job                  |
| POST /v1/messages             | Anthropic | Messages API, SSE stream, tools, images     |
| POST /v1/responses            | OpenAI    | Responses API, stateless, SSE stream, tools |
| GET  /health                  |           | liveness                                    |
| GET  /metrics                 |           | Prometheus text; HTTP, stage, layer, GPU    |

`/health` and `/metrics` answer while every worker is busy in a
generation: the thread that accepts connections serves them (with
`--event-loop`, `/health` only). With auth
on, `/metrics` gets that only for a credential in the auth cache (after
its first scrape); a new credential goes to the worker pool, so it
waits for a free worker. The KV gauges are those of the last engine
step.

Every reply from a model (text, embeddings, rerank, classify, speech,
images, video) says which model ran, in two headers. `X-Model` is
one token: the GGUF's architecture for a single model (`llama`,
`qwen2vl`, `bert`), or the pipeline (`janus-pro`, `pixart`, `flux`,
`flux-kontext`, `flux2-klein`, `flux2-dev`, `qwen-image`,
`qwen-image-edit`, `hidream-o1`, `qwen-image-2.1`, `ideogram-4.6`,
`ltx-video`).
`X-Model-Files` lists each GGUF it uses (for a pipeline, the GGUFs it
loaded from its folder, not others kept there), in the RFC 8941 style:
the file name, then `name` (`general.name`), `version`
(`general.version`, else the first 12 hex digits of
`general.source.revision`) when set, and `type`, the tensor type that
holds most of the file's bytes, which says whether and how it is
quantized (`q4_k` for a Q4_K_M file):

    X-Model: llama
    X-Model-Files: "llama-3.2-1b-q4_k_m.gguf";name="Llama 3.2 1B Instruct";type=q4_k

A FLUX reply that applied LoRAs adds `X-Image-Lora`, each LoRA's name
and scale (`"line-art";scale=0.6`). The server reads these from the
GGUF headers once, at startup; it hashes no weights. An error reply
(400, 503) may carry them too, naming the model that would have run.
A GGUF whose architecture is not a header token gets no `X-Model`.

Embeddings, rerank, classify, speech and image chat run one request
at a time per model. While one runs, up to `--model-queue` (default 2)
embedding, rerank or classify requests wait, and the rest get a 503
with `Retry-After: 1`; speech and image chat never wait (a 503 with
`Retry-After: 10`). Retry a 503 after `Retry-After` seconds. All
waiting and running requests on these routes together leave two of the
server's HTTP threads free for the other routes.

The chat endpoints and `/v1/responses` accept a `tools` list and
return structured tool calls (OpenAI `tool_calls`, Anthropic
`tool_use`, Responses `function_call` items), streamed or not.
The OpenAI paths also support `logprobs` and `usage` accounting.
A stream that fails part way (a lost device, a full KV pool) ends with
an error event, not a finish reason: OpenAI `data: {"error": ...}` and
`[DONE]`, Anthropic `event: error`, Responses `response.failed`.
Prompt tokens served from the prefix cache, in RAM or (with
`--prefix-cache-dir DIR`, capped by `--prefix-cache-disk-mib`) on
disk, count as `usage.prompt_tokens_details.cached_tokens` (Anthropic:
`cache_read_input_tokens`). The disk cache keeps each prefix's prompt
tokens, so DIR must not be readable by other users (files are 0600).
The server refuses a DIR that another user owns or that group or
others can write. It prints its cache key at boot (`prefix cache key
<16 hex>`); after an upgrade or a model change, `locus-prefix-clean
--keep KEY DIR` (a KEY for each server sharing DIR) removes the files
no server will read again.

The prefix cache is scoped by caller (`--prefix-cache-scope identity`,
the default): a request reuses only prefixes that the same auth
identity sent, in RAM and on disk, and so does a `--guard` model's
own prompt cache, so neither `cached_tokens` nor a guard check's time
can tell one client what another sent. Each caller then holds its own
copy of a shared system prompt. The scope needs an auth helper that
names its callers (`locus-auth-helper` names each key `user:N`): with
auth off, or a helper that gives no identity, every caller shares one
scope. Behind `locus-router` in `--upstream-auth key` mode the server
sees the router's one key; the router sends each client's identity in
`X-Locus-Caller` (base64), and a server started with
`--trust-caller-from <the router key's identity>` takes the caller
from it, so each client keeps its own scope (a bad header from the
router is a 400; the header from any other caller is ignored). A
router with auth off has no client identity, so its clients share one
scope. `--prefix-cache-scope global` shares one cache across callers
on purpose (one tenant with many keys); `--no-prompt-cache` turns the
RAM cache off. Files written before scopes, and every file of the
shared scope, keep their names and stay readable.

Structured output forces the reply to match a format, by masking the
tokens that would break it:

| Field                        | Endpoints                      |
|------------------------------|--------------------------------|
| `response_format`            | chat completions, completions  |
| `text.format`                | /v1/responses                  |
| `output_config.format`       | /v1/messages                   |
| `output_format` (older beta) | /v1/messages                   |

The format's `type` is `json_object` (a JSON object), `json_schema`
(Chat Completions puts the schema in `json_schema.schema`, the others
in `schema`), or, as locus extensions, `grammar` (a GBNF grammar in
`grammar`, start rule `root`) or `regex` (in `regex`, matched whole).
A schema's properties come out in its order. Supported keywords:
type, const, enum, anyOf, oneOf, $ref with $defs, properties,
required, additionalProperties, items, prefixItems, min/max items and
length, pattern and the formats date, time, date-time and uuid;
numeric bounds are not enforced. A bad schema, grammar or regex is a
400.

Every error body is JSON. `/v1/messages` uses Anthropic's nested
envelope; every other route, and an error the HTTP layer answers
before any route (a malformed request, a 408, a 413, a 505), uses the
OpenAI flat one, `{"error": {"message": ..., "type": ...}}`, with
`invalid_request_error` for a request the client got wrong and
`server_error` or `api_error` otherwise; a request cancelled because
the client left (499) is `api_error` on every route.

Images in chat requests (an OpenAI `image_url` part with a base64
`data:` URL, or an Anthropic base64 image block) need a Janus-Pro
model whose GGUF holds the vision tower, or a Qwen2.5-VL model with
its vision tower given by `--mmproj` (llama.cpp's mmproj GGUF). With
Qwen2.5-VL each image keeps its size within the processor's bounds
(sides rounded to multiples of 28, at most 12.8 million pixels), one
token per 28 x 28 pixels, and the language model runs on a CPU
backend. A large photo is many tokens (4000 x 3000 is about 15,000):
a prompt that does not fit `--ctx` with `max_tokens` is refused
before the image is processed, and a client that wants it faster
sends the image smaller. locus never fetches a URL.
Requests with images do not support streaming, tools or structured
output yet (each is a 400).

### Image output

`/v1/images/generations` returns one PNG as `b64_json`, from either
model the server loaded. A request whose `model` names a model (the
prefixes below) runs on it, or gets a 400 when that model is not
loaded; it never runs on another one. The most specific name matches
first, so `flux` names FLUX.1 and `qwen-image` names Qwen-Image: with
only FLUX.2 or only Qwen-Image 2.1 loaded they get a 400; send
`flux2-...` or `qwen-image-2.1`. "Every request" below means
every request that names no model (or an unknown one, such as
`dall-e-3`); the same holds for `/v1/images/edits`. With HiDream-O1's
edits and FLUX.2, Qwen-Image 2.1 or Ideogram 4.6 loaded (and no
Qwen-Image-Edit or Kontext), an edit that names no model gets a 400
that lists the names to send.

`/v1/models` lists the image (and video) model after the language
model, under its family name: `pixart`, `flux`, `flux-kontext`,
`flux2-klein`, `flux2-dev`, `qwen-image`, `qwen-image-edit`,
`qwen-image-2.1`, `ideogram-4.6`, `janus-pro`, `hidream-o1`,
`ltx-video`; `--image-model-name NAME` replaces the image one (for
example `qwen-image-2.1-turbo`), and the server prints the ids at
start. `locus-router` sends a request to the instances that list its
`model`, so behind a router a client sends, for an image request, the
image model's id (not the language model's, also listed). A model
that no instance lists still goes to any instance of the kind (the
router logs the first such name), and a lone server takes any name as
above, so a typo in `model` can reach another model's server.

| Model        | Server flag                   | Image               | Extra fields (defaults)                                                                                                   |
|--------------|-------------------------------|---------------------|---------------------------------------------------------------------------------------------------------------------------|
| Janus-Pro-1B | `--image-decoder <vq16.gguf>` | 384x384             | `cfg` (5), `temperature` (1; 0 = argmax), `seed` (random)                                                                 |
| PixArt-alpha | `--image-model <dir>`         | 512x512             | `steps` (20, up to 100), `guidance_scale` (4.5), `seed` (random), `negative_prompt`                                       |
| FLUX.1       | `--image-model <dir>`         | WxH (*)             | `steps` (28, 4 for schnell; up to 100), `guidance_scale` (3.5), `max_sequence_length` (512), `seed`, `lora`, `lora_scale` |
| HiDream-O1   | `--model <hidream.gguf>`      | WxH (**)            | `steps` (50, up to 100), `guidance_scale` (5, up to 20; 1 or less: no CFG), `seed` (random)                               |
| FLUX.2 klein | `--image-model <dir>`         | WxH (***)           | `steps` (4, up to 50), `seed` (random); the distilled model takes no guidance                                             |
| FLUX.2 dev   | `--image-model <dir>`         | WxH (***)           | `steps` (50, up to 50), `guidance_scale` (4, embedded: no CFG), `seed` (random)                                           |
| Qwen-Img 2.1 | `--image-model <dir>`         | WxH (****)          | `steps` (40, 2 to 100), `seed` (random); no guidance, as the reference pipeline's default                                 |
| Ideogram 4.6 | `--image-model <dir>`         | WxH (*****)         | `steps` (12, up to 100), `seed` (random); CFG-free, as the reference                                                      |

(*) `size` is any "WxH" with both sides multiples of 16, up to 2048 a
side and 1024 x 1024 pixels in all; the default is 1024x1024. On
Apple the DiT runs each step on Metal (CLIP, T5 and the VAE on
Vulkan; `LOCUS_FLUX_METAL=0` keeps the DiT on Vulkan, and a set
`LOCUS_IMAGE_ENGINE` puts it on that engine): on an M4 Max a
256x256 image with 4 steps takes about 11 s, and one step at
1024x1024 about 13 s; text generation on Metal waits at most one
transformer block. On another Vulkan GPU with unified memory the DiT
runs each step there, and text generation on the same GPU waits for
the whole step. Elsewhere FLUX runs on the CPU, minutes
per image even at 256 (the same 256x256 request takes about 490 s on
an M2 Pro's CPU). For FLUX.1 and PixArt, `--text-encoder HOST:PORT`
runs T5-XXL on a `locus-text-encoder --model <t5encoder.gguf>` there
(CLIP-L stays local), as for FLUX.2 below.

(**) HiDream-O1-Image (`scripts/image/convert-hidream-o1.py`) is
loaded when the `--model` GGUF holds its `hidream.*` keys: the chat
model is the denoiser. `size` is any "WxH" with both sides multiples
of 32 from 64 to 2048; the default is 1024x1024. The two-way attention
of its image tokens runs on the CPU backends only: on a Vulkan or CUDA
backend the server prints a warning at start and does not load it
(images answer 503). A request whose `model` starts with
`hidream` goes to it, and so does every request when no other image
model is loaded.

(***) FLUX.2 klein 4B (`scripts/image/convert-flux2.py`: its qwen3
text encoder, flux2 DiT and autoencoder_kl VAE GGUFs in one
`--image-model` folder) runs as diffusers' Flux2KleinPipeline: 4
distilled steps, no CFG. `size` is any "WxH" with both sides multiples
of 16 from 64 to 2048; the default is 1024x1024. Its DiT runs each step
on the GPU where the Vulkan device shares host memory (Apple, other
unified-memory GPUs; `LOCUS_FLUX_GPU=0` keeps it on the CPU), else on
the CPU, where large images are slow. A request whose `model` starts with
`flux2` goes to it, and so does every request unless both a Janus-Pro
model and its `--image-decoder` are loaded. FLUX.2 dev (FLUX
Non-Commercial License) runs the same way as diffusers' Flux2Pipeline,
with its llama text encoder (Mistral Small 3.1's first 30 layers,
`convert-flux2.py --text-type q8_0`, 18 GB) and its 32B DiT; on a 36 GB
host the DiT takes Q5_0 (`--dit-type q5_0`, 22 GB) or Q4_0 (18 GB). M4
Max, Vulkan, 512x512: about 20 s a step (Q5_0) or 21 s (Q4_0).
`--text-encoder HOST:PORT` runs the text encoder (klein's or dev's)
on a `locus-text-encoder --model <text.gguf>` there instead, so the
image host never reads the text GGUF's weights; with
`--text-encoder-key-file F` both ends prove they hold one key.
Startup fails when the remote encoder does not fit the DiT.

(****) Qwen-Image 2.1 (`scripts/image/convert-qwen-image-21.py`: its
qwen3vl text encoder, qwen_image_21 transformer and qwen_image_vae
GGUFs in one `--image-model` folder; Qwen Research License,
non-commercial use only) runs as diffusers' QwenImage21Pipeline
without guidance: the prompt's states fill the transformer's prefix
once, then each step runs the image tokens. `size` is any "WxH" with
both sides multiples of 32 from 64 to 2048; the default is 1024x1024.
A Qwen-Image-2.1-Turbo folder runs the schedule its checkpoint stores
(8 steps; `steps` is ignored). It runs on the CPU for now.
`--text-encoder HOST:PORT` runs its text encoder on a
`locus-text-encoder --model <qwen3vl.gguf>` there, as for FLUX.2
below. The server then edits when that GGUF has the vision tower; it
resizes the images and sends their pixels there (a 1024 x 1024
reference is 3 MiB). A prompt past 4096 tokens fails (the encoder logs
why), and an edit's prompt and image tokens at most 16380. A request
whose `model` starts with `qwen-image-2.1` goes to it, and so does every
request unless both a Janus-Pro model and its `--image-decoder` are
loaded.

(*****) Ideogram 4.6 dev (`scripts/image/convert-ideogram46.py`: its
qwen3vl text encoder, ideogram46 transformer and autoencoder_kl VAE
GGUFs in one `--image-model` folder; Ideogram 4.6 Non-Commercial
license, gated on Hugging Face) runs as the reference pipeline
(ideogram-oss/ideogram4.6) without guidance: the outputs of 13 of
Qwen3-VL-8B's 36 layers (all 36 run) condition one packed sequence of
text and image tokens, and its logit-normal schedule takes 12 steps.
`size` is any "WxH" with both sides multiples of 16, each from 256 to
8192 with an aspect ratio up to 6, within the VAE's 1024 x 1024 pixels
of area; the default is 1024x1024. The DiT and the VAE run on Vulkan
when the GPU maps host memory (unified memory), else on the CPU
(`LOCUS_IMAGE_ENGINE=cuda` puts them on a CUDA device, `vulkan` on any
Vulkan one, `cpu` on the CPU); the text
encoder runs on the CPU. For every diffusion model,
`LOCUS_IMAGE_VAE_ENGINE` (same names) moves the VAE, and the text
encoders or vision towers that the model runs on its engine, apart from
the DiT (unset, it follows the DiT). On a host with a CUDA device and
no unified-memory Vulkan one, every diffusion model runs on CUDA by
default when the CUDA GEMM takes the DiT's weights (Q4_K, Q5_K, Q6_K,
Q8_0, IQ4_XS, BF16 or F16); an F32 DiT stays on the CPU
(`LOCUS_IMAGE_ENGINE=cuda` runs it there). Where
a Metal device is usable (Apple) the
DiT runs on Metal and the VAE stays as above: on an M4 Max a Q8_0 DiT
step takes 2.5 s at 512 x 512 against 4.0 s on Vulkan, 15.2 s at
1024 x 1024 against 16.3 s; `LOCUS_IDEOGRAM_METAL=0` or a set
`LOCUS_IMAGE_ENGINE` keeps the DiT with the VAE. `LOCUS_FLUX_GPU=0`
turns off the DiT's whole-step GPU stream on any engine: each op runs
on its own, the linears on the engine and the rest on the CPU.
`--text-encoder HOST:PORT` runs its text
encoder on a `locus-text-encoder --model <qwen3vl.gguf>` there, as for
FLUX.2 below; reference images stay on the server. A prompt past 2048
tokens fails (the encoder logs why). A request whose `model` starts
with `ideogram` goes to it, and so does every request unless both a
Janus-Pro model and its `--image-decoder` are loaded.

A request whose `model` starts with `pixart` (or `flux`) goes to the
pipeline in `--image-model`, and so does every request unless both a
Janus-Pro model and its `--image-decoder` are loaded. The seed used
comes back in the `X-Image-Seed` response header; send it again to
repeat an image (with
the OpenAI SDK, `client.images.with_raw_response.generate(...)` gives
the headers). `n` must be 1,
`size` must be the model's (FLUX: see above), and `response_format`
must be `b64_json` (others are a 400). The PixArt directory holds the
three GGUFs from `scripts/text/convert-t5-encoder.py`,
`scripts/image/convert-pixart.py` and `scripts/image/convert-sd-vae.py`;
the FLUX directory holds the four from `scripts/image/convert-flux.py`
(`--dit-out`, `--clip-out`, `--vae-out`) and
`scripts/text/convert-t5-encoder.py` on the pipeline's `text_encoder_2`.
One image runs at a time; a second request while one runs gets a 503
with `Retry-After`.

`/v1/images/edits` runs FLUX.1 Kontext dev on a reference image: the
same character, object or scene, changed as the prompt says. A FLUX.1
dev or schnell checkpoint (its GGUF's `flux.kontext` false, written by
`scripts/image/convert-flux.py`) does not edit: the route answers 503. It takes
a JSON body, not OpenAI's multipart form: `image` is a base64 PNG or
JPEG, or a `data:` URL of one; `prompt`, `steps`, `guidance_scale`,
`max_sequence_length` and `seed` are as above. Without `size` the
output keeps the image's aspect at 1024 x 1024 pixels (as
FluxKontextPipeline does); with it, `size`'s aspect at `size`'s area
(at most 1024 x 1024), so "256x256" gives a faster 256 x 256 edit.
`auto_resize` (default true) resizes the reference to the nearest of
Kontext's training resolutions (about 1M pixels); false keeps its own
size (floored to 16), which is faster for a small image, and then the
image may have at most 1024 x 1024 pixels and 2048 a side.

With a Qwen-Image-Edit directory, `/v1/images/edits` runs that model
instead, as diffusers' QwenImageEditPipeline does: the prompt and the
reference image go through Qwen2.5-VL with the edit template, the
reference's VAE latents join the MMDiT's tokens, and the loop runs
true CFG. With Qwen-Image-Edit-2509's or 2511's transformer (the
converter marks it `edit-plus`; the other GGUFs are Qwen-Image-Edit's,
whose weights 2511 shares) it runs as QwenImageEditPlusPipeline: the
"Picture 1: " template, the vision tower's image at about 384 x 384
pixels, and for 2511 the reference conditioned at timestep 0. One
reference image for now. The body is the same JSON (`image`, `prompt`,
`seed`), plus `negative_prompt` (true CFG runs only with one; " " is the usual
choice), `true_cfg_scale` (default 4, from 0 to 100) and `steps` (2 to
100, default 50). Without `size` the output keeps the image's aspect
at about 1024 x 1024 pixels; `size` "WxH" sets it (sides 16 to 2048,
floored to multiples of 16). Each step runs the MMDiT twice with a
negative prompt. The reference is encoded at about 1024 x 1024 pixels
whatever `size` is, as diffusers does; `auto_resize` false (default
true) encodes it at the output's area when that is smaller (an output
above 1024 x 1024 keeps the default), so a small edit runs fewer
tokens per step and the model sees the reference at that resolution.
A 512 x 512 edit of 20 steps on an M4 Max with the Q8_0 MMDiT
denoises in 344 s instead of 1104 s (7.9 s per MMDiT pass instead of
24.6 s). The directory holds four GGUFs:
`scripts/image/convert-qwen-image.py`'s transformer and VAE (`--dit-out`,
`--vae-out`), and llama.cpp's Qwen2.5-VL-7B-Instruct language model
(with its tokenizer) and mmproj. The language model runs on the CPU;
the MMDiT and the VAE run on the GPU where it maps host memory. The
start noise is locus's seeded sampler, not torch's, so a seed gives
a different (but repeatable) image than diffusers.
`--text-encoder HOST:PORT` runs the language model and the vision
tower on a `locus-text-encoder --model <qwen2vl.gguf> --vision
<mmproj.gguf>` there, as for FLUX.2 below; the folder then needs only
the transformer and the VAE. The server sends the vision tower's
image (at most 384 x 384 pixels for the Plus models, about 1024 x
1024 for the plain one: 3 MiB) with both prompts.

A HiDream-O1-Image `--model` GGUF converted with its vision tower
(`scripts/image/convert-hidream-o1.py`; older conversions lack it and
do not edit) makes `/v1/images/edits` run its edits, as the reference's
generate_image does with reference images: `image` is one base64 PNG
or JPEG (or `data:` URL) or an array of up to 8; each goes through the
Qwen3-VL vision tower at about 384 x 384 pixels and its patches sit
beside the target's. The fields are as for its generations (`prompt`,
`size`, `steps`, `guidance_scale`, `seed`). Without `size`, one image
keeps its aspect at about 1024 x 1024 pixels (the reference uses 2048)
and several give 1024 x 1024. A request goes to it when its `model`
starts with `hidream`, or always when no other edit model is loaded.
CPU backends only, as its generations.

A Qwen-Image 2.1 folder whose text encoder GGUF holds the vision tower
(`scripts/image/convert-qwen-image-21.py --text-out`; Qwen Research
License, non-commercial use only) makes `/v1/images/edits` run its
edits, as QwenImage21Pipeline does with `image`: `image` is one base64
PNG or JPEG (or `data:` URL) or an array of up to 10; each is resized
to about `resolution` x `resolution` pixels (default 1024, from 256 to
2048), read by the text encoder through its vision tower, and its VAE
latents join the transformer's prefix. `prompt`, `steps` (40, 2 to
100) and `seed` are as for its generations; without `size` the output
takes the last image's aspect at that area. A request goes to it when
its `model` starts with `qwen-image-2.1`, or always unless HiDream-O1's
edits are loaded.

A FLUX.2 klein or dev folder (its VAE GGUF holds the encoder, as
`convert-flux2.py --vae-out` writes it) makes `/v1/images/edits` run
its edits, as Flux2KleinPipeline or Flux2Pipeline does with `image`:
`image` is one base64 PNG or JPEG (or `data:` URL) or an array of up
to 10, each 64 pixels a side or more with an aspect ratio up to 8.
Each is resized down to about 1024 x 1024 pixels when larger, cropped
to multiples of 16, and its VAE latents join the image tokens in every
DiT call. `prompt`, `steps`, `seed` and dev's `guidance_scale` are as
for its generations; without `size` the output takes the first image's
prepared size, as the reference does, so a wide image can give a side
past the 2048 cap of `size` (up to 2896 x 352) at about the same pixel
count. A request goes to it when its `model` starts with `flux2`, or
always unless HiDream-O1's edits are loaded.

An Ideogram 4.6 dev folder (its VAE GGUF holds the encoder, as
`convert-ideogram46.py --vae-out` writes it; Ideogram 4.6
Non-Commercial license) makes `/v1/images/edits` run its edits, as the
reference pipeline does with `reference_images`: `image` is one base64
PNG or JPEG (or `data:` URL) or an array of up to 10. Each is scaled
down to 4096 x 4096 pixels when larger and resized (BICUBIC) to
multiples of 32, each side then from 256 to 2048 within the VAE's
limit, and its VAE latents join the sequence as 4 x 4-patch tokens,
20480 at most in all. `prompt`, `steps` and `seed` are as for its
generations. Without `size` the image is made at the first reference's
size snapped to that grid, then resized to the reference's exact size.
An output of the first reference's size then gets the reference's
snapback post-process: the pixels the edit did not change are restored
from that reference, after a Lab color match (`snapback`, default
true; false returns the model's output). A request goes to it when its
`model` starts with `ideogram`, or always unless HiDream-O1's edits are
loaded.

A Qwen-Image directory (the same GGUFs without the mmproj, and the
text-to-image transformer, Qwen/Qwen-Image's or Qwen/Qwen-Image-2512's,
whose VAE and text encoder are Qwen-Image's) makes
`/v1/images/generations` run Qwen-Image text to image, as diffusers'
QwenImagePipeline does: the prompt goes through Qwen2.5-VL with the
text-to-image template, and the loop runs true CFG on the noise
alone. A request goes to it when its `model` starts with `qwen`, or
always when Janus is not loaded. The fields are `prompt`,
`negative_prompt`, `true_cfg_scale` (default 4, from 0 to 100),
`steps` (2 to 100, default 50), `max_sequence_length` (prompt tokens
kept, 1 to 1024, default 512), `seed` and `size` (default 1024x1024,
sides 16 to 2048, floored to multiples of 16); `X-Image-Seed` and
`Server-Timing` come back as for the edits. The converter records
which checkpoint a transformer GGUF holds (`qwen_image.pipeline`,
"edit" or "text-to-image"); the server refuses to start when it does
not match the folder (an edit transformer without the mmproj, or a
text-to-image one with it), and says how to fix the folder. A GGUF
converted before this key loads as before. With `--text-encoder
HOST:PORT` (a `locus-text-encoder --model <qwen2vl.gguf>` there), the
key alone picks text to image or edits, and a prompt past
`max_sequence_length` is cut, as locally.

FLUX requests (generations and edits) can apply LoRAs from the
server's `--lora-dir`, a directory of GGUFs from
`scripts/image/convert-lora.py` (kohya or diffusers LoRAs), each named by its
file name without `.gguf`. `lora` is one name or an array of up to 8;
`lora_scale` (default 1, from -4 to 4) is one number for all of them
or an array of one per name; several LoRAs add up. An unknown name is
a 400 that lists the server's LoRAs. Every LoRA is checked against the
DiT when the server starts, so one made for another model stops it
there. On the GPU a LoRA adds two small matmuls per layer it changes
to the DiT's step.

With the OpenAI SDK, pass the extra fields in `extra_body`:

```python
img = client.images.generate(
    model="pixart", prompt="a red fox in fresh snow", size="512x512",
    response_format="b64_json", extra_body={"steps": 20, "seed": 1})
```

### Video output

`--video-model <dir>` loads LTX-Video 2B distilled (the GGUFs from
`scripts/video/convert-ltxv.py` and `scripts/text/convert-t5-encoder.py`).
A clip takes minutes (the default 512x320, 65 frames: about 4 minutes
on an M2 Pro with MoltenVK, most of it the VAE decode), so it is a job,
in the shape of OpenAI's Videos API:
`POST /v1/videos` answers at once with a `video` object whose `status`
is `queued`; `GET /v1/videos/{id}` reports `queued`, `in_progress`
(with `progress`, 0 to 100), `completed` or `failed` (with `error`);
`GET /v1/videos/{id}/content` returns the MP4 once completed (409
before). One clip is made at a time, and never while an image is (the
image endpoints answer 503 meanwhile); at most 4 jobs wait or run, and
a fifth gets a 503 with `Retry-After`. A finished job and its file are
kept for an hour (`expires_at`); the server keeps them in memory and
in a temp directory, so a restart drops them.

| Field             | Default    | Meaning                                                   |
|-------------------|------------|-----------------------------------------------------------|
| `prompt`          | (required) | the clip                                                  |
| `size`            | 512x320    | "WxH", multiples of 32, at most 1280 a side               |
| `seconds`         | "2"        | a string (as OpenAI sends it) or a number                 |
| `input_reference` | none       | `{"image_url": "data:..."}`: the first frame              |
| `fps`             | 30         | frames per second, at most 60                             |
| `sampling`        | stochastic | or `deterministic`                                        |
| `seed`            | random     | also returned in the `X-Video-Seed` header                |

The clip has $8k + 1$ frames with $k$ the rounded seconds times fps
over 8, at most 257 frames; the job's `seconds` says what that came
to. Image to video crops the first frame to the clip's aspect and
resizes it; it needs the VAE GGUF with its encoder (a 501 otherwise).

locus does not encode video: it runs ffmpeg (on PATH, or
`--ffmpeg <path>`) as a helper process, with the raw frames on its
stdin, H.264 (libx264, or ffmpeg's own mpeg4 encoder without it) and
at most two encoder threads. Without a usable ffmpeg the video routes
answer 501.

```sh
curl -s localhost:8080/v1/videos -H 'Content-Type: application/json' \
    -d '{"prompt": "a red fox walks through fresh snow", "seed": 7}'
# {"id": "video_...", "status": "queued", ...}
curl -s localhost:8080/v1/videos/video_...
curl -s -o fox.mp4 localhost:8080/v1/videos/video_.../content
```

### Image classification

`--image-classifier <cnn.gguf>` loads a CNN made by
`scripts/image/convert-cnn.py` from a timm checkpoint (ResNet-50 or
Inception-v3, ImageNet's 1000 classes). It runs one image at a time,
with the checkpoint's own eval preprocessing (resize, center crop,
mean and std). The convs run on Vulkan when the GPU maps host memory
(Apple: ResNet-50 in 0.15 s, against 1.5 s on the CPU of an M2 Pro);
otherwise on the CPU.

`POST /v1/classify` takes `{"image": ..., "top_k": 5}` and returns
Hugging Face's image-classification shape: a list of `{label, score}`,
the highest softmax probability first. The image is base64 or a
`data:` URL (locus does not fetch URLs); `top_k` is 1 to the class
count, 5 by default, and `model`, if given, must be the classifier's
name. `/v1/embeddings` with that name as `model` takes images as its
`input` strings and returns each one's pooled feature (2048 floats,
the layer before the classifier), for image search and retrieval.
`/v1/models` lists the classifier, and `locus_kinds` has `classify`.

```sh
img=$(base64 < apple.png)
curl -s localhost:8080/v1/classify -H 'Content-Type: application/json' \
    -d "{\"image\": \"$img\", \"top_k\": 2}"
# [{"label":"Granny Smith","score":0.27},{"label":"butternut squash",...}]
```

## Clients

### OpenAI ecosystem

Point the client's base URL at locus (`http://host:port/v1`):

- OpenAI Python and JS SDKs: set `base_url` or `OPENAI_BASE_URL`.
- LangChain, LlamaIndex, LiteLLM: use their OpenAI-compatible
  provider with that base URL.
- Aider, Continue (OpenAI mode), Open WebUI: set the API base to
  locus.

Any API key is accepted (see Auth below).

### Anthropic ecosystem

- Anthropic Python and JS SDKs: set the base URL to locus.
- Claude Code: `ANTHROPIC_BASE_URL=http://host:port` runs it against a
  locally served model. Its first request is about 18k tokens (system
  prompt and tool list), so start the server with `--ctx 32768` or
  more.

### OpenAI Codex

Codex speaks only the Responses API. Add a provider to
`~/.codex/config.toml`:

    model_provider = "locus"
    model = "<the model name locus reports>"

    [model_providers.locus]
    name = "locus"
    base_url = "http://host:port/v1"
    wire_api = "responses"

Its first request is about 22k tokens (developer prompt and a long
tool list), so start the server with `--ctx 40960` or more, and use a
model that calls tools well. Codex sets no output limit and treats a
reply cut at the server's cap as an error, so raise the cap too
(`--max-tokens 8192`). Codex logs that it cannot decode the
`/v1/models` reply (it expects its own catalog format) and then uses
default model metadata; that is harmless. A streamed request with
tools sends no events until the reply is complete; Codex reconnects
when a stream stays silent for a few minutes (it did at 4.5 minutes,
while a 30B MoE prefilled those 22k tokens on an M2 Pro), so locus
sends an SSE comment (`: keepalive`) after every 15 s of silence
(`--sse-keepalive S`, 0 = off).

### Google Antigravity SDK

The SDK (`pip install google-antigravity`) reaches locus through
`LocalOpenAIAgentConfig`, which speaks streamed Chat Completions:

    from google.antigravity import Agent, LocalOpenAIAgentConfig

    config = LocalOpenAIAgentConfig(
        base_url="http://host:port/v1",
        model="<the model name locus reports>",
        tools=[my_function],
    )
    async with Agent(config) as agent:
        print(await (await agent.chat("...")).text())

Its first request is about 13k tokens (a long system prompt and 19
built-in tools), so start the server with `--ctx 24576` or more, and
use a model that calls tools well (Qwen3-Coder-30B-A3B works; a 1B
model answers without calling the tool). It sends
`max_completion_tokens: 65535`, so the server's `--max-tokens` sets
the real cap. The SDK runs a bundled harness binary, which has its own
built-in tools for file reads, file writes and commands; they are on by
default, so point `workspaces` at a folder it may change. The
Antigravity IDE has no documented way to use a custom endpoint.

### GitHub Copilot CLI (offline)

Copilot CLI can target any OpenAI Chat Completions endpoint:

    export COPILOT_PROVIDER_BASE_URL=http://host:port
    export COPILOT_MODEL=<the model name locus reports>
    export COPILOT_OFFLINE=true   # talk only to locus; telemetry off

It requires a model with tool calling and streaming, and locus
provides both. It may still ask for a one-time GitHub sign-in, even
for local models.

## Agentic clients

Agent CLIs (Copilot CLI, Claude Code, Codex, Aider) drive a tool loop, so
they need streaming and tool calling. locus recognizes a tool call
only from the whole completion, so a streamed request with `tools` is
buffered: the call (or the text) arrives in the final chunk, and the
client never sees raw tool JSON as incremental content. Until then the
stream carries SSE comments (`: keepalive`, every 15 s of silence),
which clients ignore.

locus renders the tool list into a system instruction and parses the
completion (best effort); it has no native structured function
calling. Reliable agent use therefore needs a capable instruct model.

## Caveats

- Auth: `locus-server` listens on 127.0.0.1 unless `--host` says
  otherwise, and checks no API keys unless `--auth-helper PATH` is
  given (`locus-auth-helper` is a reference helper with an
  allow-list); then every request but `/health` needs a key the helper
  allows. `locus-router` takes the same flag, and listens on
  127.0.0.1 unless `--listen` says otherwise. Without a helper,
  anything exposed on a network is unauthenticated; `locus-router`
  then refuses `--upstream-auth key` off loopback. A helper that exits
  or breaks is started again (at most once per 100 ms, doubling to 5 s
  while it keeps failing; each break is logged), and while no helper
  answers a request gets 503 with `Retry-After: 1`, not 401. A key
  over 8 KiB is refused without asking the helper. Give the reference
  helper its keys in `LOCUS_AUTH_TOKENS` (comma-separated), not as arguments
  (`--auth-helper-arg`), which every local user can read in `ps`; it
  names each key's caller `user:N`, N the key's place among the
  distinct keys of that list, so add new keys at the end (removing or
  reordering one renumbers the callers after it). A helper (this one,
  or `--prefix-cache-helper`'s) must be a binary or a script that
  starts with `#!`. A bare name is found on PATH (`/usr/bin:/bin` when
  PATH is unset), a name with a `/` is used as given, and either is
  started with `execv`, which runs no shell for a script without
  `#!`.
- Guards: with `--guard-model` or `--guard`, each guard judges each
  `/v1/chat/completions`, `/v1/completions` (its prompt as one user
  turn), `/v1/messages` and `/v1/responses` request first, in order;
  Llama Guard 3 and Qwen3Guard (`kind=qwen3-guard`) judge the last user
  turn, with the earlier user and assistant turns as context (Qwen3Guard
  also the system turn); Granite Guardian (`kind=granite-guardian`)
  judges the last user turn for one risk, alone (3.1) or with the
  earlier system, user and assistant turns (3.3); gpt-oss-safeguard
  (`kind=gpt-oss-safeguard`) judges every turn (system, user, assistant
  and tool) by the operator's policy; Prompt Guard (`kind=prompt-guard`), an
  encoder classifier (`kind=classifier`) and a linear head on an
  embedding model (`kind=linear-head`) score every user turn and
  every tool result of the request, each in windows of its context, for the labels the operator picked, but
  not the system or assistant turns (the history is the client's, so
  every turn is judged, not only the last). Tool results count as
  user turns; system turns and images are left out. A request any guard flags
  never reaches the chat model and gets a 400, naming that guard; the
  OpenAI endpoints use Azure OpenAI's fields for a filtered prompt,
  plus the guard and the labels:
  `{"error": {"message": "the request was flagged by the guard harm:
  S1", "type": "invalid_request_error", "param": "prompt", "code":
  "content_filter", "guard": "harm", "categories": ["S1"]}}`;
  `/v1/messages` gives its `invalid_request_error`. A guard that fails
  (any reply but a verdict, a chat longer than its KV pool: `--ctx`,
  else 4096 positions, or for a classifier more than its
  `max_windows=`, 64 by default, about 29k tokens) gives a 500, and
  the request is not run.
  Replies are not checked, and the media endpoints (`/v1/images/*`,
  `/v1/videos`, `/v1/audio/speech`) are not guarded.
- Guards behind locus-router: with `--guard`, the router checks those
  four endpoints with a guard instance before routing and relays its
  400 or 500; none answering gives a 503. A client that reaches a chat
  instance directly skips the router's guard, so such instances need
  their own guard or a firewall that lets only the router reach them.
- Tool execution: locus only expresses tool calls; it never runs them.
  Running them is the client's job (locus is a model runner, not an
  MCP host).
- Tool history: on `/v1/chat/completions` and `/v1/responses`, earlier
  tool calls and their outputs reach the model as plain turns (the call
  as its JSON, the output as a user turn that starts with "Tool
  result"). On `/v1/messages`, `tool_use` and `tool_result` blocks are
  still dropped (#590); only text (and images, with a vision model)
  reaches the model.
- Content arrays: on `/v1/chat/completions`, content may be a string
  or an array of parts (the OpenAI multimodal shape); text parts are
  joined with newlines. A part other than text or an image is a 400.
- Responses API: stateless, so `previous_response_id` is a 400 (send
  the whole conversation, as Codex does). `instructions` and every
  system or `developer` message join one leading system message;
  `function_call` and `function_call_output` items go back to the
  model as its JSON call and a "Tool result" user turn (an image in a
  tool's output becomes "[image omitted]"); reasoning and other
  foreign items are skipped. Only function tools are offered; a tool
  inside a `namespace` entry is shown to the model as
  `<namespace>.<name>` and called back under its own name. Image and
  file inputs from the user are a 400. With no `max_output_tokens`,
  the server's output cap applies (`--max-tokens`, default 1024).
- Chat formatting: the chat endpoints use the chat template the GGUF
  carries, matched to a known family (DESIGN.md 4.5); an unknown
  template falls back to plain concatenation. A control token's text
  in a message (such as `<|im_start|>`) is encoded as plain text, so a
  message cannot open a new role; `/v1/completions` takes its prompt
  as written.

See docs/COMPARISON.md for how locus compares to other engines.
