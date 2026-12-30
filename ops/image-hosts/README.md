# Image models on several hosts

One `locus-router` in front of several `locus-server` processes, each
serving one image model (i#1622). The router sends a request to a
server that lists the request's model in its `/v1/models`
(`/v1/images/generations`, `/v1/images/edits`, `/v1/videos`). Roles
below name hardware, not hosts.

## Layout

From the model files each host holds, measured at main dc9b56f1 with
the miners stopped; memory is the peak against the host's RAM (wired
GPU memory on the Mac, the lowest available memory on Linux):

| role       | RAM, GPU               | serves                              | files   | memory at the peak              |
|------------|------------------------|-------------------------------------|---------|---------------------------------|
| router     | 4 GB, Pi 5             | `locus-router` only                 | none    | 11.0 MB resident                |
| Apple GPU  | 36 GB, M4 Max          | PixArt and FLUX.2 klein 4B          | 28.3 GB | 22.0 GB wired, no swap          |
| Apple GPU  | (instead of the above) | Ideogram 4.6, alone                 | 25.3 GB | 6.5 GB wired, 12.8 GB footprint |
| x86 CUDA 1 | 31 GB, GTX 750 Ti 2 GB | PixArt and Janus-Pro-1B, on the CPU | 16.4 GB | 17.6 GiB of 31 still available  |
| x86 CUDA 2 | 31 GB, GT 1030 2 GB    | Qwen-Image 2.1 Turbo, alone         | 26.4 GB | 22.3 GiB of 31 still available  |
| M2         | 32 GB, interactive     | on its owner's request only         |         | not run                         |

## Rules for every host

- One `locus-server` per `--image-model` folder. The positional
  language model is required; the image servers here pass a tiny one
  (`stories260K.gguf`, 1 MB).
- The router picks a server by the request's `model` only when a
  server lists that name in `/v1/models`; else it takes any image
  server. A server lists only its language model's file name (#1890),
  so pass the positional model through a link named after the image
  model: `ln -s "$PWD/stories260K.gguf" names/pixart` (an absolute
  target: a relative one resolves from the link's own folder), then
  `names/pixart` as the positional model. Clients send that name (`pixart`, `flux2-klein`,
  `ideogram-4.6`, `janus-pro`, `qwen-image-2.1-turbo`). Two servers
  of one model list one name, and the router shares requests between
  them.
- No swap. Size each host's models so its peak stays well under its
  RAM: macOS swaps without asking, and swap wears the SSD. Weights are
  mapped read-only, so their pages are dropped clean, not swapped; GPU
  buffers are wired and count fully. Check before and after a run:
  `vm_stat | grep Swapouts` (macOS), `free -m` and `vmstat 1` (Linux).
- No disk prefix cache (`--prefix-cache-dir` stays unset).
- One copy of each model file per host.
- A host that runs a miner serves images only with the miner stopped:
  the times in docs/HOSTS.md are measured that way.
- A test leg and a resident 18 GB text encoder do not share one host's
  RAM.
- Every request is authenticated. The router runs with
  `--auth-helper` (docs/CLIENTS.md), so a request without an allowed
  key gets 401; the reference `locus-auth-helper` reads its keys from
  `LOCUS_AUTH_TOKENS`, not from arguments that `ps` shows. The image
  servers take the same `--auth-helper` (the router passes the
  client's key on by default), or listen only on the private network
  (`--host` set to that address, not `'*'`), never on a public
  interface.

## Router (Raspberry Pi 5, 4 GB)

The router is the only locus process here; the Pi never serves a
model. The Pi's other services stay up, and its test legs run beside
the router under the Pi's memory rules: a leg starts with about 1.3 GB
available, and the full V3D suite runs only with 2.5 GB available.
The router takes little of that: 2.1 MB resident idle, a 3.5 MB peak
over 1000 `GET /v1/models` and 1000 image requests (built with GCC 12;
two refusing upstreams, so no image passed through it; next to the
Pi's other services and a locus build). Start it with `oom_score_adj`
1000, so the kernel stops it before the Pi's other services when
memory runs out.

    locus-router --listen LAN_IP:8080 --auth-helper locus-auth-helper \
        --upstream-auth none --media-timeout 3600 \
        --register-keys /etc/locus/register.keys HOST:PORT ...

`--upstream-auth none`: only the router checks keys, and no key leaves
the Pi; the image servers then run with no helper, on the private
address only. `--media-timeout 3600`: the router waits 1800 s of
silence by default, and PixArt on the SSE4 host takes 1300 s alone
and 1620 s beside another request. List every server from the start:
the router reads each one's `/v1/models` every 10 s, so a server that
starts later joins within 10 s, and one that stops leaves the list.
The router's log gives each server's state at start only; `GET
/v1/models` on the router shows the current list.

Fixed servers are listed as `HOST:PORT`. A server that comes and goes
registers itself instead (LAN_IP: its private address):

    locus-server --image-model DIR stories260K.gguf PORT --host LAN_IP \
        --register http://ROUTER:8080 --register-as LAN_IP:PORT \
        --register-key-file KEYFILE

A registration lasts 30 s unless renewed (every 10 s), so the router
drops a stopped server about 30 s later.

## Apple GPU host (M4 Max, 36 GB)

Measured on an M4 Max, the miner stopped, one 512 x 512 image with
each model's default steps, warm; wired is the growth of the system's
wired memory (GPU buffers) during the request, footprint the server's
peak memory footprint (`/usr/bin/time -l`):

| model                    | files   | steps | time      | wired   | footprint |
|--------------------------|---------|-------|-----------|---------|-----------|
| PixArt (F32 DiT, F16 T5) | 12.2 GB | 20    | 9.1 s     | 13.0 GB | 5.2 GB    |
| FLUX.2 klein 4B (BF16)   | 16.1 GB | 4     | 13.2 s    | 9.1 GB  | 3.1 GB    |
| Ideogram 4.6 (Q8_0 DiT)  | 25.3 GB | 12    | 33 - 41 s | 6.5 GB  | 12.8 GB   |

Together, as measured:

- PixArt and FLUX.2 klein: 22.0 GB wired at the peak, no swap; one at
  a time 10.6 and 15.1 s, both at once 17 to 18 s each. This is the
  host's set.
- Adding Ideogram 4.6 swaps (over 400 MB, stopped there): its
  footprint and its 15 GB BF16 text encoder do not fit beside the
  other two. It runs alone here, or on an x86 host.
- FLUX.2 dev wires 20.5 GB (Q4_0 DiT) or 24.4 GB (Q5_0) alone
  (docs/HOSTS.md): alone too.

Start (one process each):

    locus-server --image-model pixart/ names/pixart 8081 --host LAN_IP
    locus-server --image-model flux2-klein/ names/flux2-klein 8082 \
        --host LAN_IP

The PixArt, FLUX.1 and Ideogram DiTs run on Metal by default
(Ideogram's from #1664, which the times above include), their text
encoders and VAEs on Vulkan or the CPU (README.md).

## x86 CUDA host 1 (32 GB, 31 usable, GTX 750 Ti 2 GB, 4-core SSE4)

Measured with the miner stopped, the host's other services up (about
21 GB available before the runs), warm, the range of 3 requests;
available is the lowest `MemAvailable` during the request, the number
to fit (the peak RSS also counts touched pages of the mapped weights):

| model (files)                     | engine | size | time          | peak RSS | VRAM    | available |
|-----------------------------------|--------|------|---------------|----------|---------|-----------|
| PixArt (F32 DiT, F16 T5; 12.2 GB) | CPU    | 512  | 1291 - 1302 s | 12.0 GiB | 337 MiB | 19.1 GiB  |
| Janus-Pro-1B (BF16; 4.3 GB)       | CPU    | 384  | 321 - 328 s   | 6.0 GiB  | 369 MiB | 17.9 GiB  |

Both pick the CPU by default: CUDA runs an F32 DiT 4.6x slower a step
(docs/HOSTS.md), and Janus-Pro's 3.9 GB of weights pass the 1.3 GB
pool. Both servers fit together (17.6 GiB still available, swap up
0.4 GB), but they share the 4 cores: a request to each at once takes
1620 s (PixArt) and 756 s (Janus-Pro). This is the host's set.

    locus-server --image-model pixart/ names/pixart 8081 --host LAN_IP
    locus-server --image-decoder janus-vq16-decoder.gguf \
        names/janus-pro 8082 --host LAN_IP

Janus-Pro is a language model with an image decoder: its link
`names/janus-pro` points to `janus-pro-1b-bf16.gguf`, not to the tiny
model.

## x86 CUDA host 2 (31 GB, GT 1030 2 GB, 4-core AVX2 CPU)

Qwen-Image 2.1 Turbo alone (DiT Q8_0 7.6 GB, text encoder BF16 17.6
GB, VAE 1.3 GB), 8 steps at 512 x 512, warm, the miner stopped: 813 -
822 s a request (denoise 664 - 673 s, VAE 145 - 147 s, encode 4 s; the
first request 957 s). The DiT and the VAE run on CUDA (1931 of 2048
MiB at the peak), the text encoder on the CPU. Peak RSS 26.9 GiB of
mapped weights; available fell from 28.9 to 22.3 GiB, so the server
needs about 6.6 GiB, but its weights fill the page cache: a second
model beside it would read its weights from the disk again. It runs
alone.

    locus-server --image-model qwen-image-21-turbo/ \
        names/qwen-image-2.1-turbo 8081 --host LAN_IP

## Interactive Mac (M2, 32 GB)

Serves only when its owner starts it, with `--register` as above; off
by default. Its join and leave are not run yet.

## One run through the router

The router on the Pi with the start line above, the servers of the
layout table, the requests sent from the Pi with a key, warm servers,
512 x 512 (Janus-Pro 384 x 384). The first four went at once; the Qwen
request went after its host's warm-up; Ideogram 4.6 went later, alone
on the Apple GPU host:

| request                | served by        | HTTP | time from the Pi |
|------------------------|------------------|------|------------------|
| `pixart`               | Apple GPU        | 200  | 19 s             |
| `pixart`               | x86 CUDA 1 (CPU) | 200  | 2167 s (*)       |
| `flux2-klein`          | Apple GPU        | 200  | 18 s             |
| `janus-pro`            | x86 CUDA 1 (CPU) | 200  | 694 s            |
| `qwen-image-2.1-turbo` | x86 CUDA 2       | 200  | 808 s            |
| `ideogram-4.6`         | Apple GPU        | 200  | 32 s             |

(*) Not a clean time: other work loaded that host during the request;
its served rows above are 1291 s alone and 1620 s beside Janus-Pro.

- The two `pixart` requests went one to each PixArt server.
- The `ideogram-4.6` request came after the Apple GPU host stopped
  PixArt and FLUX.2 klein and started Ideogram 4.6: the router's list
  followed within its 10 s poll, with no restart.
- A request with no key, or with a wrong key, got 401 from the router.
- No host's swap grew during the run.
- The router peaked at 11.0 MB resident (4 MB idle) with the images
  passing through it; the Pi's available memory fell from 1287 to 949
  MB, its other services up.
