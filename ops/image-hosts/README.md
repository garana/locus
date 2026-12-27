# Image models on several hosts

One `locus-router` in front of several `locus-server` processes, each
serving one image model (i#1622). The router sends a request to a
server that lists the request's model in its `/v1/models`
(`/v1/images/generations`, `/v1/images/edits`, `/v1/videos`). Roles
below name hardware, not hosts.

## Rules for every host

- One `locus-server` per `--image-model` folder. The positional
  language model is required; the image servers here pass a tiny one
  (`stories260K.gguf`, 1 MB).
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

    locus-router --listen :8080 --auth-helper locus-auth-helper \
        --register-keys /etc/locus/register.keys HOST:PORT ...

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

    locus-server --image-model pixart/ stories260K.gguf 8081 --host LAN_IP
    locus-server --image-model flux2-klein/ stories260K.gguf 8082 \
        --host LAN_IP

The PixArt, FLUX.1 and Ideogram DiTs run on Metal by default
(Ideogram's from #1664, which the times above include), their text
encoders and VAEs on Vulkan or the CPU (README.md).

## x86 CUDA host 1 (32 GB, GTX 750 Ti 2 GB)

Planned: PixArt and Ideogram 4.6, on the CPU or on CUDA once i#1607's
fixes merge; FLUX.2 dev's text encoder (`locus-text-encoder`, 18.8 GB
Q8_0) if they leave room, which leaves about 12 GB of 31 for the rest.
Measurements to come.

## x86 CUDA host 2 (31 GB, GT 1030 2 GB)

Planned: FLUX.2 klein and Janus-Pro, models on its data disk. It runs
a miner: stopped while it serves. Measurements to come.

## Interactive Mac (M2, 32 GB)

Serves only when its owner starts it, with `--register` as above; off
by default.
