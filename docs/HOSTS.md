# Recommended settings per host type

Which backend and flags to run locus with, by hardware, each choice
backed by a measurement on the named part. A section applies to other
hardware only by the matching rule it states; the numbers hold for the
named part alone. Speeds are tokens a second unless said otherwise.

Some choices are automatic:

- The CPU backend: the best variant the CPU supports, read at startup
  (`--backend` or `LOCUS_BACKEND` overrides it).
- The image, image-edit and video models pick their own engine,
  whatever `--backend` says: the GPU through Vulkan where the Vulkan
  device maps host memory (Apple's unified memory), else CUDA for a
  DiT whose weights the CUDA GEMM takes (quantized, BF16 or F16;
  #1854, #1869), else the CPU (an F32 DiT). `LOCUS_IMAGE_ENGINE=cuda`,
  `vulkan` or `cpu` forces the diffusion models' engine.
  `locus-server` prints one `engine:` line per kind of request.
- On Apple GPUs, the Metal kernels pick their layout by GPU family
  (the Q6_K matvec, #1060; the decode norm fold, #1082).
- The Vulkan pipelines are kept in one file per GPU and driver, in
  `$XDG_CACHE_HOME/locus` (else `~/Library/Caches/locus` on macOS,
  `~/.cache/locus` elsewhere), so a later start builds them from it
  (#1704). `LOCUS_VK_PIPELINE_CACHE` names another folder; `0` turns it
  off.

The text model is not automatic yet: without `--backend` it runs on
the CPU, and `locus-server` warns when a GPU is usable.

How each was measured: `locus-run --warmup --timing` (decode: 127
generated tokens after a short prompt; prefill: a prompt of the length
given), against `llama-bench` (`tg128`, `pp<N>`) on the same host.
llama.cpp's figure counts the graph alone, locus's the engine's whole
step, so the gap is a little smaller than the ratio.

Each section's "Against llama.cpp" table is `scripts/bench/vs-llama.sh`
(#1242): the first 2200 and 8600 bytes of docs/DESIGN.md as prompts,
then 128 decoded tokens, three rounds (locus's median, llama-bench's
mean), the miner stopped. Rerun it when a perf change lands on that
host's path, and replace the table.

## Apple M2 Pro

Match rule: Apple GPU family apple8 (M2). Measured on an M2 Pro: arm64
with neon, dotprod and i8mm; 32 GB unified memory; macOS. Vulkan runs
on MoltenVK.

Recommended: `--backend metal` for text, the default since #1042
(metal for the models its forward takes, else vulkan). Images and
video take the GPU through Vulkan by themselves. Its KV cache is f16
by default (#1400; `--kv-type f32` for the old one): the prefill's
attention reads half the bytes. Main db4995c4, 128 tokens out, medians
of 3 rounds, tok/s:

| model, prompt          | prefill f32 | prefill f16 | decode f32 | decode f16 |
|------------------------|-------------|-------------|------------|------------|
| Llama 1B Q8_0, 501     | 2303.0      | 2321.9      | 107.3      | 106.2      |
| Llama 1B Q8_0, 2117    | 2064.1      | 2124.3      | 99.2       | 100.4      |
| Llama 1B Q4_K_M, 501   | 2075.9      | 2088.6      | 160.9      | 160.5      |
| Llama 1B Q4_K_M, 2117  | 1863.3      | 1896.2      | 142.3      | 144.7      |
| Qwen2.5 Q8_0, 501      | 5446.8      | 5522.4      | 189.2      | 192.7      |
| Qwen2.5 Q8_0, 2148     | 4681.8      | 4888.8      | 182.7      | 182.1      |

Concurrent clients
decode together since #1184; locus-server, Llama 1B, 128 tokens a
client, tok/s in all:

| model  | clients | Metal before #1184 | Metal, invariant | Metal, not invariant | Vulkan |
|--------|---------|--------------------|------------------|----------------------|--------|
| Q8_0   | 1       | 106.4              | 108.5            | 107.3                | 95.8   |
| Q8_0   | 4       | 103.9              | 149.4            | 152.0                | 166.1  |
| Q8_0   | 8       | 102.7              | 157.2            | 159.3                | 165.9  |
| Q4_K_M | 1       | 162.8              | 161.2            | 162.2                | 112.7  |
| Q4_K_M | 4       | 158.2              | 187.1            | 217.0                | 127.3  |
| Q4_K_M | 8       | 156.7              | 197.3            | 243.1                | 119.3  |

Q8_0's default is the invariant column, Q4_K_M's the other (as on the
M4 Max below). Several Q8_0 clients still do 4 to 9% better on
`--backend vulkan`; Q4_K_M runs 1.4 to 2x Vulkan at every count.

| workload                         | command                        | locus Metal     | locus Vulkan | llama.cpp Metal                 | source       |
|----------------------------------|--------------------------------|-----------------|--------------|---------------------------------|--------------|
| decode, Llama 3.2 1B Q4_K_M      | `--backend metal`              | 164             | 111          | 172                             | #1069, #1071 |
| decode, Llama 3.2 1B Q8_0        | `--backend metal`              | 105             | 94           | 121                             | #1082        |
| decode, Qwen2.5-0.5B Q8_0        | `--backend metal`              | 196             | 153          | not measured                    | #1082        |
| prefill 2.3k, Llama 1B Q4_K_M    | `--backend metal`              | 1063            | 674          | 2109 (pp2048)                   | #1066, #1070 |
| prefill 2.3k, Llama 1B Q8_0      | `--backend metal`              | 1144            | 705          | 2347 (pp2048)                   | #1066        |
| prefill 2.3k, Qwen2.5-0.5B Q8_0  | `--backend metal`              | 2437            | 1556         | not measured                    | #1066        |
| speech, Orpheus 3B Q4_K_M + SNAC | `locus-server --backend metal` | 15.5 ms a token | not measured | 15.9 ms a token (with sampling) | #784, #1060  |

- Speech: 17.7 ms a token on Metal before #1060's Q6_K kernel; the
  same request, 784 tokens with sampling, in both.
- PixArt's VAE decode, 128 x 128: CPU 27.2 s, Vulkan 3.09 s, Metal's
  convs 2.83 s (#1055). The server takes Vulkan for it today (#1057).

Against llama.cpp (Homebrew, ggml 1.1.1, build 12977; 2026-12-09, on
AC power): main db4995c4; `llama-bench -ngl 0` still uses Accelerate
for its CPU prefill. tok/s:

| model                      | phase                   | Metal  | llama.cpp Metal | share | CPU (neon) | llama.cpp CPU | share |
|----------------------------|-------------------------|--------|-----------------|-------|------------|---------------|-------|
| llama-3.2-1b-q8_0          | prefill 512 (501 tok)   | 2305.5 | 2544.9          | 0.91x | 718.5      | 679.8         | 1.06x |
| llama-3.2-1b-q8_0          | decode 128              | 108.0  | 120.1           | 0.90x | 79.7       | 83.8          | 0.95x |
| llama-3.2-1b-q8_0          | prefill 2048 (2117 tok) | 2069.9 | 2349.9          | 0.88x | 509.1      | 400.4         | 1.27x |
| llama-3.2-1b-q4_k_m        | prefill 512 (501 tok)   | 2080.7 | 2287.7          | 0.91x | 631.3      | 252.5         | 2.50x |
| llama-3.2-1b-q4_k_m        | decode 128              | 160.7  | 169.2           | 0.95x | 115.6      | 104.1         | 1.11x |
| llama-3.2-1b-q4_k_m        | prefill 2048 (2117 tok) | 1875.4 | 1889.6          | 0.99x | 469.9      | 204.2         | 2.30x |
| qwen2.5-0.5b-instruct-q8_0 | prefill 512 (501 tok)   | 5465.7 | 5982.9          | 0.91x | 1599.9     | 1220.2        | 1.31x |
| qwen2.5-0.5b-instruct-q8_0 | decode 128              | 187.6  | 190.3           | 0.99x | 170.1      | 177.6         | 0.96x |
| qwen2.5-0.5b-instruct-q8_0 | prefill 2048 (2148 tok) | 4699.6 | 5276.3          | 0.89x | 1136.4     | 646.1         | 1.76x |

The prefill matmuls stage their tiles in half precision, as llama.cpp's
do (#1380, #1384), with a store kernel apart from the accumulating one,
whose pipeline on this family allows 896 threads against 832 (#1386).
Metal prefill is at 0.88x to 0.99x of llama.cpp's; Q8_0 prefill trails
by 9 to 12% (#1074).

## Apple M4 Max

Match rule: Apple GPU family apple9 (M3, M4), 32 GB or more of unified
memory. Measured on an M4 Max: 14 CPU cores (10 performance, 4
efficiency), 32 GPU cores; arm64 with neon, dotprod and i8mm; 36 GB;
macOS.

Recommended: `--backend metal` for text, the default since #1042: it
leads Vulkan on every prefill and on most decode rows. Its KV cache is
f16 by default (#1245): Llama 1B decode after a 2101-token prompt,
Q8_0 191.2 -> 200.8 and Q4_K_M 244.8 -> 260.8 tok/s against f32
(llama.cpp at depth 2048: 206.2 and 278.9), prefill and short-context
decode level. On the decode of Orpheus and Qwen3-Coder the two are
within 1%. Concurrent clients decode together since #1184;
locus-server, Llama 1B, 128 tokens a client, tok/s in all:

| model  | clients | Metal before #1184 | Metal, invariant | Metal, not invariant | Vulkan |
|--------|---------|--------------------|------------------|----------------------|--------|
| Q8_0   | 1       | 213.0              | 212.3            | 213.0                | 208.0  |
| Q8_0   | 4       | 206.2              | 500.8            | 512.5                | 434.3  |
| Q8_0   | 8       | 201.9              | 527.9            | 540.1                | 431.1  |
| Q4_K_M | 1       | 279.8              | 276.2            | 280.1                | 285.4  |
| Q4_K_M | 4       | 273.2              | 372.6            | 397.4                | 403.5  |
| Q4_K_M | 8       | 265.2              | 392.8            | 430.8                | 414.8  |

Batch-invariant mode (a request decodes to the same bits alone or
batched) is the default for Q8_0, at no cost to a lone request and
about 2% with several; `LOCUS_METAL_BATCH_INVARIANT=0` turns it off. A
Q4_K or Q6_K model runs the fastest kernels by default instead, as on
Vulkan, and `LOCUS_METAL_BATCH_INVARIANT=1` makes it invariant at the
cost above.

A batch commits its first 16 dispatches early, so the GPU starts while
the CPU encodes the rest (`LOCUS_METAL_EARLY_COMMIT`, 0 turns it off;
i#1689). Decode gains 3.1% on Llama 3.2 1B Q4_K_M (308.1 to 317.5) and
2.7% on Qwen3-Coder-30B-A3B Q4_K_M (94.8 to 97.4); prefill is unchanged.
More parts, or a later split, made a short prompt's first token up to
2x slower on the MoE model.

| workload, model                    | locus Metal | locus Vulkan | llama.cpp Metal | source |
|------------------------------------|-------------|--------------|-----------------|--------|
| decode, Llama 3.2 1B Q4_K_M        | 293.7       | 291.9        | 311.7           | #1064  |
| decode, Llama 3.2 1B Q8_0          | 221.1       | 213.3        | 223.7           | #1064  |
| decode, Orpheus 3B Q4_K_M          | 126.7       | 127.4        | 134.4           | #1064  |
| decode, Qwen2.5-0.5B Q8_0          | 345.6       | 304.0        | 337.7           | #1064  |
| decode, Qwen1.5-MoE-A2.7B Q4_K_M   | 132.6       | 117.0        | 156.3           | #1064  |
| decode, Qwen3-Coder-30B-A3B Q4_K_M | 97.2        | 98.0         | 108.0           | #1064  |
| prefill 1.7k, Llama 1B Q8_0        | 3442        | 2142         | 4939 (pp1681)   | #1063  |
| prefill 1.7k, Llama 1B Q4_K_M      | 3302        | 2107         | 4737            | #1063  |
| prefill 1.7k, Orpheus 3B Q4_K_M    | 1177        | 797          | 1653            | #1063  |
| prefill 1.7k, Qwen2.5-0.5B Q8_0    | 8051        | 4620         | 11101           | #1063  |
| prefill 1.7k, Qwen1.5-MoE Q4_K_M   | 1534        | 939          | 1917            | #1063  |
| prefill 1.7k, Qwen3-Coder Q4_K_M   | 939         | 567          | 1195            | #1063  |

- The CPU alone (no GPU): `--backend neon` with `LOCUS_CPU_FAST=1`
  prefills 1.7k tokens through Accelerate: Qwen2.5-0.5B Q8_0 1231
  against 875 by default, Llama 1B Q8_0 701 against 401 (#1027). The
  results are close to the default's but not bit-identical.
- CPU decode runs q, k and v in one pool dispatch, its slices split by
  bytes (i#1956): Llama 1B Q4_K_M 221.7 -> 232.7 tok/s, Qwen2.5-0.5B
  Q8_0 328.5 -> 337.7, Llama 1B Q8_0 159.2 either way (llama.cpp
  `-ngl 0`: 200.9, 332.8 and 163.1).
- FLUX.1 Kontext Q8_0, one DiT step: 512 x 512 Vulkan 4.88 s, Metal
  4.30 s; 1024 x 1024 Vulkan 17.6 s, Metal 16.4 s (#1044). The server
  runs the FLUX DiT on Metal, CLIP, T5 and the VAE on Vulkan (#1057):
  a served 4-step image, warm, 256 x 256 10.7 s against 25.2 s with
  the DiT on Vulkan, 512 x 512 19.8 against 31.2 s, 1024 x 1024 64.8
  against 80.7 s. PixArt the same way: a served 512 x 512, 20-step
  image, warm, denoise 7.7 s against 11.3 s, whole image 9.4 s against
  12.8 s.
- Ideogram 4.6, one DiT step (100 text tokens), Vulkan against Metal,
  the miner stopped (i#1638): Q8_0 512 x 512 4.03 against 2.54 s,
  1024 x 1024 16.3 against 15.2 s; BF16 6.55 against 6.09 s and 18.9
  against 16.9 s. The VAE decode is faster on Vulkan: 512 x 512 1.06
  against 1.11 s, 1024 x 1024 4.27 against 5.25 s. The server runs the
  DiT on Metal and the VAE on Vulkan.
- Served 512 x 512 images, warm, the miner stopped (i#1622): FLUX.2
  klein 4B BF16 (4 steps) 13.2 s with 9.1 GB wired; Ideogram 4.6, Q8_0
  DiT on Metal (#1664) and BF16 text encoder (12 steps), 33 to 41 s
  with 6.5 GB wired and a 12.8 GB footprint. Which models fit together:
  ops/image-hosts/.
- FLUX.2 dev (#1595, #1601), 512 x 512, 20 steps, guidance 4, the
  miner stopped: the DiT on Vulkan (MoltenVK), the Q8_0 text encoder
  (18 GB) on the CPU, its pages dropped while the DiT runs. A Q5_0 DiT
  (22.2 GB) denoises in 401 s, 20 s a step, with 24.4 GB wired at
  most; Q4_0 (18.1 GB) in 420 s, 21 s a step, with 20.5 GB, and a
  similar image by eye on one prompt (its DiT error is twice Q5_0's,
  #1588). Its 20.5 GB peak should fit a 32 GB Mac (not run on one).
  With `--text-encoder` (#1621), dev's Q8_0 encoder in a
  locus-text-encoder on the same host, over loopback, page cache
  warm, the miner stopped: a 9-word prompt encodes in 0.99 s, 71
  words in 1.85 s, 284 words in 5.40 s (512 rows, CPU); the first
  after a cold start took 10.4 s. The image server then holds no text
  GGUF open (lsof).
- PixArt with `--text-encoder` (#1626): T5-XXL f16 in a
  locus-text-encoder on the same host (the neon backend), over
  loopback, the miner stopped. Each request encodes the prompt and the
  empty negative prompt in one turn: 0.72 s for a 9-word prompt, 3.06
  s for 48 words, page cache warm; the first after a cold start took
  5.36 s. The image server then holds no t5encoder GGUF open (lsof).

Against llama.cpp (Homebrew, ggml 1.1.1). The Metal columns are main
1f99a6ec (2026-12-04; prefill 2048 is 2117 tokens, Qwen 2148). The CPU
columns are main 5443ecf5 (2026-11-27, 2101 and 2123 tokens), before
#1232's block-32 change (its Q8_0 prefill gain is not in them);
`llama-bench -ngl 0` uses Accelerate for its CPU prefill. tok/s:

| model                      | phase                 | Metal   | llama.cpp Metal | share | CPU (neon) | llama.cpp CPU | share |
|----------------------------|-----------------------|---------|-----------------|-------|------------|---------------|-------|
| llama-3.2-1b-q8_0          | prefill 512 (501 tok) | 4923.7  | 5218.6          | 0.94x | 520.5      | 925.4         | 0.56x |
| llama-3.2-1b-q8_0          | decode 128            | 234.6   | 231.1           | 1.02x | 139.1      | 164.2         | 0.85x |
| llama-3.2-1b-q8_0          | prefill 2048          | 4588.3  | 4952.8          | 0.93x | 393.7      | 510.5         | 0.77x |
| llama-3.2-1b-q4_k_m        | prefill 512 (501 tok) | 4688.2  | 5005.5          | 0.94x | 550.7      | 387.1         | 1.42x |
| llama-3.2-1b-q4_k_m        | decode 128            | 312.0   | 319.5           | 0.98x | 172.7      | 177.8         | 0.97x |
| llama-3.2-1b-q4_k_m        | prefill 2048          | 4410.2  | 4759.3          | 0.93x | 413.5      | 286.0         | 1.45x |
| qwen2.5-0.5b-instruct-q8_0 | prefill 512 (501 tok) | 11798.1 | 12266.9         | 0.96x | 1119.7     | 1762.7        | 0.64x |
| qwen2.5-0.5b-instruct-q8_0 | decode 128            | 372.6   | 368.3           | 1.01x | 271.3      | 309.5         | 0.88x |
| qwen2.5-0.5b-instruct-q8_0 | prefill 2048          | 10718.4 | 11213.7         | 0.96x | 847.3      | 838.4         | 1.01x |

Metal prefill was at 0.79x to 0.91x of llama.cpp's at main 5443ecf5,
and 1.07x at Q8_0 2048, where llama.cpp's own run dipped 30% below
its 512 row.

## Intel Core i5-2400 with an NVIDIA GTX 750 Ti

Match rule: x86-64 with SSE4.1 and AVX, no AVX2 and no FMA; an NVIDIA
GPU of compute capability 5.0. Measured on an Intel Core i5-2400
(Sandy Bridge, 4 cores), 32 GB RAM without ECC, and a GTX 750 Ti (2
GB; driver 580.178.04, CUDA 12.6); Ubuntu 24.04, GCC 13.

Automatic: CUDA when its one-submit forward takes the model (a dense
llama or qwen2, an f32 or f16 KV cache, weights within the pool, about
80% of free VRAM: 2.3x to 4.8x the CPU's decode, 8.7x to 12x its
prefill); else the CPU backend `sse4` (its AVX build), which beats
CUDA's per-op path on models that do not fit the 2 GB card. The
`backend:` line at startup says which and why.

Against llama.cpp (e8e6c7a, built here: CUDA for sm_50 with `-ngl 99`,
and CPU-only, 4 threads; 2026-12-13), `--backend cuda` on main
1736f8d1 and `--backend sse4` on main 51dd794c (with the block-32
decode prefetch of i#1462). tok/s:

| model                      | phase                   | CUDA   | llama.cpp CUDA | share | CPU (sse4) | llama.cpp CPU | share |
|----------------------------|-------------------------|--------|----------------|-------|------------|---------------|-------|
| llama-3.2-1b-q8_0          | prefill 512 (501 tok)   | 558.4  | 501.4          | 1.11x | 57.7       | 38.5          | 1.50x |
| llama-3.2-1b-q8_0          | decode 128              | 46.4   | 36.2           | 1.28x | 9.9        | 9.2           | 1.07x |
| llama-3.2-1b-q8_0          | prefill 2048 (2121 tok) | 466.3  | 449.0          | 1.04x | 47.6       | 35.8          | 1.33x |
| llama-3.2-1b-q4_k_m        | prefill 512 (501 tok)   | 556.0  | 496.6          | 1.12x | 51.3       | 41.7          | 1.23x |
| llama-3.2-1b-q4_k_m        | decode 128              | 36.9   | 31.4           | 1.17x | 13.8       | 13.5          | 1.02x |
| llama-3.2-1b-q4_k_m        | prefill 2048 (2121 tok) | 465.0  | 448.5          | 1.04x | 43.0       | 39.0          | 1.10x |
| qwen2.5-0.5b-instruct-q8_0 | prefill 512 (501 tok)   | 1343.3 | 1189.2         | 1.13x | 133.6      | 95.6          | 1.40x |
| qwen2.5-0.5b-instruct-q8_0 | decode 128              | 82.0   | 80.3           | 1.02x | 21.6       | 21.8          | 0.99x |
| qwen2.5-0.5b-instruct-q8_0 | prefill 2048 (2154 tok) | 1000.2 | 995.2          | 1.01x | 106.7      | 89.6          | 1.19x |

On CUDA the long prompt's prefill leads a little (1.01x to 1.04x), the
512-token one leads (1.11x to 1.13x), and decode leads even though
locus decodes after its 501-token prompt and llama-bench from an empty
context. On the CPU, prefill leads by 1.10x to 1.50x and decode by up
to 1.07x; Qwen2.5's decode is level (0.99x). CPU tok/s moves by about
10% between days on this host for both programs, so compare the
shares, not the tok/s, across dates.

| workload                         | default (CPU) | llama.cpp CPU | `--backend cuda` | llama.cpp CUDA | source      |
|----------------------------------|---------------|---------------|------------------|----------------|-------------|
| prefill 512, Llama 3.2 1B Q4_K_M | 31.9          | 46.2          | 381.5            | 499.9          | #412, #1200 |
| decode, Llama 3.2 1B Q4_K_M      | 16.1          | 17.8          | 27.9             | 31.7           | #412, #411  |
| prefill 512, Llama 3.2 1B Q8_0   | 38.4          | 44.0          | 400.9            | 500.1          | #412, #1200 |
| decode, Llama 3.2 1B Q8_0        | 11.6          | 11.9          | 37.5             | 36.2           | #412, #1197 |
| prefill 512, Qwen2.5-0.5B Q8_0   | 86.7          | 115.3         | 843.9            | 1195.6         | #412, #1200 |
| decode, Qwen2.5-0.5B Q8_0        | 25.9          | 27.9          | 55.7             | 80.9           | #412, #1197 |
| prefill 512, Orpheus 3B Q4_K_M   | 12.4          | 15.9          | 32.1             | does not load  | #412, #1200 |
| decode, Orpheus 3B Q4_K_M        | 6.5           | 7.0           | 1.6              | does not load  | #412, #1196 |
| prefill 512, Qwen1.5-MoE Q4_K_M  | 14.2          | 20.1          | does not fit     | not run        | #412        |
| decode, Qwen1.5-MoE Q4_K_M       | 8.1           | 9.1           | does not fit     | not run        | #412        |
| LTX-Video 2B, one DiT step       | 75.3 s        | PyTorch 85 s  | not run          | not run        | #982        |

- Measured on main at 4fb4f9d8 against llama.cpp e8e6c7a (a CPU build,
  4 threads, and a CUDA build for sm_50), median of 3 runs. Decode
  follows the prompt "1, 2, 3, 4, 5,", on which every model decodes all
  127 tokens.
- On the CPU (the "Against llama.cpp" table is the current ratio),
  decode is bound by memory bandwidth: with 16 GB (one module out) it
  ran 32% to 40% slower on both. The MoE rows have the 9.5 GB file in
  the page cache; a cold first prefill runs at 8.5.
- On CUDA (the "Against llama.cpp" table is the current ratio), chunks
  of 32 tokens or more run as a cuBLAS GEMM (#1200; its rows on main
  c65a89b9 plus that change), and the Q8_0 decode kernel takes two rows
  a warp (#1197; its rows on main 098a2590 plus that change). Qwen2.5
  runs on the one-submit forward since #1196; Orpheus per op (below).
- Orpheus (1.94 GB of weights) does not fit the 2 GB card: llama.cpp
  fails to load it, and locus runs it per op, paging its weights
  (slower than the CPU). The one-submit forward declines a model whose
  weights exceed the weight pool, as paging through it on every step
  is slower still (Orpheus prefill 19.3, decode 1.5).
- Tests on this host run with the Vulkan drivers hidden
  (`VK_LOADER_DRIVERS_DISABLE='*'`): Vulkan compute on this card
  faulted (Xid 13) and froze the host twice.
- What `LOCUS_CPU_FAST=1` used to switch on this host is the default
  now: the polynomial-exp softmax and SiLU (#1251; prefill 1 to 2%
  faster, and the DiT step's self attention 12.2 to 10.4 s, #1062) and
  llama.cpp's AVX Q4_K / Q6_K rows for one token (#1252; Llama 3.2 1B
  Q4_K_M decode 9% faster through `forward()`). The flag has nothing
  left to switch here.
- Vulkan on this card has 2 GB of device memory and no host import:
  an MoE whose experts do not fit routes on the host and runs the
  picked experts on the CPU (i#1174), the rest on the GPU. Qwen1.5-MoE
  Q4_K_M, 48 tokens, page cache warm: decode 3.9 tok/s, against 2.6
  on the CPU backend and 0.1 when the picks were uploaded each token
  (`LOCUS_VK_HOST_EXPERTS=0` still does that).

A quantized, BF16 or F16 DiT runs on CUDA by default here, and an F32
one on the CPU (#1854, #1869); `LOCUS_IMAGE_ENGINE=cuda` puts every
image model on the CUDA image ops. A DiT larger than the weight pool
runs on CUDA too: the pool copies the weights it cannot hold on each
step. The VAE moves with the DiT, and at a few steps it gives most of
the gain: the Qwen-Image 2.1 VAE decode below takes 503 s on the CPU
and 133 s on CUDA, against 23 s and 1.4 s for one DiT step. On CUDA,
the FLUX.1, FLUX.2, Qwen-Image (and its edits), PixArt and Ideogram
4.6 DiTs run each whole step on the GPU with the activations resident
(`LOCUS_FLUX_GPU=0` runs FLUX.1, FLUX.2 and Ideogram 4.6 per op;
`LOCUS_PIXART_GPU=0` and `LOCUS_QWEN_IMAGE_GPU=0` do so for PixArt
and Qwen-Image).
Qwen-Image 2.1's DiT runs per op: each linear and attention on the
GPU, the rest on the CPU. The VAEs run their convolutions on the GPU.
T5-XXL and CLIP-L run their linears on the GPU and their attention on
the CPU. The text encoders of FLUX.2, Qwen-Image 2.1 and Ideogram 4.6
stay on the CPU. Times of one step, the CPU engine against the CUDA
engine, the miner stopped. Server rows at 512 x 512, best of 3 warm
requests; the Ideogram DiT (at 512 px) and Janus rows are their bench
cases; the golden rows are the test case times:

| model file                            | stage                   | what runs on CUDA | CPU     | CUDA    |
|---------------------------------------|-------------------------|-------------------|---------|---------|
| flux2-klein-1x1-bf16.gguf (1.1 GB)    | DiT step                | whole step        | n/m     | n/m     |
| flux2-klein-vae.gguf                  | VAE decode              | convolutions      | n/m     | n/m     |
| ideogram46-2b-bf16.gguf (1.6 GB)      | DiT step                | whole step        | 24.2 s  | 1.85 s  |
| ideogram46-vae.gguf                   | VAE decode              | convolutions      | n/m     | n/m     |
| qwen-image-21-2b-bf16.gguf (1.1 GB)   | DiT step                | per op            | 23.3 s  | 1.4 s   |
| qwen-image-21-vae.gguf                | VAE decode              | convolutions      | 503.2 s | 133.2 s |
| qwen-image-edit-2511-1block-bf16.gguf | DiT, the golden's block | whole step        | 0.81 s  | 0.51 s  |
| qwen-image-vae.gguf                   | VAE, the golden's sizes | convolutions      | 18.1 s  | 0.89 s  |
| t5-xxl-enc-f16.gguf (8.9 GB)          | T5 encode, two prompts  | linears, streamed | 11.0 s  | 5.7 s   |
| pixart-xl-2-512-f32.gguf (2.3 GB)     | DiT step                | whole step        | 56.1 s  | 256.5 s |
| sd-vae-f32.gguf                       | VAE decode              | convolutions      | 220.7 s | 75.7 s  |
| janus-pro-1b-bf16.gguf                | vision tower, one image | whole step        | 16.0 s  | 0.60 s  |

Served full models, 3 warm requests, the miner stopped (i#1622; the
default engine, the host's other services up): PixArt-XL 512 (F32
DiT, CPU engine, 20 steps) 1291 to 1302 s an image at 512 x 512;
Janus-Pro-1B (CPU, its weights pass the pool) 321 to 328 s at 384 x
384. ops/image-hosts/README.md gives their memory.

The cut files hold the first blocks only (1 double and 1 single for
FLUX.2, 2 for Ideogram 4.6 and Qwen-Image 2.1, 1 for Qwen-Image); a
full model's step runs each of its blocks the same way. n/m: not
measured here; the test models hold cut text encoders, which these
servers refuse (FLUX.2 reads deeper layers than the cut holds), and no
case times these stages on both engines.

Limits on this card:

- The weight pool holds about 80% of the free VRAM. A weight it cannot
  hold is copied to the card for each call, on every step. None of
  these fits: the PixArt-XL DiT (2.3 GB in F32), the T5-XXL encoder
  (8.9 GB) and the cut FLUX.2 dev file (2.3 GB). A full 20B BF16 DiT
  (about 40 GB) copies about 40 GB each step: at least 5 s on this
  card's PCIe 2.0 x16 link (8 GB/s peak), at least 10 s on PCIe 3.0 x4
  (3.9 GB/s). A DiT larger than the RAM is also read from the disk on
  each step, on either engine.
- Maxwell has no tensor cores and no fast FP16. From 32 token rows a
  BF16, F16, Q8_0, Q4_K, Q5_K, Q6_K or IQ4_XS linear runs as a
  dequantize to F32 plus a cuBLAS SGEMM (a weight up to 64 M values),
  else as a batch kernel. An F32 weight (PixArt-XL's) has neither: it
  runs one matvec per token.
- A VAE convolution that does not fit beside the pool runs in tiles of
  output rows; when not one row fits, it runs on the CPU threads.
- Attention with heads over 256 wide runs on the CPU: the VAEs' mid
  attention (one head of every channel) does.
- The server runs Janus's vision tower on the CPU; its CUDA path runs
  in the tests only. HiDream-O1 runs on the text model's backend.
  LTX-Video and the image classifiers have no CUDA path.

## Intel Core i5-7400 with an NVIDIA GT 1030

Measured on an Intel Core i5-7400 (Kaby Lake, 4 cores, AVX2 and FMA:
the `avx2` backend), 32 GB RAM without ECC, and a GT 1030 (2 GB,
compute capability 6.1; driver 580.178.04, CUDA 12.4); Ubuntu 26.04,
GCC 13.

Qwen-Image 2.1 with a remote text encoder (#1626): the full text GGUF
(qwen3vl in BF16, 17.6 GB: the language model and the vision tower) in
a `locus-text-encoder` on the same host, the tower on the CPU
(`avx2`), over loopback, page cache warm, the miner stopped (i#1824).
The case `bench: qwen image 21 remote encoder` times each call from
the client; the encoder logs the same times within 0.1 s:

| request                            | rows  | bytes sent | bytes back | time           |
|------------------------------------|-------|------------|------------|----------------|
| one prompt (22 words)              | 31    | 116 B      | 0.5 MB     | 5.6 to 6.7 s   |
| edit, 10 references at 512 x 512   | 2652  | 7.9 MB     | 43.5 MB    | 572 to 582 s   |
| edit, 10 references at 1024 x 1024 | 10332 | 31.5 MB    | 169 MB     | 2947 s (1 run) |

An edit's encode runs the vision tower on each reference, then the
language model on the prompt and the image rows; the tower is not timed
apart. Each row comes back as 4096 F32 values (16 KiB). Over a network,
add the bytes sent and back at the link's speed: about 1.6 s at 1 Gb/s
for the 1024 edit. The encoder peaked at 20.6 GiB resident; the host's
available memory fell to 22.7 GiB, and swap use grew by 1.3 GiB during
the run.

A whole edit with ten 1024 x 1024 references does not fit this host:
the DiT keeps its prefix's keys and values in F16 (2 x 32 blocks x 4096
x 2 B, 512 KiB a token), and those references make 40960 latent tokens
plus the encoder's 10332 rows, about 25 GiB. A step adds one layer's
keys and values in F32 (prefix and target rows, about 1.7 GiB there),
and the Q8_0 DiT takes 7 GiB. At 512 x 512 the prefix is 10240 plus
2652 tokens, about 6.3 GiB.

## Raspberry Pi 5

Match rule: arm64 with dotprod, no i8mm; a V3D 7.x GPU (Mesa V3DV).
The CPU rows hold for any arm64 CPU with dotprod. Measured
on a Raspberry Pi 5 (BCM2712, 4 Cortex-A76 at 2.4 GHz), 4 GB RAM,
V3D 7.1 (Mesa 24.2.8, Vulkan 1.2); Debian 12, GCC 12.

Automatic: `neon` (it uses its dotprod kernels on this CPU).
Recommended: no flags; leave `--kv-type` at its default (f16 for a GQA
model, #1365) and `--engines` at 1.

Against llama.cpp (a956a85, CPU build, `-ngl 0`, 4 threads;
2026-12-01, started from 56 C, 70 C at the end, not throttled), main
491ad576 (#1243's load-time copies, #1322's interleaved activations
and #1324's token-major output in), `--backend neon`. llama.cpp has
no Vulkan build here. tok/s:

| model                      | phase                   | CPU (neon) | llama.cpp CPU | share |
|----------------------------|-------------------------|------------|---------------|-------|
| llama-3.2-1b-q8_0          | prefill 512 (501 tok)   | 72.8       | 57.1          | 1.28x |
| llama-3.2-1b-q8_0          | decode 128              | 6.6        | 5.9           | 1.12x |
| llama-3.2-1b-q8_0          | prefill 2048 (2120 tok) | 52.6       | 48.5          | 1.08x |
| llama-3.2-1b-q4_k_m        | prefill 512 (501 tok)   | 66.6       | 71.2          | 0.94x |
| llama-3.2-1b-q4_k_m        | decode 128              | 9.2        | 9.6           | 0.96x |
| llama-3.2-1b-q4_k_m        | prefill 2048 (2120 tok) | 52.9       | 60.4          | 0.88x |
| llama-3.2-1b-q4_0          | prefill 512 (501 tok)   | 81.5       | 118.9         | 0.69x |
| llama-3.2-1b-q4_0          | decode 128              | 9.8        | 9.1           | 1.07x |
| llama-3.2-1b-q4_0          | prefill 2048 (2120 tok) | 57.3       | 91.9          | 0.62x |
| qwen2.5-0.5b-instruct-q8_0 | prefill 512 (501 tok)   | 171.7      | 231.7         | 0.74x |
| qwen2.5-0.5b-instruct-q8_0 | decode 128              | 16.4       | 13.1          | 1.25x |
| qwen2.5-0.5b-instruct-q8_0 | prefill 2048 (2147 tok) | 111.7      | 177.2         | 0.63x |

The script runs back to back, so the Pi warms through it; each run
started under 60 C gives a few percent more (Llama 1B Q4_K_M at main
4f2e32c5: decode 8.35 against the table's 7.2 then). The copies
against `LOCUS_CPU_REPACK=0` at 4f2e32c5, runs started under 60 C:
Q4_K_M prefill 51.6 against 38.9, decode 8.35 against 8.1; Q8_0
prefill 58.1 against 47.8, decode 5.75 against 5.9.

Most of what is left of the Q4_0 gap is the gemm kernel: llama.cpp's
is hand-written asm that keeps 16 tokens' accumulators in registers,
where GCC 12 spills them; prefill attention is slower too, more so on
longer prompts (#1320).

| workload                         | command               | number                                                                  | source     |
|----------------------------------|-----------------------|-------------------------------------------------------------------------|------------|
| text, Llama 3.2 1B Q4_K_M        | default               | prefill 34 to 38, decode 10.7 to 11.0 (llama.cpp: 66, 8.1)              | #412       |
| text, Llama 3.2 1B Q8_0          | default               | prefill 34 to 35, decode 6.9 (llama.cpp: 52, 6.0)                       | #412       |
| text, Qwen2.5-0.5B Q8_0          | default               | prefill 71 to 89, decode 16.6 to 17.5 (llama.cpp: 205, 12.1)            | #412       |
| text, Qwen2.5-0.5B Q8_0          | `LOCUS_CPU_FAST=1`    | prefill 124 to 127, decode 15.4 to 15.8 (llama.cpp: 226, 13.6)          | #1076      |
| text on V3D                      | do not                | 1B Q4_K_M prefill 1.3, decode 0.7 (neon: 35, 10.7)                      | #412       |
| MoE, DeepSeek-V2-Lite Q4_K_M     | default               | 15 decode tokens in 34.6 s; Vulkan 4x slower                            | #679, #252 |
| speech, Orpheus 3B Q4_K_M + SNAC | default, `--ctx 2048` | real-time factor 27 to 29, first audio after 56 to 70 s                 | #245, #984 |
| speech on V3D                    | does not run          | the weights exceed V3D's 1.98 GiB heap                                  | #245, #976 |
| embeddings, bge-small Q8_0       | default               | 60 tokens in 151 ms (V3D: 974 ms)                                       | #692       |
| image VAE, FLUX 128 x 128 decode | default               | 16.5 s (V3D: 55.6 s)                                                    | #393       |
| image DiT (PixArt, FLUX)         | does not fit          | not enough memory in 4 GB                                               | #245       |
| KV cache, Llama 1B Q4_K_M        | `--kv-type f32`       | prefill 54.0 to 54.5; f16, q8 and q4 the same (49.7 to 56.8)            | #1354      |
| engine core pinning              | not offered           | no gain on 4 cores with 2 engines                                       | #1015      |

- The text rows: main at 2f96456b against llama.cpp a956a85 (a CPU
  build, 4 threads), the range of 3 runs; prefill is a prompt of 505
  or 506 tokens, decode 127 tokens after "1, 2, 3, 4, 5,". bitcoind and
  other processes left about 1.8 GB free, and the prefill runs vary up
  to 20% (Qwen2.5 71 to 89).
- The text rows above are older (main 2f96456b); the "Against
  llama.cpp" table is the current comparison. The decode columns
  differ in setup there too: locus decodes after its prompt,
  llama-bench's tg128 from an empty context.
- On V3D, the 1B Q8_0 prefill is killed out of memory (4 GB shared with
  the CPU), and Orpheus 3B fails to allocate its heap, as speech on
  V3D does.
- Orpheus 3B as text ran at prefill 2.3 to 2.8 and decode 0.4 to 1.8
  here, against llama.cpp's 18.0 and 3.65 on the same host: not yet
  explained, so it has no row.
- `--kv-type q8` only to fit a longer context: since #1354 every cache
  type prefills at f32's speed (a 2048-token prompt, main 2bb6eb4e, 4
  threads, 2 rounds, the spread the Pi's noise); the older decode
  figures (#1059) were q8 8.3, q4 8.1, f16 7.4 against f32's 8.1.
- The `LOCUS_CPU_FAST=1` Q8_0 row above was measured when the four
  interleaved row `sdot` prefill was opt-in; it is the default now
  (#1076), while decode keeps the one-row kernel, in the same float
  order. The flag still turns on the faster softmax, not measured
  here.
