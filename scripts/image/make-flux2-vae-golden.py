#!/usr/bin/env python3
"""Makes tests/golden/flux2_klein_vae_decode.f32 (i#1499): FLUX.2's
decode of packed latents, as Flux2KleinPipeline.__call__ ends (diffusers
0.37.0): the tokens scattered to their (y, x) grid
(_unpack_latents_with_ids), x * sqrt(running_var + eps) + running_mean
per channel, _unpatchify_latents, then AutoencoderKLFlux2.decode, in
float32 on the CPU with black-forest-labs/FLUX.2-klein-4B's VAE at
e7b7dc27 (Apache-2.0).

Input: HP x WP tokens of 128 values (32 latent channels x 2 x 2), the
tests' LCG from SEED times SCALE, row-major. The file holds the decoded
image, [3][2 HP * 8][2 WP * 8] float32 (before the pipeline's
postprocess).

tests/golden/flux2_klein_vae_encode.f32: the encode side
(_encode_vae_image with sample_mode argmax, then _pack_latents) of an
image of that size, the LCG from ENC_SEED times 4 (so in [-1, 1)):
HP x WP tokens of 128 values.

    run-offline.sh qwen2511 scripts/image/make-flux2-vae-golden.py \\
        --model DIR

The sha256 is printed.
"""
import argparse
import hashlib
import pathlib

import numpy as np
import torch
from diffusers import AutoencoderKLFlux2
from diffusers.pipelines.flux2.pipeline_flux2_klein import (
    Flux2KleinPipeline)

HP, WP, SEED, SCALE = 8, 6, 2024, 4.0
ENC_SEED = 2025
GOLDEN = pathlib.Path(__file__).resolve().parents[2] / "tests" / "golden"


def lcg(state, n):
    """qwen_tiny::lcg: n values in [-0.25, 0.25), and the new state."""
    out = np.empty(n, np.float32)
    for i in range(n):
        state = (state * 1664525 + 1013904223) & 0xFFFFFFFF
        out[i] = np.float32((state >> 8) / 16777216.0 - 0.5) * \
            np.float32(0.5)
    return out, state


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    a = ap.parse_args()
    vae = AutoencoderKLFlux2.from_pretrained(
        pathlib.Path(a.model) / "vae", torch_dtype=torch.float32).eval()
    c4 = 4 * vae.config.latent_channels
    x, _ = lcg(SEED, HP * WP * c4)
    tokens = torch.from_numpy(x * np.float32(SCALE)).view(1, HP * WP, c4)
    ids = torch.cartesian_prod(torch.arange(1), torch.arange(HP),
                               torch.arange(WP), torch.arange(1))
    with torch.no_grad():
        lat = Flux2KleinPipeline._unpack_latents_with_ids(tokens,
                                                          ids[None])
        lat = torch.stack(lat) if isinstance(lat, list) else lat
        mean = vae.bn.running_mean.view(1, -1, 1, 1)
        std = torch.sqrt(vae.bn.running_var.view(1, -1, 1, 1) +
                         vae.config.batch_norm_eps)
        lat = lat * std + mean
        lat = Flux2KleinPipeline._unpatchify_latents(lat)
        img = vae.decode(lat, return_dict=False)[0]
    data = img[0].contiguous().numpy().astype("<f4").tobytes()
    out = GOLDEN / "flux2_klein_vae_decode.f32"
    out.write_bytes(data)
    print(out.name, hashlib.sha256(data).hexdigest(), "shape",
          tuple(img.shape), "rms %.4g" % float(img.pow(2).mean().sqrt()))

    # The encode side (_encode_vae_image's argmax: the mode, patchified,
    # normalized; then _pack_latents) on an LCG image in [-1, 1) of the
    # same size (ENC_SEED, values x 4).
    h, w = 2 * HP * 8, 2 * WP * 8
    x, _ = lcg(ENC_SEED, 3 * h * w)
    image = torch.from_numpy(x * np.float32(4.0)).view(1, 3, h, w)
    with torch.no_grad():
        mode = vae.encode(image).latent_dist.mode()
        lat = Flux2KleinPipeline._patchify_latents(mode)
        lat = (lat - mean) / std
        tok = Flux2KleinPipeline._pack_latents(lat)
    data = tok[0].contiguous().numpy().astype("<f4").tobytes()
    out = GOLDEN / "flux2_klein_vae_encode.f32"
    out.write_bytes(data)
    print(out.name, hashlib.sha256(data).hexdigest(), "shape",
          tuple(tok.shape), "rms %.4g" % float(tok.pow(2).mean().sqrt()))


if __name__ == "__main__":
    main()
