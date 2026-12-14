#!/usr/bin/env python3
"""Makes tests/golden/qwen_image_21_vae.f32 (i#1519): Qwen-Image 2.1's
VAE (diffusers 0.43.0's AutoencoderKLQwenImage21, float32, the real
weights) on one frame:

- decode: a 64-channel 4 x 6 latent, qwen_tiny::lcg values from seed
  SEED times SCALE, through vae.decode (post_quant_conv, the decoder,
  the clamp): [4][64][96];
- encode: a 4-channel 64 x 96 image in [-1, 1] (pixel (y, x, c) =
  ((y * 7 + x * 13 + c * 61) % 256) / 127.5 - 1), through vae.encode,
  the posterior's mode (the pipeline's sample_mode "argmax"):
  [64][4][6].

The file holds the decode, then the encode, as float32.

    run-offline.sh qwen21 scripts/image/make-qwen-image-21-vae-golden.py \\
        --model DIR

Tested with the qwen21 lock (torch 2.15.0, diffusers 0.43.0) on
Qwen/Qwen-Image-2.1 at d26bb612; the sha256 is printed.
"""

import argparse
import hashlib
import pathlib

import numpy as np
import torch
from diffusers import AutoencoderKLQwenImage21

LH, LW, SEED, SCALE = 4, 6, 77, 4.0
OUT = (pathlib.Path(__file__).resolve().parent.parent.parent /
       "tests" / "golden" / "qwen_image_21_vae.f32")


def lcg(state, n):
    """qwen_tiny::lcg: n values in [-0.25, 0.25)."""
    out = np.empty(n, np.float32)
    for i in range(n):
        state = (state * 1664525 + 1013904223) & 0xFFFFFFFF
        out[i] = np.float32((state >> 8) / 16777216.0 - 0.5) * \
            np.float32(0.5)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    a = ap.parse_args()
    vae = AutoencoderKLQwenImage21.from_pretrained(
        str(pathlib.Path(a.model) / "vae"), torch_dtype=torch.float32).eval()
    z = torch.from_numpy(lcg(SEED, 64 * LH * LW) * np.float32(SCALE))
    z = z.view(1, 64, 1, LH, LW)
    h, w = LH * 16, LW * 16
    y, x, c = np.meshgrid(np.arange(h), np.arange(w), np.arange(4),
                          indexing="ij")
    img = ((y * 7 + x * 13 + c * 61) % 256).astype(np.float32) / \
        np.float32(127.5) - np.float32(1.0)
    img = torch.from_numpy(img).permute(2, 0, 1).reshape(1, 4, 1, h, w)
    with torch.no_grad():
        dec = vae.decode(z, return_dict=False)[0][0, :, 0]
        enc = vae.encode(img).latent_dist.mode()[0, :, 0]
    assert dec.shape == (4, h, w) and enc.shape == (64, LH, LW)
    blob = b"".join(t.contiguous().numpy().astype("<f4").tobytes()
                    for t in (dec, enc))
    OUT.write_bytes(blob)
    print(OUT.name, hashlib.sha256(blob).hexdigest(), "decode rms %.4f"
          % float(dec.pow(2).mean().sqrt()), "encode rms %.4f"
          % float(enc.pow(2).mean().sqrt()))


if __name__ == "__main__":
    main()
