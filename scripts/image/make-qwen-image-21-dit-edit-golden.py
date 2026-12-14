#!/usr/bin/env python3
"""Makes tests/golden/qwen_image_21_dit_edit_2b.f32 (i#1528): Qwen-Image
2.1's transformer (diffusers 0.43.0's QwenImage21Transformer2DModel,
float32, the default QwenImage21AttnProcessor, no KV cache) cut to its
first BLOCKS blocks, on the real weights, with one condition image.

TEXT text states (rows of 4096) whose rows PAD0 .. PAD0 + CH * CW / 4 - 1
are the image's pads (each stands for 2 x 2 latent tokens), a CH x CW
condition latent block, then a GH x GW target; img_mask marks the pads
and the target's slots, as the pipeline builds it. Inputs are
qwen_tiny::lcg values: the text from SEED_TXT times SCALE_TXT, the
condition latents from SEED_COND and the target's from SEED_IMG, both
times SCALE_IMG; the timestep is T. The file holds the target's
GH * GW output rows of 64, as float32.

    run-offline.sh qwen21 scripts/image/make-qwen-image-21-dit-edit-golden.py \\
        --model DIR

Tested with the qwen21 lock (torch 2.15.0, diffusers 0.43.0) on
Qwen/Qwen-Image-2.1 at d26bb612; the sha256 is printed.
"""

import argparse
import hashlib
import json
import pathlib

import numpy as np
import torch
from safetensors import safe_open
from diffusers import QwenImage21Transformer2DModel

BLOCKS, TEXT, PAD0, CH, CW, GH, GW, T = 2, 10, 3, 4, 4, 2, 4, 0.37
SEED_TXT, SCALE_TXT, SEED_COND, SEED_IMG, SCALE_IMG = 5, 8.0, 7, 6, 4.0
OUT = (pathlib.Path(__file__).resolve().parent.parent.parent /
       "tests" / "golden" / "qwen_image_21_dit_edit_2b.f32")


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
    tdir = pathlib.Path(a.model) / "transformer"
    cfg = json.loads((tdir / "config.json").read_text())
    cfg = {k: v for k, v in cfg.items() if not k.startswith("_")}
    cfg["num_layers"] = BLOCKS
    torch.manual_seed(0)
    model = QwenImage21Transformer2DModel(**cfg).float().eval()
    idx = json.loads((tdir / "diffusion_pytorch_model.safetensors.index.json")
                     .read_text())["weight_map"]
    want = model.state_dict()
    for shard in sorted(set(idx.values())):
        with safe_open(str(tdir / shard), "pt") as f:
            for k in f.keys():
                if k in want:
                    want[k].copy_(f.get_tensor(k).float())

    width = cfg["context_in_dim"]
    n_cond, n_img = CH * CW, GH * GW
    txt = torch.from_numpy(lcg(SEED_TXT, TEXT * width) *
                           np.float32(SCALE_TXT)).view(1, TEXT, width)
    cond = torch.from_numpy(lcg(SEED_COND, n_cond * 64) *
                            np.float32(SCALE_IMG)).view(1, n_cond, 64)
    lat = torch.from_numpy(lcg(SEED_IMG, n_img * 64) *
                           np.float32(SCALE_IMG)).view(1, n_img, 64)
    img_mask = torch.zeros(1, TEXT + n_img // 4, dtype=torch.bool)
    img_mask[0, PAD0:PAD0 + n_cond // 4] = True
    img_mask[0, TEXT:] = True
    with torch.no_grad():
        out = model(hidden_states=torch.cat([cond, lat], dim=1),
                    encoder_hidden_states=txt, timestep=torch.tensor([T]),
                    img_shapes=[[(1, CH, CW), (1, GH, GW)]],
                    img_mask=img_mask, return_dict=False)[0]
    x0 = out[0, -n_img:]
    assert x0.shape == (n_img, 64), x0.shape
    blob = x0.contiguous().numpy().astype("<f4").tobytes()
    OUT.write_bytes(blob)
    print(OUT.name, hashlib.sha256(blob).hexdigest(), "rms %.4f"
          % float(x0.pow(2).mean().sqrt()))


if __name__ == "__main__":
    main()
