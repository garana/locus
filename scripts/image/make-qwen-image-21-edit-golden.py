#!/usr/bin/env python3
"""Makes tests/golden/qwen_image_21_edit_{1,2}.f32 (i#1528): diffusers
0.43.0's QwenImage21Pipeline.__call__ with `image` (one reference, then
two), end to end on small real-weight parts: the text encoder cut to its
first TEXT_LAYERS layers and its vision tower to VISION blocks (one
deepstack layer), the transformer to DIT_BLOCKS blocks, the whole VAE,
float32, the KV cache on, no guidance; output_resolution RES, so the
square references are resized to RES x RES.

Reference K (K = 1, 2) is S_K x S_K RGB, pixel (y, x, c) =
(y * 7 + x * 13 + c * 61 + K * 37) % 256. The start latents are
qwen_tiny::lcg values from SEED times SCALE, as (1, H / 16 * W / 16, 64).
Each file holds H and W (float32), then the image as output_type "np"
gives it: [H][W][4] in [0, 1].

    run-offline.sh qwen21 scripts/image/make-qwen-image-21-edit-golden.py \\
        --model DIR

Tested with the qwen21 lock (torch 2.15.0, diffusers 0.43.0,
transformers 5.24.1) on Qwen/Qwen-Image-2.1 at d26bb612; the sha256s are
printed.
"""

import argparse
import hashlib
import json
import pathlib

import numpy as np
import torch
from PIL import Image
from safetensors import safe_open
from diffusers import (AutoencoderKLQwenImage21,
                       FlowMatchEulerDiscreteScheduler,
                       QwenImage21Pipeline, QwenImage21Transformer2DModel)
from transformers import (AutoConfig, AutoProcessor,
                          Qwen3VLForConditionalGeneration)

PROMPT = "Make the sky purple"
H, W, STEPS, SEED, SCALE, RES = 64, 96, 2, 31, 4.0, 256
SIDES = [300, 270]
TEXT_LAYERS, VISION, DIT_BLOCKS = 2, 9, 2
GOLDEN = (pathlib.Path(__file__).resolve().parent.parent.parent /
          "tests" / "golden")


def lcg(state, n):
    """qwen_tiny::lcg: n values in [-0.25, 0.25)."""
    out = np.empty(n, np.float32)
    for i in range(n):
        state = (state * 1664525 + 1013904223) & 0xFFFFFFFF
        out[i] = np.float32((state >> 8) / 16777216.0 - 0.5) * \
            np.float32(0.5)
    return out


def reference(k, side):
    y, x, c = np.meshgrid(np.arange(side), np.arange(side), np.arange(3),
                          indexing="ij")
    px = (y * 7 + x * 13 + c * 61 + k * 37) % 256
    return Image.fromarray(px.astype(np.uint8), "RGB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    a = ap.parse_args()
    mdir = pathlib.Path(a.model)

    tcfg = AutoConfig.from_pretrained(str(mdir / "text_encoder"))
    tcfg.text_config.num_hidden_layers = TEXT_LAYERS
    tcfg.vision_config.depth = VISION
    tcfg.vision_config.deepstack_visual_indexes = [
        i for i in tcfg.vision_config.deepstack_visual_indexes
        if i < VISION]
    text = Qwen3VLForConditionalGeneration.from_pretrained(
        str(mdir / "text_encoder"), config=tcfg,
        torch_dtype=torch.float32).eval()

    tdir = mdir / "transformer"
    cfg = json.loads((tdir / "config.json").read_text())
    cfg = {k: v for k, v in cfg.items() if not k.startswith("_")}
    cfg["num_layers"] = DIT_BLOCKS
    torch.manual_seed(0)
    dit = QwenImage21Transformer2DModel(**cfg).float().eval()
    idx = json.loads((tdir / "diffusion_pytorch_model.safetensors.index.json")
                     .read_text())["weight_map"]
    want = dit.state_dict()
    for shard in sorted(set(idx.values())):
        with safe_open(str(tdir / shard), "pt") as f:
            for k in f.keys():
                if k in want:
                    want[k].copy_(f.get_tensor(k).float())

    pipe = QwenImage21Pipeline(
        scheduler=FlowMatchEulerDiscreteScheduler.from_pretrained(
            str(mdir / "scheduler")),
        vae=AutoencoderKLQwenImage21.from_pretrained(
            str(mdir / "vae"), torch_dtype=torch.float32).eval(),
        text_encoder=text,
        processor=AutoProcessor.from_pretrained(str(mdir / "processor")),
        transformer=dit)

    n = (H // 16) * (W // 16)
    for count in (1, 2):
        refs = [reference(k + 1, SIDES[k]) for k in range(count)]
        lat = torch.from_numpy(lcg(SEED, n * 64) * np.float32(SCALE))
        with torch.no_grad():
            img = pipe(prompt=PROMPT, image=refs, height=H, width=W,
                       num_inference_steps=STEPS, latents=lat.view(1, n, 64),
                       output_resolution=RES, output_type="np").images[0]
        assert img.shape == (H, W, 4), img.shape
        blob = np.concatenate([[H, W], img.reshape(-1)]) \
            .astype("<f4").tobytes()
        out = GOLDEN / ("qwen_image_21_edit_%d.f32" % count)
        out.write_bytes(blob)
        print(out.name, hashlib.sha256(blob).hexdigest(),
              "rms %.4f" % float(np.sqrt((img ** 2).mean())))


if __name__ == "__main__":
    main()
