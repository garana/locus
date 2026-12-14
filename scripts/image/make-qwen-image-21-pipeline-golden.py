#!/usr/bin/env python3
"""Makes tests/golden/qwen_image_21_pipeline.f32 (i#1526): diffusers
0.43.0's QwenImage21Pipeline.__call__ end to end, text to image, on
small real-weight parts: the text encoder cut to its first TEXT_LAYERS
layers, the transformer cut to its first DIT_BLOCKS blocks (the
checkpoint's BF16 in float32, as the BF16 GGUFs hold them), the whole
VAE, float32, with the KV cache on (the pipeline's default) and no
guidance (its default true_cfg_scale 1).

The start latents are qwen_tiny::lcg values from SEED times SCALE, as
(1, H / 16 * W / 16, 64) tokens. The file holds H and W (float32),
then the image as output_type "np" gives it: [H][W][4] in [0, 1] (RGB
and alpha).

With --turbo TURBO_DIR (Qwen/Qwen-Image-2.1-Turbo, i#1530) the
transformer, the scheduler and the pipeline's sample_sigmas come from
that directory (the text encoder and the VAE stay --model's, whose code
the schedule does not touch), so the run takes Turbo's stored 8 steps
whatever STEPS says; the file is qwen_image_21_turbo_pipeline.f32.

    run-offline.sh qwen21 scripts/image/make-qwen-image-21-pipeline-golden.py \\
        --model DIR [--turbo TURBO_DIR]

Tested with the qwen21 lock (torch 2.15.0, diffusers 0.43.0,
transformers 5.24.1) on Qwen/Qwen-Image-2.1 at d26bb612; the sha256 is
printed.
"""

import argparse
import hashlib
import json
import pathlib

import numpy as np
import torch
from safetensors import safe_open
from diffusers import (AutoencoderKLQwenImage21,
                       FlowMatchEulerDiscreteScheduler,
                       QwenImage21Pipeline, QwenImage21Transformer2DModel)
from transformers import (AutoConfig, AutoProcessor,
                          Qwen3VLForConditionalGeneration)

PROMPT = "A red fox in fresh snow, morning light"
H, W, STEPS, SEED, SCALE = 64, 96, 2, 21, 4.0
TEXT_LAYERS, DIT_BLOCKS = 2, 2
OUT = (pathlib.Path(__file__).resolve().parent.parent.parent /
       "tests" / "golden" / "qwen_image_21_pipeline.f32")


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
    ap.add_argument("--turbo", help="Qwen-Image-2.1-Turbo's directory")
    a = ap.parse_args()
    mdir = pathlib.Path(a.model)
    ddir = pathlib.Path(a.turbo) if a.turbo else mdir
    out = OUT.with_name("qwen_image_21_turbo_pipeline.f32") if a.turbo \
        else OUT
    sample_sigmas = json.loads((ddir / "model_index.json").read_text()) \
        .get("sample_sigmas")

    tcfg = AutoConfig.from_pretrained(str(mdir / "text_encoder"))
    tcfg.text_config.num_hidden_layers = TEXT_LAYERS
    text = Qwen3VLForConditionalGeneration.from_pretrained(
        str(mdir / "text_encoder"), config=tcfg,
        torch_dtype=torch.float32).eval()

    tdir = ddir / "transformer"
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

    vae = AutoencoderKLQwenImage21.from_pretrained(
        str(mdir / "vae"), torch_dtype=torch.float32).eval()
    pipe = QwenImage21Pipeline(
        scheduler=FlowMatchEulerDiscreteScheduler.from_pretrained(
            str(ddir / "scheduler")),
        vae=vae, text_encoder=text,
        processor=AutoProcessor.from_pretrained(str(mdir / "processor")),
        transformer=dit, sample_sigmas=sample_sigmas)

    n = (H // 16) * (W // 16)
    lat = torch.from_numpy(lcg(SEED, n * 64) * np.float32(SCALE))
    lat = lat.view(1, n, 64)
    with torch.no_grad():
        img = pipe(prompt=PROMPT, height=H, width=W,
                   num_inference_steps=STEPS, latents=lat,
                   output_type="np").images[0]
    assert img.shape == (H, W, 4), img.shape
    blob = np.concatenate([[H, W], img.reshape(-1)]).astype("<f4").tobytes()
    out.write_bytes(blob)
    print(out.name, hashlib.sha256(blob).hexdigest(),
          "rms %.4f" % float(np.sqrt((img ** 2).mean())))


if __name__ == "__main__":
    main()
