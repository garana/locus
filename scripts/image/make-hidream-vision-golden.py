#!/usr/bin/env python3
"""Makes tests/golden/hidream_o1_vision_9b.f32 (i#1511): HiDream-O1's
Qwen3-VL vision tower on one small image, cut to its first 9 blocks (so
it keeps the deepstack merger after block 8), as
convert-hidream-o1.py --vision-only --vision-blocks 9 writes it: the 2-D
weights rounded to BF16, the norms, biases, patch conv and positions
F32.

The reference modules run in float32, eager: transformers'
Qwen2VLImageProcessor (the slow one, do_resize off: the image's sides
are multiples of 32) for the patches, and Qwen3VLVisionModel (the class
HiDream-ai/HiDream-O1-Image's models/qwen3_vl_transformers.py at
2c2d29ff copies) for the tower.

The image is H x W RGB, pixel (y, x, c) = (y * 7 + x * 13 + c * 61) %
256. The file holds, as float32: the processor's patches (in its order,
H / 16 * W / 16 rows of 1536), the tower's output tokens (rows of 4096)
and the deepstack feature (rows of 4096).

    run-offline.sh hidream scripts/image/make-hidream-vision-golden.py \
        --model DIR

Made with the hidream lock at torch 2.10.0 and transformers 4.57.1, on
HiDream-ai/HiDream-O1-Image at 0b0901d9; the sha256 is printed. Its
torch 2.14.1 gives the same file, byte for byte (M4 Max).
"""

import argparse
import hashlib
import json
import pathlib

import numpy as np
import torch
from safetensors import safe_open
from transformers import Qwen2VLImageProcessor
from transformers.models.qwen3_vl.configuration_qwen3_vl import (
    Qwen3VLVisionConfig)
from transformers.models.qwen3_vl.modeling_qwen3_vl import (
    Qwen3VLVisionModel)

H, W = 64, 96
BLOCKS = 9
OUT = "tests/golden/hidream_o1_vision_9b.f32"


def bf16(t):
    """Rounds float32 to BF16 (nearest even) and back, as the GGUF."""
    return t.to(torch.bfloat16).to(torch.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    a = ap.parse_args()
    mdir = pathlib.Path(a.model)
    cfg = json.loads((mdir / "config.json").read_text())["vision_config"]
    cfg["depth"] = BLOCKS
    cfg["deepstack_visual_indexes"] = [
        i for i in cfg["deepstack_visual_indexes"] if i < BLOCKS]
    vc = Qwen3VLVisionConfig(**cfg)
    vc._attn_implementation = "eager"
    torch.manual_seed(0)
    model = Qwen3VLVisionModel(vc).eval()

    idx = json.loads((mdir / "model.safetensors.index.json").read_text())
    want = {k: v for k, v in idx["weight_map"].items()
            if k.startswith("model.visual.")}
    sd = {}
    for shard in sorted(set(want.values())):
        with safe_open(str(mdir / shard), "pt") as f:
            for k in f.keys():
                if k in want:
                    sd[k[len("model.visual."):]] = f.get_tensor(k).float()
    state = {}
    for k, p in model.state_dict().items():
        t = sd[k]
        # 2-D Linear weights are BF16 in the GGUF; the patch conv, the
        # positions, norms and biases F32.
        if t.ndim == 2 and k != "pos_embed.weight":
            t = bf16(t)
        state[k] = t
    model.load_state_dict(state)

    y, x, c = np.meshgrid(np.arange(H), np.arange(W), np.arange(3),
                          indexing="ij")
    img = ((y * 7 + x * 13 + c * 61) % 256).astype(np.uint8)
    pre = json.loads((mdir / "preprocessor_config.json").read_text())
    proc = Qwen2VLImageProcessor(
        do_resize=False, patch_size=pre["patch_size"],
        temporal_patch_size=pre["temporal_patch_size"],
        merge_size=pre["merge_size"], image_mean=pre["image_mean"],
        image_std=pre["image_std"])
    b = proc(images=[img], return_tensors="pt")
    pv, grid = b["pixel_values"].float(), b["image_grid_thw"]
    assert grid.tolist() == [[1, H // 16, W // 16]], grid
    with torch.no_grad():
        emb, ds = model(pv, grid_thw=grid)
    assert len(ds) == 1
    parts = [pv, emb, ds[0]]
    blob = b"".join(p.numpy().astype("<f4").tobytes() for p in parts)
    pathlib.Path(OUT).write_bytes(blob)
    print("wrote", OUT, "sha256", hashlib.sha256(blob).hexdigest())
    for name, p in zip(("patches", "embeds", "deepstack"), parts):
        print(name, tuple(p.shape), "rms %.4f" % p.pow(2).mean().sqrt())


if __name__ == "__main__":
    main()
