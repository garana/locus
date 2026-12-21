#!/usr/bin/env python3
"""Makes tests/golden/hidream_o1_step_2block.f32 (i#1484): one HiDream-O1
denoiser evaluation (the x0 prediction of every patch) on the language
model cut to its first 2 layers, the checkpoint's F32 weights rounded to
BF16 as the BF16 GGUF holds them (convert-hidream-o1.py --blocks 2).

It follows Qwen3VLModel._forward_generation (HiDream-ai/HiDream-O1-Image,
models/qwen3_vl_transformers.py at 2c2d29ff) on the standard (not flash)
path: the timestep token's embedding replaced by t_embedder1(t), the
patches' by x_embedder, appended after the prompt; position_ids as
get_rope_index_fix_point gives them for text to image (text i at
(i, i, i), patch (r, c) at (4096, 4096 + r, 4096 + c)); the 4-D mask
causal for text and open for the timestep token and the patches; the
language model (transformers' Qwen3VLTextModel, float32, eager), then
final_layer2.

Input: the prompt TOKENS (then <|boi_token|>, <|tms_token|>), a GH x GW
image whose patches are qwen_tiny::lcg values from seed SEED times
SCALE, and t = T. The file holds the GH * GW * 3072 predicted values,
patch by patch.

    run-offline.sh hidream scripts/image/make-hidream-step-golden.py \
        --model DIR

Made with the hidream lock at torch 2.10.0 and transformers 4.57.1, on
HiDream-ai/HiDream-O1-Image at 0b0901d9; the sha256 is printed. Its
torch 2.14.1 gives the same file, byte for byte (M4 Max).
"""

import argparse
import hashlib
import json
import math
import pathlib

import numpy as np
import torch
from safetensors import safe_open
from transformers import Qwen3VLTextConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import (
    Qwen3VLTextModel)

TOKENS = [9707, 11, 1879, 0, 576, 11729, 304, 279, 11794, 13]
BOI, TMS = 151669, 151673
GH, GW, SEED, SCALE, T = 2, 3, 1234, 32.0, 0.3
LAYERS, BASE = 2, 4096
GOLDEN = (pathlib.Path(__file__).resolve().parent.parent.parent /
          "tests" / "golden")
LM = "model.language_model."


def as_gguf(t):
    """@returns t as the BF16 GGUF holds it: a 2-D weight rounded to
    BF16 (nearest even), a vector (norm, bias) as is, in float32."""
    if t.dim() == 2:
        return t.to(torch.bfloat16).float()
    return t.float()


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
    mdir = pathlib.Path(a.model)
    cfg = json.loads((mdir / "config.json").read_text())["text_config"]
    cfg["num_hidden_layers"] = LAYERS
    tc = Qwen3VLTextConfig(**cfg)
    tc._attn_implementation = "eager"
    torch.manual_seed(0)
    model = Qwen3VLTextModel(tc).float().eval()
    idx = json.loads((mdir / "model.safetensors.index.json")
                     .read_text())["weight_map"]

    def get(name):
        with safe_open(str(mdir / idx[name]), "pt") as f:
            return as_gguf(f.get_tensor(name))

    sd = model.state_dict()
    for name in sorted(sd):
        sd[name].copy_(get(LM + name))
    x1 = get("model.x_embedder.proj1.weight")
    x2w, x2b = (get("model.x_embedder.proj2.weight"),
                get("model.x_embedder.proj2.bias"))
    t1w, t1b = (get("model.t_embedder1.mlp.0.weight"),
                get("model.t_embedder1.mlp.0.bias"))
    t2w, t2b = (get("model.t_embedder1.mlp.2.weight"),
                get("model.t_embedder1.mlp.2.bias"))
    fw, fb = (get("model.final_layer2.linear.weight"),
              get("model.final_layer2.linear.bias"))

    ids = torch.tensor([TOKENS + [BOI, TMS]])
    n_txt = ids.shape[1]
    n_img = GH * GW
    pd = x1.shape[1]
    z, _ = lcg(SEED, n_img * pd)
    z = torch.from_numpy(z * np.float32(SCALE)).view(1, n_img, pd)

    with torch.no_grad():
        # TimestepEmbedder: sinusoid of 1000 t, 256 wide, cos then sin.
        half = t1w.shape[1] // 2
        freqs = torch.exp(-math.log(10000) *
                          torch.arange(half, dtype=torch.float32) / half)
        args = torch.tensor([T * 1000], dtype=torch.float32)[:, None] * \
            freqs[None]
        s = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        t_emb = torch.nn.functional.silu(s @ t1w.T + t1b) @ t2w.T + t2b

        emb = model.embed_tokens(ids)
        emb = torch.where((ids == TMS)[..., None], t_emb[:, None], emb)
        img = (z @ x1.T) @ x2w.T + x2b
        emb = torch.cat([emb, img], dim=1)
        n = n_txt + n_img

        pos = torch.zeros(3, 1, n, dtype=torch.long)
        pos[:, 0, :n_txt] = torch.arange(n_txt)
        for r in range(GH):
            for c in range(GW):
                k = n_txt + r * GW + c
                pos[:, 0, k] = torch.tensor([BASE, BASE + r, BASE + c])

        gen = torch.zeros(n, dtype=torch.bool)
        gen[n_txt - 1:] = True  # the timestep token and the patches
        mask = torch.triu(torch.full((n, n), torch.finfo(torch.float32)
                                     .min), diagonal=1)
        mask[gen, :] = 0
        h = model(inputs_embeds=emb, position_ids=pos,
                  attention_mask=mask[None, None]).last_hidden_state
        x0 = h[0, n_txt:] @ fw.T + fb

    data = x0.contiguous().numpy().astype("<f4").tobytes()
    out = GOLDEN / "hidream_o1_step_2block.f32"
    out.write_bytes(data)
    print(out.name, hashlib.sha256(data).hexdigest(), "values",
          len(data) // 4, "rms %.4g" % float(x0.pow(2).mean().sqrt()))


if __name__ == "__main__":
    main()
