#!/usr/bin/env python3
"""Makes tests/golden/ideogram46_dit_2b.f32 (i#1544): the Ideogram 4.6
dev transformer cut to its first BLOCKS blocks, the reference module
(scripts/image/ideogram46_ref/modeling_ideogram4_6.py, upstream commit
8d4685d, unchanged) on the checkpoint's weights (BF16, run in float32),
on one packed sample laid out as the reference pipeline's _build_inputs
does: N_TXT text tokens (positions (l, l, l)), one REF_H x REF_W
reference grid (_reference_position_ids: from N_TXT + 1), then the
GH x GW image grid (positions (0, h, w) + 65536); one segment.

Inputs are qwen_tiny::lcg values times SCALE: the text features from
SEED_TXT, the reference latents from SEED_REF, the noise tokens from
SEED_X; t is T. The file holds the rows after block 0 (all L tokens,
[L][4608]), then the image tokens' velocity ([GH GW][128]).

    run-offline.sh qwen21 scripts/image/make-ideogram46-dit-golden.py \\
        --model DIR

Tested with the qwen21 lock (torch 2.15.0) on ideogram-ai/Ideogram-4.6-dev
at 3293483f; the sha256 is printed.
"""

import argparse
import hashlib
import json
import pathlib
import sys
import types
import importlib

import numpy as np
import torch
from safetensors import safe_open

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE.parent.parent / "tests" / "golden" / "ideogram46_dit_2b.f32"
BLOCKS = 2
N_TXT, REF_H, REF_W, GH, GW = 5, 2, 3, 4, 6
SEED_TXT, SEED_REF, SEED_X, SCALE, T = 11, 22, 33, 2.0, 0.6


def reference():
    """The vendored modules as the package `ideogram4`, found by path
    (no sys.path entry, so python -I works)."""
    pkg = types.ModuleType("ideogram4")
    pkg.__path__ = [str(HERE / "ideogram46_ref")]
    sys.modules["ideogram4"] = pkg
    return (importlib.import_module("ideogram4.modeling_ideogram4_6"),
            importlib.import_module("ideogram4.constants"))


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
    m, c = reference()

    cfg = json.loads((tdir / "config.json").read_text())
    conf = m.Ideogram4_6Config(
        emb_dim=cfg["num_attention_heads"] * cfg["attention_head_dim"],
        num_layers=BLOCKS, num_heads=cfg["num_attention_heads"],
        intermediate_size=cfg["intermediate_size"],
        adanln_dim=cfg["adaln_dim"], in_channels=cfg["in_channels"],
        ref_in_channels=cfg["ref_in_channels"],
        llm_features_dim=cfg["llm_features_dim"],
        rope_theta=cfg["rope_theta"],
        mrope_section=tuple(cfg["mrope_section"]),
        norm_eps=cfg["norm_eps"])
    model = m.Ideogram4_6Transformer(conf).float().eval()

    # The checkpoint's diffusers names, fused as the reference's loader
    # (pipeline_ideogram4_6.py) fuses them: qkv = [to_q; to_k; to_v].
    idx = json.loads((tdir / "diffusion_pytorch_model.safetensors.index.json")
                     .read_text())["weight_map"]
    src = {}
    for name, shard in idx.items():
        if name.startswith("layers.") and \
                int(name.split(".")[1]) >= BLOCKS:
            continue
        with safe_open(str(tdir / shard), "pt") as f:
            src[name] = f.get_tensor(name).float()
    sd = {}
    for name, v in src.items():
        if ".attention.to_q." in name or ".attention.to_k." in name or \
                ".attention.to_v." in name:
            continue
        if name.endswith(".attention.to_out.0.weight"):
            sd[name.replace(".to_out.0.", ".o.")] = v
        else:
            sd[name] = v
    for b in range(BLOCKS):
        p = f"layers.{b}.attention."
        sd[p + "qkv.weight"] = torch.cat(
            [src[p + "to_q.weight"], src[p + "to_k.weight"],
             src[p + "to_v.weight"]], dim=0)
    model.load_state_dict(sd, strict=True)  # raises on a missing name

    n_ref, n_img = REF_H * REF_W, GH * GW
    L = N_TXT + n_ref + n_img
    llm = torch.zeros(1, L, conf.llm_features_dim)
    llm[0, :N_TXT] = torch.from_numpy(
        lcg(SEED_TXT, N_TXT * conf.llm_features_dim) * np.float32(SCALE)
    ).view(N_TXT, -1)
    ref = torch.zeros(1, L, conf.ref_in_channels)
    ref[0, N_TXT:N_TXT + n_ref] = torch.from_numpy(
        lcg(SEED_REF, n_ref * conf.ref_in_channels) * np.float32(SCALE)
    ).view(n_ref, -1)
    x = torch.zeros(1, L, conf.in_channels)
    x[0, N_TXT + n_ref:] = torch.from_numpy(
        lcg(SEED_X, n_img * conf.in_channels) * np.float32(SCALE)
    ).view(n_img, -1)

    pos = torch.zeros(1, L, 3, dtype=torch.long)
    tp = torch.arange(N_TXT)
    pos[0, :N_TXT] = torch.stack([tp, tp, tp], dim=1)
    # _reference_position_ids for one grid, start_position N_TXT: the
    # grid's (0, h, w) + 1, shifted so its minimum is N_TXT.
    hh = torch.arange(REF_H).view(-1, 1).expand(REF_H, REF_W).reshape(-1)
    ww = torch.arange(REF_W).view(1, -1).expand(REF_H, REF_W).reshape(-1)
    rp = torch.stack([torch.zeros_like(hh), hh, ww], dim=1) + 1
    pos[0, N_TXT:N_TXT + n_ref] = rp - int(rp.min()) + N_TXT
    hh = torch.arange(GH).view(-1, 1).expand(GH, GW).reshape(-1)
    ww = torch.arange(GW).view(1, -1).expand(GH, GW).reshape(-1)
    pos[0, N_TXT + n_ref:] = torch.stack(
        [torch.zeros_like(hh), hh, ww], dim=1) + c.IMAGE_POSITION_OFFSET

    ind = torch.empty(1, L, dtype=torch.long)
    ind[0, :N_TXT] = c.LLM_TOKEN_INDICATOR
    ind[0, N_TXT:N_TXT + n_ref] = c.INPUT_IMAGE_LATENT_INDICATOR
    ind[0, N_TXT + n_ref:] = c.OUTPUT_IMAGE_INDICATOR
    seg = torch.ones(1, L, dtype=torch.long)

    rows = {}
    model.layers[0].register_forward_hook(
        lambda mod, inp, out: rows.__setitem__("b0", out.detach()))
    with torch.no_grad():
        v = model(llm_features=llm, x=x, ref_latents=ref,
                  t=torch.tensor([T]), position_ids=pos, segment_ids=seg,
                  indicator=ind)
    blob = np.concatenate([
        rows["b0"][0].numpy().reshape(-1),
        v[0, N_TXT + n_ref:].numpy().reshape(-1)]).astype("<f4").tobytes()
    OUT.write_bytes(blob)
    print(OUT.name, hashlib.sha256(blob).hexdigest(),
          "rms %.4f" % float(v[0, N_TXT + n_ref:].pow(2).mean().sqrt()))


if __name__ == "__main__":
    main()
