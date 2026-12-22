#!/usr/bin/env python3
"""Makes tests/golden/flux2_klein_dit_1x1.f32 (i#1501): FLUX.2 klein's
Flux2Transformer2DModel cut to its first double and first single block
(the layers outside the blocks whole), on its real weights
(black-forest-labs/FLUX.2-klein-4B at e7b7dc27, Apache-2.0; BF16, read
as float32), in float32 on the CPU with diffusers 0.37.0.

Input: a GH x GW image grid of LCG tokens (x 4, 128 values each) at ids
(0, row, column, 0), and N_TXT LCG text rows (x 4, 7680 values) at ids
(0, 0, 0, l), as Flux2KleinPipeline's _prepare_latent_ids /
_prepare_text_ids; sigma SIGMA. The file holds, float32: the image rows
and the text rows after the double block, the joined rows after the
single block, then the velocity.

The matching GGUF: convert-flux2.py --dit-out --blocks 1,1 (BF16).

    run-offline.sh qwen2511 scripts/image/make-flux2-dit-golden.py \\
        --model DIR

For FLUX.2 dev (black-forest-labs/FLUX.2-dev at e8af80c9; its
transformer is sharded, and it has a guidance embedding; i#1584):

    run-offline.sh qwen2511 scripts/image/make-flux2-dit-golden.py \\
        --model DIR --guidance 4 --out flux2_dev_dit_1x1.f32

with 15360-value text rows (dev's joint_attention_dim) and the
pipeline's default guidance scale, 4.

The sha256 is printed.
"""
import argparse
import hashlib
import json
import pathlib

import numpy as np
import torch
from diffusers import Flux2Transformer2DModel
from safetensors import safe_open

GH, GW, N_TXT, SIGMA = 4, 6, 5, 0.5
X_SEED, T_SEED = 777, 999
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
    ap.add_argument("--guidance", type=float,
                    help="the guidance scale (dev; klein has no guidance "
                         "embedding)")
    ap.add_argument("--out", default="flux2_klein_dit_1x1.f32",
                    help="the fixture's name under tests/golden")
    a = ap.parse_args()
    tdir = pathlib.Path(a.model) / "transformer"
    cfg = json.loads((tdir / "config.json").read_text())
    cfg = {k: v for k, v in cfg.items() if not k.startswith("_")}
    cfg["num_layers"] = 1
    cfg["num_single_layers"] = 1
    m = Flux2Transformer2DModel(**cfg).float().eval()
    sd = m.state_dict()
    # One file (klein) or shards with an index (dev).
    index = tdir / "diffusion_pytorch_model.safetensors.index.json"
    if index.exists():
        where = json.loads(index.read_text())["weight_map"]
    else:
        where = {n: "diffusion_pytorch_model.safetensors" for n in sd}
    for shard in sorted({where[n] for n in sd}):
        with safe_open(str(tdir / shard), "pt") as f:
            for name in sorted(n for n in sd if where[n] == shard):
                sd[name].copy_(f.get_tensor(name).float())

    n_img = GH * GW
    x, _ = lcg(X_SEED, n_img * cfg["in_channels"])
    t, _ = lcg(T_SEED, N_TXT * cfg["joint_attention_dim"])
    x = torch.from_numpy(x * np.float32(4.0)).view(1, n_img, -1)
    t = torch.from_numpy(t * np.float32(4.0)).view(1, N_TXT, -1)
    img_ids = torch.cartesian_prod(torch.arange(1), torch.arange(GH),
                                   torch.arange(GW), torch.arange(1))
    txt_ids = torch.cartesian_prod(torch.arange(1), torch.arange(1),
                                   torch.arange(1), torch.arange(N_TXT))
    trace = {}

    def double_hook(_mod, _inp, outp):
        trace["double"] = (outp[0].detach().clone(),
                           outp[1].detach().clone())

    def single_hook(_mod, _inp, outp):
        trace["single"] = outp.detach().clone()
    m.transformer_blocks[0].register_forward_hook(double_hook)
    m.single_transformer_blocks[0].register_forward_hook(single_hook)
    with torch.no_grad():
        v = m(hidden_states=x, encoder_hidden_states=t,
              timestep=torch.tensor([SIGMA]), img_ids=img_ids[None],
              txt_ids=txt_ids[None],
              guidance=None if a.guidance is None
              else torch.tensor([a.guidance]),
              return_dict=False)[0]
    txt0, img0 = trace["double"]
    single0 = trace["single"]
    blob = np.concatenate([img0.numpy().ravel(), txt0.numpy().ravel(),
                           single0.numpy().ravel(), v.numpy().ravel()])
    data = blob.astype("<f4").tobytes()
    out = GOLDEN / a.out
    out.write_bytes(data)
    rms = lambda z: float(z.pow(2).mean().sqrt())  # noqa: E731
    print(out.name, hashlib.sha256(data).hexdigest(),
          "rms img0 %.4g txt0 %.4g single0 %.4g v %.4g" % (
              rms(img0), rms(txt0), rms(single0), rms(v)))


if __name__ == "__main__":
    main()
