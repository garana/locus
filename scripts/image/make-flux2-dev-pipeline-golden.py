#!/usr/bin/env python3
"""Makes tests/golden/flux2_dev_pipeline.f32 (i#1583): diffusers
0.37.0's own Flux2Pipeline.__call__ end to end on small real-weight
parts of black-forest-labs/FLUX.2-dev at e8af80c9 (FLUX Non-Commercial
License), float32 on the CPU:

- the text encoder (Mistral Small 3.1) cut to its first LAYERS layers,
  the pipeline's SDPA attention, the prompt padded on the left to
  MAX_LEN, tapped after TAPS (text_encoder_out_layers). The DiT reads
  three taps; a 3-layer cut has only layers 1 and 2 to tap (the last
  hidden state carries the final norm), so layer 2 is tapped twice;
- the DiT cut to its first double and single block, its guidance
  embedding at GUIDANCE;
- the whole VAE; the pipeline's scheduler config.

The start noise is given, as make-flux2-pipeline-golden.py gives it:
H / 16 x W / 16 tokens of 128 LCG values (x 4), token-major, passed as
the pipeline's [1][128][H / 16][W / 16] latents. STEPS steps. The file
holds H and W (float32), then the output image (output_type "np":
[H][W][3] in [0, 1]).

With --edit (i#1585) it writes flux2_dev_edit.f32 instead: the same
call with `image` set to one, then two, synthetic references (pattern()
at 100 x 70 and 72 x 136, as make-flux2-pipeline-golden.py --edit), as
H, W, then both images.

The matching GGUFs (Q8_0 parts, as the dev text and DiT tests use):
convert-flux2.py --text-out --text-layers 3 --text-type q8_0, --dit-out
--blocks 1,1 --dit-type q8_0, --vae-out.

    run-offline.sh qwen2511 scripts/image/make-flux2-dev-pipeline-golden.py \\
        --model DIR [--edit]

Tested with the qwen2511 lock (torch 2.14.1, diffusers 0.37.0,
transformers 4.57.1). The sha256 is printed.
"""
import argparse
import hashlib
import json
import pathlib

import numpy as np
import PIL.Image
import torch
from diffusers import (AutoencoderKLFlux2, FlowMatchEulerDiscreteScheduler,
                       Flux2Pipeline, Flux2Transformer2DModel)
from safetensors import safe_open
from transformers import (AutoConfig, AutoProcessor,
                          Mistral3ForConditionalGeneration)

PROMPT = "A red fox sitting in fresh snow, morning light"
H, W, STEPS, SEED = 64, 96, 2, 4242
MAX_LEN, LAYERS, TAPS, GUIDANCE = 64, 3, (1, 2, 2), 4.0
GOLDEN = pathlib.Path(__file__).resolve().parents[2] / "tests" / "golden"


def lcg(state, n):
    """qwen_tiny::lcg: n values in [-0.25, 0.25), and the new state."""
    out = np.empty(n, np.float32)
    for i in range(n):
        state = (state * 1664525 + 1013904223) & 0xFFFFFFFF
        out[i] = np.float32((state >> 8) / 16777216.0 - 0.5) * \
            np.float32(0.5)
    return out, state


def pattern(w, h):
    """A synthetic RGB image the C++ test rebuilds: byte (x, y, c) is
    (7 x + 13 y + 50 c + (x y) % 31) % 256."""
    y, x = np.mgrid[0:h, 0:w]
    img = np.stack([(7 * x + 13 * y + 50 * c + (x * y) % 31) % 256
                    for c in range(3)], axis=-1).astype(np.uint8)
    return PIL.Image.fromarray(img, "RGB")


def load_dit(tdir):
    """The DiT cut to one double and one single block, its weights read
    from the shards the index names (float32)."""
    cfg = json.loads((tdir / "config.json").read_text())
    cfg = {k: v for k, v in cfg.items() if not k.startswith("_")}
    cfg["num_layers"] = 1
    cfg["num_single_layers"] = 1
    dit = Flux2Transformer2DModel(**cfg).float().eval()
    sd = dit.state_dict()
    index = json.loads(
        (tdir / "diffusion_pytorch_model.safetensors.index.json")
        .read_text())["weight_map"]
    by_shard = {}
    for name in sd:
        by_shard.setdefault(index[name], []).append(name)
    for shard, names in sorted(by_shard.items()):
        with safe_open(str(tdir / shard), "pt") as f:
            for name in names:
                sd[name].copy_(f.get_tensor(name).float())
    return dit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--edit", action="store_true")
    a = ap.parse_args()
    mdir = pathlib.Path(a.model)

    tcfg = AutoConfig.from_pretrained(mdir / "text_encoder")
    tcfg.text_config.num_hidden_layers = LAYERS
    text = Mistral3ForConditionalGeneration.from_pretrained(
        mdir / "text_encoder", config=tcfg, torch_dtype=torch.float32,
        attn_implementation="sdpa").eval()
    dit = load_dit(mdir / "transformer")
    vae = AutoencoderKLFlux2.from_pretrained(
        mdir / "vae", torch_dtype=torch.float32).eval()
    sched = FlowMatchEulerDiscreteScheduler.from_pretrained(
        mdir / "scheduler")
    proc = AutoProcessor.from_pretrained(mdir / "tokenizer")
    pipe = Flux2Pipeline(scheduler=sched, vae=vae, text_encoder=text,
                         tokenizer=proc, transformer=dit)
    pipe.set_progress_bar_config(disable=True)

    hp, wp = H // 16, W // 16
    x, _ = lcg(SEED, hp * wp * 128)
    tokens = torch.from_numpy(x * np.float32(4.0)).view(hp * wp, 128)
    latents = tokens.T.reshape(1, 128, hp, wp).contiguous()
    if a.edit:
        refs = [pattern(100, 70), pattern(72, 136)]
        imgs = []
        for n in (1, 2):
            with torch.no_grad():
                img = pipe(prompt=PROMPT, image=refs[:n], height=H, width=W,
                           num_inference_steps=STEPS,
                           guidance_scale=GUIDANCE, latents=latents.clone(),
                           max_sequence_length=MAX_LEN,
                           text_encoder_out_layers=TAPS,
                           output_type="np").images
            assert img.shape == (1, H, W, 3), img.shape
            imgs.append(np.asarray(img, np.float32).ravel())
        blob = np.concatenate([np.array([H, W], np.float32)] + imgs)
        data = blob.astype("<f4").tobytes()
        out = GOLDEN / "flux2_dev_edit.f32"
        out.write_bytes(data)
        print(out.name, hashlib.sha256(data).hexdigest())
        return
    with torch.no_grad():
        img = pipe(prompt=PROMPT, height=H, width=W,
                   num_inference_steps=STEPS, guidance_scale=GUIDANCE,
                   latents=latents, max_sequence_length=MAX_LEN,
                   text_encoder_out_layers=TAPS,
                   output_type="np").images
    assert img.shape == (1, H, W, 3), img.shape
    blob = np.concatenate([np.array([H, W], np.float32),
                           np.asarray(img, np.float32).ravel()])
    data = blob.astype("<f4").tobytes()
    out = GOLDEN / "flux2_dev_pipeline.f32"
    out.write_bytes(data)
    print(out.name, hashlib.sha256(data).hexdigest(), "rms %.4g" %
          float(np.sqrt(np.mean(np.square(img, dtype=np.float64)))))


if __name__ == "__main__":
    main()
