#!/usr/bin/env python3
"""Makes tests/golden/flux2_klein_pipeline.f32 (i#1506): diffusers
0.37.0's own Flux2KleinPipeline.__call__ end to end on small real-weight
parts of black-forest-labs/FLUX.2-klein-4B at e7b7dc27 (Apache-2.0),
float32 on the CPU:

- the text encoder cut to its first 10 layers, tapped after 3, 6 and 9
  (text_encoder_out_layers), the prompt padded to MAX_LEN;
- the DiT cut to its first double and single block;
- the whole VAE; the pipeline's scheduler config; is_distilled (no CFG).

The start noise is given: H / 16 x W / 16 tokens of 128 LCG values
(x 4), token-major, as the C++ test makes it, passed as the pipeline's
[1][128][H / 16][W / 16] latents. STEPS steps. The file holds H and W
(float32), then the output image (output_type "np": [H][W][3] in
[0, 1]).

The matching GGUFs: convert-flux2.py --text-out --text-layers 10,
--dit-out --blocks 1,1, --vae-out.

    run-offline.sh qwen2511 scripts/image/make-flux2-pipeline-golden.py \\
        --model DIR

The sha256 is printed.
"""
import argparse
import hashlib
import json
import pathlib

import numpy as np
import torch
from diffusers import (AutoencoderKLFlux2, FlowMatchEulerDiscreteScheduler,
                       Flux2KleinPipeline, Flux2Transformer2DModel)
from safetensors import safe_open
from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

PROMPT = "A red fox sitting in fresh snow, morning light"
H, W, STEPS, MAX_LEN, TAPS, SEED = 64, 96, 2, 32, (3, 6, 9), 4242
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
    mdir = pathlib.Path(a.model)

    tcfg = Qwen3Config.from_pretrained(mdir / "text_encoder")
    tcfg.num_hidden_layers = 10
    tcfg._attn_implementation = "eager"
    text = Qwen3ForCausalLM.from_pretrained(
        mdir / "text_encoder", config=tcfg,
        torch_dtype=torch.float32).eval()

    dcfg = json.loads((mdir / "transformer" / "config.json").read_text())
    dcfg = {k: v for k, v in dcfg.items() if not k.startswith("_")}
    dcfg["num_layers"] = 1
    dcfg["num_single_layers"] = 1
    dit = Flux2Transformer2DModel(**dcfg).float().eval()
    sd = dit.state_dict()
    with safe_open(str(mdir / "transformer" /
                       "diffusion_pytorch_model.safetensors"), "pt") as f:
        for name in sorted(sd):
            sd[name].copy_(f.get_tensor(name).float())

    vae = AutoencoderKLFlux2.from_pretrained(
        mdir / "vae", torch_dtype=torch.float32).eval()
    sched = FlowMatchEulerDiscreteScheduler.from_pretrained(
        mdir / "scheduler")
    tok = AutoTokenizer.from_pretrained(mdir / "tokenizer")
    pipe = Flux2KleinPipeline(scheduler=sched, vae=vae, text_encoder=text,
                              tokenizer=tok, transformer=dit,
                              is_distilled=True)
    pipe.set_progress_bar_config(disable=True)

    hp, wp = H // 16, W // 16
    x, _ = lcg(SEED, hp * wp * 128)
    tokens = torch.from_numpy(x * np.float32(4.0)).view(hp * wp, 128)
    latents = tokens.T.reshape(1, 128, hp, wp).contiguous()
    with torch.no_grad():
        img = pipe(prompt=PROMPT, height=H, width=W,
                   num_inference_steps=STEPS, latents=latents,
                   max_sequence_length=MAX_LEN,
                   text_encoder_out_layers=TAPS,
                   output_type="np").images
    assert img.shape == (1, H, W, 3), img.shape
    blob = np.concatenate([np.array([H, W], np.float32),
                           np.asarray(img, np.float32).ravel()])
    data = blob.astype("<f4").tobytes()
    out = GOLDEN / "flux2_klein_pipeline.f32"
    out.write_bytes(data)
    print(out.name, hashlib.sha256(data).hexdigest(), "rms %.4g" %
          float(np.sqrt(np.mean(np.square(img, dtype=np.float64)))))


if __name__ == "__main__":
    main()
