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

With --edit (i#1516) it writes flux2_klein_edit.f32 instead: the same
call with `image` set to one, then two, synthetic references (pattern()
at 100 x 70 and 72 x 136, so the crop to multiples of 16 runs), as H, W,
then both images. It also writes flux2_reference_prep.u8: the
preprocessing of a 1100 x 1000 pattern (over 1024 x 1024 pixels, so the
LANCZOS resize to the target area runs), as the prepared width and
height (uint32 LE), then every 97th byte of its RGB, before the scaling
to [-1, 1].

    run-offline.sh qwen2511 scripts/image/make-flux2-pipeline-golden.py \\
        --model DIR [--edit]

The sha256 is printed.
"""
import argparse
import hashlib
import json
import pathlib

import numpy as np
import PIL.Image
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


def pattern(w, h):
    """A synthetic RGB image the C++ test rebuilds: byte (x, y, c) is
    (7 x + 13 y + 50 c + (x y) % 31) % 256."""
    y, x = np.mgrid[0:h, 0:w]
    img = np.stack([(7 * x + 13 * y + 50 * c + (x * y) % 31) % 256
                    for c in range(3)], axis=-1).astype(np.uint8)
    return PIL.Image.fromarray(img, "RGB")


def reference_prep(pipe):
    """__call__'s preprocessing of one image, before the normalize."""
    img = pattern(1100, 1000)
    pipe.image_processor.check_image_input(img)
    w, h = img.size
    if w * h > 1024 * 1024:
        img = pipe.image_processor._resize_to_target_area(img, 1024 * 1024)
        w, h = img.size
    m = pipe.vae_scale_factor * 2
    w, h = (w // m) * m, (h // m) * m
    t = pipe.image_processor.preprocess(img, height=h, width=w,
                                        resize_mode="crop")
    # preprocess ends with 2 x / 255 - 1; undo it to the bytes.
    rgb = np.rint((t[0].permute(1, 2, 0).numpy() + 1.0) / 2.0 * 255.0)
    data = np.array([w, h], "<u4").tobytes() + \
        rgb.astype(np.uint8).ravel()[::97].tobytes()
    out = GOLDEN / "flux2_reference_prep.u8"
    out.write_bytes(data)
    print(out.name, hashlib.sha256(data).hexdigest(), w, h)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--edit", action="store_true")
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
    if a.edit:
        reference_prep(pipe)
        refs = [pattern(100, 70), pattern(72, 136)]
        imgs = []
        for n in (1, 2):
            with torch.no_grad():
                img = pipe(prompt=PROMPT, image=refs[:n], height=H, width=W,
                           num_inference_steps=STEPS,
                           latents=latents.clone(),
                           max_sequence_length=MAX_LEN,
                           text_encoder_out_layers=TAPS,
                           output_type="np").images
            assert img.shape == (1, H, W, 3), img.shape
            imgs.append(np.asarray(img, np.float32).ravel())
        blob = np.concatenate([np.array([H, W], np.float32)] + imgs)
        data = blob.astype("<f4").tobytes()
        out = GOLDEN / "flux2_klein_edit.f32"
        out.write_bytes(data)
        print(out.name, hashlib.sha256(data).hexdigest())
        return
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
