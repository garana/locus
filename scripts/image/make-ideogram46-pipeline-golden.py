#!/usr/bin/env python3
"""Makes tests/golden/ideogram46_pipeline.f32 (i#1546): Ideogram 4.6 dev
text to image end to end, as the reference pipeline's __call__ runs it
without reference images (ideogram-oss/ideogram4.6 at 8d4685d), on small
real-weight parts in float32: the text encoder cut to its first
TEXT_LAYERS layers with the 13 taps TAPS (repeats, so the DiT still
reads 13 x 4096 features), the DiT cut to its first BLOCKS blocks, the
whole VAE. H x W, STEPS steps of the V4_6_TURBO_12 preset's schedule.

The modules come from scripts/image/ideogram46_ref (unchanged, loaded
by path): modeling_ideogram4_6, scheduler, sampler_configs, constants,
autoencoder and latent_norm. The pipeline's own steps (its module pulls
in opencv, peft and bitsandbytes) are repeated here line for line:
_tokenize, _get_qwen3_vl_embeddings and _encode_text, _build_inputs,
the sampling loop of __call__, and _decode up to the clamp.

The start noise is given: H / 16 x W / 16 tokens of 128 qwen_tiny::lcg
values from SEED, times SCALE. The file holds H and W (float32), then
the decoded image clamped to [-1, 1], [3][H][W].

With --edit (i#1547) it writes ideogram46_edit.f32 instead: the same
call with one, then two, pattern() references of REF_SIZES (as
_encode_reference_image, _reference_position_ids and _tokenize without
the assistant turn build them; snapback off, the output at H x W), as
H, W, then both images.

    run-offline.sh qwen21 scripts/image/make-ideogram46-pipeline-golden.py \\
        --model DIR [--edit]

Tested with the qwen21 lock (torch 2.15.0, transformers 5.24.1) on
ideogram-ai/Ideogram-4.6-dev at 3293483f; the sha256 is printed.
"""

import argparse
import hashlib
import importlib
import json
import pathlib
import sys
import types

import numpy as np
import PIL.Image
import torch
from safetensors import safe_open
from safetensors.torch import load_file
from transformers import AutoConfig, AutoModel, AutoTokenizer
from transformers.masking_utils import create_causal_mask

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE.parent.parent / "tests" / "golden" / "ideogram46_pipeline.f32"
PROMPT = "A red fox reading a map, poster with the word ATLAS"
H, W, STEPS, SEED, SCALE = 256, 256, 2, 4646, 4.0
TEXT_LAYERS, BLOCKS = 4, 2
TAPS = (0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 3)
# --edit: pattern() references, (width, height), already on the 32-pixel
# reference grid, so no BICUBIC resize runs: Pillow 13's BICUBIC differs
# from Pillow 12's (which image::resize_bicubic matches) in a quarter of
# the bytes of a 260 x 300 to 256 x 288 resize, and this golden checks
# the model, not Pillow's version.
REF_SIZES = ((256, 288), (256, 256))


def reference(*names):
    """The vendored modules as the package `ideogram4`, found by path
    (no sys.path entry, so python -I works)."""
    pkg = types.ModuleType("ideogram4")
    pkg.__path__ = [str(HERE / "ideogram46_ref")]
    sys.modules["ideogram4"] = pkg
    return [importlib.import_module("ideogram4." + n) for n in names]


def lcg(state, n):
    """qwen_tiny::lcg: n values in [-0.25, 0.25)."""
    out = np.empty(n, np.float32)
    for i in range(n):
        state = (state * 1664525 + 1013904223) & 0xFFFFFFFF
        out[i] = np.float32((state >> 8) / 16777216.0 - 0.5) * \
            np.float32(0.5)
    return out


def text_features(mdir, prompt, generation_prompt=True):
    """_tokenize (the assistant turn only without reference images),
    then _get_qwen3_vl_embeddings and _encode_text for one unpadded
    sample."""
    cfg = AutoConfig.from_pretrained(str(mdir / "text_encoder"))
    cfg.text_config.num_hidden_layers = TEXT_LAYERS
    model = AutoModel.from_pretrained(str(mdir / "text_encoder"), config=cfg,
                                      torch_dtype=torch.float32).eval()
    tok = AutoTokenizer.from_pretrained(str(mdir / "tokenizer"))
    text = f"<|im_start|>user\n{prompt}<|im_end|>\n"
    if generation_prompt:
        text += "<|im_start|>assistant\n"
    ids = tok(text, return_tensors="pt",
              add_special_tokens=False)["input_ids"]
    lm = model.language_model
    pos_2d = torch.arange(ids.shape[1]).unsqueeze(0)
    inputs_embeds = lm.embed_tokens(ids)
    position_ids_4d = pos_2d[None, ...].expand(4, pos_2d.shape[0], -1)
    causal_mask = create_causal_mask(
        config=lm.config, inputs_embeds=inputs_embeds,
        attention_mask=torch.ones_like(ids), past_key_values=None,
        position_ids=position_ids_4d[0])
    position_embeddings = lm.rotary_emb(inputs_embeds, position_ids_4d[1:])
    captured = {}
    hidden_states = inputs_embeds
    for layer_idx, decoder_layer in enumerate(lm.layers):
        hidden_states = decoder_layer(
            hidden_states, attention_mask=causal_mask,
            position_ids=position_ids_4d[0], past_key_values=None,
            position_embeddings=position_embeddings)
        if layer_idx in set(TAPS):
            captured[layer_idx] = hidden_states
    selected = [captured[i] for i in TAPS]
    stacked = torch.stack(selected, dim=0).permute(1, 2, 3, 0)
    return stacked.reshape(1, ids.shape[1], -1)[0]


def dit(mdir, m):
    """The transformer cut to BLOCKS blocks, its checkpoint fused as the
    reference's loader fuses it (qkv = [to_q; to_k; to_v], o)."""
    tdir = mdir / "transformer"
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
    idx = json.loads((tdir / "diffusion_pytorch_model.safetensors.index.json")
                     .read_text())["weight_map"]
    src = {}
    for name, shard in idx.items():
        if name.startswith("layers.") and int(name.split(".")[1]) >= BLOCKS:
            continue
        with safe_open(str(tdir / shard), "pt") as f:
            src[name] = f.get_tensor(name).float()
    sd = {}
    for name, v in src.items():
        if any(f".attention.{p}." in name for p in ("to_q", "to_k", "to_v")):
            continue
        sd[name.replace(".attention.to_out.0.", ".attention.o.")] = v
    for b in range(BLOCKS):
        p = f"layers.{b}.attention."
        sd[p + "qkv.weight"] = torch.cat(
            [src[p + "to_q.weight"], src[p + "to_k.weight"],
             src[p + "to_v.weight"]], dim=0)
    model.load_state_dict(sd, strict=True)
    return model


def pattern(w, h):
    """A synthetic RGB image the C++ test rebuilds: byte (x, y, c) is
    (7 x + 13 y + 50 c + (x y) % 31) % 256."""
    y, x = np.mgrid[0:h, 0:w]
    img = np.stack([(7 * x + 13 * y + 50 * c + (x * y) % 31) % 256
                    for c in range(3)], axis=-1).astype(np.uint8)
    return PIL.Image.fromarray(img, "RGB")


def encode_reference(ae, ln, image):
    """_encode_reference_image: snap (_snap_reference_size, BICUBIC),
    x / 127.5 - 1, the encoder's mean, the latent norm per 2 x 2 slot,
    then 4 x 4 patches packed (patch row, patch col, channel)."""
    pps = 32  # ae_scale_factor 8 x reference_patch_size 4
    w, h = image.size
    scale = min(1.0, (4096 * 4096 / float(w * h)) ** 0.5)
    tw = max(pps, int(w * scale) // pps * pps)
    th = max(pps, int(h * scale) // pps * pps)
    if (tw, th) != image.size:
        image = image.resize((tw, th), PIL.Image.Resampling.BICUBIC)
    pixels = torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8)
    pixels = pixels.view(image.size[1], image.size[0], 3)
    x = pixels.permute(2, 0, 1)[None].to(dtype=torch.float32)
    x = x / 127.5 - 1.0
    moments = ae.encoder(x)
    z = moments[:, :32].to(torch.float32)
    shift, lscale = ln.get_latent_norm()
    shift = shift.view(2, 2, 32).permute(2, 0, 1)
    lscale = lscale.view(2, 2, 32).permute(2, 0, 1)
    _, _, lh, lw = z.shape
    tiles = (1, lh // 2, lw // 2)
    z = (z - shift.repeat(tiles)) / lscale.repeat(tiles)
    gh, gw = lh // 4, lw // 4
    z = z.view(1, 32, gh, 4, gw, 4)
    z = z.permute(0, 2, 4, 3, 5, 1).reshape(gh * gw, 512)
    return z, (gh, gw)


def reference_positions(grids, start):
    """_reference_position_ids."""
    blocks = []
    next_start = 0
    for gh, gw in grids:
        offset = next_start + 1
        hh = torch.arange(gh).view(-1, 1).expand(gh, gw).reshape(-1)
        ww = torch.arange(gw).view(1, -1).expand(gh, gw).reshape(-1)
        blocks.append(torch.stack([torch.zeros_like(hh), hh, ww], dim=1)
                      + offset)
        next_start = offset + max(gh, gw)
    p = torch.cat(blocks, dim=0)
    return p - int(p.min()) + start


def generate(mdir, mods, model, ae, refs):
    """__call__ for one prompt with `refs` (PIL images; none: text to
    image) at H x W, snapback off; the decoded image clamped."""
    m, s, sc, c, ae_mod, ln = mods
    llm = text_features(mdir, PROMPT, generation_prompt=not refs)
    enc = [encode_reference(ae, ln, r) for r in refs]
    n_txt = llm.shape[0]
    n_ref = sum(z.shape[0] for z, _ in enc)
    cond = n_txt + n_ref
    gh, gw = H // 16, W // 16
    n_img = gh * gw
    L = cond + n_img
    hh = torch.arange(gh).view(-1, 1).expand(gh, gw).reshape(-1)
    ww = torch.arange(gw).view(1, -1).expand(gh, gw).reshape(-1)
    pos = torch.zeros(1, L, 3, dtype=torch.long)
    tp = torch.arange(n_txt)
    pos[0, :n_txt] = torch.stack([tp, tp, tp], dim=1)
    pos[0, cond:] = torch.stack([torch.zeros_like(hh), hh, ww], dim=1) \
        + c.IMAGE_POSITION_OFFSET
    ind = torch.full((1, L), c.OUTPUT_IMAGE_INDICATOR, dtype=torch.long)
    ind[0, :n_txt] = c.LLM_TOKEN_INDICATOR
    seg = torch.ones(1, L, dtype=torch.long)
    llm_features = torch.zeros(1, L, llm.shape[1])
    llm_features[0, :n_txt] = llm
    ref_latents = torch.zeros(1, L, model.config.ref_in_channels)
    if enc:
        pos[0, n_txt:cond] = reference_positions([g for _, g in enc], n_txt)
        ind[0, n_txt:cond] = c.INPUT_IMAGE_LATENT_INDICATOR
        ref_latents[0, n_txt:cond] = torch.cat([z for z, _ in enc], dim=0)

    p = sc.PRESETS_4_6["V4_6_TURBO_12"]
    schedule = s.get_schedule_for_resolution(
        (H, W), known_mean=p.mu, std=p.std, alpha=p.alpha)
    step_intervals = s.make_step_intervals(STEPS)
    z = torch.from_numpy(lcg(SEED, n_img * 128) * np.float32(SCALE)) \
        .view(1, n_img, 128)
    pad = torch.zeros(1, cond, 128)
    for i in range(STEPS - 1, -1, -1):
        t_val = float(schedule(step_intervals[i + 1].unsqueeze(0)).item())
        s_val = float(schedule(step_intervals[i].unsqueeze(0)).item())
        out = model(llm_features=llm_features,
                    x=torch.cat([pad, z], dim=1), ref_latents=ref_latents,
                    t=torch.full((1,), t_val), position_ids=pos,
                    segment_ids=seg, indicator=ind)
        z = z + out[:, cond:] * (s_val - t_val)

    # _decode up to the clamp.
    shift, scale = ln.get_latent_norm()
    z = z * scale + shift
    z = z.view(1, gh, gw, 2, 2, 32).permute(0, 5, 1, 3, 2, 4) \
        .contiguous().view(1, 32, gh * 2, gw * 2)
    return ae.decoder(z).float().clamp(-1.0, 1.0)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--edit", action="store_true")
    a = ap.parse_args()
    mdir = pathlib.Path(a.model)
    mods = reference("modeling_ideogram4_6", "scheduler", "sampler_configs",
                     "constants", "autoencoder", "latent_norm")
    m, ae_mod = mods[0], mods[4]
    with torch.no_grad():
        model = dit(mdir, m)
        ae = ae_mod.AutoEncoder(ae_mod.AutoEncoderParams())
        ae.load_state_dict(ae_mod.convert_diffusers_state_dict(
            load_file(str(mdir / "vae" /
                          "diffusion_pytorch_model.safetensors"))))
        ae = ae.float().eval()
        if a.edit:
            refs = [pattern(*REF_SIZES[0]), pattern(*REF_SIZES[1])]
            imgs = [generate(mdir, mods, model, ae, refs[:n])
                    for n in (1, 2)]
            out = OUT.with_name("ideogram46_edit.f32")
        else:
            imgs = [generate(mdir, mods, model, ae, [])]
            out = OUT

    blob = np.concatenate([np.array([H, W], np.float32)] +
                          [i.numpy().reshape(-1) for i in imgs]) \
        .astype("<f4").tobytes()
    out.write_bytes(blob)
    print(out.name, hashlib.sha256(blob).hexdigest(),
          ["rms %.4f" % float(i.pow(2).mean().sqrt()) for i in imgs])


if __name__ == "__main__":
    main()
