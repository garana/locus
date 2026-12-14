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

    run-offline.sh qwen21 scripts/image/make-ideogram46-pipeline-golden.py \\
        --model DIR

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


def text_features(mdir, prompt):
    """_tokenize (with the assistant turn: no reference image), then
    _get_qwen3_vl_embeddings and _encode_text for one unpadded sample."""
    cfg = AutoConfig.from_pretrained(str(mdir / "text_encoder"))
    cfg.text_config.num_hidden_layers = TEXT_LAYERS
    model = AutoModel.from_pretrained(str(mdir / "text_encoder"), config=cfg,
                                      torch_dtype=torch.float32).eval()
    tok = AutoTokenizer.from_pretrained(str(mdir / "tokenizer"))
    text = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    a = ap.parse_args()
    mdir = pathlib.Path(a.model)
    m, s, sc, c, ae_mod, ln = reference(
        "modeling_ideogram4_6", "scheduler", "sampler_configs", "constants",
        "autoencoder", "latent_norm")

    with torch.no_grad():
        llm = text_features(mdir, PROMPT)
        model = dit(mdir, m)
        ae = ae_mod.AutoEncoder(ae_mod.AutoEncoderParams())
        ae.load_state_dict(ae_mod.convert_diffusers_state_dict(
            load_file(str(mdir / "vae" /
                          "diffusion_pytorch_model.safetensors"))))
        ae = ae.float().eval()

        # _build_inputs for one sample without references.
        n_txt = llm.shape[0]
        gh, gw = H // 16, W // 16
        n_img = gh * gw
        L = n_txt + n_img
        hh = torch.arange(gh).view(-1, 1).expand(gh, gw).reshape(-1)
        ww = torch.arange(gw).view(1, -1).expand(gh, gw).reshape(-1)
        pos = torch.zeros(1, L, 3, dtype=torch.long)
        tp = torch.arange(n_txt)
        pos[0, :n_txt] = torch.stack([tp, tp, tp], dim=1)
        pos[0, n_txt:] = torch.stack([torch.zeros_like(hh), hh, ww], dim=1) \
            + c.IMAGE_POSITION_OFFSET
        ind = torch.full((1, L), c.OUTPUT_IMAGE_INDICATOR, dtype=torch.long)
        ind[0, :n_txt] = c.LLM_TOKEN_INDICATOR
        seg = torch.ones(1, L, dtype=torch.long)
        llm_features = torch.zeros(1, L, llm.shape[1])
        llm_features[0, :n_txt] = llm
        ref_latents = torch.zeros(1, L, model.config.ref_in_channels)

        # __call__'s schedule and loop.
        p = sc.PRESETS_4_6["V4_6_TURBO_12"]
        schedule = s.get_schedule_for_resolution(
            (H, W), known_mean=p.mu, std=p.std, alpha=p.alpha)
        step_intervals = s.make_step_intervals(STEPS)
        z = torch.from_numpy(lcg(SEED, n_img * 128) * np.float32(SCALE)) \
            .view(1, n_img, 128)
        pad = torch.zeros(1, n_txt, 128)
        for i in range(STEPS - 1, -1, -1):
            t_val = float(schedule(step_intervals[i + 1].unsqueeze(0)).item())
            s_val = float(schedule(step_intervals[i].unsqueeze(0)).item())
            out = model(llm_features=llm_features,
                        x=torch.cat([pad, z], dim=1), ref_latents=ref_latents,
                        t=torch.full((1,), t_val), position_ids=pos,
                        segment_ids=seg, indicator=ind)
            z = z + out[:, n_txt:] * (s_val - t_val)

        # _decode up to the clamp.
        shift, scale = ln.get_latent_norm()
        z = z * scale + shift
        z = z.view(1, gh, gw, 2, 2, 32).permute(0, 5, 1, 3, 2, 4) \
            .contiguous().view(1, 32, gh * 2, gw * 2)
        img = ae.decoder(z).float().clamp(-1.0, 1.0)[0]

    blob = np.concatenate([np.array([H, W], np.float32),
                           img.numpy().reshape(-1)]).astype("<f4").tobytes()
    OUT.write_bytes(blob)
    print(OUT.name, hashlib.sha256(blob).hexdigest(), "n_txt", n_txt,
          "rms %.4f" % float(img.pow(2).mean().sqrt()))


if __name__ == "__main__":
    main()
