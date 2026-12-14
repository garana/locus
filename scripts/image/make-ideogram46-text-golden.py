#!/usr/bin/env python3
"""Makes tests/golden/ideogram46_text.f32 (i#1543): Ideogram 4.6 dev's
text conditioning on its Qwen3-VL-8B text encoder cut to its first
LAYERS layers, float32, taps TAPS (layer indices; the reference's
QWEN3_VL_ACTIVATION_LAYERS cut to the layers kept).

The steps are the reference pipeline's (ideogram-oss/ideogram4.6 at
8d4685d, pipeline_ideogram4_6.py), repeated here line for line because
importing that module pulls in its whole dependency set: _tokenize
(the chat turn, add_special_tokens=False), _get_qwen3_vl_embeddings
(embed_tokens, the causal mask, every M-RoPE axis at the token index,
each decoder layer's output at the taps) and _encode_text (stack,
permute and reshape: features [token][unit][tap]).

For each PROMPTS entry (prompt, add_generation_prompt) the file holds
n (float32), the n token ids (float32), then n rows of
len(TAPS) * hidden floats.

    run-offline.sh qwen21 scripts/image/make-ideogram46-text-golden.py \\
        --model DIR

Tested with the qwen21 lock (torch 2.15.0, transformers 5.24.1) on
ideogram-ai/Ideogram-4.6-dev at 3293483f; the sha256 is printed.
"""

import argparse
import hashlib
import pathlib

import numpy as np
import torch
from transformers import AutoConfig, AutoModel, AutoTokenizer
from transformers.masking_utils import create_causal_mask

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE.parent.parent / "tests" / "golden" / "ideogram46_text.f32"
LAYERS, TAPS = 4, (0, 3)
PROMPTS = (("A red fox reading a map, poster with the word ATLAS", True),
           ("Make the fox blue", False))


def tokenize(tok, prompt, add_generation_prompt):
    """_tokenize."""
    text = f"<|im_start|>user\n{prompt}<|im_end|>\n"
    if add_generation_prompt:
        text += "<|im_start|>assistant\n"
    return tok(text, return_tensors="pt",
               add_special_tokens=False)["input_ids"][0]


def taps(language_model, token_ids):
    """_get_qwen3_vl_embeddings for one unpadded sample."""
    pos_2d = torch.arange(token_ids.shape[1]).unsqueeze(0)
    attention_mask = torch.ones_like(token_ids)
    inputs_embeds = language_model.embed_tokens(token_ids)
    position_ids_4d = pos_2d[None, ...].expand(4, pos_2d.shape[0], -1)
    text_position_ids = position_ids_4d[0]
    mrope_position_ids = position_ids_4d[1:]
    causal_mask = create_causal_mask(
        config=language_model.config, inputs_embeds=inputs_embeds,
        attention_mask=attention_mask, past_key_values=None,
        position_ids=text_position_ids)
    position_embeddings = language_model.rotary_emb(inputs_embeds,
                                                    mrope_position_ids)
    captured = {}
    hidden_states = inputs_embeds
    for layer_idx, decoder_layer in enumerate(language_model.layers):
        hidden_states = decoder_layer(
            hidden_states, attention_mask=causal_mask,
            position_ids=text_position_ids, past_key_values=None,
            position_embeddings=position_embeddings)
        if layer_idx in TAPS:
            captured[layer_idx] = hidden_states
    selected = [captured[i] for i in TAPS]
    # _encode_text: (taps, B, L, H) -> (B, L, H, taps) -> (B, L, H * taps).
    stacked = torch.stack(selected, dim=0).permute(1, 2, 3, 0)
    return stacked.reshape(1, token_ids.shape[1], -1)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    a = ap.parse_args()
    mdir = pathlib.Path(a.model)
    cfg = AutoConfig.from_pretrained(str(mdir / "text_encoder"))
    cfg.text_config.num_hidden_layers = LAYERS
    model = AutoModel.from_pretrained(str(mdir / "text_encoder"), config=cfg,
                                      torch_dtype=torch.float32).eval()
    tok = AutoTokenizer.from_pretrained(str(mdir / "tokenizer"))
    parts = []
    with torch.no_grad():
        for prompt, gen in PROMPTS:
            ids = tokenize(tok, prompt, gen)
            feats = taps(model.language_model, ids.unsqueeze(0))
            parts += [np.array([ids.shape[0]], np.float32),
                      ids.numpy().astype(np.float32),
                      feats.numpy().reshape(-1).astype(np.float32)]
    blob = np.concatenate(parts).astype("<f4").tobytes()
    OUT.write_bytes(blob)
    print(OUT.name, hashlib.sha256(blob).hexdigest())


if __name__ == "__main__":
    main()
