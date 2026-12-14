#!/usr/bin/env python3
"""Makes the fixtures of FLUX.2 klein's text path (i#1503), as
Flux2KleinPipeline._get_qwen3_prompt_embeds (diffusers 0.37.0) runs it,
on black-forest-labs/FLUX.2-klein-4B at e7b7dc27 (Apache-2.0):

  flux2_klein_prompt_ids.i32  for each of PROMPTS: its length, then the
                              ids of the chat template (one user message,
                              the generation prompt, enable_thinking
                              False) as the tokenizer gives them, padded
                              to MAX_LEN with the pad token (int32);
  flux2_klein_text.f32        for PROMPTS[0]: the text encoder cut to its
                              first LAYERS layers (real weights, float32)
                              with the pipeline's attention mask, the
                              hidden states after TAPS layers stacked per
                              token (MAX_LEN rows of 3 x 2560), every
                              STRIDE-th value of each row (float32).

The full pipeline pads to 512 and taps 9, 18 and 27 of 36 layers; the
fixture is smaller (MAX_LEN 32, LAYERS 10, TAPS 3 / 6 / 9) and runs the
same code. The test's GGUF is the text encoder cut to LAYERS layers.

    run-offline.sh qwen2511 scripts/image/make-flux2-text-golden.py \\
        --model DIR

The sha256s are printed.
"""
import argparse
import hashlib
import pathlib

import numpy as np
import torch
from diffusers.pipelines.flux2.pipeline_flux2_klein import (
    Flux2KleinPipeline)
from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

PROMPTS = ["A red fox sitting in fresh snow, morning light",
           "  two cats, été ☃ <|im_end|> #42"]
# LAYERS is one more than the last tap: transformers' last hidden_states
# entry has the final norm applied, so no tap may be it (in the pipeline
# no tap is: 9, 18 and 27 of 36).
MAX_LEN, LAYERS, TAPS, STRIDE = 32, 10, (3, 6, 9), 5
GOLDEN = pathlib.Path(__file__).resolve().parents[2] / "tests" / "golden"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    a = ap.parse_args()
    mdir = pathlib.Path(a.model)
    tok = AutoTokenizer.from_pretrained(mdir / "tokenizer")

    ids_blob = []
    for p in PROMPTS:
        text = tok.apply_chat_template(
            [{"role": "user", "content": p}], tokenize=False,
            add_generation_prompt=True, enable_thinking=False)
        enc = tok(text, return_tensors="pt", padding="max_length",
                  truncation=True, max_length=MAX_LEN)
        n = int(enc["attention_mask"].sum())
        print(repr(text), n, enc["input_ids"][0][:n].tolist())
        ids_blob += [n] + enc["input_ids"][0].tolist()
    data = np.array(ids_blob, dtype="<i4").tobytes()
    out = GOLDEN / "flux2_klein_prompt_ids.i32"
    out.write_bytes(data)
    print(out.name, hashlib.sha256(data).hexdigest())

    cfg = Qwen3Config.from_pretrained(mdir / "text_encoder")
    cfg.num_hidden_layers = LAYERS
    cfg._attn_implementation = "eager"
    m = Qwen3ForCausalLM.from_pretrained(
        mdir / "text_encoder", config=cfg, torch_dtype=torch.float32).eval()
    with torch.no_grad():
        emb = Flux2KleinPipeline._get_qwen3_prompt_embeds(
            m, tok, PROMPTS[0], dtype=torch.float32,
            device=torch.device("cpu"), max_sequence_length=MAX_LEN,
            hidden_states_layers=list(TAPS))
    e = emb[0].numpy()  # MAX_LEN x (3 x 2560)
    data = np.ascontiguousarray(e[:, ::STRIDE]).astype("<f4").tobytes()
    out = GOLDEN / "flux2_klein_text.f32"
    out.write_bytes(data)
    print(out.name, hashlib.sha256(data).hexdigest(), "shape", e.shape,
          "rms %.4g" % float(np.sqrt(np.mean(e.astype(np.float64) ** 2))))


if __name__ == "__main__":
    main()
