#!/usr/bin/env python3
"""Makes the fixtures of FLUX.2 dev's text path (i#1582), as
Flux2Pipeline._get_mistral_3_small_prompt_embeds (diffusers 0.37.0)
runs it, on black-forest-labs/FLUX.2-dev at e8af80c9 (only its
tokenizer/ and text_encoder/ are read):

  flux2_dev_prompt_ids.i32  for each of PROMPTS: its length, then the
                            ids of the chat template (format_input: the
                            system message and one user message, [IMG]
                            removed) as the processor gives them, padded
                            on the left to MAX_LEN with the pad token
                            (int32);
  flux2_dev_text.f32        for PROMPTS[0]: the text encoder cut to its
                            first LAYERS layers (real weights, float32,
                            the pipeline's default SDPA attention) with
                            the pipeline's attention mask, the hidden
                            states after TAPS layers stacked per token
                            (MAX_LEN rows of 2 x 5120), every STRIDE-th
                            value of each row (float32).

The full pipeline pads to 512 and taps 10, 20 and 30 of 40 layers; the
fixture is smaller (MAX_LEN 64, LAYERS 3, TAPS 1 / 2) and runs the same
code. The test's GGUF is the text encoder cut to LAYERS layers:

    convert-flux2.py --model DIR --text-out F --text-layers 3 \\
        --text-type q8_0

The pad rows come first. Each attends to no key, so SDPA gives it a
zero attention output (its rows are a lone pad token's, near zero);
eager attention would spread it over every key instead, which is not
what the pipeline runs.

    run-offline.sh qwen2511 scripts/image/make-flux2-dev-text-golden.py \\
        --model DIR

The sha256s are printed.
"""
import argparse
import hashlib
import pathlib

import numpy as np
import torch
from diffusers.pipelines.flux2.pipeline_flux2 import (Flux2Pipeline,
                                                       format_input)
from diffusers.pipelines.flux2.system_messages import SYSTEM_MESSAGE
from transformers import (AutoConfig, AutoProcessor,
                          Mistral3ForConditionalGeneration)

# No control-token text in PROMPTS: locus encodes a user's "[INST]" as
# text (i#1128), where this processor reads it as the control token; the
# C++ test checks that case on its own.
PROMPTS = ["A red fox sitting in fresh snow, morning light",
           "  two cats, été ☃ [IMG]a #42 ½"]
# LAYERS is one more than the last tap: transformers' last hidden_states
# entry has the final norm applied, so no tap may be it (in the pipeline
# no tap is: 10, 20 and 30 of 40).
MAX_LEN, LAYERS, TAPS, STRIDE = 64, 3, (1, 2), 5
GOLDEN = pathlib.Path(__file__).resolve().parents[2] / "tests" / "golden"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    a = ap.parse_args()
    mdir = pathlib.Path(a.model)
    proc = AutoProcessor.from_pretrained(mdir / "tokenizer")

    ids_blob = []
    for p in PROMPTS:
        msgs = format_input(prompts=[p], system_message=SYSTEM_MESSAGE)
        enc = proc.apply_chat_template(
            msgs, add_generation_prompt=False, tokenize=True,
            return_dict=True, return_tensors="pt", padding="max_length",
            truncation=True, max_length=MAX_LEN)
        ids = enc["input_ids"][0].tolist()
        n = int(enc["attention_mask"].sum())
        print(repr(p), n, ids[MAX_LEN - n:])
        ids_blob += [n] + ids
    data = np.array(ids_blob, dtype="<i4").tobytes()
    out = GOLDEN / "flux2_dev_prompt_ids.i32"
    out.write_bytes(data)
    print(out.name, hashlib.sha256(data).hexdigest())

    cfg = AutoConfig.from_pretrained(mdir / "text_encoder")
    cfg.text_config.num_hidden_layers = LAYERS
    m = Mistral3ForConditionalGeneration.from_pretrained(
        mdir / "text_encoder", config=cfg, torch_dtype=torch.float32,
        attn_implementation="sdpa").eval()
    with torch.no_grad():
        emb = Flux2Pipeline._get_mistral_3_small_prompt_embeds(
            m, proc, PROMPTS[0], dtype=torch.float32,
            device=torch.device("cpu"), max_sequence_length=MAX_LEN,
            hidden_states_layers=list(TAPS))
    e = emb[0].numpy()  # MAX_LEN x (2 x 5120)
    data = np.ascontiguousarray(e[:, ::STRIDE]).astype("<f4").tobytes()
    out = GOLDEN / "flux2_dev_text.f32"
    out.write_bytes(data)
    print(out.name, hashlib.sha256(data).hexdigest(), "shape", e.shape,
          "rms %.4g" % float(np.sqrt(np.mean(e.astype(np.float64) ** 2))))


if __name__ == "__main__":
    main()
