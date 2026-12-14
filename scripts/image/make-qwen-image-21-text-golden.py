#!/usr/bin/env python3
"""Makes the Qwen-Image 2.1 text goldens (i#1523): the prompt's ids and
the text encoder's states, as QwenImage21Pipeline._get_qwen_prompt_embeds
(diffusers 0.43.0) makes them, on the text encoder cut to its first
LAYERS layers (convert-qwen-image-21.py --text-out --text-layers 2; the
checkpoint's BF16, as the GGUF holds it).

The prompt template is the pipeline's raw string (system message, user
PROMPT, assistant header), tokenized by the pipeline's processor; the
states are the last decoder layer's output before the final norm (the
pipeline's forward hook on the norm), float32, with the system
message's tokens (_drop_idx, from the processor's chat template) cut
off the front.

Writes tests/golden/qwen_image_21_text_ids.i32 (int32: drop_idx, the
number of ids, the ids) and tests/golden/qwen_image_21_text_2l.f32 (the
kept rows of 4096).

    run-offline.sh qwen21 scripts/image/make-qwen-image-21-text-golden.py \\
        --model DIR

Tested with the qwen21 lock (torch 2.15.0, transformers 5.24.1) on
Qwen/Qwen-Image-2.1 at d26bb612; the sha256s are printed.
"""

import argparse
import hashlib
import json
import pathlib

import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoProcessor, Qwen3VLTextConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import (
    Qwen3VLTextModel)

LAYERS = 2
PROMPT = "A red fox in fresh snow, morning light"
SYS = "Comprehend and analyze the provided prompt."
GOLDEN = (pathlib.Path(__file__).resolve().parent.parent.parent /
          "tests" / "golden")
LM = "model.language_model."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    a = ap.parse_args()
    mdir = pathlib.Path(a.model)
    proc = AutoProcessor.from_pretrained(str(mdir / "processor"))
    text = ("<|im_start|>system\n%s<|im_end|>\n<|im_start|>user\n%s"
            "<|im_end|>\n<|im_start|>assistant\n" % (SYS, PROMPT))
    ids = proc(text=[text], return_tensors="pt").input_ids
    sys_msg = [{"role": "system", "content": [{"type": "text", "text": SYS}]}]
    drop = len(proc.apply_chat_template(sys_msg, tokenize=True,
                                        return_dict=False)[0])

    tdir = mdir / "text_encoder"
    cfg = json.loads((tdir / "config.json").read_text())["text_config"]
    cfg["num_hidden_layers"] = LAYERS
    tc = Qwen3VLTextConfig(**cfg)
    tc._attn_implementation = "eager"
    torch.manual_seed(0)
    model = Qwen3VLTextModel(tc).float().eval()
    idx = json.loads((tdir / "model.safetensors.index.json")
                     .read_text())["weight_map"]
    sd = model.state_dict()
    for name in sorted(sd):
        with safe_open(str(tdir / idx[LM + name]), "pt") as f:
            sd[name].copy_(f.get_tensor(LM + name).float())
    handle = model.norm.register_forward_hook(lambda m, args, out: args[0])
    with torch.no_grad():
        h = model(input_ids=ids).last_hidden_state[0]
    handle.remove()
    kept = h[drop:]

    blob = np.concatenate([[drop, ids.shape[1]],
                           ids[0].numpy()]).astype("<i4").tobytes()
    (GOLDEN / "qwen_image_21_text_ids.i32").write_bytes(blob)
    print("ids", ids.shape[1], "drop", drop, "sha256",
          hashlib.sha256(blob).hexdigest())
    data = kept.contiguous().numpy().astype("<f4").tobytes()
    (GOLDEN / "qwen_image_21_text_2l.f32").write_bytes(data)
    print("states", tuple(kept.shape), "sha256",
          hashlib.sha256(data).hexdigest(),
          "rms %.4f" % float(kept.pow(2).mean().sqrt()))


if __name__ == "__main__":
    main()
