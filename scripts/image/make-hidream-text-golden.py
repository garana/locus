#!/usr/bin/env python3
"""Makes tests/golden/hidream_o1_text_2block.f32 (i#1481): the logits of
HiDream-O1-Image's Qwen3-VL language model cut to its first 2 layers
(transformers' Qwen3VLTextModel and its lm_head, float32 on the CPU, the
checkpoint's F32 weights rounded to BF16, as the BF16 GGUF holds them, so
the test checks locus's arithmetic like for like), for the text-only
prompt TOKENS, whose three M-RoPE positions are equal. The test loads
the matching GGUF (convert-hidream-o1.py --blocks 2, BF16) and compares.

The file holds the last token's logits at the vocabulary ids 0, 37,
74, ... (every STRIDE-th; 4107 values), then that token's argmax over
the whole vocabulary as one float.

    run-offline.sh hidream scripts/image/make-hidream-text-golden.py \
        --model DIR

Made with the hidream lock at torch 2.10.0 and transformers 4.57.1, on
HiDream-ai/HiDream-O1-Image at 0b0901d9; its torch 2.14.1 gives the
same file. The output's sha256 on an M4 Max (CPU):

  hidream_o1_text_2block.f32
    f0f9de28fba35230a75107c7e1d24be1999857c46974cb9ed63a4e7337a03cee
"""

import argparse
import hashlib
import json
import pathlib

import numpy as np
import torch
from safetensors import safe_open
from transformers import Qwen3VLTextConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import (
    Qwen3VLTextModel)

TOKENS = [9707, 11, 1879, 0, 576, 11729, 304, 279, 11794, 13]
LAYERS = 2
STRIDE = 37
GOLDEN = (pathlib.Path(__file__).resolve().parent.parent.parent /
          "tests" / "golden")
LM = "model.language_model."


def as_gguf(t):
    """@returns t as the BF16 GGUF holds it, in float32: a 2-D weight
    rounded to BF16 (nearest even), a vector (norm) as is."""
    if t.dim() == 2:
        return t.to(torch.bfloat16).float()
    return t.float()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    a = ap.parse_args()
    mdir = pathlib.Path(a.model)
    cfg = json.loads((mdir / "config.json").read_text())["text_config"]
    cfg["num_hidden_layers"] = LAYERS
    tc = Qwen3VLTextConfig(**cfg)
    torch.manual_seed(0)
    model = Qwen3VLTextModel(tc).float().eval()
    head = torch.nn.Linear(tc.hidden_size, tc.vocab_size, bias=False)

    idx = json.loads((mdir / "model.safetensors.index.json")
                     .read_text())["weight_map"]
    sd = model.state_dict()
    for name in sorted(sd):
        src = LM + name
        with safe_open(str(mdir / idx[src]), "pt") as f:
            sd[name].copy_(as_gguf(f.get_tensor(src)))
    with safe_open(str(mdir / idx["lm_head.weight"]), "pt") as f:
        head.weight.data.copy_(as_gguf(f.get_tensor("lm_head.weight")))

    ids = torch.tensor([TOKENS])
    n = len(TOKENS)
    pos = torch.arange(n).view(1, 1, n).expand(3, 1, n)
    with torch.no_grad():
        h = model(input_ids=ids, position_ids=pos).last_hidden_state
        logits = head(h[0, -1]).double().numpy()
    blob = np.concatenate([logits[::STRIDE],
                           [float(np.argmax(logits))]]).astype("<f4")
    data = blob.tobytes()
    out = GOLDEN / "hidream_o1_text_2block.f32"
    out.write_bytes(data)
    print(out.name, hashlib.sha256(data).hexdigest(), "values", blob.size,
          "argmax", int(np.argmax(logits)), "rms %.4g" %
          float(np.sqrt((logits ** 2).mean())))


if __name__ == "__main__":
    main()
