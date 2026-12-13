#!/usr/bin/env python3
"""Makes tests/golden/qwen3vl_imrope.f32 (i#1476): Qwen3-VL's interleaved
M-RoPE, as transformers applies it (Qwen3VLTextRotaryEmbedding and
apply_rotary_pos_emb, 4.57.1), on HiDream-O1-Image's layout: head_dim
128, theta 5e6, sections 24 / 20 / 20. No model needed.

Input: HEADS heads of 128 LCG values (qwen_tiny::lcg from seed 777) for
each position in POSITIONS: two text tokens (t = h = w) and the patches
of a 2 x 3 image at (4096, 4096 + r, 4096 + c), as HiDream places them.
The file holds the rotated values, position by position.

    run-offline.sh hidream scripts/image/make-qwen3vl-mrope-golden.py

The output's sha256 on an M4 Max (CPU) is printed.
"""

import hashlib
import pathlib

import numpy as np
import torch
from transformers import Qwen3VLTextConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import (
    Qwen3VLTextRotaryEmbedding, apply_rotary_pos_emb)

HD, HEADS, THETA, SECTIONS = 128, 2, 5e6, [24, 20, 20]
POSITIONS = [(0, 0, 0), (7, 7, 7)] + [
    (4096, 4096 + r, 4096 + c) for r in range(2) for c in range(3)]
GOLDEN = (pathlib.Path(__file__).resolve().parent.parent.parent /
          "tests" / "golden")


def lcg(state, n):
    """qwen_tiny::lcg: n values in [-0.25, 0.25), and the new state."""
    out = np.empty(n, np.float32)
    for i in range(n):
        state = (state * 1664525 + 1013904223) & 0xFFFFFFFF
        out[i] = np.float32((state >> 8) / 16777216.0 - 0.5) * \
            np.float32(0.5)
    return out, state


def main():
    cfg = Qwen3VLTextConfig(head_dim=HD, hidden_size=HD * HEADS,
                            num_attention_heads=HEADS,
                            num_key_value_heads=HEADS, rope_theta=THETA,
                            rope_scaling={"rope_type": "default",
                                          "mrope_section": SECTIONS,
                                          "mrope_interleaved": True})
    rot = Qwen3VLTextRotaryEmbedding(cfg)
    n = len(POSITIONS)
    x, _ = lcg(777, n * HEADS * HD)
    q = torch.from_numpy(x).view(1, n, HEADS, HD).transpose(1, 2)
    pos = torch.tensor(POSITIONS, dtype=torch.long).T.view(3, 1, n)
    cos, sin = rot(q, pos)
    out, _ = apply_rotary_pos_emb(q, q.clone(), cos, sin)
    data = out.transpose(1, 2).contiguous().numpy().astype("<f4").tobytes()
    path = GOLDEN / "qwen3vl_imrope.f32"
    path.write_bytes(data)
    print(path.name, hashlib.sha256(data).hexdigest(), "values",
          len(data) // 4)


if __name__ == "__main__":
    main()
