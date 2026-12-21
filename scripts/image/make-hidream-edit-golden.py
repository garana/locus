#!/usr/bin/env python3
"""Makes the HiDream-O1 edit goldens (i#1512): the edit prompt's ids and
3-D positions, and one denoiser evaluation with condition images on the
language model cut to its first 2 layers (convert-hidream-o1.py
--blocks 2: the checkpoint's F32 weights rounded to BF16).

It follows generate_image's reference-image path (HiDream-ai/
HiDream-O1-Image, models/pipeline.py at 2c2d29ff) for the sample: the
processor's chat template with K images and the caption, then
<|boi_token|><|tms_token|>; the vision tokens of the target image and of
each reference image after it; get_rope_index_fix_point (imported from
the reference's models/utils.py, --ref) with skip_vision_start_token
[0] * K + [1] + [1] * K. The forward follows _forward_generation: the
image pads' embeddings replaced by the vision tower's (here given
values), the timestep token's by t_embedder1(t), the target and
reference patches' by x_embedder, appended; text causal, the timestep
token and every patch open; the deepstack features added after the
first layers at the image pads (transformers' Qwen3VLTextModel takes
them as visual_pos_masks / deepstack_visual_embeds); final_layer2 on
the target's rows.

The condition images only set the grids (the processor's ids); their
embeddings and deepstack features are qwen_tiny::lcg values, as are the
target and reference patches. Keep the constants in sync with
tests/test_hidream.cpp.

Writes tests/golden/hidream_o1_edit_ids.i32 (int32: the prompt's
length, its ids, the whole sequence's length, then its t, h and w
positions) and tests/golden/hidream_o1_edit_2block.f32 (the target's
GH * GW predicted patches).

    run-offline.sh hidream scripts/image/make-hidream-edit-golden.py \
        --model DIR --ref HIDREAM_SRC/models

Made with the hidream lock at torch 2.10.0 and transformers 4.57.1, on
HiDream-ai/HiDream-O1-Image at 0b0901d9; the sha256s are printed. Its
torch 2.14.1 gives the same files, byte for byte (M4 Max).
"""

import argparse
import hashlib
import importlib.util
import json
import math
import pathlib

import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoProcessor, Qwen3VLTextConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import (
    Qwen3VLTextModel)

CAPTION = "Make the sky purple"
# The condition images' (height, width) in pixels: the processor's
# grids 16 x 16 and 16 x 20, merged 8 x 8 and 8 x 10.
COND = [(256, 256), (256, 320)]
GH, GW = 2, 3                 # the target's patch grid
REFS = [(2, 2), (1, 3)]       # the reference images' patch grids
T = 0.3
SEED_EMB, SEED_DS, SEED_Z, SEED_REF = 11, 22, 33, 44
# The embeddings and deepstack features at about the real tower's RMS
# (1.9 and 0.35 in make-hidream-vision-golden.py's run).
SCALE_EMB, SCALE_DS, SCALE_Z, SCALE_REF = 4.0, 2.5, 32.0, 4.0
DEEPSTACK = 3
LAYERS, BOI, TMS = 2, 151669, 151673
GOLDEN = (pathlib.Path(__file__).resolve().parent.parent.parent /
          "tests" / "golden")
LM = "model.language_model."


def as_gguf(t):
    """t as the BF16 GGUF holds it: a 2-D weight rounded to BF16."""
    if t.dim() == 2:
        return t.to(torch.bfloat16).float()
    return t.float()


def lcg(state, n):
    """qwen_tiny::lcg: n values in [-0.25, 0.25), and the new state."""
    out = np.empty(n, np.float32)
    for i in range(n):
        state = (state * 1664525 + 1013904223) & 0xFFFFFFFF
        out[i] = np.float32((state >> 8) / 16777216.0 - 0.5) * \
            np.float32(0.5)
    return out, state


def values(seed, scale, shape):
    v, _ = lcg(seed, int(np.prod(shape)))
    return torch.from_numpy(v * np.float32(scale)).view(*shape)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--ref", required=True,
                    help="the reference's models/ (utils.py) at 2c2d29ff")
    a = ap.parse_args()
    mdir = pathlib.Path(a.model)
    spec = importlib.util.spec_from_file_location(
        "hidream_utils", pathlib.Path(a.ref) / "utils.py")
    utils = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(utils)
    full = json.loads((mdir / "config.json").read_text())
    image_id = full["image_token_id"]
    video_id = full["video_token_id"]
    vstart_id = full["vision_start_token_id"]
    merge = full["vision_config"]["spatial_merge_size"]

    # The sample, as generate_image builds it for K references.
    proc = AutoProcessor.from_pretrained(str(mdir))
    k = len(COND)
    content = [{"type": "image"} for _ in range(k)]
    content.append({"type": "text", "text": CAPTION})
    text = proc.apply_chat_template([{"role": "user", "content": content}],
                                    tokenize=False,
                                    add_generation_prompt=True)
    imgs = [np.zeros((h, w, 3), np.uint8) for h, w in COND]
    b = proc(text=[text], images=imgs, return_tensors="pt")
    tail = proc.tokenizer.encode("<|boi_token|><|tms_token|>",
                                 return_tensors="pt",
                                 add_special_tokens=False)
    ids = torch.cat([b.input_ids, tail], dim=-1)
    assert ids[0, -2:].tolist() == [BOI, TMS], ids[0, -2:]
    g_cond = b.image_grid_thw.clone()
    g_cond[:, 1:] //= merge
    g_tgt = torch.tensor([[1, GH, GW]])
    g_ref = torch.tensor([[1, h, w] for h, w in REFS])
    n_tgt = GH * GW
    n_refs = [h * w for h, w in REFS]
    vt = []
    for n in [n_tgt] + n_refs:
        v = torch.full((1, n), image_id, dtype=ids.dtype)
        v[0, 0] = vstart_id
        vt.append(v)
    ids_pad = torch.cat([ids] + vt, dim=-1)
    pos, _ = utils.get_rope_index_fix_point(
        1, image_id, video_id, vstart_id, input_ids=ids_pad,
        image_grid_thw=torch.cat([g_cond, g_tgt, g_ref]),
        video_grid_thw=None, attention_mask=None,
        skip_vision_start_token=[0] * k + [1] + [1] * k)
    n_txt, n_all = ids.shape[1], pos.shape[-1]
    assert n_all == n_txt + n_tgt + sum(n_refs)

    blob = np.concatenate([
        [n_txt], ids[0].numpy(), [n_all],
        pos[:, 0, :].reshape(-1).numpy()]).astype("<i4").tobytes()
    out = GOLDEN / "hidream_o1_edit_ids.i32"
    out.write_bytes(blob)
    print(out.name, hashlib.sha256(blob).hexdigest(), "prompt", n_txt,
          "sequence", n_all)

    # The model, cut to LAYERS.
    cfg = full["text_config"]
    cfg["num_hidden_layers"] = LAYERS
    tc = Qwen3VLTextConfig(**cfg)
    tc._attn_implementation = "eager"
    torch.manual_seed(0)
    model = Qwen3VLTextModel(tc).float().eval()
    idx = json.loads((mdir / "model.safetensors.index.json")
                     .read_text())["weight_map"]

    def get(name):
        with safe_open(str(mdir / idx[name]), "pt") as f:
            return as_gguf(f.get_tensor(name))

    sd = model.state_dict()
    for name in sorted(sd):
        sd[name].copy_(get(LM + name))
    x1 = get("model.x_embedder.proj1.weight")
    x2w, x2b = (get("model.x_embedder.proj2.weight"),
                get("model.x_embedder.proj2.bias"))
    t1w, t1b = (get("model.t_embedder1.mlp.0.weight"),
                get("model.t_embedder1.mlp.0.bias"))
    t2w, t2b = (get("model.t_embedder1.mlp.2.weight"),
                get("model.t_embedder1.mlp.2.bias"))
    fw, fb = (get("model.final_layer2.linear.weight"),
              get("model.final_layer2.linear.bias"))
    e, pd = x2w.shape[0], x1.shape[1]

    pads = ids[0] == image_id
    n_vis = int(pads.sum())
    img_emb = values(SEED_EMB, SCALE_EMB, (n_vis, e))
    ds = values(SEED_DS, SCALE_DS, (DEEPSTACK, n_vis, e))
    z = values(SEED_Z, SCALE_Z, (1, n_tgt, pd))
    refp = values(SEED_REF, SCALE_REF, (1, sum(n_refs), pd))

    with torch.no_grad():
        half = t1w.shape[1] // 2
        freqs = torch.exp(-math.log(10000) *
                          torch.arange(half, dtype=torch.float32) / half)
        args = torch.tensor([T * 1000], dtype=torch.float32)[:, None] * \
            freqs[None]
        s = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        t_emb = torch.nn.functional.silu(s @ t1w.T + t1b) @ t2w.T + t2b

        emb = model.embed_tokens(ids)
        emb[0, pads] = img_emb
        emb = torch.where((ids == TMS)[..., None], t_emb[:, None], emb)
        vin = torch.cat([z, refp], dim=1)
        emb = torch.cat([emb, (vin @ x1.T) @ x2w.T + x2b], dim=1)

        gen = torch.zeros(n_all, dtype=torch.bool)
        gen[n_txt - 1:] = True  # the timestep token and every patch
        mask = torch.triu(torch.full((n_all, n_all),
                                     torch.finfo(torch.float32).min),
                          diagonal=1)
        mask[gen, :] = 0
        vis = torch.zeros(1, n_all, dtype=torch.bool)
        vis[0, :n_txt] = pads
        h = model(inputs_embeds=emb, position_ids=pos,
                  attention_mask=mask[None, None], visual_pos_masks=vis,
                  deepstack_visual_embeds=list(ds)).last_hidden_state
        x0 = h[0, n_txt:n_txt + n_tgt] @ fw.T + fb

    data = x0.contiguous().numpy().astype("<f4").tobytes()
    out = GOLDEN / "hidream_o1_edit_2block.f32"
    out.write_bytes(data)
    print(out.name, hashlib.sha256(data).hexdigest(), "values",
          len(data) // 4, "rms %.4g" % float(x0.pow(2).mean().sqrt()))
    print("image pads", n_vis, "text", proc.tokenizer.decode(ids[0])[:400])


if __name__ == "__main__":
    main()
