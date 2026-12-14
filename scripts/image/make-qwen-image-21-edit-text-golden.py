#!/usr/bin/env python3
"""Makes the Qwen-Image 2.1 edit text goldens (i#1528): the prompt's ids
and the text encoder's states with one condition image, as
QwenImage21Pipeline._get_qwen_prompt_embeds (diffusers 0.43.0) makes
them for image-conditioned generation, on the text encoder cut to its
first LAYERS layers and its vision tower to its first VISION blocks
(convert-qwen-image-21.py --text-out --text-layers 2 --vision-blocks 9:
the checkpoint's BF16, in float32 here).

The image is SIDE x SIDE RGB, pixel (y, x, c) =
(y * 7 + x * 13 + c * 61) % 256 (opaque, so the pipeline's composite
over white leaves it as it is), already at a size the processor keeps
(SIDE^2 pixels is its minimum). The template is the pipeline's
ti2i string; the states are the last layer's output before the final
norm (the norm hooked away), without the system message's tokens.

Writes tests/golden/qwen_image_21_edit_text_ids.i32 (int32: drop, the
number of ids, the ids) and tests/golden/qwen_image_21_edit_text_2l.f32
(the kept rows of 4096).

    run-offline.sh qwen21 \\
        scripts/image/make-qwen-image-21-edit-text-golden.py --model DIR

Tested with the qwen21 lock (torch 2.15.0, transformers 5.24.1) on
Qwen/Qwen-Image-2.1 at d26bb612; the sha256s are printed.
"""

import argparse
import hashlib
import pathlib

import numpy as np
import torch
from PIL import Image
from transformers import (AutoConfig, AutoProcessor,
                          Qwen3VLForConditionalGeneration)

LAYERS, VISION, SIDE = 2, 9, 256
PROMPT = "Make the sky purple"
SYS = "Comprehend and analyze the provided prompt."
GOLDEN = (pathlib.Path(__file__).resolve().parent.parent.parent /
          "tests" / "golden")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    a = ap.parse_args()
    mdir = pathlib.Path(a.model)
    proc = AutoProcessor.from_pretrained(str(mdir / "processor"))
    text = ("<|im_start|>system\n%s<|im_end|>\n<|im_start|>user\n"
            "<image1><|vision_start|><|image_pad|><|vision_end|>%s"
            "<|im_end|>\n<|im_start|>assistant\n" % (SYS, PROMPT))
    y, x, c = np.meshgrid(np.arange(SIDE), np.arange(SIDE), np.arange(3),
                          indexing="ij")
    img = Image.fromarray(((y * 7 + x * 13 + c * 61) % 256)
                          .astype(np.uint8), "RGB")
    b = proc(text=[text], images=[img], return_tensors="pt")
    ids = b.input_ids
    assert b.image_grid_thw.tolist() == [[1, SIDE // 16, SIDE // 16]], \
        b.image_grid_thw
    sys_msg = [{"role": "system", "content": [{"type": "text", "text": SYS}]}]
    drop = len(proc.apply_chat_template(sys_msg, tokenize=True,
                                        return_dict=False)[0])

    cfg = AutoConfig.from_pretrained(str(mdir / "text_encoder"))
    cfg.text_config.num_hidden_layers = LAYERS
    cfg.vision_config.depth = VISION
    cfg.vision_config.deepstack_visual_indexes = [
        i for i in cfg.vision_config.deepstack_visual_indexes if i < VISION]
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        str(mdir / "text_encoder"), config=cfg,
        torch_dtype=torch.float32).eval()
    model.config._attn_implementation = "eager"
    norm = model.model.language_model.norm
    handle = norm.register_forward_hook(lambda m, args, out: args[0])
    with torch.no_grad():
        extra = {}
        if "mm_token_type_ids" in b:  # as the pipeline passes it
            extra["mm_token_type_ids"] = b.mm_token_type_ids
        out = model(input_ids=ids, attention_mask=b.attention_mask,
                    pixel_values=b.pixel_values,
                    image_grid_thw=b.image_grid_thw,
                    output_hidden_states=True, **extra)
    handle.remove()
    kept = out.hidden_states[-1][0, drop:]

    blob = np.concatenate([[drop, ids.shape[1]],
                           ids[0].numpy()]).astype("<i4").tobytes()
    (GOLDEN / "qwen_image_21_edit_text_ids.i32").write_bytes(blob)
    print("ids", ids.shape[1], "drop", drop, "sha256",
          hashlib.sha256(blob).hexdigest())
    data = kept.contiguous().numpy().astype("<f4").tobytes()
    (GOLDEN / "qwen_image_21_edit_text_2l.f32").write_bytes(data)
    print("states", tuple(kept.shape), "sha256",
          hashlib.sha256(data).hexdigest(),
          "rms %.4f" % float(kept.pow(2).mean().sqrt()))


if __name__ == "__main__":
    main()
