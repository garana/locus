#!/usr/bin/env python3
"""Prints HiDream-O1-Image's prompt ids for PROMPTS (i#1489), as the
reference's build_t2i_text_sample makes them (models/pipeline.py at
2c2d29ff): the processor's chat template on one user message with the
generation prompt, then <|boi_token|> and one <|tms_token|>, encoded
without special tokens added. tests/test_hidream.cpp holds the output.

    run-offline.sh hidream scripts/image/hidream-prompt-ids.py --model DIR
"""

import argparse

from transformers import AutoProcessor

PROMPTS = ["A red fox in the snow", " ",
           "  Two cats, été ☃ #42\n\nmore"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    a = ap.parse_args()
    proc = AutoProcessor.from_pretrained(a.model, local_files_only=True)
    tok = proc.tokenizer
    for p in PROMPTS:
        text = proc.apply_chat_template(
            [{"role": "user", "content": p}], tokenize=False,
            add_generation_prompt=True) + "<|boi_token|>" + "<|tms_token|>"
        ids = tok.encode(text, add_special_tokens=False)
        print(repr(p), repr(text))
        print(ids)


if __name__ == "__main__":
    main()
