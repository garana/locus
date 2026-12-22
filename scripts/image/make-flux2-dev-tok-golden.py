#!/usr/bin/env python3
"""Writes tests/golden/flux2_dev_tokenizer.jsonl: the ids (no special
tokens) that FLUX.2 dev's Mistral tokenizer gives a corpus that covers
Llama 3's split, so tests/test_bpe_tokenizer.cpp can check locus token
for token (i#1581).

Needs the FLUX.2 dev pipeline directory (black-forest-labs/FLUX.2-dev
revision e8af80c9dd820ab07ee4171d024f03e5c4b3024b; only its tokenizer/
is read), in the qwen2511 lock (transformers 4.57.1). The test also
needs the vocab-only GGUF of the same directory:

    run-offline.sh qwen2511 scripts/image/make-flux2-dev-tok-golden.py \\
        --model DIR
    run-offline.sh qwen2511 scripts/image/convert-flux2.py --model DIR \\
        --vocab-out tests/models/flux2-dev-vocab.gguf
"""
import argparse
import json
import pathlib

from transformers import AutoTokenizer

GOLDEN = pathlib.Path(__file__).resolve().parents[2] / "tests" / "golden"

CORPUS = [
    "A red fox jumping over a frozen river at dawn, cinematic lighting",
    "The capital of France is",
    "12345 and 3.14 and 2026-10-25 and 1234567890",
    "a\n\nb\r\nc\n",
    "a \n b  \n\n  c\r\n\r\nd",
    "tabs\there\tand  two  spaces",
    "trailing spaces   ",
    "   leading spaces",
    "I'm sure it's fine, they'll see; we'd go. DON'T SHOUT, It'S ok",
    "你好，世界！这是一个测试。",
    "안녕하세요 세계",
    "こんにちは世界、カタカナ",
    "مرحبا بالعالم",
    "Привет, мир! Ёлка",
    "Γειά σου Κόσμε",
    "café naïve façade Straße",
    "I ❤ \U0001F34E and \U0001F600!",
    "ＡＢＣ１２３ｘｙｚ",
    "Hello, world! (test) [x] {y} <z> \"q\" 'r'",
    "def f(x):\n    return x**2  # square\n",
    "https://example.com/a?b=1&c=two#frag",
    "½ ² ① ٣ ४",
    "Bengali ৩৪ Thai ๕๖ Tamil ௧௨",
    "a　b　　c",
    "mixed中文English123混合",
    "‘quoted’ “double” — dash … ellipsis",
    "x" * 40,
    "antidisestablishmentarianism photorealistic",
    # The control tokens the pipeline's chat template writes.
    "[SYSTEM_PROMPT]Describe images.[/SYSTEM_PROMPT][INST]a cat[/INST]",
    "",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True,
                    help="the FLUX.2 dev pipeline directory")
    args = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(
        pathlib.Path(args.model) / "tokenizer")
    path = GOLDEN / "flux2_dev_tokenizer.jsonl"
    with open(path, "w", encoding="utf-8") as f:
        for s in CORPUS:
            ids = tok.encode(s, add_special_tokens=False)
            f.write(json.dumps({"text": s, "ids": ids}, ensure_ascii=False) +
                    "\n")
    print(f"wrote {path}: {len(CORPUS)} cases")


if __name__ == "__main__":
    main()
