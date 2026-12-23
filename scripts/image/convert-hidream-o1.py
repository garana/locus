#!/usr/bin/env python3
"""Converts HiDream-O1-Image (HiDream-ai/HiDream-O1-Image, a
Qwen3VLForConditionalGeneration with an image path; MIT) to one GGUF
that locus loads as the `qwen3vl` arch (i#1481, part of i#1469):

- the Qwen3-VL language model under llama.cpp's qwen3vl names
  (token_embd, blk.N.attn_* with attn_q_norm / attn_k_norm, ffn_*,
  output_norm, output), its M-RoPE sections and theta;
- the image path under hidream.*: x_embed1 (3072 -> 1024, a 32 x 32 x 3
  pixel patch, no bias), x_embed2 (1024 -> 4096), t_embed1 (256 ->
  4096) and t_embed2 (4096 -> 4096) around a SiLU, final (4096 -> 3072);
- metadata: hidream.patch_size, hidream.channels, hidream.freq_dim
  (the timestep sinusoid's width), hidream.timestep_scale (1000: the
  sinusoid takes 1000 t) and hidream.timestep_token (the token whose
  embedding the timestep's replaces); config.json does not carry these,
  so they are the reference's constants (HiDream-ai/HiDream-O1-Image at
  2c2d29ff: patch_size 32, in_channels 3, frequency_embedding_size 256,
  t * 1000 and tms_token_id 151673 in models/qwen3_vl_transformers.py;
  PATCH_SIZE in models/pipeline.py);
- the BPE tokenizer from tokenizer.json (tokenizer.ggml.model "gpt2",
  pre "qwen2").

- the Qwen3-VL vision tower, for edits (i#1511): model.visual.* as
  v.* (the checkpoint's names after "model.visual."), its sizes as
  qwen3vl.vision.* keys; the patch conv ([width][3][2][16][16]) as one
  F32 width x 1536 matrix over [channel][frame][y][x], the learned
  positions (pos_embed, 48 x 48) F32.

Only one tensor is in memory at a time (the shards are memory-mapped and
the GGUF is written tensor by tensor).

    run-offline.sh hidream scripts/image/convert-hidream-o1.py \
        --model DIR --out FILE.gguf [--type bf16|q8_0] [--blocks N] \
        [--vision-blocks N] [--vision-only]

--type: the 2-D weights' type (default bf16). The checkpoint holds F32,
so bf16 and q8_0 round the weights (f32 keeps them); norms and biases
stay F32. --blocks N keeps the first N language-model layers and
--vision-blocks N the first N vision blocks (with the deepstack mergers
of the kept blocks); --vision-only writes the vision tower alone (small
real-weight models for tests).
"""

import argparse
import json
import pathlib
import struct
import sys

import gguf
import numpy as np
from gguf import GGMLQuantizationType, TokenType, quants

Q8 = GGMLQuantizationType.Q8_0
BF16 = GGMLQuantizationType.BF16
ARCH = "qwen3vl"
LM = "model.language_model."


def read_header(path):
    """@returns (header dict without metadata, data offset)."""
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        hdr = json.loads(f.read(n))
    hdr.pop("__metadata__", None)
    return hdr, 8 + n


def load_dir(d):
    """@returns {name: array} of every model*.safetensors file in d,
    memory-mapped; BF16 as uint16 bits, F16 and F32 as floats."""
    files = sorted(pathlib.Path(d).glob("model*.safetensors"))
    if not files:
        sys.exit("no model*.safetensors in %s" % d)
    out = {}
    for path in files:
        hdr, base = read_header(path)
        mm = np.memmap(path, dtype=np.uint8, mode="r")
        for name, t in hdr.items():
            if name in out:
                sys.exit("%s repeats across the shards" % name)
            b0, b1 = t["data_offsets"]
            dt = {"BF16": np.uint16, "F16": np.float16,
                  "F32": np.float32}.get(t["dtype"])
            if dt is None:
                sys.exit("%s: unsupported dtype %s" % (name, t["dtype"]))
            out[name] = mm[base + b0:base + b1].view(dt).reshape(
                t["shape"] or [1])
    return out


def to_f32(a):
    """@returns a as float32 (BF16 bits widened exactly)."""
    if a.dtype == np.uint16:
        return (a.astype(np.uint32) << 16).view(np.float32)
    return a.astype(np.float32)


class Out:
    """A GGUF written tensor by tensor: add() records each tensor's type
    and size and a function that makes its bytes; finish() writes the
    header, the keys and the tensor table, then each tensor in turn, so
    only one is in memory at a time."""

    def __init__(self, path):
        self.w = gguf.GGUFWriter(str(path), ARCH)
        self.make = []

    def add(self, name, src, kind):
        """kind: "f32", "bf16" or "q8_0"; src: the source array."""
        shape = list(src.shape)
        rows = int(np.prod(shape[:-1])) if len(shape) > 1 else 1
        cols = shape[-1]
        if kind == "f32":
            self.w.add_tensor_info(name, shape, np.dtype(np.float32),
                                   4 * rows * cols)
            self.make.append(lambda: to_f32(src))
        elif kind == "bf16":
            self.w.add_tensor_info(name, shape, np.dtype(np.uint16),
                                   2 * rows * cols, raw_dtype=BF16)
            if src.dtype == np.uint16:
                self.make.append(lambda: np.asarray(src))
            else:
                self.make.append(lambda: quants.quantize(to_f32(src), BF16))
        else:
            if cols % 32 != 0:
                sys.exit("%s: Q8_0 needs a multiple of 32 columns" % name)
            byte_shape = shape[:-1] + [cols // 32 * 34]
            self.w.add_tensor_info(name, byte_shape, np.dtype(np.uint8),
                                   rows * (cols // 32) * 34, raw_dtype=Q8)
            self.make.append(lambda: quants.quantize(to_f32(src), Q8))

    def finish(self):
        self.w.write_header_to_file()
        self.w.write_kv_data_to_file()
        self.w.write_ti_data_to_file()
        for make in self.make:
            self.w.write_tensor_data(np.ascontiguousarray(make()))
        self.w.close()


def add_tokenizer(w, mdir, n_vocab):
    tok = json.loads((mdir / "tokenizer.json").read_text())
    if tok["model"]["type"] != "BPE":
        sys.exit("expected a BPE tokenizer")
    tokens = [""] * n_vocab
    types = [TokenType.UNUSED] * n_vocab
    for s, i in tok["model"]["vocab"].items():
        tokens[i] = s
        types[i] = TokenType.NORMAL
    for a in tok["added_tokens"]:
        tokens[a["id"]] = a["content"]
        types[a["id"]] = (TokenType.CONTROL if a["special"]
                          else TokenType.USER_DEFINED)
    for i in range(n_vocab):
        if tokens[i] == "":
            tokens[i] = "[PAD%d]" % i
    merges = tok["model"]["merges"]
    if merges and not isinstance(merges[0], str):
        merges = [" ".join(m) for m in merges]
    gen = json.loads((mdir / "generation_config.json").read_text())
    eos = gen.get("eos_token_id")
    eos = eos[0] if isinstance(eos, list) else eos
    w.add_tokenizer_model("gpt2")
    w.add_tokenizer_pre("qwen2")
    w.add_token_list(tokens)
    w.add_token_types(types)
    w.add_token_merges(merges)
    if eos is not None:
        w.add_eos_token_id(int(eos))
    w.add_add_bos_token(False)


def add_vision(out, sd, cfg, big, n_blocks):
    """The vision tower as v.* tensors and qwen3vl.vision.* keys.
    n_blocks: the first blocks to keep (None: all)."""
    v = cfg["vision_config"]
    w = out.w
    k = ARCH + ".vision."
    depth = v["depth"] if n_blocks is None else n_blocks
    if not 0 < depth <= v["depth"]:
        sys.exit("--vision-blocks must be in 1 .. %d" % v["depth"])
    if v["hidden_act"] != "gelu_pytorch_tanh":
        sys.exit("expected the vision MLP's tanh GELU")
    ds = [int(i) for i in v["deepstack_visual_indexes"]]
    kept = [j for j, i in enumerate(ds) if i < depth]
    w.add_uint32(k + "block_count", depth)
    w.add_uint32(k + "embedding_length", v["hidden_size"])
    w.add_uint32(k + "feed_forward_length", v["intermediate_size"])
    w.add_uint32(k + "attention.head_count", v["num_heads"])
    w.add_uint32(k + "patch_size", v["patch_size"])
    w.add_uint32(k + "temporal_patch_size", v["temporal_patch_size"])
    w.add_uint32(k + "spatial_merge_size", v["spatial_merge_size"])
    w.add_uint32(k + "projection_dim", v["out_hidden_size"])
    w.add_uint32(k + "position_count", v["num_position_embeddings"])
    # The reference's LayerNorm eps (Qwen3VLVisionBlock and the mergers).
    w.add_float32(k + "attention.layer_norm_epsilon", 1e-6)
    w.add_array(k + "deepstack_layers", [ds[j] for j in kept])
    # The image processor's image_mean / image_std: preprocessor_config.json,
    # or processor_config.json's "image_processor" (newer checkpoints, as
    # Qwen-Image 2.1 at fc13ba19).
    pp = out.mdir / "preprocessor_config.json"
    if pp.exists():
        pre = json.loads(pp.read_text())
    else:
        pre = json.loads((out.mdir / "processor_config.json").read_text())
        pre = pre["image_processor"]
    w.add_array(k + "image_mean", [float(x) for x in pre["image_mean"]])
    w.add_array(k + "image_std", [float(x) for x in pre["image_std"]])

    def need(name):
        if name not in sd:
            sys.exit("missing " + name)
        return sd[name]

    s = "model.visual."
    pw = need(s + "patch_embed.proj.weight")
    out.add("v.patch_embed.proj.weight", pw.reshape(pw.shape[0], -1), "f32")
    out.add("v.patch_embed.proj.bias", need(s + "patch_embed.proj.bias"),
            "f32")
    out.add("v.pos_embed.weight", need(s + "pos_embed.weight"), "f32")

    def linear(src, dst):
        out.add(dst + ".weight", need(src + ".weight"), big)
        out.add(dst + ".bias", need(src + ".bias"), "f32")

    def norm(src, dst):
        out.add(dst + ".weight", need(src + ".weight"), "f32")
        out.add(dst + ".bias", need(src + ".bias"), "f32")

    for i in range(depth):
        p, b = "%sblocks.%d." % (s, i), "v.blocks.%d." % i
        norm(p + "norm1", b + "norm1")
        norm(p + "norm2", b + "norm2")
        linear(p + "attn.qkv", b + "attn.qkv")
        linear(p + "attn.proj", b + "attn.proj")
        linear(p + "mlp.linear_fc1", b + "mlp.linear_fc1")
        linear(p + "mlp.linear_fc2", b + "mlp.linear_fc2")
    for src, dst in [(s + "merger", "v.merger")] + [
            ("%sdeepstack_merger_list.%d" % (s, j),
             "v.deepstack_merger_list.%d" % n) for n, j in enumerate(kept)]:
        norm(src + ".norm", dst + ".norm")
        linear(src + ".linear_fc1", dst + ".linear_fc1")
        linear(src + ".linear_fc2", dst + ".linear_fc2")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="the checkpoint dir")
    ap.add_argument("--out", required=True, help="the GGUF to write")
    ap.add_argument("--type", choices=("bf16", "q8_0", "f32"),
                    default="bf16")
    ap.add_argument("--blocks", type=int,
                    help="keep only the first N layers (tests)")
    ap.add_argument("--vision-blocks", type=int,
                    help="keep only the first N vision blocks (tests)")
    ap.add_argument("--vision-only", action="store_true",
                    help="write the vision tower alone (tests)")
    a = ap.parse_args()

    mdir = pathlib.Path(a.model)
    cfg = json.loads((mdir / "config.json").read_text())
    if cfg.get("architectures") != ["Qwen3VLForConditionalGeneration"]:
        sys.exit("expected a Qwen3VLForConditionalGeneration")
    t = cfg["text_config"]
    rs = t.get("rope_scaling") or {}
    if not rs.get("mrope_interleaved"):
        sys.exit("expected interleaved M-RoPE")
    sections = [int(x) for x in rs["mrope_section"]]
    hd = t.get("head_dim") or t["hidden_size"] // t["num_attention_heads"]
    if len(sections) != 3 or sum(sections) != hd // 2:
        sys.exit("expected three M-RoPE sections covering head_dim / 2")
    n_layer = t["num_hidden_layers"]
    if a.blocks is not None:
        if not 0 < a.blocks <= n_layer:
            sys.exit("--blocks must be in 1 .. %d" % n_layer)
        n_layer = a.blocks
    big = a.type

    sd = load_dir(mdir)

    def need(name):
        if name not in sd:
            sys.exit("missing " + name)
        return sd[name]

    out = Out(a.out)
    out.mdir = mdir
    w = out.w
    w.add_name("HiDream-O1-Image")
    if a.vision_only:
        add_vision(out, sd, cfg, big, a.vision_blocks)
        out.finish()
        print("wrote", a.out)
        return
    n_vocab = need(LM + "embed_tokens.weight").shape[0]
    w.add_context_length(int(t.get("max_position_embeddings", 32768)))
    w.add_embedding_length(t["hidden_size"])
    w.add_block_count(n_layer)
    w.add_feed_forward_length(t["intermediate_size"])
    w.add_head_count(t["num_attention_heads"])
    w.add_head_count_kv(t["num_key_value_heads"])
    w.add_key_length(hd)
    w.add_value_length(hd)
    w.add_rope_freq_base(float(t["rope_theta"]))
    w.add_layer_norm_rms_eps(float(t["rms_norm_eps"]))
    w.add_vocab_size(n_vocab)
    w.add_array(ARCH + ".rope.dimension_sections", sections + [0])
    w.add_uint32("hidream.patch_size", 32)
    w.add_uint32("hidream.channels", 3)
    w.add_uint32("hidream.freq_dim", 256)
    w.add_float32("hidream.timestep_scale", 1000.0)
    w.add_uint32("hidream.timestep_token", 151673)
    add_tokenizer(w, mdir, n_vocab)

    out.add("token_embd.weight", need(LM + "embed_tokens.weight"), big)
    for i in range(n_layer):
        p = "%slayers.%d." % (LM, i)
        b = "blk.%d." % i
        out.add(b + "attn_norm.weight",
                need(p + "input_layernorm.weight"), "f32")
        for src, dst in (("q_proj", "attn_q"), ("k_proj", "attn_k"),
                         ("v_proj", "attn_v"), ("o_proj", "attn_output")):
            out.add(b + dst + ".weight",
                    need(p + "self_attn." + src + ".weight"), big)
        out.add(b + "attn_q_norm.weight",
                need(p + "self_attn.q_norm.weight"), "f32")
        out.add(b + "attn_k_norm.weight",
                need(p + "self_attn.k_norm.weight"), "f32")
        out.add(b + "ffn_norm.weight",
                need(p + "post_attention_layernorm.weight"), "f32")
        for src, dst in (("gate_proj", "ffn_gate"), ("up_proj", "ffn_up"),
                         ("down_proj", "ffn_down")):
            out.add(b + dst + ".weight", need(p + "mlp." + src + ".weight"),
                    big)
    out.add("output_norm.weight", need(LM + "norm.weight"), "f32")
    out.add("output.weight", need("lm_head.weight"), big)

    # The image path: weights in the 2-D type, biases F32.
    for src, dst in (("model.x_embedder.proj1", "hidream.x_embed1"),
                     ("model.x_embedder.proj2", "hidream.x_embed2"),
                     ("model.t_embedder1.mlp.0", "hidream.t_embed1"),
                     ("model.t_embedder1.mlp.2", "hidream.t_embed2"),
                     ("model.final_layer2.linear", "hidream.final")):
        out.add(dst + ".weight", need(src + ".weight"), big)
        if src + ".bias" in sd:
            out.add(dst + ".bias", sd[src + ".bias"], "f32")
    add_vision(out, sd, cfg, big, a.vision_blocks)
    out.finish()
    print("wrote", a.out)


if __name__ == "__main__":
    main()
