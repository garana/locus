#!/usr/bin/env python3
"""Converts the diffusers FLUX.2 pipeline directory
(black-forest-labs/FLUX.2-klein-4B, Flux2KleinPipeline; the epic i#1470)
to GGUFs locus reads. So far (i#1499):

- --vae-out: the VAE (AutoencoderKLFlux2) as an "autoencoder_kl" GGUF,
  the layout image::SdVaeDecoder reads (FLUX.1's, convert-flux.py), all
  F32: its encoder and decoder under diffusers' names, quant_conv and
  post_quant_conv, and the batch norm over the 2 x 2 patchified latents
  (bn.running_mean, bn.running_var; autoencoder_kl.batch_norm_eps).
  FLUX.2 normalizes the latents with that batch norm, not with a
  scaling and shift factor, so those are written as 1 and 0 (the
  decoder's x / scaling + shift then changes nothing).
- --dit-out (i#1501): the transformer (Flux2Transformer2DModel) as a
  "flux2" GGUF, image::Flux2Dit's layout: diffusers' tensor names, the
  2-D weights BF16 (or Q8_0, Q5_0, Q4_0 with --dit-type), the norms F32; the
  sizes as flux2.* keys. --blocks D,S keeps the first D double and S
  single blocks (a small real-weight model for tests).
- --text-out (i#1503): the text encoder (Qwen3ForCausalLM, Qwen3-4B
  for klein) as a "qwen3" GGUF under llama.cpp's names, 2-D weights
  BF16, norms F32, with the BPE tokenizer of tokenizer/ and its pad
  token (the pipeline pads every prompt with it). --text-layers N keeps
  the first N layers (the pipeline reads the residual after 9, 18 and
  27 of 36; a small model for tests). For dev (i#1582): Mistral Small
  3.1's language model as a "llama" GGUF (head_dim 128 as
  attention.key_length, q and k permuted for llama's RoPE), its first
  30 layers by default (the pipeline reads 10, 20 and 30), no head;
  --text-type q8_0 for Q8_0 weights.
- --vocab-out (i#1581): FLUX.2 dev only (Flux2Pipeline), its Mistral
  tokenizer as a vocab-only GGUF: Llama 3's split (pre llama-bpe),
  BOS prepended, the 1000 special tokens as control tokens.

Run it only in a hash-locked venv (scripts/pyenv), offline:

    run-offline.sh qwen2511 scripts/image/convert-flux2.py \\
        --model DIR --vae-out FILE.gguf
"""
import argparse
import importlib.util
import json
import pathlib
import sys

import gguf
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
# Flux2Pipeline reads the residual after 10, 20 and 30 of Mistral Small
# 3.1's 40 layers; layers 31 to 40 never reach the image.
DEV_TEXT_LAYERS = 30


def flux1():
    """convert-flux.py as a module (its name has a hyphen): its
    safetensors reader and GGUF helpers."""
    sys.dont_write_bytecode = True
    spec = importlib.util.spec_from_file_location("convert_flux",
                                                  HERE / "convert-flux.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def float_tensors(d, f1):
    """@returns [(name, array)] of the BF16 / F16 / F32 tensors of every
    diffusion_pytorch_model*.safetensors in d, sorted by name, memory-
    mapped. The batch norm's num_batches_tracked (I64, a training
    counter) is the only other kind allowed, and is skipped."""
    import numpy as np
    files = sorted(pathlib.Path(d).glob("diffusion_pytorch_model*"
                                        ".safetensors"))
    if not files:
        sys.exit("no diffusion_pytorch_model*.safetensors in %s" % d)
    out = []
    for path in files:
        hdr, base = f1.read_header(path)
        mm = np.memmap(path, dtype=np.uint8, mode="r")
        for name, t in hdr.items():
            dt = {"BF16": np.uint16, "F16": np.float16,
                  "F32": np.float32}.get(t["dtype"])
            if dt is None:
                if name.endswith("num_batches_tracked"):
                    continue
                sys.exit("%s: unsupported dtype %s" % (name, t["dtype"]))
            b0, b1 = t["data_offsets"]
            out.append((name, mm[base + b0:base + b1].view(dt).reshape(
                t["shape"] or [1])))
    out.sort(key=lambda x: x[0])
    return out


def write_vae(path, mdir, f1):
    v = f1.config(mdir / "vae")
    if v.get("_class_name") != "AutoencoderKLFlux2":
        sys.exit("expected an AutoencoderKLFlux2")
    if v.get("act_fn") != "silu":
        sys.exit("expected act_fn silu")
    if any(b != "UpDecoderBlock2D" for b in v["up_block_types"]) or \
            any(b != "DownEncoderBlock2D" for b in v["down_block_types"]):
        sys.exit("expected DownEncoderBlock2D / UpDecoderBlock2D blocks")
    if not v.get("mid_block_add_attention", True):
        sys.exit("expected the mid-block attention")
    if list(v.get("patch_size", [2, 2])) != [2, 2]:
        sys.exit("expected a 2 x 2 latent patch")
    chans = v["block_out_channels"]
    if any(c % v["norm_num_groups"] != 0 for c in chans):
        sys.exit("channels must be multiples of norm_num_groups")

    w = gguf.GGUFWriter(str(path), "autoencoder_kl")
    w.add_name("flux2-vae")
    f1.hf_source.add_source(w, mdir)
    k = "autoencoder_kl."
    w.add_uint32(k + "latent_channels", v["latent_channels"])
    w.add_uint32(k + "out_channels", v["out_channels"])
    w.add_uint32(k + "in_channels", v["in_channels"])
    w.add_array(k + "block_out_channels", [int(c) for c in chans])
    w.add_uint32(k + "layers_per_block", v["layers_per_block"])
    w.add_uint32(k + "norm_groups", v["norm_num_groups"])
    w.add_float32(k + "norm_epsilon", 1e-6)
    w.add_float32(k + "scaling_factor", 1.0)
    w.add_float32(k + "shift_factor", 0.0)
    w.add_float32(k + "batch_norm_eps", float(v["batch_norm_eps"]))
    w.add_bool(k + "mid_block_attention", True)
    w.add_bool(k + "use_quant_conv", bool(v.get("use_quant_conv", True)))
    w.add_bool(k + "use_post_quant_conv",
               bool(v.get("use_post_quant_conv", True)))

    n = 0
    for name, a in float_tensors(mdir / "vae", f1):
        w.add_tensor(name, f1.to_f32(a))
        n += 1
    if n == 0:
        sys.exit("no VAE tensors")
    f1.finish(w)


def write_dit(path, mdir, f1, qtype, blocks):
    """The transformer as a "flux2" GGUF: diffusers' tensor names, 2-D
    weights BF16 (or qtype: "q8_0", "q5_0" or "q4_0"), vectors F32.
    blocks: (doubles, singles) to keep, or None for all."""
    from gguf import GGMLQuantizationType, quants
    t = f1.config(mdir / "transformer")
    if t.get("_class_name") != "Flux2Transformer2DModel":
        sys.exit("expected a Flux2Transformer2DModel")
    if t.get("patch_size", 1) != 1:
        sys.exit("expected patch_size 1 (the pipeline packs 2 x 2)")
    width = t["num_attention_heads"] * t["attention_head_dim"]
    ffn = int(width * t["mlp_ratio"])
    n_double, n_single = t["num_layers"], t["num_single_layers"]
    if blocks is not None:
        n_double, n_single = blocks
        if not (0 < n_double <= t["num_layers"] and
                0 < n_single <= t["num_single_layers"]):
            sys.exit("--blocks out of range")
    axes = [int(x) for x in t["axes_dims_rope"]]
    if sum(axes) != t["attention_head_dim"]:
        sys.exit("the RoPE axes must sum to attention_head_dim")

    w = gguf.GGUFWriter(str(path), "flux2")
    w.add_name(f1.hf_source.model_name(mdir))
    f1.hf_source.add_source(w, mdir)
    k = "flux2."
    w.add_uint32(k + "block_count", n_double)
    w.add_uint32(k + "single_block_count", n_single)
    w.add_uint32(k + "attention.head_count", t["num_attention_heads"])
    w.add_uint32(k + "attention.key_length", t["attention_head_dim"])
    w.add_uint32(k + "feed_forward_length", ffn)
    w.add_uint32(k + "in_channels", t["in_channels"])
    w.add_uint32(k + "out_channels",
                 t.get("out_channels") or t["in_channels"])
    w.add_uint32(k + "joint_attention_dim", t["joint_attention_dim"])
    w.add_uint32(k + "timestep.channels", t["timestep_guidance_channels"])
    w.add_float32(k + "norm_epsilon", float(t["eps"]))
    w.add_float32(k + "rope.theta", float(t["rope_theta"]))
    w.add_array(k + "rope.axes", axes)
    # dev's config leaves it out: diffusers' default, True.
    w.add_bool(k + "guidance_embeds", bool(t.get("guidance_embeds", True)))

    def kept(name):
        for pre, n in (("transformer_blocks.", n_double),
                       ("single_transformer_blocks.", n_single)):
            if name.startswith(pre):
                return int(name[len(pre):].split(".")[0]) < n
        return True

    q = {"q8_0": GGMLQuantizationType.Q8_0,
         "q5_0": GGMLQuantizationType.Q5_0,
         "q4_0": GGMLQuantizationType.Q4_0}.get(qtype)
    n = 0
    for name, a in float_tensors(mdir / "transformer", f1):
        if not kept(name):
            continue
        if a.ndim == 2 and q is not None:
            w.add_tensor(name, quants.quantize(f1.to_f32(a), q), raw_dtype=q)
        elif a.ndim == 2 and a.dtype == np.uint16:
            w.add_tensor(name, a, raw_dtype=GGMLQuantizationType.BF16)
        elif a.ndim == 2:
            w.add_tensor(name, quants.quantize(f1.to_f32(a),
                                               GGMLQuantizationType.BF16),
                         raw_dtype=GGMLQuantizationType.BF16)
        else:
            w.add_tensor(name, f1.to_f32(a))
        n += 1
    if n == 0:
        sys.exit("no transformer tensors")
    f1.finish(w)


# Llama 3's split regex: FLUX.2 dev's Mistral tokenizer (tekken) uses it
# as is, so locus reads that tokenizer as pre "llama-bpe" (i#1581).
LLAMA3_SPLIT = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+"
                r"|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+"
                r"|\s+(?!\S)|\s+")


def mistral_pre(tok):
    """Checks that tok (tokenizer.json) is FLUX.2 dev's Mistral BPE:
    Llama 3's split, then byte-level with no regex of its own."""
    pre = tok.get("pre_tokenizer") or {}
    seq = pre.get("pretokenizers") or []
    ok = (pre.get("type") == "Sequence" and len(seq) == 2 and
          seq[0].get("type") == "Split" and
          seq[0].get("pattern", {}).get("Regex") == LLAMA3_SPLIT and
          seq[0].get("behavior") == "Isolated" and
          seq[1].get("type") == "ByteLevel" and
          seq[1].get("use_regex") is False and
          tok.get("normalizer") is None)
    if not ok:
        sys.exit("expected the Mistral tokenizer's Llama 3 split")


def add_tokenizer(w, mdir, mistral=False):
    """The BPE tokenizer of tokenizer/: klein's Qwen one (gpt2 model,
    qwen2 pre, no BOS) or, with mistral, dev's Mistral one (gpt2 model,
    llama-bpe pre, BOS prepended); its pad token (the pipeline pads with
    it) and eos.
    @returns the vocabulary size"""
    from gguf import TokenType
    tok = json.loads((mdir / "tokenizer" / "tokenizer.json").read_text())
    if tok["model"]["type"] != "BPE":
        sys.exit("expected a BPE tokenizer")
    if mistral:
        mistral_pre(tok)
    added = {a["content"]: a for a in tok["added_tokens"]}
    n_vocab = max([*tok["model"]["vocab"].values(),
                   *(a["id"] for a in tok["added_tokens"])]) + 1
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
    cfg = json.loads((mdir / "tokenizer" /
                      "tokenizer_config.json").read_text())
    w.add_tokenizer_model("gpt2")
    w.add_tokenizer_pre("llama-bpe" if mistral else "qwen2")
    w.add_token_list(tokens)
    w.add_token_types(types)
    w.add_token_merges(merges)
    keys = [("pad_token", w.add_pad_token_id),
            ("eos_token", w.add_eos_token_id)]
    if mistral:
        keys.append(("bos_token", w.add_bos_token_id))
    for key, add in keys:
        name = cfg.get(key)
        name = name.get("content") if isinstance(name, dict) else name
        if name not in added:
            sys.exit("tokenizer_config's %s is not an added token" % key)
        add(added[name]["id"])
    w.add_add_bos_token(bool(mistral and cfg.get("add_bos_token")))
    return n_vocab


def write_vocab(path, mdir, f1):
    """Only dev's Mistral tokenizer, as a vocab-only "llama" GGUF: what
    the tokenizer test reads (i#1581) without the 48 GB encoder."""
    w = gguf.GGUFWriter(str(path), "llama")
    w.add_name(f1.hf_source.model_name(mdir))
    f1.hf_source.add_source(w, mdir)
    w.add_vocab_size(add_tokenizer(w, mdir, mistral=True))
    f1.finish(w)


def write_text(path, mdir, f1, n_layers, q8=False):
    """The text encoder (Qwen3ForCausalLM) as a "qwen3" GGUF under
    llama.cpp's names, 2-D weights BF16, norms F32, with the tokenizer;
    or, for dev, Mistral3ForConditionalGeneration's language model
    (Mistral Small 3.1) as a "llama" GGUF: q and k rows permuted for
    llama's adjacent-pair RoPE (as llama.cpp's converter does), no head
    (the taps never reach it), the first DEV_TEXT_LAYERS layers by
    default. n_layers: the first layers to keep (None: that default);
    q8: the 2-D weights as Q8_0."""
    from gguf import GGMLQuantizationType, quants
    cfg = f1.config(mdir / "text_encoder")
    mistral = cfg.get("architectures") == ["Mistral3ForConditionalGeneration"]
    if mistral:
        t, pre, arch = cfg["text_config"], "language_model.", "llama"
        default_nl = DEV_TEXT_LAYERS
    elif cfg.get("architectures") == ["Qwen3ForCausalLM"]:
        t, pre, arch = cfg, "", "qwen3"
        default_nl = t["num_hidden_layers"]
    else:
        sys.exit("expected a Qwen3ForCausalLM or Mistral3 text encoder")
    nl = default_nl if n_layers is None else n_layers
    if not 0 < nl <= t["num_hidden_layers"]:
        sys.exit("--text-layers out of range")
    w = gguf.GGUFWriter(str(path), arch)
    w.add_name(f1.hf_source.model_name(mdir))
    f1.hf_source.add_source(w, mdir)
    hd = t.get("head_dim") or t["hidden_size"] // t["num_attention_heads"]
    w.add_context_length(int(t["max_position_embeddings"]))
    w.add_embedding_length(t["hidden_size"])
    w.add_block_count(nl)
    w.add_feed_forward_length(t["intermediate_size"])
    w.add_head_count(t["num_attention_heads"])
    w.add_head_count_kv(t["num_key_value_heads"])
    w.add_key_length(hd)
    w.add_value_length(hd)
    w.add_rope_freq_base(float(t["rope_theta"]))
    w.add_layer_norm_rms_eps(float(t["rms_norm_eps"]))
    n_vocab = add_tokenizer(w, mdir, mistral=mistral)
    w.add_vocab_size(n_vocab)

    names = {pre + "model.embed_tokens.weight": "token_embd.weight",
             pre + "model.norm.weight": "output_norm.weight"}
    if not mistral:
        names["lm_head.weight"] = "output.weight"
    per = {"input_layernorm": "attn_norm",
           "self_attn.q_proj": "attn_q", "self_attn.k_proj": "attn_k",
           "self_attn.v_proj": "attn_v", "self_attn.o_proj": "attn_output",
           "post_attention_layernorm": "ffn_norm",
           "mlp.gate_proj": "ffn_gate", "mlp.up_proj": "ffn_up",
           "mlp.down_proj": "ffn_down"}
    if not mistral:
        per["self_attn.q_norm"] = "attn_q_norm"
        per["self_attn.k_norm"] = "attn_k_norm"
    for i in range(nl):
        for src, dst in per.items():
            names[pre + "model.layers.%d.%s.weight" % (i, src)] = \
                "blk.%d.%s.weight" % (i, dst)
    src = dict(f1.load_dir(mdir / "text_encoder", "model"))
    # Tied embeddings (Qwen3-4B): no lm_head; locus reads token_embd.
    want = [k for k in names if k in src or k != "lm_head.weight"]
    missing = [k for k in want if k not in src]
    if missing:
        sys.exit("text encoder: missing " + ", ".join(missing[:3]))
    heads = {"attn_q": t["num_attention_heads"],
             "attn_k": t["num_key_value_heads"]}
    for name in sorted(want):
        a = src[name]
        kind = names[name].split(".")[-2]
        if mistral and kind in heads:
            a = rope_permute(a, heads[kind])
        if a.ndim == 2 and q8:
            w.add_tensor(names[name], quants.quantize(
                f1.to_f32(a), GGMLQuantizationType.Q8_0),
                raw_dtype=GGMLQuantizationType.Q8_0)
        elif a.ndim == 2 and a.dtype == np.uint16:
            w.add_tensor(names[name], a, raw_dtype=GGMLQuantizationType.BF16)
        elif a.ndim == 2:
            w.add_tensor(names[name], quants.quantize(
                f1.to_f32(a), GGMLQuantizationType.BF16),
                raw_dtype=GGMLQuantizationType.BF16)
        else:
            w.add_tensor(names[name], f1.to_f32(a))
    f1.finish(w)


def rope_permute(a, n_head):
    """HF's q / k rows (RoPE on the two halves of each head) reordered
    for llama's RoPE on adjacent pairs: llama.cpp's permute."""
    return (a.reshape(n_head, 2, a.shape[0] // n_head // 2, *a.shape[1:])
            .swapaxes(1, 2).reshape(a.shape))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True,
                    help="the diffusers pipeline directory")
    ap.add_argument("--vae-out", help="the VAE GGUF")
    ap.add_argument("--dit-out", help="the transformer GGUF")
    ap.add_argument("--dit-type", choices=("bf16", "q8_0", "q5_0", "q4_0"),
                    default="bf16",
                    help="the transformer's 2-D weight type (default bf16)")
    ap.add_argument("--blocks", metavar="D,S",
                    help="keep the first D double and S single blocks "
                         "(tests)")
    ap.add_argument("--text-out",
                    help="the text encoder GGUF (klein: qwen3; dev: llama)")
    ap.add_argument("--text-layers", type=int,
                    help="keep the text encoder's first N layers (default: "
                         "all for klein, %d for dev)" % DEV_TEXT_LAYERS)
    ap.add_argument("--text-type", choices=("bf16", "q8_0"), default="bf16",
                    help="the text encoder's 2-D weight type (default bf16)")
    ap.add_argument("--vocab-out",
                    help="dev only: its Mistral tokenizer, vocab-only GGUF")
    a = ap.parse_args()
    if not (a.vae_out or a.dit_out or a.text_out or a.vocab_out):
        sys.exit("give one or more of --vae-out, --dit-out, --text-out, "
                 "--vocab-out")
    mdir = pathlib.Path(a.model)
    idx = json.loads((mdir / "model_index.json").read_text())
    if idx.get("_class_name") not in ("Flux2KleinPipeline", "Flux2Pipeline"):
        sys.exit("expected a Flux2KleinPipeline or Flux2Pipeline")
    f1 = flux1()
    if a.vocab_out:
        if idx["_class_name"] != "Flux2Pipeline":
            sys.exit("--vocab-out reads FLUX.2 dev (Flux2Pipeline)")
        write_vocab(pathlib.Path(a.vocab_out), mdir, f1)
        print("wrote", a.vocab_out)
    if a.vae_out:
        write_vae(pathlib.Path(a.vae_out), mdir, f1)
        print("wrote", a.vae_out)
    if a.dit_out:
        blocks = None
        if a.blocks:
            blocks = tuple(int(x) for x in a.blocks.split(","))
            if len(blocks) != 2:
                sys.exit("--blocks takes D,S")
        write_dit(pathlib.Path(a.dit_out), mdir, f1, a.dit_type,
                  blocks)
        print("wrote", a.dit_out)
    if a.text_out:
        write_text(pathlib.Path(a.text_out), mdir, f1, a.text_layers,
                   a.text_type == "q8_0")
        print("wrote", a.text_out)


if __name__ == "__main__":
    main()
