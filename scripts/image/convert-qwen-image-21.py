#!/usr/bin/env python3
"""Converts the diffusers Qwen-Image 2.1 pipeline directory
(Qwen/Qwen-Image-2.1, QwenImage21Pipeline; Qwen Research License,
non-commercial; the epic i#1473) to GGUFs locus reads. So far (i#1519):

- --vae-out: the VAE (AutoencoderKLQwenImage21) as a "qwen_image_vae"
  GGUF, image::QwenVae's layout (convert-qwen-image.py's, all F32,
  diffusers' names), plus the keys this VAE adds: decoder_base_dim,
  in_channels and out_channels (4: RGB and alpha), is_residual (its
  up and down blocks add a channel-shuffled copy of their input). Its
  convolutions are 2-D already ([out, in, kh, kw]).
- --dit-out (i#1521): the transformer (QwenImage21Transformer2DModel)
  as a "qwen_image_21" GGUF under its own names, the 2-D weights BF16
  (or Q8_0 with --dit-type q8_0), the norms F32; the sizes as
  qwen_image_21.* keys. --blocks N keeps the first N blocks (a small
  real-weight model for tests).
- --text-out (i#1523): the text encoder (Qwen3-VL-8B,
  Qwen3VLForConditionalGeneration) as a "qwen3vl" GGUF, HiDream-O1's
  converter's layout (convert-hidream-o1.py: llama.cpp's qwen3vl names,
  the 2-D weights BF16, norms F32, the M-RoPE sections), with the BPE
  tokenizer of processor/ and the vision tower (v.*, for edits).
  --text-layers N keeps the first N language-model layers and
  --vision-blocks N the first N vision blocks (tests).

Run it only in the hash-locked venv (scripts/pyenv), offline:

    run-offline.sh qwen21 scripts/image/convert-qwen-image-21.py \\
        --model DIR --vae-out FILE.gguf
"""
import argparse
import importlib.util
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent


def qwen_image():
    """convert-qwen-image.py as a module (its name has a hyphen): its
    safetensors reader and GGUF writer."""
    spec = importlib.util.spec_from_file_location(
        "convert_qwen_image", HERE / "convert-qwen-image.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def write_vae(path, mdir, q):
    v = q.config(mdir / "vae")
    if v.get("_class_name") != "AutoencoderKLQwenImage21":
        sys.exit("expected an AutoencoderKLQwenImage21")
    z = v["z_dim"]
    if len(v["latents_mean"]) != z or len(v["latents_std"]) != z:
        sys.exit("latents_mean / latents_std must have z_dim values")
    if len(v["temperal_downsample"]) != len(v["dim_mult"]) - 1:
        sys.exit("temperal_downsample must have len(dim_mult) - 1 values")
    if v.get("patch_size") not in (None, 1):
        sys.exit("expected no VAE patchify")
    if v.get("attn_scales"):
        sys.exit("expected no attention outside the mid blocks")

    o = q.Out(path, "qwen_image_vae")
    w = o.w
    w.add_name("qwen-image-2.1-vae")
    q.hf_source.add_source(w, mdir)
    k = "qwen_image_vae."
    for key in ("base_dim", "z_dim", "num_res_blocks", "in_channels",
                "out_channels"):
        w.add_uint32(k + key, v[key])
    w.add_uint32(k + "decoder_base_dim",
                 v.get("decoder_base_dim") or v["base_dim"])
    w.add_bool(k + "is_residual", bool(v["is_residual"]))
    w.add_array(k + "dim_mult", [int(x) for x in v["dim_mult"]])
    w.add_array(k + "temperal_downsample",
                [int(bool(x)) for x in v["temperal_downsample"]])
    w.add_array(k + "latents_mean", [float(x) for x in v["latents_mean"]])
    w.add_array(k + "latents_std", [float(x) for x in v["latents_std"]])

    n = 0
    for name, a in q.load_dir(mdir / "vae", "diffusion_pytorch_model"):
        if name.endswith(".time_conv.weight") or name.endswith(
                ".time_conv.bias"):
            continue  # one frame never runs the time convolutions
        shape = list(a.shape)
        o.add(name, shape, "f32",
              lambda a=a, shape=shape: q.to_f32(a).reshape(shape))
        n += 1
    if n == 0:
        sys.exit("no VAE tensors")
    o.finish()


def write_dit(path, mdir, q, q8, blocks):
    """The transformer: its names, 2-D weights BF16 (or Q8_0), vectors
    F32. blocks: the first blocks to keep (None: all)."""
    import numpy as np
    t = q.config(mdir / "transformer")
    if t.get("_class_name") != "QwenImage21Transformer2DModel":
        sys.exit("expected a QwenImage21Transformer2DModel")
    if t.get("patch_size", 1) != 1:
        sys.exit("expected patch_size 1")
    if not t.get("causal_condition", False):
        sys.exit("expected causal_condition (the prefix cache needs it)")
    n = t["num_layers"] if blocks is None else blocks
    if not 0 < n <= t["num_layers"]:
        sys.exit("--blocks out of range")
    axes = [int(x) for x in t["axes_dims_rope"]]
    if sum(axes) != t["attention_head_dim"]:
        sys.exit("the RoPE axes must sum to attention_head_dim")
    width = t["num_attention_heads"] * t["attention_head_dim"]

    o = q.Out(path, "qwen_image_21")
    w = o.w
    w.add_name("qwen-image-2.1")
    q.hf_source.add_source(w, mdir)
    k = "qwen_image_21."
    w.add_uint32(k + "block_count", n)
    w.add_uint32(k + "embedding_length", width)
    w.add_uint32(k + "attention.head_count", t["num_attention_heads"])
    w.add_uint32(k + "attention.key_length", t["attention_head_dim"])
    w.add_uint32(k + "feed_forward_length", width * t["mlp_ratio"])
    w.add_uint32(k + "in_channels", t["in_channels"])
    w.add_uint32(k + "out_channels",
                 t.get("out_channels") or t["in_channels"])
    w.add_uint32(k + "context_in_dim", t["context_in_dim"])
    w.add_uint32(k + "timestep.channels", 256)  # QwenImage21TemporalTimesteps
    w.add_float32(k + "norm_epsilon", float(t["eps"]))
    w.add_float32(k + "rope.theta", 10000.0)  # QwenImage21Rope(theta=10000)
    w.add_array(k + "rope.axes", axes)
    # The scheduler (FlowMatchEulerDiscreteScheduler) as image::
    # QwenImageSampler reads it (i#1526); its dynamic shift is the
    # exponential one.
    s = json.loads((mdir / "scheduler" /
                    "scheduler_config.json").read_text())
    if s.get("time_shift_type", "exponential") != "exponential":
        sys.exit("expected the exponential time shift")
    p = k + "sampler."
    w.add_uint32(p + "num_train_timesteps", s["num_train_timesteps"])
    w.add_bool(p + "use_dynamic_shifting",
               bool(s.get("use_dynamic_shifting", False)))
    # Float64: the pipeline computes the shift in double from these.
    w.add_float64(p + "shift", float(s.get("shift", 1.0)))
    w.add_float64(p + "base_shift", float(s.get("base_shift", 0.5)))
    w.add_float64(p + "max_shift", float(s.get("max_shift", 1.15)))
    w.add_float64(p + "shift_terminal",
                  float(s.get("shift_terminal") or 0.0))
    w.add_uint32(p + "base_image_seq_len", s.get("base_image_seq_len", 256))
    w.add_uint32(p + "max_image_seq_len", s.get("max_image_seq_len", 4096))
    # The pipeline's own schedule (Turbo's sample_sigmas, i#1530): it
    # replaces the linspace and fixes the step count.
    idx = json.loads((mdir / "model_index.json").read_text())
    if idx.get("sample_sigmas"):
        w.add_array(p + "sample_sigmas",
                    [float(x) for x in idx["sample_sigmas"]])

    def kept(name):
        pre = "transformer_blocks."
        if name.startswith(pre):
            return int(name[len(pre):].split(".")[0]) < n
        return True

    count = 0
    for name, a in q.load_dir(mdir / "transformer", "diffusion_pytorch_model"):
        if not kept(name):
            continue
        shape = list(a.shape)
        if len(shape) == 2 and q8 and shape[1] % 32 == 0:
            o.add(name, shape, "q8_0",
                  lambda a=a: q.gguf.quants.quantize(q.to_f32(a), q.Q8))
        elif len(shape) == 2:
            o.add(name, shape, "bf16",
                  lambda a=a: np.asarray(a) if a.dtype == np.uint16
                  else q.gguf.quants.quantize(q.to_f32(a), q.BF16))
        else:
            o.add(name, shape, "f32", lambda a=a: q.to_f32(a))
        count += 1
    if count == 0:
        sys.exit("no transformer tensors")
    o.finish()


def hidream():
    """convert-hidream-o1.py as a module: its Qwen3-VL writer pieces."""
    spec = importlib.util.spec_from_file_location(
        "convert_hidream_o1", HERE / "convert-hidream-o1.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def write_text(path, mdir, n_layers, vision_blocks):
    """The Qwen3-VL text encoder as a "qwen3vl" GGUF (the language model,
    its tokenizer, the vision tower). n_layers / vision_blocks: the first
    layers / vision blocks to keep (None: all)."""
    h = hidream()
    tdir = mdir / "text_encoder"
    cfg = json.loads((tdir / "config.json").read_text())
    if cfg.get("architectures") != ["Qwen3VLForConditionalGeneration"]:
        sys.exit("expected a Qwen3VLForConditionalGeneration text encoder")
    t = cfg["text_config"]
    rs = t.get("rope_scaling") or {}
    if not rs.get("mrope_interleaved"):
        sys.exit("expected interleaved M-RoPE")
    sections = [int(x) for x in rs["mrope_section"]]
    hd = t.get("head_dim") or t["hidden_size"] // t["num_attention_heads"]
    if len(sections) != 3 or sum(sections) != hd // 2:
        sys.exit("expected three M-RoPE sections covering head_dim / 2")
    nl = t["num_hidden_layers"] if n_layers is None else n_layers
    if not 0 < nl <= t["num_hidden_layers"]:
        sys.exit("--text-layers out of range")

    sd = h.load_dir(tdir)
    lm = "model.language_model."

    def need(name):
        if name not in sd:
            sys.exit("missing " + name)
        return sd[name]

    n_vocab = need(lm + "embed_tokens.weight").shape[0]
    out = h.Out(path)
    out.mdir = mdir / "processor"  # add_vision reads its preprocessor
    w = out.w
    w.add_name("Qwen-Image-2.1 text encoder")
    w.add_context_length(int(t.get("max_position_embeddings", 32768)))
    w.add_embedding_length(t["hidden_size"])
    w.add_block_count(nl)
    w.add_feed_forward_length(t["intermediate_size"])
    w.add_head_count(t["num_attention_heads"])
    w.add_head_count_kv(t["num_key_value_heads"])
    w.add_key_length(hd)
    w.add_value_length(hd)
    w.add_rope_freq_base(float(t["rope_theta"]))
    w.add_layer_norm_rms_eps(float(t["rms_norm_eps"]))
    w.add_vocab_size(n_vocab)
    w.add_array(h.ARCH + ".rope.dimension_sections", sections + [0])
    add_tokenizer(w, mdir, n_vocab)

    out.add("token_embd.weight", need(lm + "embed_tokens.weight"), "bf16")
    for i in range(nl):
        p, b = "%slayers.%d." % (lm, i), "blk.%d." % i
        out.add(b + "attn_norm.weight", need(p + "input_layernorm.weight"),
                "f32")
        for src, dst in (("q_proj", "attn_q"), ("k_proj", "attn_k"),
                         ("v_proj", "attn_v"), ("o_proj", "attn_output")):
            out.add(b + dst + ".weight",
                    need(p + "self_attn." + src + ".weight"), "bf16")
        out.add(b + "attn_q_norm.weight",
                need(p + "self_attn.q_norm.weight"), "f32")
        out.add(b + "attn_k_norm.weight",
                need(p + "self_attn.k_norm.weight"), "f32")
        out.add(b + "ffn_norm.weight",
                need(p + "post_attention_layernorm.weight"), "f32")
        for src, dst in (("gate_proj", "ffn_gate"), ("up_proj", "ffn_up"),
                         ("down_proj", "ffn_down")):
            out.add(b + dst + ".weight", need(p + "mlp." + src + ".weight"),
                    "bf16")
    out.add("output_norm.weight", need(lm + "norm.weight"), "f32")
    out.add("output.weight", need("lm_head.weight"), "bf16")
    h.add_vision(out, sd, cfg, "bf16", vision_blocks)
    out.finish()


def add_tokenizer(w, mdir, n_vocab):
    """The BPE tokenizer of processor/ (gpt2 model, qwen2 pre) and the
    text encoder's eos (text_encoder/generation_config.json)."""
    from gguf import TokenType
    tok = json.loads((mdir / "processor" / "tokenizer.json").read_text())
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
    gen = json.loads((mdir / "text_encoder" /
                      "generation_config.json").read_text())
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True,
                    help="the diffusers pipeline directory")
    ap.add_argument("--vae-out", help="the VAE GGUF")
    ap.add_argument("--dit-out", help="the transformer GGUF")
    ap.add_argument("--dit-type", choices=("bf16", "q8_0"), default="bf16",
                    help="the transformer's 2-D weight type (default bf16)")
    ap.add_argument("--blocks", type=int,
                    help="keep the transformer's first N blocks (tests)")
    ap.add_argument("--text-out", help="the text encoder GGUF (qwen3vl)")
    ap.add_argument("--text-layers", type=int,
                    help="keep the text encoder's first N layers (tests)")
    ap.add_argument("--vision-blocks", type=int,
                    help="keep the vision tower's first N blocks (tests)")
    a = ap.parse_args()
    if not (a.vae_out or a.dit_out or a.text_out):
        sys.exit("give one or more of --vae-out, --dit-out, --text-out")
    mdir = pathlib.Path(a.model)
    idx = json.loads((mdir / "model_index.json").read_text())
    if idx.get("_class_name") != "QwenImage21Pipeline":
        sys.exit("expected a QwenImage21Pipeline")
    q = qwen_image()
    if a.vae_out:
        write_vae(pathlib.Path(a.vae_out), mdir, q)
        print("wrote", a.vae_out)
    if a.dit_out:
        write_dit(pathlib.Path(a.dit_out), mdir, q, a.dit_type == "q8_0",
                  a.blocks)
        print("wrote", a.dit_out)
    if a.text_out:
        write_text(pathlib.Path(a.text_out), mdir, a.text_layers,
                   a.vision_blocks)
        print("wrote", a.text_out)


if __name__ == "__main__":
    main()
