#!/usr/bin/env python3
"""Converts the diffusers Ideogram 4.6 dev pipeline directory
(ideogram-ai/Ideogram-4.6-dev, Ideogram46Pipeline; Ideogram 4.6
Non-Commercial license, gated; the epic i#1471) to GGUFs locus reads.
So far (i#1544):
- --dit-out: the transformer (Ideogram46Transformer2DModel) as an
  "ideogram46" GGUF under diffusers' names (to_q / to_k / to_v and
  to_out.0, which the reference fuses into qkv and o at load), the 2-D
  weights BF16 (or Q8_0 with --dit-type q8_0), the vectors F32; the
  sizes as ideogram46.* keys. --blocks N keeps the first N blocks (a
  small real-weight model for tests). The sampler's preset and schedule
  constants go in ideogram46.sampler.* (i#1545).
- --text-out (i#1543): the text encoder (Qwen3VLModel, Qwen3-VL-8B)
  as a "qwen3vl" GGUF, convert-qwen-image-21.py's layout (llama.cpp's
  qwen3vl names, 2-D weights BF16, norms F32, the M-RoPE sections) with
  the BPE tokenizer of tokenizer/, without the vision tower or a head.
  --text-layers N keeps the first N layers (tests).
- --vae-out (i#1546): the VAE (AutoencoderKLFlux2) as convert-flux2.py
  writes FLUX.2's: an "autoencoder_kl" GGUF with the encoder, decoder
  and latent batch norm.
Run it only in the hash-locked venv (scripts/pyenv), offline:
    run-offline.sh qwen21 scripts/image/convert-ideogram46.py \\
        --model DIR --dit-out FILE.gguf
"""
import argparse
import importlib.util
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent

# Fixed in the reference (modeling_ideogram4_6.py), not in config.json.
ATTN_NORM_EPS = 1e-5       # Ideogram4_6Attention's q / k RMS norms
LLM_NORM_EPS = 1e-6        # llm_cond_norm
FINAL_NORM_EPS = 1e-6      # final_layer.norm_final (LayerNorm, no affine)
T_RANGE = (0.0, 1.0)       # t_embedding's input_range


def qwen_image():
    """convert-qwen-image.py as a module (its name has a hyphen): its
    safetensors reader and GGUF writer."""
    spec = importlib.util.spec_from_file_location(
        "convert_qwen_image", HERE / "convert-qwen-image.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def write_dit(path, mdir, q, q8, blocks):
    """The transformer: diffusers' names, 2-D weights BF16 (or Q8_0),
    vectors F32. blocks: the first blocks to keep (None: all)."""
    import numpy as np
    t = q.config(mdir / "transformer")
    if t.get("_class_name") != "Ideogram46Transformer2DModel":
        sys.exit("expected an Ideogram46Transformer2DModel")
    n = t["num_layers"] if blocks is None else blocks
    if not 0 < n <= t["num_layers"]:
        sys.exit("--blocks out of range")
    hd = t["attention_head_dim"]
    sec = [int(x) for x in t["mrope_section"]]
    if len(sec) != 3 or 3 * max(sec) > hd // 2:
        sys.exit("mrope_section must give 3 axes within head_dim / 2")
    width = t["num_attention_heads"] * hd

    o = q.Out(path, "ideogram46")
    w = o.w
    w.add_name("ideogram-4.6-dev")
    q.hf_source.add_source(w, mdir)
    k = "ideogram46."
    w.add_uint32(k + "block_count", n)
    w.add_uint32(k + "embedding_length", width)
    w.add_uint32(k + "attention.head_count", t["num_attention_heads"])
    w.add_uint32(k + "attention.key_length", hd)
    w.add_uint32(k + "feed_forward_length", t["intermediate_size"])
    w.add_uint32(k + "adaln_length", t["adaln_dim"])
    w.add_uint32(k + "in_channels", t["in_channels"])
    w.add_uint32(k + "ref_in_channels", t["ref_in_channels"])
    w.add_uint32(k + "context_in_dim", t["llm_features_dim"])
    w.add_float32(k + "norm_epsilon", float(t["norm_eps"]))
    w.add_float32(k + "attention.norm_epsilon", ATTN_NORM_EPS)
    w.add_float32(k + "context_norm_epsilon", LLM_NORM_EPS)
    w.add_float32(k + "final_norm_epsilon", FINAL_NORM_EPS)
    w.add_float32(k + "rope.theta", float(t["rope_theta"]))
    w.add_array(k + "rope.mrope_section", sec)
    # The sampler (i#1545): the reference's only preset, V4_6_TURBO_12
    # (sampler_configs.py; it is code, not in the checkpoint), and
    # LogitNormalSchedule's defaults (scheduler.py); float64, as the
    # pipeline computes in Python floats.
    p = k + "sampler."
    w.add_uint32(p + "steps", 12)
    w.add_float64(p + "mu", 1.25)
    w.add_float64(p + "std", 2.25)
    w.add_float64(p + "alpha", 0.25)
    w.add_float64(p + "logsnr_min", -15.0)
    w.add_float64(p + "logsnr_max", 18.0)
    w.add_uint32(p + "known_side", 512)

    def kept(name):
        pre = "layers."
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


def write_vae(path, mdir):
    """The VAE: FLUX.2's (AutoencoderKLFlux2), so convert-flux2.py's
    writer, unchanged. Its batch norm statistics are the reference's
    latent_norm.py LATENT_SHIFT / LATENT_SCALE (the same values, by
    token value index); Ideogram reads the 4 values of a 2 x 2 patch in
    another order than FLUX.2 (SdVaeDecoder::PatchOrder)."""
    check_latent_norm(mdir)
    spec = importlib.util.spec_from_file_location(
        "convert_flux2", HERE / "convert-flux2.py")
    f2 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(f2)
    f2.write_vae(pathlib.Path(path), mdir, f2.flux1())


def check_latent_norm(mdir):
    """Refuses a VAE whose batch-norm statistics are not the reference's
    latent norm by index (ideogram46_ref/latent_norm.py LATENT_SHIFT =
    running_mean, LATENT_SCALE = sqrt(running_var + eps), to 1e-6): the
    pipeline denormalizes with the GGUF's statistics in Ideogram's patch
    order (i#1547)."""
    import numpy as np
    from safetensors import safe_open
    spec = importlib.util.spec_from_file_location(
        "ideogram46_latent_norm", HERE / "ideogram46_ref" / "latent_norm.py")
    ln = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ln)
    vdir = mdir / "vae"
    eps = json.loads((vdir / "config.json").read_text()).get(
        "batch_norm_eps", 1e-4)
    with safe_open(str(vdir / "diffusion_pytorch_model.safetensors"),
                   "pt") as f:
        mean = f.get_tensor("bn.running_mean").double().numpy()
        var = f.get_tensor("bn.running_var").double().numpy()
    shift = np.array(ln.LATENT_SHIFT, np.float64)
    scale = np.array(ln.LATENT_SCALE, np.float64)
    if shift.shape != mean.shape or \
            np.abs(shift - mean).max() > 1e-6 or \
            np.abs(scale - np.sqrt(var + eps)).max() > 1e-6:
        sys.exit("the VAE's batch norm is not the reference's latent norm "
                 "(latent_norm.py), index for index")


def hidream():
    """convert-hidream-o1.py as a module: its Qwen3-VL GGUF writer."""
    spec = importlib.util.spec_from_file_location(
        "convert_hidream_o1", HERE / "convert-hidream-o1.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def add_tokenizer(w, mdir, n_vocab, eos):
    """The BPE tokenizer of tokenizer/ (gpt2 model, qwen2 pre)."""
    from gguf import TokenType
    tok = json.loads((mdir / "tokenizer" / "tokenizer.json").read_text())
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
    w.add_tokenizer_model("gpt2")
    w.add_tokenizer_pre("qwen2")
    w.add_token_list(tokens)
    w.add_token_types(types)
    w.add_token_merges(merges)
    if eos is not None:
        w.add_eos_token_id(int(eos))
    w.add_add_bos_token(False)


def write_text(path, mdir, n_layers):
    """The text encoder (Qwen3VLModel, Qwen3-VL-8B) as a "qwen3vl" GGUF:
    the language model and its tokenizer, without the vision tower (the
    reference feeds reference images to the DiT as VAE latents, never to
    the text encoder) or a head (the taps need none; a missing
    output.weight loads tied). n_layers: the first layers to keep (None:
    all)."""
    h = hidream()
    tdir = mdir / "text_encoder"
    cfg = json.loads((tdir / "config.json").read_text())
    if cfg.get("architectures") != ["Qwen3VLModel"]:
        sys.exit("expected a Qwen3VLModel text encoder")
    t = cfg["text_config"]
    # transformers 5 writes rope_parameters; older configs rope_scaling.
    rs = t.get("rope_parameters") or t.get("rope_scaling") or {}
    if not rs.get("mrope_interleaved"):
        sys.exit("expected interleaved M-RoPE")
    sections = [int(x) for x in rs["mrope_section"]]
    theta = rs.get("rope_theta", t.get("rope_theta"))
    hd = t.get("head_dim") or t["hidden_size"] // t["num_attention_heads"]
    if len(sections) != 3 or sum(sections) != hd // 2 or theta is None:
        sys.exit("expected three M-RoPE sections covering head_dim / 2 "
                 "and a rope_theta")
    nl = t["num_hidden_layers"] if n_layers is None else n_layers
    if not 0 < nl <= t["num_hidden_layers"]:
        sys.exit("--text-layers out of range")

    sd = h.load_dir(tdir)
    lm = "language_model."

    def need(name):
        if name not in sd:
            sys.exit("missing " + name)
        return sd[name]

    n_vocab = need(lm + "embed_tokens.weight").shape[0]
    out = h.Out(path)
    w = out.w
    w.add_name("Ideogram-4.6-dev text encoder")
    w.add_context_length(int(t.get("max_position_embeddings", 32768)))
    w.add_embedding_length(t["hidden_size"])
    w.add_block_count(nl)
    w.add_feed_forward_length(t["intermediate_size"])
    w.add_head_count(t["num_attention_heads"])
    w.add_head_count_kv(t["num_key_value_heads"])
    w.add_key_length(hd)
    w.add_value_length(hd)
    w.add_rope_freq_base(float(theta))
    w.add_layer_norm_rms_eps(float(t["rms_norm_eps"]))
    w.add_vocab_size(n_vocab)
    w.add_array(h.ARCH + ".rope.dimension_sections", sections + [0])
    add_tokenizer(w, mdir, n_vocab, t.get("eos_token_id"))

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
    out.finish()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True,
                    help="the diffusers Ideogram-4.6-dev directory")
    ap.add_argument("--dit-out", help="the transformer GGUF")
    ap.add_argument("--dit-type", choices=("bf16", "q8_0"), default="bf16",
                    help="the transformer's 2-D weights")
    ap.add_argument("--blocks", type=int,
                    help="keep the first N transformer blocks (tests)")
    ap.add_argument("--vae-out", help="the VAE GGUF (autoencoder_kl)")
    ap.add_argument("--text-out", help="the text encoder GGUF (qwen3vl)")
    ap.add_argument("--text-layers", type=int,
                    help="keep the text encoder's first N layers (tests)")
    a = ap.parse_args()
    if not (a.dit_out or a.text_out or a.vae_out):
        sys.exit("give --dit-out, --text-out, --vae-out or several")
    mdir = pathlib.Path(a.model)
    if a.dit_out:
        q = qwen_image()
        write_dit(a.dit_out, mdir, q, a.dit_type == "q8_0", a.blocks)
        print("wrote", a.dit_out)
    if a.text_out:
        write_text(a.text_out, mdir, a.text_layers)
        print("wrote", a.text_out)
    if a.vae_out:
        write_vae(a.vae_out, mdir)
        print("wrote", a.vae_out)


if __name__ == "__main__":
    main()
