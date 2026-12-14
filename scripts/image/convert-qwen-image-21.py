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
    a = ap.parse_args()
    if not (a.vae_out or a.dit_out):
        sys.exit("give --vae-out, --dit-out or both")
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


if __name__ == "__main__":
    main()
