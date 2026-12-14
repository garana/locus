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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True,
                    help="the diffusers pipeline directory")
    ap.add_argument("--vae-out", help="the VAE GGUF")
    a = ap.parse_args()
    if not a.vae_out:
        sys.exit("give --vae-out")
    mdir = pathlib.Path(a.model)
    idx = json.loads((mdir / "model_index.json").read_text())
    if idx.get("_class_name") != "QwenImage21Pipeline":
        sys.exit("expected a QwenImage21Pipeline")
    q = qwen_image()
    write_vae(pathlib.Path(a.vae_out), mdir, q)
    print("wrote", a.vae_out)


if __name__ == "__main__":
    main()
