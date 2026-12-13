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

HERE = pathlib.Path(__file__).resolve().parent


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
    if idx.get("_class_name") not in ("Flux2KleinPipeline", "Flux2Pipeline"):
        sys.exit("expected a Flux2KleinPipeline or Flux2Pipeline")
    f1 = flux1()
    write_vae(pathlib.Path(a.vae_out), mdir, f1)
    print("wrote", a.vae_out)


if __name__ == "__main__":
    main()
