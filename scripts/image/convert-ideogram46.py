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
Run it only in the hash-locked venv (scripts/pyenv), offline:
    run-offline.sh qwen21 scripts/image/convert-ideogram46.py \\
        --model DIR --dit-out FILE.gguf
"""
import argparse
import importlib.util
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True,
                    help="the diffusers Ideogram-4.6-dev directory")
    ap.add_argument("--dit-out", help="the transformer GGUF")
    ap.add_argument("--dit-type", choices=("bf16", "q8_0"), default="bf16",
                    help="the transformer's 2-D weights")
    ap.add_argument("--blocks", type=int,
                    help="keep the first N transformer blocks (tests)")
    a = ap.parse_args()
    if not a.dit_out:
        sys.exit("give --dit-out")
    mdir = pathlib.Path(a.model)
    q = qwen_image()
    write_dit(a.dit_out, mdir, q, a.dit_type == "q8_0", a.blocks)
    print("wrote", a.dit_out)


if __name__ == "__main__":
    main()
