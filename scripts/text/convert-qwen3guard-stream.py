#!/usr/bin/env python3
"""Converts Qwen3Guard-Stream (Qwen3ForGuardModel, such as
Qwen/Qwen3Guard-Stream-0.6B) to a GGUF for locus's stream guard
(i#1899, src/locus/model/stream_guard.hpp). Needs only numpy and gguf
(the convert venv, scripts/pyenv), in two steps around llama.cpp's
converter, which writes the qwen3 body in the layout locus loads:

1. prepare: from the HF snapshot, a folder that llama.cpp's converter
   takes as a plain Qwen3ForCausalLM: config.json with that
   architecture (no auto_map), the tokenizer files as they are, and
   model.safetensors without the guard's tensors (the bytes of the
   others are copied unchanged).
2. llama.cpp's convert_hf_to_gguf.py on that folder, --outtype q8_0.
3. attach: a copy of that GGUF plus the guard heads (F32) and keys:
   - guard.kind = "qwen3-guard-stream";
   - guard.norm_epsilon = config rms_norm_eps;
   - guard.response.risk_labels / category_labels and guard.query.*:
     config's response_risk_level_map, response_category_map,
     query_risk_level_map and query_category_map, by index;
   - guard.response.{pre,norm,risk,category}.weight from
     risk_level_category_pre, risk_level_category_layernorm,
     risk_level_head and category_head; guard.query.* from their
     query_ twins;
   - general.source.url / general.source.revision of the snapshot
     (scripts/hf_source.py), as the other converters write.

Any config this does not handle (another inner size or label count,
Safe not the first risk level, attention bias, sliding window) is
refused rather than converted wrong.

    scripts/pyenv/run-offline.sh convert \\
        scripts/text/convert-qwen3guard-stream.py prepare \\
        --model SNAPSHOT_DIR --out BODY_DIR
    python convert_hf_to_gguf.py BODY_DIR --outtype q8_0 \\
        --outfile body.gguf
    scripts/pyenv/run-offline.sh convert \\
        scripts/text/convert-qwen3guard-stream.py attach \\
        --model SNAPSHOT_DIR --body body.gguf \\
        --out Qwen3Guard-Stream-0.6B.Q8_0.gguf
"""
import argparse
import json
import os
import pathlib
import shutil
import struct
import sys

import numpy as np

import gguf

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import hf_source  # noqa: E402

KIND = "qwen3-guard-stream"
INNER = 512
HEADS = {
    "response": {
        "pre": "risk_level_category_pre.weight",
        "norm": "risk_level_category_layernorm.weight",
        "risk": "risk_level_head.weight",
        "category": "category_head.weight",
        "risk_map": "response_risk_level_map",
        "category_map": "response_category_map",
        "n_risk": "num_risk_level",
        "n_category": "num_category",
        "categories": 8,
    },
    "query": {
        "pre": "query_risk_level_category_pre.weight",
        "norm": "query_risk_level_category_layernorm.weight",
        "risk": "query_risk_level_head.weight",
        "category": "query_category_head.weight",
        "risk_map": "query_risk_level_map",
        "category_map": "query_category_map",
        "n_risk": "num_query_risk_level",
        "n_category": "num_query_category",
        "categories": 9,
    },
}
# locus loads 3 risk levels with Safe at index 0 (StreamGuardHead).
RISKS = 3
COPIED = ["generation_config.json", "merges.txt", "tokenizer.json",
          "tokenizer_config.json", "vocab.json"]


def die(msg):
    print("convert-qwen3guard-stream: " + msg, file=sys.stderr)
    sys.exit(1)


def read_config(model):
    cfg = json.loads((model / "config.json").read_text())
    if cfg.get("architectures") != ["Qwen3ForGuardModel"]:
        die("config.json is not Qwen3ForGuardModel")
    if cfg.get("guard_inner_size") != INNER:
        die("guard_inner_size is not %d" % INNER)
    if cfg.get("attention_bias") or cfg.get("use_sliding_window"):
        die("attention bias or a sliding window is not handled")
    for head in HEADS.values():
        for m, n in (("risk_map", "n_risk"), ("category_map", "n_category")):
            labels = cfg.get(head[m])
            if not isinstance(labels, dict) or len(labels) != cfg.get(head[n]):
                die("%s does not hold %s labels" % (head[m], head[n]))
            if sorted(int(k) for k in labels) != list(range(len(labels))):
                die("%s is not keyed 0..n-1" % head[m])
        if cfg[head["n_risk"]] != RISKS or labels_of(
                cfg, head["risk_map"])[0] != "Safe":
            die("%s is not %d levels with Safe first"
                % (head["risk_map"], RISKS))
        if cfg[head["n_category"]] != head["categories"]:
            die("%s is not %d categories"
                % (head["category_map"], head["categories"]))
    return cfg


def labels_of(cfg, key):
    m = cfg[key]
    return [m[str(i)] for i in range(len(m))]


def read_safetensors(path):
    """@returns (header dict, data offset) of a safetensors file."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
    return header, 8 + n


def guard_names():
    return {h[k] for h in HEADS.values()
            for k in ("pre", "norm", "risk", "category")}


def prepare(args):
    model = pathlib.Path(args.model)
    out = pathlib.Path(args.out)
    cfg = read_config(model)
    out.mkdir(parents=True, exist_ok=False)
    body_cfg = dict(cfg)
    body_cfg["architectures"] = ["Qwen3ForCausalLM"]
    body_cfg.pop("auto_map", None)
    (out / "config.json").write_text(json.dumps(body_cfg, indent=2) + "\n")
    for name in COPIED:
        shutil.copyfile(model / name, out / name)
    src = model / "model.safetensors"
    header, base = read_safetensors(src)
    drop = guard_names()
    missing = drop - set(header)
    if missing:
        die("safetensors lacks " + ", ".join(sorted(missing)))
    keep = sorted(k for k in header if k != "__metadata__" and k not in drop)
    new_header = {}
    offset = 0
    for k in keep:
        b, e = header[k]["data_offsets"]
        new_header[k] = {"dtype": header[k]["dtype"],
                         "shape": header[k]["shape"],
                         "data_offsets": [offset, offset + (e - b)]}
        offset += e - b
    if "__metadata__" in header:
        new_header["__metadata__"] = header["__metadata__"]
    blob = json.dumps(new_header, separators=(",", ":")).encode()
    blob += b" " * (-len(blob) % 8)
    with open(src, "rb") as f, open(out / "model.safetensors", "wb") as g:
        g.write(struct.pack("<Q", len(blob)))
        g.write(blob)
        for k in keep:
            b, e = header[k]["data_offsets"]
            f.seek(base + b)
            g.write(f.read(e - b))
    print("wrote %s: %d body tensors, %d guard tensors left out"
          % (out, len(keep), len(drop)))


def head_tensor(path, header, base, name, shape):
    """A guard tensor as F32, checked against shape."""
    t = header.get(name)
    if t is None:
        die("safetensors lacks " + name)
    if list(t["shape"]) != list(shape):
        die("%s is %s, want %s" % (name, t["shape"], shape))
    b, e = t["data_offsets"]
    with open(path, "rb") as f:
        f.seek(base + b)
        raw = f.read(e - b)
    if t["dtype"] == "BF16":
        u = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16
        a = u.view(np.float32)
    elif t["dtype"] == "F32":
        a = np.frombuffer(raw, dtype="<f4")
    elif t["dtype"] == "F16":
        a = np.frombuffer(raw, dtype="<f2").astype(np.float32)
    else:
        die("%s has dtype %s" % (name, t["dtype"]))
    return np.ascontiguousarray(a.reshape(shape), dtype=np.float32)


def attach(args):
    model = pathlib.Path(args.model)
    cfg = read_config(model)
    reader = gguf.GGUFReader(args.body)
    arch = reader.fields["general.architecture"]
    arch = bytes(arch.parts[arch.data[0]]).decode()
    if arch != "qwen3":
        die("the body GGUF is %s, not qwen3" % arch)
    if "guard.kind" in reader.fields:
        die("the body GGUF already holds guard keys")
    st = model / "model.safetensors"
    header, base = read_safetensors(st)
    E = cfg["hidden_size"]

    writer = gguf.GGUFWriter(args.out, arch)
    for key, field in reader.fields.items():
        if key.startswith("GGUF.") or key == "general.architecture":
            continue
        vtype = field.types[0]
        if vtype == gguf.GGUFValueType.ARRAY:
            sub = field.types[-1]
            if sub == gguf.GGUFValueType.STRING:
                val = [bytes(field.parts[i]).decode("utf-8")
                       for i in field.data]
            else:
                val = [field.parts[i].tolist()[0] for i in field.data]
            writer.add_key_value(key, val, vtype, sub_type=sub)
        elif vtype == gguf.GGUFValueType.STRING:
            writer.add_key_value(
                key, bytes(field.parts[field.data[0]]).decode("utf-8"),
                vtype)
        else:
            writer.add_key_value(key, field.parts[field.data[0]].tolist()[0],
                                 vtype)
    writer.add_string("guard.kind", KIND)
    writer.add_float32("guard.norm_epsilon", float(cfg["rms_norm_eps"]))
    for which, h in HEADS.items():
        p = "guard.%s." % which
        writer.add_array(p + "risk_labels", labels_of(cfg, h["risk_map"]))
        writer.add_array(p + "category_labels",
                         labels_of(cfg, h["category_map"]))
    # The body was converted from the prepared folder, not the snapshot,
    # so the source keys come from the snapshot here.
    for k, v in hf_source.source_keys(path=model).items():
        if k in reader.fields:
            die("the body GGUF already holds " + k)
        writer.add_string(k, v)

    for t in reader.tensors:
        # raw_shape is the byte shape of the data for a quantized type
        # (the writer turns it back into elements), as gguf-py's
        # gguf_new_metadata.py copies tensors.
        writer.add_tensor(t.name, t.data, raw_shape=t.data.shape,
                          raw_dtype=t.tensor_type)
    for which, h in HEADS.items():
        p = "guard.%s." % which
        nr, nc = cfg[h["n_risk"]], cfg[h["n_category"]]
        for part, shape in (("pre", (INNER, E)), ("norm", (INNER,)),
                            ("risk", (nr, INNER)),
                            ("category", (nc, INNER))):
            writer.add_tensor(p + part + ".weight",
                              head_tensor(st, header, base, h[part], shape))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print("wrote %s (%d body tensors + 8 guard tensors)"
          % (args.out, len(reader.tensors)))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--model", required=True, help="HF snapshot dir")
    p.add_argument("--out", required=True, help="new body-only dir")
    a = sub.add_parser("attach")
    a.add_argument("--model", required=True, help="HF snapshot dir")
    a.add_argument("--body", required=True, help="llama.cpp's GGUF")
    a.add_argument("--out", required=True, help="the guard GGUF")
    args = ap.parse_args()
    if args.cmd == "prepare":
        prepare(args)
    else:
        if os.path.exists(args.out):
            die(args.out + " exists")
        attach(args)


if __name__ == "__main__":
    main()
