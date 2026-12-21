#!/usr/bin/env python3
"""Makes tests/golden/hidream_o1_edit_refs.u8 (i#1513): HiDream-O1's
reference-image preprocessing with Pillow, as generate_image runs it
(HiDream-ai/HiDream-O1-Image, models/pipeline.py and models/utils.py at
2c2d29ff, imported from --ref): resize_pilimage(image, side, 32) (BOX
halving, then BICUBIC and a center crop), then the condition copy for
the vision tower, calculate_dimensions(384, width / height) with
LANCZOS.

Each case's image is W x H RGB, pixel (x, y, c) =
(x * 3 + y * 5 + c * 101 + (x * y) % 7) % 256. The file holds, per case
in CASES order: the resized image's width and height (uint32), its
bytes (row-major RGB), the condition copy's width and height (uint32)
and the 64-bit FNV-1a of its bytes (resize_lanczos has its own
byte-exact test).

    run-offline.sh hidream scripts/image/make-hidream-edit-image-golden.py \
        --ref HIDREAM_SRC/models

Made with the hidream lock's Pillow 13.0.0, whose resize order locus
follows for HiDream (Pillow::v13, i#1553); the sha256 is printed.
Pillow 12.1.1 gave different bytes (7498 of them).
"""

import argparse
import hashlib
import importlib.util
import pathlib
import struct

import numpy as np
from PIL import Image

# (width, height, side): a plain resize, a BOX halving (500 >= 2 x 192),
# a tall image.
CASES = [(300, 200, 256), (900, 500, 192), (64, 400, 128)]
COND = 384
OUT = (pathlib.Path(__file__).resolve().parent.parent.parent /
       "tests" / "golden" / "hidream_o1_edit_refs.u8")


def fnv1a(b):
    """64-bit FNV-1a of b."""
    h = 0xcbf29ce484222325
    for v in b:
        h = ((h ^ v) * 0x100000001b3) & 0xFFFFFFFFFFFFFFFF
    return h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True,
                    help="the reference's models/ (utils.py) at 2c2d29ff")
    a = ap.parse_args()
    spec = importlib.util.spec_from_file_location(
        "hidream_utils", pathlib.Path(a.ref) / "utils.py")
    utils = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(utils)
    blob = b""
    for w, h, side in CASES:
        x, y, c = np.meshgrid(np.arange(w), np.arange(h), np.arange(3),
                              indexing="xy")
        px = ((x * 3 + y * 5 + c * 101 + (x * y) % 7) % 256).astype(np.uint8)
        img = Image.fromarray(px.transpose(0, 1, 2), "RGB")
        assert img.size == (w, h)
        r = utils.resize_pilimage(img, side, 32)
        cw, ch = utils.calculate_dimensions(COND, r.width / r.height)
        cond = r.resize((cw, ch), resample=Image.LANCZOS)
        blob += struct.pack("<II", r.width, r.height)
        blob += np.asarray(r, np.uint8).tobytes()
        blob += struct.pack("<IIQ", cond.width, cond.height,
                            fnv1a(np.asarray(cond, np.uint8).tobytes()))
        print(w, h, side, "->", r.size, "cond", cond.size)
    OUT.write_bytes(blob)
    print(OUT.name, hashlib.sha256(blob).hexdigest(), len(blob), "bytes")


if __name__ == "__main__":
    main()
