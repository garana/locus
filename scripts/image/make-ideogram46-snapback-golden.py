#!/usr/bin/env python3
"""Makes tests/golden/ideogram46_snapback.bin (i#1552): the Ideogram 4.6
edit post-process diff_snapback (scripts/image/ideogram46_ref/snapback.py,
upstream commit 8d4685d, unchanged) with its defaults, as the reference
pipeline's __call__ runs it, on a synthetic edit.

The inputs come from integer formulas that test_ideogram46_snapback.cpp
recomputes: a W x H reference, and an output that is the reference
shifted by +6 per channel plus noise in [-3, 3], with an inverted
rectangle (the edit). The file holds the result (H x W x 3 bytes), then
the blend weight a of each pixel (H x W float32, the feathered mask the
function blends with), so a mismatch shows whether the mask or the
color match moved.

    run-offline.sh snapback scripts/image/make-ideogram46-snapback-golden.py

Tested with the snapback lock (OpenCV 4.13.0.92, numpy 2.4.2, Pillow
13.0.0; Pillow 12.1.1 gave the same file) on macOS arm64; the sha256
is printed. On x86 Linux (the same lock's Linux wheels) 167 of the
92160 result bytes are off by 1 and the blend weights move by up to
3.9e-6.
"""

import hashlib
import importlib
import pathlib
import sys
import types

import numpy as np
from PIL import Image

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE.parent.parent / "tests" / "golden" / "ideogram46_snapback.bin"
W, H = 192, 160
X0, X1, Y0, Y1 = 60, 130, 50, 110  # the edited rectangle


def reference():
    """The vendored snapback module, found by path (python -I)."""
    pkg = types.ModuleType("ideogram4")
    pkg.__path__ = [str(HERE / "ideogram46_ref")]
    sys.modules["ideogram4"] = pkg
    return importlib.import_module("ideogram4.snapback")


def inputs():
    """@returns (reference, output) H x W x 3 uint8 arrays."""
    y, x, c = np.meshgrid(np.arange(H), np.arange(W), np.arange(3),
                          indexing="ij")
    ref = (x * 7 + y * 13 + c * 50 + ((x * y) >> 5)) & 255
    m = np.uint64(0xFFFFFFFF)
    hsh = ((x.astype(np.uint64) * np.uint64(73856093)) & m) ^ \
          ((y.astype(np.uint64) * np.uint64(19349663)) & m) ^ \
          ((c.astype(np.uint64) * np.uint64(83492791)) & m)
    noise = (hsh % np.uint64(7)).astype(np.int64) - 3
    out = np.clip(ref + 6 + noise, 0, 255)
    edit = (y >= Y0) & (y < Y1) & (x >= X0) & (x < X1)
    out = np.where(edit, 255 - ref, out)
    return ref.astype(np.uint8), out.astype(np.uint8)


def main():
    s = reference()
    ref, out = inputs()
    res = s.diff_snapback(Image.fromarray(out), Image.fromarray(ref))
    # The blend weight: rerun the mask half of diff_snapback.
    import cv2
    d = np.abs(out.astype(np.float32) - ref.astype(np.float32)).mean(-1)
    d = cv2.GaussianBlur(d, (0, 0), s.BLUR)
    core = (d >= s.CHANGE_THRESHOLD).astype(np.uint8)
    dist = cv2.distanceTransform(1 - core, cv2.DIST_L2, 5)
    a = np.clip(1.0 - dist / s.FEATHER, 0.0, 1.0)
    a = (a * a * (3 - 2 * a)).astype("<f4")
    blob = np.asarray(res, np.uint8).tobytes() + a.tobytes()
    OUT.write_bytes(blob)
    print(OUT.name, hashlib.sha256(blob).hexdigest(),
          "core", int(core.sum()), "a>0", int((a > 0).sum()))


if __name__ == "__main__":
    main()
