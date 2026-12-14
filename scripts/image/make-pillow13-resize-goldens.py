#!/usr/bin/env python3
"""Makes tests/golden/image_input/p13_<filter>_<W>x<H>.rgb (i#1553):
Pillow 13's Image.resize((W, H), <filter>) of src.png (the
make-image-goldens.py pattern, 61 x 37), RGB bytes, row-major.

Pillow 13 runs the vertical pass first when the height shrinks by more
than twice as many pixels as the width (Resample.c,
ImagingResampleInner); Pillow 12 and earlier always run the horizontal
pass first. Each pass rounds to bytes, so the two differ. The sizes here
take the vertical-first path; the older goldens (resize_*, lanczos_*)
take the horizontal-first one, which both versions share.

    run-offline.sh qwen21 scripts/image/make-pillow13-resize-goldens.py

Tested with the qwen21 lock (Pillow 13.0.0); the sha256 of each file is
printed.
"""

import hashlib
import pathlib

import PIL
from PIL import Image

OUT = (pathlib.Path(__file__).resolve().parents[2] / "tests" / "golden" /
       "image_input")
SIZES = [(57, 20), (59, 30)]
FILTERS = {"bicubic": Image.Resampling.BICUBIC,
           "lanczos": Image.Resampling.LANCZOS,
           "bilinear": Image.Resampling.BILINEAR}


def main():
    assert PIL.__version__.startswith("13."), PIL.__version__
    src = Image.open(OUT / "src.png").convert("RGB")
    assert src.size == (61, 37), src.size
    for name, f in FILTERS.items():
        for w, h in SIZES:
            # Pillow 13's rule for the vertical-first pass.
            assert h < src.height and src.height - h > (src.width - w) * 2
            blob = src.resize((w, h), f).tobytes()
            path = OUT / f"p13_{name}_{w}x{h}.rgb"
            path.write_bytes(blob)
            print(path.name, hashlib.sha256(blob).hexdigest())


if __name__ == "__main__":
    main()
