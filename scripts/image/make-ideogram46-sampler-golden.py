#!/usr/bin/env python3
"""Makes tests/golden/ideogram46_sampler.f32 (i#1545): the Ideogram 4.6
dev schedule, as the reference pipeline's __call__ builds it
(scripts/image/ideogram46_ref, upstream commit 8d4685d, unchanged):
get_schedule_for_resolution((height, width)) with the V4_6_TURBO_12
preset's mu, std and alpha, evaluated at make_step_intervals(steps),
for each CASES entry. The file holds, case by case, the steps + 1
times sched(u_k), k = 0..steps (float32). The loop steps from
k = steps down to 0: t = sched(u[i + 1]), s = sched(u[i]),
z += v (s - t).

    run-offline.sh qwen21 scripts/image/make-ideogram46-sampler-golden.py

Tested with the qwen21 lock (torch 2.15.0); the sha256 is printed.
"""

import hashlib
import importlib
import pathlib
import sys
import types

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE.parent.parent / "tests" / "golden" / "ideogram46_sampler.f32"
CASES = ((12, 1024, 1024), (12, 512, 768), (4, 256, 256))  # steps, h, w


def reference():
    """The vendored modules as the package `ideogram4`, found by path
    (no sys.path entry, so python -I works)."""
    pkg = types.ModuleType("ideogram4")
    pkg.__path__ = [str(HERE / "ideogram46_ref")]
    sys.modules["ideogram4"] = pkg
    return (importlib.import_module("ideogram4.scheduler"),
            importlib.import_module("ideogram4.sampler_configs"))


def main():
    s, c = reference()
    p = c.PRESETS_4_6["V4_6_TURBO_12"]
    out = []
    for steps, h, w in CASES:
        sched = s.get_schedule_for_resolution(
            (h, w), known_mean=p.mu, std=p.std, alpha=p.alpha)
        u = s.make_step_intervals(steps)
        out.append(np.array([float(sched(u[k].unsqueeze(0)).item())
                             for k in range(steps + 1)], np.float32))
    blob = np.concatenate(out).astype("<f4").tobytes()
    OUT.write_bytes(blob)
    print(OUT.name, hashlib.sha256(blob).hexdigest(), out[0])


if __name__ == "__main__":
    main()
