#!/usr/bin/env python3
"""Makes tests/golden/hidream_o1_unipc.f32 (i#1487): HiDream-O1-Image's
scheduler loop, as models/pipeline.py's generate_image drives it for the
full model (FlowUniPCMultistepScheduler from models/fm_solvers_unipc.py,
STEPS steps, shift SHIFT, guidance GUIDANCE), on a fake model, so no
weights are needed and the test checks the sampler alone.

The fake model's x0 predictions at step k (float32, exact IEEE ops, so
C++ computes the same values):
    cond   = z * 0.5 / (1 + |z| * 0.125) + 0.02 k
    uncond = z * 0.25 / (1 + |z| * 0.125) - 0.01 k
The start z: N values qwen_tiny::lcg from seed SEED, x 4 x NOISE, in
BF16. Each step as the pipeline: t-independent fake model, v = (x0 - z)
/ max(T / 1000, 0.001), CFG, step with -v, z to BF16.

The file holds the STEPS + 1 sigmas, the STEPS timesteps (as floats),
then the final z (N floats).

    run-offline.sh hidream scripts/image/make-hidream-sampler-golden.py \
        --ref DIR

DIR: a HiDream-ai/HiDream-O1-Image checkout at 2c2d29ff (its models/
directory, holding fm_solvers_unipc.py). The sha256 is printed.
"""

import argparse
import hashlib
import importlib.util
import pathlib

import numpy as np
import torch

STEPS, SHIFT, GUIDANCE, NOISE, SEED, N = 50, 3.0, 5.0, 8.0, 99, 64
GOLDEN = (pathlib.Path(__file__).resolve().parent.parent.parent /
          "tests" / "golden")


def lcg(state, n):
    """qwen_tiny::lcg: n values in [-0.25, 0.25), and the new state."""
    out = np.empty(n, np.float32)
    for i in range(n):
        state = (state * 1664525 + 1013904223) & 0xFFFFFFFF
        out[i] = np.float32((state >> 8) / 16777216.0 - 0.5) * \
            np.float32(0.5)
    return out, state


def load_scheduler(ref):
    path = pathlib.Path(ref) / "fm_solvers_unipc.py"
    if not path.exists():
        path = pathlib.Path(ref) / "models" / "fm_solvers_unipc.py"
    spec = importlib.util.spec_from_file_location("fm_solvers_unipc", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.FlowUniPCMultistepScheduler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    a = ap.parse_args()
    Sched = load_scheduler(a.ref)
    # build_scheduler("default"): no timesteps_list.
    sched = Sched(use_dynamic_shifting=False, shift=SHIFT)
    sched.set_timesteps(STEPS, device="cpu")

    x, _ = lcg(SEED, N)
    z = (torch.from_numpy(x) * 4 * NOISE).to(torch.bfloat16).view(1, N)
    for k, step_t in enumerate(sched.timesteps):
        sigma = (step_t.float() / 1000.0).to(torch.float32).clamp_min(0.001)
        zf = z.to(torch.float32)
        den = 1 + zf.abs() * 0.125
        xc = zf * 0.5 / den + 0.02 * k
        xu = zf * 0.25 / den - 0.01 * k
        vc = (xc - zf) / sigma
        vu = (xu - zf) / sigma
        v = vu + GUIDANCE * (vc - vu)
        z = sched.step((-v).float(), step_t.to(torch.float32), zf,
                       return_dict=False)[0].to(torch.bfloat16)

    blob = np.concatenate([
        sched.sigmas.numpy().astype(np.float32),
        sched.timesteps.numpy().astype(np.float32),
        z.float().view(-1).numpy()]).astype("<f4")
    data = blob.tobytes()
    out = GOLDEN / "hidream_o1_unipc.f32"
    out.write_bytes(data)
    print(out.name, hashlib.sha256(data).hexdigest(), "values", blob.size,
          "timesteps", sched.timesteps[:4].tolist(), "...",
          sched.timesteps[-3:].tolist())


if __name__ == "__main__":
    main()
