# Ideogram 4.6 reference modules

Unchanged copies of the reference implementation's modules that the
Ideogram 4.6 golden scripts import (i#1471), so the goldens need no
checkout of the upstream repo (DESIGN.md section 6, i#1540).

- Upstream: https://github.com/ideogram-oss/ideogram4.6
- Commit: 8d4685de27e2ba222dee8c757842c923f4cbb67d
- License: Apache-2.0 (`LICENSE.md`, copied unchanged; upstream has no
  NOTICE file). The model weights are under a separate license, the
  Ideogram 4.6 Non-Commercial license.

| file                    | upstream path                           | sha256                                                           |
|-------------------------|-----------------------------------------|------------------------------------------------------------------|
| modeling_ideogram4_6.py | src/ideogram4/modeling_ideogram4_6.py   | ba1157c8d99c27796f136caaa6a2f3a4a2ba353605ac6129c3bde961fa41085a |
| constants.py            | src/ideogram4/constants.py              | ad63a4ae60061cf5a6f9bafe8756795ca0c33c9776b34ce3b818c94ca2de8757 |
| scheduler.py            | src/ideogram4/scheduler.py              | 834e695f0b2e5f6977edaa16708abe5ad2bff898bf3a3ac966e094e6d6b79e03 |
| sampler_configs.py      | src/ideogram4/sampler_configs.py        | e4ae4e9d934b45219088af5ef4421993f890cf5625fe96acdbef295c23b065a6 |
| autoencoder.py          | src/ideogram4/autoencoder.py            | 1e8dd28d5d3a4b88dceccf417e334e69dab84a785de1997bdfeebaf1c427ff2b |
| latent_norm.py          | src/ideogram4/latent_norm.py            | 10e87017aaf6638350db20022bbe78ebde44d51538278dd3b681d26a4d0869ed |
| snapback.py             | src/ideogram4/snapback.py               | 271d2b5e0ff42d1755bdf55368a480434c40e812c597fc964708cdfe27c9b6da |
| LICENSE.md              | LICENSE.md                              | 43070e2d4e532684de521b885f385d0841030efa2b1a20bafb76133a5e1379c1 |

To re-verify: `shasum -a 256` each file here and compare with the
table, or with the same file at that commit upstream.

The modules import each other as the package `ideogram4`
(`from ideogram4.constants import ...`). The golden scripts register
that package from this folder with importlib, by path, so they also run
under `scripts/pyenv/run-offline.sh` (`python -I`).
