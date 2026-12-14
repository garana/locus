# Janus reference package

Unchanged copies of the `janus` package of the Janus repository, which
the Janus scripts import (convert-janus-vq16.py, make-janus-goldens.py,
make-image-goldens.py), so they need no checkout (i#1540). The scripts
put this folder first on `sys.path` by absolute path, so they also run
under `scripts/pyenv/run-offline.sh` (`python -I`), with the janus lock.

- Upstream: https://github.com/deepseek-ai/Janus
- Commit: 1daa72fa409002d40931bd7b36a9280362469ead
- License: MIT (`LICENSE-CODE`, copied unchanged). The Janus-Pro
  weights are under a separate license, the DeepSeek Model License.
- `janus/__init__.py` patches `collections` on Python 3.10 and later,
  so `attrdict` 2.0.1 (in the lock) imports there.

| file                                 | sha256                                                           |
|--------------------------------------|------------------------------------------------------------------|
| LICENSE-CODE                         | 6e4c38e1172f42fdbff13edf9a7a017679fb82b0fde415a3e8b3c31c6ed4a4e4 |
| janus/__init__.py                    | 3790984df4c51224d3ee6acdaeb1934b2bc339590654ede913f7d69bcba0700c |
| janus/models/__init__.py             | 81526804aa517e7cbac3f4294eb4e1fe20aa52d54964bb9cb737cf42af9d283c |
| janus/models/clip_encoder.py         | cb0c56afa47b3b810d9d5694e8240cb1e0ddb11b697c1740161a632ec5febee3 |
| janus/models/image_processing_vlm.py | 364deb2b4782c25fa1a1878eaefd62886ed9bf72a5645176000cd55cddb0453d |
| janus/models/modeling_vlm.py         | 3a676a7e373bb30f35f15f681ff1b03246f562fa33e31bd709340202bae4341f |
| janus/models/processing_vlm.py       | e506b5bec2dd4f28d77f4430374cd307bf5e1892a464c291dcb3d62eda4de17e |
| janus/models/projector.py            | 0573f1e238f88c80dd658649fe6a374a6ce06930150bb07140cb94d701337480 |
| janus/models/siglip_vit.py           | 4195dcbb4b57faaed56584aba8523e4d555b9d25d80856ebccfa023d4f39b2fe |
| janus/models/vq_model.py             | a1328dfcad344170342528cfc3aeba7ade7f990ef4b7f0025d658b6e09f9f8ad |
| janus/utils/__init__.py              | bbc0bef9e809313fc30e6d091b77eb5c649034dbfa71f200ba63e1821ce4c619 |
| janus/utils/conversation.py          | e1e201df4b480b34b4c6f442b91321dd27b6fcf22c5c91e44e5624283a9b539b |
| janus/utils/io.py                    | 28d583b56f3ac84d76a0ebbac02850eb3d58e6ff4c6a19e483891ea0c7c627c1 |

To re-verify: `shasum -a 256` each file here and compare with the
table, or with the same file at that commit upstream.
