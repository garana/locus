"""Loads a SNAC model (snac 1.2.1) with its weights read in torch's
weights-only mode (i#1540).

snac.SNAC.from_pretrained calls torch.load with no weights_only, a full
unpickle on torch below 2.6, and hubertsiuzdak/snac_24khz ships only
pytorch_model.bin. load() runs the same steps (config.json, then the
state dict) with weights_only=True.
"""
import pathlib

import snac as snac_mod
import torch


def load(repo):
    """
    @param repo HuggingFace repo id or local SNAC directory.
    @returns The SNAC model with the checkpoint's weights.
    """
    d = pathlib.Path(repo)
    if d.is_dir():
        cfg, weights = d / "config.json", d / "pytorch_model.bin"
    else:
        from huggingface_hub import hf_hub_download
        cfg = hf_hub_download(repo_id=repo, filename="config.json")
        weights = hf_hub_download(repo_id=repo,
                                  filename="pytorch_model.bin")
    model = snac_mod.SNAC.from_config(str(cfg))
    model.load_state_dict(
        torch.load(weights, map_location="cpu", weights_only=True))
    return model
