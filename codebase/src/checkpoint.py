"""Portable inference checkpoints containing tensors and simple metadata."""
from pathlib import Path

import torch

from .chemistry.atom_mapping import FEATURE_NAMES
from .data.dataset import SCHEMA
from .models.ranker import ReactionRanker


def save_model(path, model, metadata):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    info = dict(metadata, schema=SCHEMA, edit_features=FEATURE_NAMES if model.method == "II" else ())
    weights = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    tmp = path.with_suffix(".pt.tmp")
    torch.save({"version": 1, "metadata": info, "weights": weights}, tmp)
    tmp.replace(path)


def load_model(path, device="cpu"):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    info = checkpoint["metadata"]
    if checkpoint["version"] != 1 or info["schema"] != SCHEMA:
        raise ValueError("Incompatible checkpoint or species features")
    model = ReactionRanker(**info["architecture"])
    if model.method != info["method"] or (model.method == "II" and info["edit_features"] != FEATURE_NAMES):
        raise ValueError("Checkpoint method or edit features do not match")
    model.load_state_dict(checkpoint["weights"])
    return model.to(device).eval(), info
