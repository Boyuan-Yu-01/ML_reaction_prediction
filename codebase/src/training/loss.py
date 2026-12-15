"""Positive versus unlabeled ranking over the current fitting set."""

import torch
from torch.nn import functional as F


def ranking_loss(scores, positive_mask):
    """Mean logistic loss over all ordered (listed, unlabeled) pairs."""
    if positive_mask.dtype != torch.bool or positive_mask.numel() != scores.numel():
        raise ValueError("Provide one Boolean listed flag per equation")
    scores, mask = scores.reshape(-1), positive_mask.reshape(-1)
    listed, unlabeled = scores[mask], scores[~mask]
    if not listed.numel() or not unlabeled.numel():
        raise ValueError("Ranking requires both listed and unlabeled equations")
    return F.softplus(unlabeled[None, :] - listed[:, None]).mean()
