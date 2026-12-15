"""Ranking metrics shared by source validation and frozen target evaluation."""

import numpy as np


def average_precision(labels, scores) -> float:
    """Non-interpolated AP, advancing recall once per distinct score."""
    y = np.asarray(labels, dtype=bool).reshape(-1)
    s = np.asarray(scores, dtype=float).reshape(-1)
    if y.size != s.size or not np.isfinite(s).all():
        raise ValueError("Expected one finite score per label")
    if not y.any():
        return 0.0

    order = np.argsort(-s, kind="stable")
    sorted_scores = s[order]
    ends = np.flatnonzero(np.r_[sorted_scores[:-1] != sorted_scores[1:], True])
    hits = np.cumsum(y[order])[ends]
    precision = hits / (ends + 1)
    return float(precision @ np.diff(hits, prepend=0) / hits[-1])
