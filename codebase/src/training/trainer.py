"""Independent full-batch fits for source validation and final refitting."""

from copy import deepcopy
import math

import numpy as np
import torch

from src.evaluation.metrics import average_precision
from src.models.ranker import ReactionRanker
from .loss import ranking_loss


def stratified_folds(labels, folds, seed):
    """Assign one-based fold ids to canonical equations, balancing both classes."""
    y = np.asarray(labels, dtype=bool)
    if y.ndim != 1 or folds < 2 or min(y.sum(), (~y).sum()) < folds:
        raise ValueError("Need at least two folds and one example per class per fold")
    rng = np.random.default_rng(seed)
    ids = np.empty(y.size, dtype=np.int64)
    offset = 0
    for group in (y, ~y):
        rows = rng.permutation(np.flatnonzero(group))
        ids[rows] = (np.arange(len(rows)) + offset) % folds + 1
        offset += len(rows)
    return ids


def select_epoch(histories):
    """Choose the earliest epoch with maximal mean AP across validation folds."""
    ap = np.array([[row["validation_ap"] for row in history] for history in histories],
                  dtype=float)
    if ap.size == 0 or not np.isfinite(ap).all():
        raise ValueError("Expected finite validation AP for each fold and epoch")
    return int(ap.mean(axis=0).argmax()) + 1


def _subset(batch, mask):
    """Share the species inventory, selecting only the requested equations."""
    rows = torch.as_tensor(mask, device=batch.stoich.device)
    edits = None if batch.edits is None else batch.edits[rows]
    return batch._replace(stoich=batch.stoich[rows], edits=edits)


def fit(batch, labels, fold_ids, fold, architecture, epochs, lr, seed, weight_decay, device):
    """Restore the best validation weights for a CV fold. Fold 0 refits all rows."""
    y = np.asarray(labels, dtype=bool)
    if y.shape != (len(batch.stoich),) or epochs < 1 or fold < 0:
        raise ValueError("Check the label count, epoch count and fold index")
    if fold:
        held_out = np.asarray(fold_ids) == fold
        if held_out.shape != y.shape or np.unique(y[held_out]).size < 2:
            raise ValueError("Validation fold must contain both classes")
        train, valid = _subset(batch, ~held_out), _subset(batch, held_out)
        positive = torch.as_tensor(y[~held_out], device=device)
    else:
        train, positive = batch, torch.as_tensor(y, device=device)

    torch.manual_seed(int(seed + fold))
    model = ReactionRanker(**architecture).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    history, best_ap = [], -1.0
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = ranking_loss(model(train), positive)
        value = loss.item()
        if not math.isfinite(value):
            raise FloatingPointError(f"Nonfinite loss at fold {fold}, epoch {epoch}")
        loss.backward()
        optimizer.step()

        ap = None
        if fold:
            model.eval()
            with torch.no_grad():
                ap = average_precision(y[held_out], model(valid).cpu().numpy())
            if ap > best_ap:
                best_ap = ap
                best_state = deepcopy(model.state_dict())
        history.append(dict(fold=fold or "final", epoch=epoch, train_loss=value,
                            validation_ap=ap))

    if fold:
        model.load_state_dict(best_state)
    return model.eval(), history
