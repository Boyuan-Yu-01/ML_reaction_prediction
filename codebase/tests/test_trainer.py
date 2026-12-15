"""Tests of cross-validation splits, refit behavior and loss isolation."""

import numpy as np
import pytest
import torch

from src.models.ranker import ReactionBatch
from src.training.trainer import fit, select_epoch, stratified_folds


def test_stratification():
    labels = np.arange(4312) < 169
    ids = stratified_folds(labels, 5, 42)
    np.testing.assert_array_equal(ids, stratified_folds(labels, 5, 42))
    assert set(ids) == set(range(1, 6))
    for group in (labels, ~labels, np.ones_like(labels)):
        assert np.ptp(np.bincount(ids[group])[1:]) <= 1
    with pytest.raises(ValueError):
        stratified_folds(labels, 170, 42)


def test_epoch_is_selected_by_mean_ap_with_earliest_tie():
    histories = [[{"validation_ap": x} for x in fold]
                 for fold in [[0.9, 0.8, 0.8], [0.1, 0.6, 0.6]]]
    assert select_epoch(histories) == 2


@pytest.mark.parametrize("method", ["I", "II"])
def test_fit_excludes_validation_rows_and_restores_best(monkeypatch, method):
    torch.manual_seed(7)
    batch = ReactionBatch(
        torch.rand(4, 1, 8), torch.zeros(4, 3, 1, 1), torch.ones(4, 1, 1),
        torch.eye(3)[[0, 1, 2, 0]], torch.rand(8, 2, 4),
        torch.rand(8, 2, 25) if method == "II" else None,
    )
    y = np.arange(8) % 2 == 0
    ids = stratified_folds(y, 2, 42)
    opts = dict(fold_ids=ids, architecture={"method": method}, seed=7,
                lr=0.001, weight_decay=0, device="cpu")
    aps = iter([0.75, 0.75, 0.5, 0.8])
    monkeypatch.setattr("src.training.trainer.average_precision", lambda *_: next(aps))
    model, hist = fit(batch, y, fold=1, epochs=3, **opts)
    assert [r["validation_ap"] for r in hist] == [0.75, 0.75, 0.5]
    # Changing only validation labels cannot alter the first gradient update.
    other, _ = fit(batch, y ^ (ids == 1), fold=1, epochs=1, **opts)
    torch.testing.assert_close(model.state_dict(), other.state_dict())
    final, hist = fit(batch, y, fold=0, epochs=3, **opts)
    assert not final.training and len(hist) == 3
    assert all(h["validation_ap"] is None and h["fold"] == "final" for h in hist)
