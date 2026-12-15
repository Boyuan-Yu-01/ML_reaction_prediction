"""Architecture, symmetry, pooling and loss checks for both methods."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from src.models.ranker import ReactionRanker, make_batch
from src.training.loss import ranking_loss


def molecule(symbols, edges=(), spin=0):
    atoms = np.zeros((len(symbols), 8), dtype=np.float32)
    bonds = np.zeros((3, len(symbols), len(symbols)), dtype=np.float32)
    for i, element in enumerate(symbols):
        atoms[i, "HOC".index(element)] = 1
    for i, j in edges:
        bonds[0, i, j] = bonds[0, j, i] = 1
    return SimpleNamespace(X=atoms, bonds=bonds, spin=np.eye(3, dtype=np.float32)[spin])


GRAPHS = {
    "H": molecule("H", spin=1),
    "OH": molecule("OH", [(0, 1)], spin=1),
    "HO2": molecule("HOO", [(0, 1), (1, 2)], spin=1),
    "H2": molecule("HH", [(0, 1)]),
    "O": molecule("O", spin=2),
}
EQUATIONS = [(("H", "HO2"), ("OH", "OH")), (("H2", "O"), ("H", "OH"))]


@pytest.mark.parametrize("method,width", [("I", 66), ("II", 91)])
def test_symmetric_ranker(method, width):
    torch.manual_seed(42)
    model = ReactionRanker(method)
    edits = np.random.default_rng(2).normal(size=(2, 2, 25)) if method == "II" else None
    batch = make_batch(GRAPHS, EQUATIONS, edits)
    assert model.encode(batch).shape == (len(GRAPHS), 32)
    assert len(model.encoder.messages) == 3
    assert [m.out_features for m in model.encoder.messages] == [32] * 3
    assert [(m.in_features, m.out_features) for m in model.encoder.readout
            if isinstance(m, nn.Linear)] == [(35, 32), (32, 32)]
    assert [(m.in_features, m.out_features) for m in model.scorer
            if isinstance(m, nn.Linear)] == [(width, 64), (64, 32), (32, 1)]

    inputs = []
    hook = model.scorer.register_forward_pre_hook(lambda _, args: inputs.append(args[0]))
    scores = model(batch)
    hook.remove()
    assert scores.shape == (2,)
    assert inputs[0][0, 0, 65].item() == 2
    oh = model.encode(batch)[sorted(GRAPHS).index("OH")]
    torch.testing.assert_close(inputs[0][0, 0, 33:65], 2 * oh)
    if method == "II":
        torch.testing.assert_close(inputs[0][:, :, 66:], batch.edits)
    direct = model.scorer(inputs[0][:, 0])
    reverse = model.scorer(inputs[0][:, 1])
    torch.testing.assert_close(scores, (direct + reverse).flatten() / 2)

    # Reverse sides, molecule order and atoms, and exchange directional features.
    permuted = {**GRAPHS, "HO2": molecule("OOH", [(0, 1), (1, 2)], spin=1)}
    reversed_eqs = [(right[::-1], left[::-1]) for left, right in EQUATIONS]
    swapped = edits[:, ::-1] if edits is not None else None
    torch.testing.assert_close(scores, model(make_batch(permuted, reversed_eqs, swapped)))

    # An unrelated larger species must not affect the embeddings through padding.
    padded = make_batch({**GRAPHS, "CH4": molecule("CHHHH", [(0, i) for i in range(1, 5)])},
                        EQUATIONS, edits)
    torch.testing.assert_close(scores, model(padded))
    ranking_loss(scores, torch.tensor([True, False])).backward()
    for component in (model.encoder.messages, model.encoder.readout, model.scorer):
        grads = [p.grad for p in component.parameters()]
        assert all(g is not None and torch.isfinite(g).all() for g in grads)
        assert any(torch.count_nonzero(g) for g in grads)


def test_loss():
    scores = torch.tensor([3., 1., -3., 2.], requires_grad=True)
    labels = torch.tensor([True, False, True, False])
    differences = np.array([-2., -1., 4., 5.])
    loss = ranking_loss(scores, labels)
    assert loss.item() == pytest.approx(np.logaddexp(0, differences).mean())
    loss.backward()
    assert (scores.grad[labels] < 0).all() and (scores.grad[~labels] > 0).all()
    extreme = torch.tensor([1e4, -1e4])
    assert ranking_loss(extreme, ~labels[:2]).item() == 2e4
    with pytest.raises(ValueError):
        ranking_loss(scores, torch.ones_like(labels))


def test_model_input_contract():
    with pytest.raises(ValueError):
        ReactionRanker("II")(make_batch(GRAPHS, EQUATIONS))
    with pytest.raises(ValueError):
        make_batch(GRAPHS, EQUATIONS, np.zeros((2, 25)))
    with pytest.raises(ValueError):
        ReactionRanker("I")(make_batch(GRAPHS, EQUATIONS, np.zeros((2, 2, 25))))
