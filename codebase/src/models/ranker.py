"""Full-batch, direction-invariant scoring for Models I and II."""

from typing import NamedTuple

import numpy as np
import torch
from torch import nn

from .molecular_encoder import MolecularEncoder, mlp


class ReactionBatch(NamedTuple):
    atoms: torch.Tensor
    bonds: torch.Tensor
    valid: torch.Tensor
    spin: torch.Tensor
    stoich: torch.Tensor         # [equations, 2 sides, species]
    edits: torch.Tensor | None   # [equations, 2 directions, 25]


def make_batch(graphs, equations, edits=None, device="cpu"):
    """Pack constant inputs once. Repeated names encode stoichiometric coefficients."""
    if not graphs:
        raise ValueError("A reaction batch needs at least one species")
    index = {name: i for i, name in enumerate(sorted(graphs))}
    s, n = len(graphs), max(len(g.X) for g in graphs.values())
    atoms = np.zeros((s, n, 8), dtype=np.float32)
    bonds = np.zeros((s, 3, n, n), dtype=np.float32)
    valid = np.zeros((s, n, 1), dtype=bool)
    spin = np.empty((s, 3), dtype=np.float32)
    for name, i in index.items():
        g = graphs[name]
        m = len(g.X)
        atoms[i, :m], bonds[i, :, :m, :m] = g.X, g.bonds
        valid[i, :m], spin[i] = True, g.spin

    stoich = np.zeros((len(equations), 2, s), dtype=np.float32)
    for i, (left, right) in enumerate(equations):
        for j, side in enumerate((left, right)):
            for name in side:
                stoich[i, j, index[name]] += 1

    if edits is not None:
        if np.shape(edits) != (len(equations), 2, 25):
            raise ValueError("Expected 25 edit features per equation and direction")
        edits = torch.as_tensor(np.ascontiguousarray(edits), dtype=torch.float32, device=device)
    tensors = (torch.as_tensor(a, device=device) for a in (atoms, bonds, valid, spin, stoich))
    return ReactionBatch(*tensors, edits)


class ReactionRanker(nn.Module):
    """Use one reaction MLP for both orders. The final score is a raw logit."""

    def __init__(self, method, hidden=32, layers=3, embedding=32,
                 molecular_hidden=(32,), reaction_hidden=(64, 32)):
        super().__init__()
        if method not in ("I", "II"):
            raise ValueError("Choose method I or II")
        if min(hidden, layers, embedding, *molecular_hidden, *reaction_hidden) < 1:
            raise ValueError("Layer widths and message-passing depth must be positive")
        self.method = method
        self.encoder = MolecularEncoder(hidden, layers, embedding, molecular_hidden)
        width = 2 * (embedding + 1) + (25 if method == "II" else 0)
        self.scorer = mlp((width, *reaction_hidden, 1))

    def encode(self, batch):
        """One learned embedding per species in sorted name order."""
        return self.encoder(batch.atoms, batch.bonds, batch.valid, batch.spin)

    def forward(self, batch):
        if (batch.edits is not None) != (self.method == "II"):
            raise ValueError("Only Model II requires directional edit features")
        # A trailing 1 per species yields the molecule count in the same matmul.
        species = nn.functional.pad(self.encode(batch), (0, 1), value=1.0)
        sides = batch.stoich @ species
        features = [sides, sides.flip(1)]
        if batch.edits is not None:
            features.append(batch.edits)
        scores = self.scorer(torch.cat(features, dim=-1))
        return scores.squeeze(-1).mean(dim=1)
