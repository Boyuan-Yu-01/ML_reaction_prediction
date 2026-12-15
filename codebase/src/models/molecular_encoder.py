"""Species encoder shared across every molecular copy on both sides."""

import torch
from torch import nn


def mlp(widths):
    """ReLU between affine layers, linear output."""
    layers = []
    for i, (a, b) in enumerate(zip(widths, widths[1:])):
        if i:
            layers.append(nn.ReLU())
        layers.append(nn.Linear(a, b))
    return nn.Sequential(*layers)


class MolecularEncoder(nn.Module):
    def __init__(self, hidden, layers, embedding, molecular_hidden):
        super().__init__()
        # Separate weight blocks for self, single, double and triple bonds.
        self.messages = nn.ModuleList(
            nn.Linear(4 * (8 if i == 0 else hidden), hidden) for i in range(layers)
        )
        self.readout = mlp((hidden + 3, *molecular_hidden, embedding))

    def forward(self, atoms, bonds, valid, spin):
        x = atoms
        for layer in self.messages:
            # [species, bond type, atom, feature] -> one row per atom.
            neighbors = (bonds @ x[:, None]).transpose(1, 2).flatten(2)
            x = layer(torch.cat((x, neighbors), dim=-1)).relu()
        pooled = (x * valid).sum(dim=1)  # Exclude padded atoms, including their biases.
        return self.readout(torch.cat((pooled, spin), dim=-1))
