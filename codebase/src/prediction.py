"""Rank an independent species inventory without a reference mechanism."""

from collections import Counter
from numbers import Integral

import numpy as np
import torch

from src.checkpoint import load_model
from src.chemistry.atom_mapping import AtomMapper
from src.data.dataset import canonical, enumerate_equations, load_graphs
from src.models.ranker import make_batch


class ReactionPredictor:
    def __init__(self, model, metadata, device):
        self.model = model.eval()
        self.device = device
        self.limits = (metadata["max_reactants"], metadata["max_products"])
        self.graphs = None

    @classmethod
    def load(cls, checkpoint, device="cpu"):
        model, metadata = load_model(checkpoint, device)
        return cls(model, metadata, device)

    def load_species(self, path, pool=None):
        """Replace the current pool. Omit pool for a standalone species file."""
        self.graphs = load_graphs(path, pool)
        self.mapper = AtomMapper(self.graphs) if self.model.method == "II" else None
        return self

    @torch.inference_mode()
    def _scores(self, equations):
        edits = None
        if self.mapper is not None:
            edits = np.stack([self.mapper.features(eq) for eq in equations])
        scores = self.model(make_batch(self.graphs, equations, edits, self.device)).cpu().numpy()
        if not np.isfinite(scores).all():
            raise FloatingPointError("Model produced nonfinite scores")
        return scores.tolist()

    def rank_reactions(self, top_k=None, *, world=None):
        """Rank by score, then canonical equation. MPI workers return an empty list."""
        if self.graphs is None:
            raise RuntimeError("Call load_species before ranking")
        if top_k is not None and not _positive_integer(top_k):
            raise ValueError("top_k must be a positive integer")
        equations = enumerate_equations(self.graphs, *self.limits)
        # Fixed batches limit memory and keep CPU matmul shapes independent of MPI size.
        rank, size = (world.rank, world.size) if world is not None else (0, 1)
        chunk = 1024
        rows = []
        for start in range(rank * chunk, len(equations), size * chunk):
            block = equations[start:start + chunk]
            rows.extend(zip(block, self._scores(block)))
        if world is not None:
            shards = world.gather(rows)
            if not world.root:
                return []
            rows = [row for shard in shards for row in shard]
        return sorted(rows, key=lambda row: (-row[1], row[0]))[:top_k]

    def score_reaction(self, reactants: dict, products: dict) -> float:
        """Score one balanced net equation, cancelling unchanged participants."""
        if self.graphs is None:
            raise RuntimeError("Call load_species before scoring")
        for side in (reactants, products):
            if not isinstance(side, dict) or not all(_positive_integer(n) for n in side.values()):
                raise ValueError("Use dictionaries of species and positive integer counts")
        r, p = Counter(reactants), Counter(products)
        left, right = r - p, p - r
        sizes = sorted((left.total(), right.total()))
        if not sizes[0] or any(n > cap for n, cap in zip(sizes, sorted(self.limits))):
            raise ValueError("Net side sizes fall outside the checkpoint limits")
        unknown = (left.keys() | right.keys()) - self.graphs.keys()
        if unknown:
            raise ValueError(f"Unknown species: {sorted(unknown)}")
        equation = canonical(left.elements(), right.elements())
        totals = [sum(self.graphs[name].X[:, :3].sum(0) for name in side) for side in equation]
        if not np.array_equal(*totals):
            raise ValueError("Reaction must conserve each element")
        return self._scores([equation])[0]


def _positive_integer(n):
    return isinstance(n, Integral) and not isinstance(n, bool) and n > 0
