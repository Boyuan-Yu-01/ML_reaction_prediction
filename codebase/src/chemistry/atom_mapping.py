"""Exact minimum bond-order edits for C/H/O graphs with monovalent hydrogen."""

from itertools import combinations, permutations
from math import factorial, log1p, perm
from typing import NamedTuple

import numpy as np


_PAIRS = ("HH", "HC", "HO", "CC", "CO", "OO")
_CHANGES = ("break", "form", "decrease", "increase")
FEATURE_NAMES = tuple(f"{p}_{c}" for p in _PAIRS for c in _CHANGES) + ("log1p_sites",)
_BASE = {pair: 4 * i for i, pair in enumerate(_PAIRS)}


class _Side(NamedTuple):
    # Atom order is carbon, oxygen, then hydrogen.
    composition: tuple[int, int, int]
    h2: int
    attached: list[int]
    heavy_bonds: list[list[int]]


def _structure(molecules):
    """Expand every copy with its own atom indices, including explicit H."""
    elements = np.concatenate([mol.X[:, :3] for mol in molecules])
    if not np.isin(elements, (0, 1)).all() or not (elements.sum(1) == 1).all():
        raise ValueError("Atom mapping requires only H, O and C atoms")
    h, o, c = map(int, elements.sum(0))
    order = np.zeros((len(elements), len(elements)), dtype=int)
    offset = 0
    for mol in molecules:
        b = mol.bonds
        if (
            b.shape != (3, len(mol.X), len(mol.X))
            or not np.isin(b, (0, 1)).all()
            or (b.sum(0) > 1).any()
            or b.diagonal(axis1=1, axis2=2).any()
            or not np.array_equal(b, b.transpose(0, 2, 1))
        ):
            raise ValueError("Expected an undirected graph with one order per bond")
        stop = offset + len(mol.X)
        order[offset:stop, offset:stop] = b[0] + 2 * b[1] + 3 * b[2]
        offset = stop

    indices = np.argsort(-elements.argmax(1))
    order = order[np.ix_(indices, indices)]
    n = c + o
    if (order[n:].sum(1) > 1).any():
        raise ValueError("Each H may have at most one single bond")
    return _Side(
        (c, o, h), int(order[n:, n:].sum() // 2),
        order[:n, n:].sum(1).tolist(), order[:n, :n].tolist(),
    )


def _optimal(left, right):
    """Return number of optimal labelled bijections and their mean edit vector."""
    if left.composition != right.composition:
        raise ValueError("Atom mapping requires an element-balanced equation")
    c, o, h = left.composition
    heavy = "C" * c + "O" * o
    pairs = [(i, j, _BASE[heavy[i] + heavy[j]]) for i, j in combinations(range(c + o), 2)]
    keep_h2 = min(left.h2, right.h2)
    # Assign intact H2 molecules and the two possible orientations of each pair.
    pair_ways = perm(max(left.h2, right.h2), keep_h2) * 2**keep_h2
    best, count = float("inf"), 0
    for carbons in permutations(range(c)):
        for oxygens in permutations(range(c, c + o)):
            mapping = carbons + oxygens
            bins = [0] * 24
            bins[0] = left.h2 - keep_h2
            bins[1] = right.h2 - keep_h2

            for i, j, base in pairs:
                old = left.heavy_bonds[i][j]
                new = right.heavy_bonds[mapping[i]][mapping[j]]
                if old != new:
                    if old and new:
                        change = 2 if new < old else 3
                    else:
                        change = 0 if old else 1
                    bins[base + change] += abs(new - old)

            # With fixed heavy atoms, all possible H bonds can be kept independently.
            # Each unmatched H is now free to pair with any remaining destination.
            ways, free = pair_ways, h - 2 * keep_h2
            for i, j in enumerate(mapping):
                a, b = left.attached[i], right.attached[j]
                kept = min(a, b)
                ways *= perm(max(a, b), kept)
                free -= kept
                base = _BASE["H" + heavy[i]]
                bins[base] += a - kept
                bins[base + 1] += b - kept
            ways *= factorial(free)

            cost = sum(bins)
            if cost < best:
                best, count, totals = cost, 0, [0] * 24
            if cost == best:
                count += ways
                for k, value in enumerate(bins):
                    totals[k] += ways * value
    return count, np.array(totals, dtype=np.float64) / count


class AtomMapper:
    """Cache side structures and symmetry factors within a single inventory.

    Two optimal maps give the same edits on fixed reactant indices exactly when
    they differ by a bond-order and element preserving product permutation.
    Each edit list therefore occurs |Aut(products)| times, including swaps of
    identical products. Dividing gives the distinct site count. Equal repetition
    also makes the mean over labelled maps the mean over distinct edit lists.
    """

    def __init__(self, graphs):
        self.graphs = graphs
        self._sides = {}

    def _side(self, names):
        key = tuple(sorted(names))
        if key not in self._sides:
            side = _structure([self.graphs[name] for name in key])
            symmetries, _ = _optimal(side, side)
            self._sides[key] = side, symmetries
        return self._sides[key]

    def features(self, equation):
        """Return forward and reverse features in FEATURE_NAMES order, [2, 25]."""
        left, left_sym = self._side(equation[0])
        right, right_sym = self._side(equation[1])
        count, mean = _optimal(left, right)
        result = np.empty((2, 25), dtype=np.float32)
        result[0, :24] = mean
        # Inverting all bijections swaps break/form and decrease/increase.
        result[1, :24] = mean.reshape(-1, 2)[:, ::-1].ravel()
        result[:, 24] = log1p(count // right_sym), log1p(count // left_sym)
        return result
