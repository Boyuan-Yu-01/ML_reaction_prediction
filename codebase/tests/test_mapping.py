"""Verify the analytic H shortcut against explicit, indexed bond-edit lists."""

from itertools import combinations, permutations, product
from math import log1p
from pathlib import Path

import numpy as np
import pytest

from src.chemistry.atom_mapping import AtomMapper, FEATURE_NAMES


@pytest.fixture
def graphs(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]))
    from species_dataset.load_species import load_graphs
    return load_graphs()


def _expanded(graphs, side):
    elements, bonds = [], {}
    for name in side:
        g = graphs[name]
        offset = len(elements)
        elements.extend("HOC"[i] for i in g.X[:, :3].argmax(1))
        for k, i, j in zip(*np.nonzero(g.bonds)):
            bonds[offset + i, offset + j] = int(k + 1)
    return elements, bonds


def _exhaustive(graphs, left, right):
    """Enumerate all atom bijections, including hydrogen, for a small case."""
    x, a = _expanded(graphs, left)
    y, b = _expanded(graphs, right)
    src = [i for el in "HCO" for i, sym in enumerate(x) if sym == el]
    dest = [permutations(i for i, sym in enumerate(y) if sym == el) for el in "HCO"]
    best = float("inf")
    for groups in product(*dest):
        pi = dict(zip(src, sum(groups, ())))
        edits = []
        for i, j in combinations(range(len(x)), 2):
            old = a.get((i, j), 0)
            new = b.get((pi[i], pi[j]), 0)
            if old != new:
                edits.append((i, j, old, new))
        cost = sum(abs(new - old) for i, j, old, new in edits)
        if cost < best:
            best, count, distinct = cost, 0, set()
        if cost == best:
            count += 1
            distinct.add(tuple(edits))

    result = np.zeros(25)
    for edits in distinct:
        for i, j, old, new in edits:
            pair = "".join(sorted([x[i], x[j]], key="HCO".index))
            kind = "increase" if new > old else "decrease"
            if min(old, new) == 0:
                kind = "form" if new else "break"
            result[FEATURE_NAMES.index(pair + "_" + kind)] += abs(new - old)
    result[:24] /= len(distinct)
    result[24] = log1p(len(distinct))
    return result, count


@pytest.mark.parametrize("equation", [
    (("CH4", "OH"), ("CH3", "H2O")),
    (("CO", "OH"), ("CO2", "H")),
    (("H", "HO2"), ("OH", "OH")),
    (("H2", "O2"), ("OH", "OH")),
    (("CH4", "O2"), ("CO2", "H2", "H2")),
    (("CH2(S)",), ("CH2",)),
    (("C2H", "C2H3"), ("CH", "CH", "H2CC")),  # tied maps with different bins
])
def test_exact_edits(graphs, equation):
    mapper = AtomMapper(graphs)
    actual = mapper.features(equation)
    assert actual.dtype == np.float32
    for i, pair in enumerate([equation, equation[::-1]]):
        expected, _ = _exhaustive(graphs, *pair)
        np.testing.assert_allclose(actual[i], expected)
    np.testing.assert_array_equal(mapper.features(equation[::-1]), actual[::-1])


def test_site_counts_exclude_product_permutations(graphs):
    mapper = AtomMapper(graphs)
    methane = (("CH4", "OH"), ("CH3", "H2O"))
    assert _exhaustive(graphs, *methane)[1] == 48
    both = mapper.features(methane)
    np.testing.assert_allclose(both[:, -1], np.log1p([4, 2]))
    assert both[0, 4] == both[0, 9] == 1 and both[0, :-1].sum() == 2
    co = mapper.features((("CO", "OH"), ("CO2", "H")))
    np.testing.assert_allclose(co[:, -1], np.log1p([1, 2]))
    assert co[0, 8] == co[0, 18] == 1 and co[0, 17] == 2 and co[0, :-1].sum() == 4


def test_permutation_invariance(graphs):
    expected = AtomMapper(graphs).features((("CH4", "OH"), ("CH3", "H2O")))
    ch4 = graphs["CH4"]
    graphs["CH4"] = ch4._replace(X=ch4.X[::-1], bonds=ch4.bonds[:, ::-1, ::-1])
    permuted = AtomMapper(graphs).features((("OH", "CH4"), ("H2O", "CH3")))
    np.testing.assert_array_equal(permuted, expected)


def test_invalid_hydrogens(graphs):
    bonds = graphs["OH"].bonds
    bonds[0], bonds[1] = 0, bonds[0].copy()
    with pytest.raises(ValueError, match="one single bond"):
        AtomMapper(graphs).features((("CO", "OH"), ("CO2", "H")))


def test_unbalanced_or_unsupported(graphs):
    mapper = AtomMapper(graphs)
    with pytest.raises(ValueError, match="balanced"):
        mapper.features((("CH4",), ("CH3",)))
    with pytest.raises(ValueError, match="H, O and C"):
        mapper.features((("N2",), ("O2",)))
