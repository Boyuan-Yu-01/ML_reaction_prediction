import csv
import json

import pytest

from src.evaluation.evaluator import compare, evaluate
from src.evaluation.metrics import average_precision


def test_ap_ties_and_validation():
    for y in ([1, 0, 1], [1, 1, 0]):
        assert average_precision(y, [3, 2, 2]) == pytest.approx((1 + 2 / 3) / 2)
    assert average_precision([1, 0, 1], [-1, 1, 0]) == pytest.approx((1 / 2 + 2 / 3) / 2)
    assert average_precision([0, 0], [0, 1]) == 0
    with pytest.raises(ValueError):
        average_precision([1], [float("nan")])


# A is shared, B is source-only, C and D are unseen, E is in neither mechanism.
A, B, C, D, E = [((s,), ("X",)) for s in "ABCDE"]
REF, SOURCE, TRAIN = {A, C, D}, {A, B}, set("ABCX")
KS = (1, 2, 3, 10)


def run(out, equations, plots=False):
    ranked = [(e, -i) for i, e in enumerate(equations)]
    return evaluate(out, ranked, REF, SOURCE, TRAIN, KS, plots)


def test_discovery_reranks_after_all_source_positives_removed(tmp_path):
    metrics = run(tmp_path, [B, A, C, E, D])
    assert json.loads((tmp_path / "metrics.json").read_text()) == metrics
    full, discovery = metrics["full"], metrics["unseen"]
    assert full["candidates"] == 5 and discovery["candidates"] == 3
    assert full["groups"]["seen"]["hits_at_k"]["2"] == 1
    assert full["groups"]["unseen"]["recall_at_k"]["2"] == 0
    assert discovery["groups"]["known_species"]["recall_at_k"]["1"] == 1
    assert discovery["groups"]["new_species"]["recall_at_k"]["2"] == 0
    assert discovery["groups"]["all"]["recall_at_k"]["10"] == 1
    assert discovery["average_precision"] == pytest.approx((1 + 2 / 3) / 2)
    assert discovery["groups"]["seen"]["recall_at_k"]["2"] is None


def test_missing_targets_and_duplicates(tmp_path):
    metrics = run(tmp_path, [A, C])
    assert metrics["full"]["average_precision"] == pytest.approx(2 / 3)
    assert metrics["unseen"]["groups"]["all"]["recall_at_k"]["3"] == 0.5
    with pytest.raises(ValueError, match="Duplicate"):
        run(tmp_path, [A, A])


def test_method_comparison(tmp_path):
    run(tmp_path / "model_I", [A, C, E, D, B])
    run(tmp_path / "model_II", [A, D, E, C, B])
    compare(tmp_path, KS, plots=False)
    with (tmp_path / "comparison/reaction_comparison.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["protocol"] == "unseen" and r["k"] == "1"]
    assert {r["group"]: r["recovered_by"] for r in rows} == {
        "known_species": "I_only", "new_species": "II_only"
    }
