"""Integration checks with the four local mechanisms. Only write to test directories."""
import csv
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import config
from src.data import preparation
from src.data.dataset import canonical, load_graphs
from src.parallel import World
from src.pipeline import ReactionPredictor, run


def test_graph_parity_and_states(monkeypatch):
    monkeypatch.syspath_prepend(str(config.PROJECT))
    from species_dataset import load_species

    expected = load_species.load_graphs(net_reactive_only=True)
    for path in [config.SPECIES, config.SPECIES.with_suffix(".yaml")]:
        graphs = load_graphs(path)
        assert graphs.keys() == expected.keys()
        for name in graphs:
            for actual, ref in zip(graphs[name], expected[name]):
                np.testing.assert_array_equal(actual, ref)
        assert graphs["CO"].bonds[2, 0, 1] == 1
        assert list(graphs["CO"].X[:, 3]) == [-1, 1]
        assert not np.array_equal(graphs["CH2"].spin, graphs["CH2(S)"].spin)


def test_study_end_to_end(tmp_path, monkeypatch):
    """Train both methods from scratch for one epoch, then audit the blind ranking."""
    torch.set_num_threads(1)
    outputs = tmp_path / "outputs"
    cache = tmp_path / "data"
    args = SimpleNamespace(method="both", stage="all", output_dir=outputs, cache_dir=cache,
                           device="cpu", plots=False, lr=0.001, folds=2, seed=7, epochs=1)
    original = preparation.read_mechanism
    seen = []

    def audit(path):
        if path.stem == config.TEST_MECHANISM:
            for m in ["I", "II"]:
                assert (outputs / f"model_{m}/ranked_reactions.csv").exists()
        seen.append(path.stem)
        return original(path)

    monkeypatch.setattr(preparation, "read_mechanism", audit)
    run(args, World())
    assert seen == [*config.TRAIN_MECHANISMS, config.TEST_MECHANISM]
    inventory = json.loads((cache / "inventory.json").read_text())
    assert (len(inventory["train_species"]), len(inventory["target_species"])) == (26, 29)
    assert (inventory["train_candidates"], inventory["listed"]) == (4312, 169)
    assert (inventory["target_candidates"], inventory["remaining"]) == (7275, 7140)
    splits = (cache / "training/candidates.csv").read_bytes()
    for m in ["I", "II"]:
        folder = outputs / f"model_{m}"
        assert (folder / "splits.csv").read_bytes() == splits
        report = json.loads((folder / "metrics.json").read_text())
        assert report["full"]["positives"] == 217
        assert report["full"]["groups"]["seen"]["positives"] == 132
        assert report["unseen"]["positives"] == 85
        assert report["unseen"]["groups"]["known_species"]["positives"] == 6
        assert report["unseen"]["groups"]["new_species"]["positives"] == 79
        predictor = ReactionPredictor.load(folder / "checkpoints/final_model.pt")
        predictor.load_species(config.SPECIES, config.TEST_MECHANISM)
        top = predictor.rank_reactions(10)
        with (folder / "ranked_reactions.csv").open() as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == len({row["equation"] for row in rows}) == 7275
        assert [preparation.format_equation(r) for r, _ in top] == [r["equation"] for r in rows[:10]]
        assert [s for _, s in top] == pytest.approx([float(r["score"]) for r in rows[:10]])

    args.stage, args.seed = "evaluate", 99
    monkeypatch.setattr(config, "RECALL_K", (10, 20))
    run(args, World())
    assert (cache / "training/candidates.csv").read_bytes() == splits
    assert (outputs / "comparison/performance_summary.csv").exists()


def test_net_equations():
    eq = canonical(("H", "H", "CO"), ("CH2O",))
    assert eq == canonical(("CH2O",), ("H", "CO", "H"))
    assert len(eq[0]) <= 2 and len(eq[1]) == 3
