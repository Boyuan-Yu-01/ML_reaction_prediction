"""Public inference API and CSV behavior using real molecular graphs."""

import csv
import json
from pathlib import Path

import pytest
import torch

from predict import main
from src.checkpoint import save_model
from src.data.dataset import canonical
from src.models.ranker import ReactionRanker
from src.prediction import ReactionPredictor

SPECIES = Path(__file__).resolve().parents[2] / "species_dataset" / "species.json"


def checkpoint(tmp_path, method, ties=False):
    torch.manual_seed(3)
    model = ReactionRanker(method)
    if ties:
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()
    path = tmp_path / "model.pt"
    save_model(path, model, dict(method=method, architecture={"method": method},
                                 max_reactants=2, max_products=3))
    return path


@pytest.mark.parametrize("method", ["I", "II"])
def test_prediction(tmp_path, method):
    known = json.loads(SPECIES.read_text())["species"]
    file = tmp_path / "new.json"
    inventory = {s: known[s] for s in ("CH4", "OH", "CH3", "H2O", "H", "O")}
    file.write_text(json.dumps({"species": inventory}))
    predictor = ReactionPredictor.load(checkpoint(tmp_path, method))
    with pytest.raises(RuntimeError):
        predictor.rank_reactions()
    predictor.load_species(file)
    ranked = predictor.rank_reactions()
    assert ranked == sorted(ranked, key=lambda r: (-r[1], r[0]))
    assert predictor.rank_reactions(2) == ranked[:2]
    score = pytest.approx(dict(ranked)[canonical(("CH4", "OH"), ("CH3", "H2O"))], abs=1e-6)
    assert predictor.score_reaction({"CH4": 1, "OH": 1}, {"CH3": 1, "H2O": 1}) == score
    assert predictor.score_reaction({"CH3": 1, "H2O": 1, "M": 1},
                                    {"CH4": 1, "OH": 1, "M": 1}) == score
    for r, p in [({"H": 2}, {"O": 1}), ({"H2": 1}, {"H": 2}), ({"CH4": 0}, {"O": 1}),
                 ({"H": 4, "O": 2}, {"H2O": 2}), ({"H": True}, {"OH": 1})]:
        with pytest.raises(ValueError):
            predictor.score_reaction(r, p)


def test_cli_and_ties(tmp_path):
    path = checkpoint(tmp_path, "I", ties=True)
    out = tmp_path / "output" / "ranking.csv"
    main(["--checkpoint", str(path), "--species", str(SPECIES), "--pool", "LiDryer",
          "--top-k", "3", "--output", str(out)])
    with out.open() as f:
        rows = list(csv.DictReader(f))
    assert [row["rank"] for row in rows] == ["1", "2", "3"]
    assert all(float(row["score"]) == 0 for row in rows)
    ranked = ReactionPredictor.load(path).load_species(SPECIES, "LiDryer").rank_reactions()
    assert ranked == sorted(ranked)
