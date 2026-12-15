"""Parameter entry points and compatibility with cluster overrides."""
from pathlib import Path
import sys

import pytest

import config
from src.runner import _options, run, run_study


def test_preview_uses_local_settings_and_leaves_no_outputs(tmp_path, capsys):
    original = config.architecture("II")
    run_study(tmp_path, {"method": "II", "describe": True, "num_gnn_layers": 2,
                         "gnn_hidden_dim": 16, "molecular_embedding_dim": 12,
                         "reaction_mlp_hidden": (40, 20), "epochs": 17})
    text = capsys.readouterr().out
    assert "17 epochs per fold" in text
    assert "8 -> 16 -> 16" in text
    assert "51 -> 40 -> 20 -> 1" in text
    assert "Model I  |" not in text
    assert config.architecture("II") == original
    assert not list(tmp_path.iterdir())


def test_file_defaults_and_cluster_overrides(tmp_path):
    settings = {"method": "both", "epochs": 500, "output_dir": "out", "learning_rate": 0.001}
    local = _options(tmp_path, settings, [])
    assert local.output_dir == tmp_path / "out"
    assert local.epochs == 500 and local.lr == 0.001
    flags = "--method II --epochs 3 --threads 2 --lr 0.004 --mpi --no-plots --output-dir batch"
    job = _options(tmp_path, settings, flags.split())
    assert (job.method, job.epochs, job.threads, job.lr) == ("II", 3, 2, 0.004)
    assert job.mpi and not job.plots and job.output_dir == Path("batch")
    assert settings["epochs"] == 500


def test_import_does_not_launch_training(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["another_script.py"])
    run(tmp_path / "run.py", {"invalid_setting": 1})
    assert not list(tmp_path.iterdir())


def test_unknown_option_rejected_before_writes(tmp_path):
    with pytest.raises(SystemExit):
        run_study(tmp_path, {"epohcs": 1})
    assert not list(tmp_path.iterdir())
