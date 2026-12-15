"""Shared entry points for the experiment folders and existing Python callers."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "codebase"))
from src.runner import run, run_study

__all__ = ["run", "run_study", "run_experiment"]


def run_experiment(folder, epochs, folds, seed, lr, *, describe_only=False):
    """Retain the original API for earlier notebooks and scripts."""
    run_study(folder, dict(stage="train", epochs=epochs, folds=folds, seed=seed, learning_rate=lr,
                           device="cpu", fixed_dir="fixed_epochs", summary_file="summary.csv",
                           describe=describe_only))
