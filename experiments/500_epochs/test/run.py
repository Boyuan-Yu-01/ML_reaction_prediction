"""Run python run.py here to score Ethylene_30 with the four saved final models."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from score_ethylene import run

parameters = {
    "folders": ("fixed_epochs", "outputs"),  # Exact 500 epochs, then validation-selected fits.
    "methods": ("I", "II"),          # II includes directional bond changes and multiplicity.
    # Each trained reaction MLP scores both orders. Rank by their mean, highest first.
    # Recall@n = matches among the first n / total reference reactions (217 or 85).
    "recall_k": (100, 200, 500, 1000),  # Both recalls use the same unfiltered top n.
    "device": "cpu",
    "threads": 1,
    "output_dir": "results",         # Relative to this script, separate from training.
    "plot_epochs": (242, 500),       # Actual saved epochs. Use () to skip, or add 452 for Model II.
    "excel": True,                   # Optional report. CSV output always works without Node.
}

run(__file__, parameters)
