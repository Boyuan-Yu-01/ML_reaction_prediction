"""Make the shared study runner available when launched from this directory."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from epoch_study import run

__all__ = ["run"]
