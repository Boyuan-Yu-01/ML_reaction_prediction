"""Load the species dataset as dense NumPy inputs, keyed by mechanism label."""
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np

DEFAULT_FILE = Path(__file__).with_name("species.json")


class MolecularGraph(NamedTuple):
    X: np.ndarray       # [atoms, 8]
    bonds: np.ndarray   # [single/double/triple, atoms, atoms]
    spin: np.ndarray    # [singlet, doublet, triplet]


def dense_inputs(record):
    """Convert a JSON or YAML species record with bonds in both directions."""
    record = record.get("train_input_representation", record)
    X = np.asarray(record["X"], dtype=np.float32)
    src, dst = np.asarray(record["edge_index"], dtype=np.int64)
    attr = np.asarray(record["edge_attr"], dtype=np.float32).reshape(-1, 3)
    spin = np.asarray(record["spin_one_hot"], dtype=np.float32)
    if X.shape != (len(record["symbols"]), 8) or spin.shape != (3,):
        raise ValueError("Unexpected node or spin feature shape")
    if len(src) != len(dst) or len(src) != len(attr):
        raise ValueError("Inconsistent edge counts")
    bonds = np.zeros((3, len(X), len(X)), dtype=np.float32)
    bonds[:, src, dst] = attr.T
    return MolecularGraph(X, bonds, spin)


def load_graphs(mechanisms=None, *, net_reactive_only=False, path=DEFAULT_FILE):
    """Read JSON (default) or YAML (via PyYAML) and select mechanism inventories."""
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() in (".yaml", ".yml"):
        try:
            import yaml
        except ModuleNotFoundError as exc:
            raise ImportError("Reading species.yaml requires PyYAML. The default species.json needs only NumPy.") from exc
        data = yaml.safe_load(text)
    else:
        data = json.loads(text)
    if data["schema_version"] != 1:
        raise ValueError("Unsupported species schema")
    available = set(data["sources"]["mechanisms"])
    if mechanisms is None:
        selected = available
    elif isinstance(mechanisms, str):
        selected = {mechanisms}
    else:
        selected = set(mechanisms)
    if selected - available:
        raise ValueError(f"Unknown mechanisms: {sorted(selected - available)}")
    return {
        name: dense_inputs(record)
        for name, record in data["species"].items()
        if selected.intersection(record["mechanisms"])
        and (record["net_reactive"] or not net_reactive_only)
    }
