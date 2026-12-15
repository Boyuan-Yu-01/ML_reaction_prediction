"""Validate the project graph schema and build balanced, direction-free equations."""
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations_with_replacement
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np


class MolecularGraph(NamedTuple):
    X: np.ndarray
    bonds: np.ndarray
    spin: np.ndarray


Equation = tuple[tuple[str, ...], tuple[str, ...]]
SCHEMA = {
    "node_features": ["is_H", "is_O", "is_C", "formal_charge", "radical_electrons",
                      "lone_pairs", "degree_over_4", "bond_order_sum_over_4"],
    "edge_features": ["single", "double", "triple"],
    "spin_features": ["singlet", "doublet", "triplet"],
}


def _graph(row):
    # The same dense inputs as species_dataset/load_species.py, also for a
    # standalone prediction pool without a mechanisms or sources section.
    row = row.get("train_input_representation", row)
    x = np.asarray(row["X"], dtype=np.float32)
    spin = np.asarray(row["spin_one_hot"], dtype=np.float32)
    n = len(x)
    if not n or x.shape != (n, 8) or not np.isfinite(x).all():
        raise ValueError("Expected eight finite features per atom")
    if spin.shape != (3,):
        raise ValueError("Expected three spin indicators")
    for one_hot in (x[:, :3], spin):
        if not np.isin(one_hot, (0, 1)).all() or not (one_hot.sum(-1) == 1).all():
            raise ValueError("Expected one-hot H/O/C elements and spin")
    symbols = ["HOC"[i] for i in x[:, :3].argmax(1)]
    if row.get("symbols", symbols) != symbols:
        raise ValueError("Inconsistent element channels")
    edge = np.asarray(row["edge_index"])
    attr = np.asarray(row["edge_attr"], dtype=np.float32).reshape(-1, 3)
    if (edge.shape != (2, len(attr)) or (edge.size and edge.dtype.kind not in "iu")
            or (edge < 0).any() or (edge >= n).any() or (edge[0] == edge[1]).any()
            or not np.isin(attr, (0, 1)).all() or not (attr.sum(1) == 1).all()):
        raise ValueError("Invalid directed bonds")
    bonds = np.zeros((3, n, n), dtype=np.float32)
    src, dst = edge.astype(int)
    bonds[:, src, dst] = attr.T
    if bonds.sum() != len(attr) or not np.array_equal(bonds, bonds.transpose(0, 2, 1)):
        raise ValueError("Each bond must appear once in each direction")
    return MolecularGraph(x, bonds, spin)


def load_graphs(path, pool=None):
    """Read a JSON/YAML species inventory. Exclude the inert N2 collider."""
    path = Path(path)
    if path.suffix.lower() in {".yml", ".yaml"}:
        from ruamel.yaml import YAML
        data = YAML(typ="safe").load(path.read_text(encoding="utf-8"))
    else:
        data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema_version", 1) != 1 or any(data.get(k, v) != v for k, v in SCHEMA.items()):
        raise ValueError("Unexpected species feature order or schema")
    wanted = {pool} if isinstance(pool, str) else set(pool or ())
    graphs = {}
    found = set()
    for name, row in data["species"].items():
        selected = wanted.intersection(row.get("mechanisms", ()))
        found.update(selected)
        if name == "N2" or (wanted and not selected):
            continue
        try:
            graphs[name] = _graph(row)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid graph for {name}: {exc}") from exc
    if not graphs or wanted - found:
        raise ValueError(f"Empty species set or missing inventories: {sorted(wanted - found)}")
    return graphs


def canonical(left, right) -> Equation:
    """Coefficients are repeated names. Sort both sides and the side pair."""
    a, b = sorted((tuple(sorted(left)), tuple(sorted(right))))
    # Display three-molecule sides on the right.
    return (b, a) if len(a) > len(b) and len(a) > 2 else (a, b)


def format_equation(equation):
    def side_text(side):
        return " + ".join(f"{n} {name}" if n > 1 else name for name, n in Counter(side).items())
    return " <=> ".join(map(side_text, equation))


def enumerate_equations(graphs, max_reactants=2, max_products=3):
    counts = {s: g.X[:, :3].sum(0).astype(int).tolist() for s, g in graphs.items()}
    groups = defaultdict(list)
    small, large = sorted((max_reactants, max_products))
    equations = []
    for size in range(1, large + 1):
        for side in combinations_with_replacement(sorted(graphs), size):
            totals = tuple(map(sum, zip(*(counts[s] for s in side))))
            members = set(side)
            for other in groups[totals]:
                if members.isdisjoint(other):
                    equations.append(canonical(side, other))
            if size <= small:
                groups[totals].append(side)
    # Split order is independent of the displayed equation orientation.
    return sorted(equations, key=sorted)


def read_mechanism(path):
    """Only training calls and post-ranking evaluation may read reaction labels."""
    import cantera as ct

    gas = ct.Solution(str(Path(path).resolve()), "gas", transport_model=None)
    net = gas.product_stoich_coeffs - gas.reactant_stoich_coeffs
    if not np.array_equal(net, net.round()):
        raise ValueError(f"Fractional stoichiometry in {path}")
    equations = set()
    for column in net.astype(int).T:
        sides = ([], [])
        for name, value in zip(gas.species_names, column):
            if value:
                sides[int(value > 0)].extend([name] * abs(value))
        if all(sides):
            equations.add(canonical(*sides))
    return equations


def fingerprint(graphs, equations):
    key = sha256(json.dumps(equations).encode())
    for name in sorted(graphs):
        key.update(name.encode())
        for data in graphs[name]:
            key.update(data.tobytes())
    return key.hexdigest()
