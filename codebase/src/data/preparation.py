"""Prepare source folds. Construct the target pool only for evaluation."""
from dataclasses import dataclass
from hashlib import sha256
import json

import numpy as np

import config
from .dataset import (canonical, enumerate_equations, fingerprint, format_equation,
                      load_graphs, read_mechanism)
from src.files import write_csv, write_json
from src.training.trainer import stratified_folds


@dataclass
class Pool:
    graphs: dict
    equations: list
    edits: np.ndarray | None = None


@dataclass
class Study:
    train: Pool
    target: Pool
    listed: set
    labels: np.ndarray
    folds: np.ndarray | None
    digest: str


def mechanism_labels(names, cache):
    """Content-addressed Cantera results. Never called for target during preparation."""
    paths = [config.MECHANISMS / f"{name}.yaml" for name in names]
    key = sha256(b"cantera-net-v1")
    for path in paths:
        key.update(sha256(path.read_bytes()).digest())
    file = cache / f"{key.hexdigest()}.json"
    if file.exists():
        return {canonical(*pair) for pair in json.loads(file.read_text())}
    labels = set().union(*(read_mechanism(path) for path in paths))
    write_json(file, sorted(labels))
    return labels


def prepare(directory, n_folds, seed, stage="all"):
    def pool(names):
        graphs = load_graphs(config.SPECIES, names)
        return Pool(graphs, enumerate_equations(graphs, config.MAX_REACTANTS, config.MAX_PRODUCTS))

    if config.TEST_MECHANISM in config.TRAIN_MECHANISMS:
        raise ValueError("The target mechanism cannot also be a training source")
    train = pool(config.TRAIN_MECHANISMS)
    target = pool(config.TEST_MECHANISM) if stage in ("all", "evaluate") else Pool({}, [])
    listed = mechanism_labels(config.TRAIN_MECHANISMS, directory / "training" / "labels")
    if missing := listed.difference(train.equations):
        raise ValueError(f"Training labels outside candidate space: {sorted(missing)[:3]}")
    labels = np.array([r in listed for r in train.equations], dtype=bool)
    key = fingerprint(train.graphs, train.equations)
    digest = sha256(key.encode() + labels.tobytes()).hexdigest()
    if stage == "evaluate":
        return Study(train, target, listed, labels, None, digest)
    folds = stratified_folds(labels, n_folds, seed)
    write_csv(directory / "training" / "candidates.csv", ["equation", "listed", "fold"],
              ((format_equation(r), int(y), f) for r, y, f in zip(train.equations, labels, folds)))
    inventory = {
        "train_species": sorted(train.graphs), "train_candidates": len(train.equations),
        "listed": len(listed), "training_fingerprint": digest, "seed": seed, "folds": n_folds,
    }
    if stage == "all":
        write_csv(directory / "testing" / "candidates.csv", ["equation"],
                  ((format_equation(r),) for r in target.equations))
        inventory.update(target_species=sorted(target.graphs), target_candidates=len(target.equations),
                         remaining=len(set(target.equations) - listed))
    write_json(directory / "inventory.json", inventory)
    return Study(train, target, listed, labels, folds, digest)


def add_edits(study, directory, world, stage="all"):
    from src.chemistry.cache import cached_edits

    if stage in ("prepare", "train", "evaluate"):
        pool = study.target if stage == "evaluate" else study.train
        pool.edits = cached_edits(pool.graphs, pool.equations, directory / "mapping_cache", world)
        return
    graphs = study.train.graphs | study.target.graphs
    equations = sorted(set(study.train.equations).union(study.target.equations))
    table = cached_edits(graphs, equations, directory / "mapping_cache", world)
    locations = {eq: i for i, eq in enumerate(equations)}
    for pool in (study.train, study.target):
        pool.edits = table[[locations[r] for r in pool.equations]]
