"""Match frozen global rankings to target reactions, then compare both models."""

import csv
import json
from pathlib import Path

import numpy as np

from src.data.dataset import format_equation
from src.files import write_csv, write_json
from .metrics import average_precision


def _protocol(out, name, ranked, reference, listed, train_species, ks):
    unseen = reference - listed
    known = {r for r in unseen if train_species.issuperset(r[0] + r[1])}
    groups = dict(all=reference, seen=reference & listed, unseen=unseen,
                  known_species=known, new_species=unseen - known)
    names = {r: g for g in ("seen", "known_species", "new_species") for r in groups[g]}
    positions = {r: i for i, (r, _) in enumerate(ranked, 1)}
    stats = {}
    for group, targets in groups.items():
        ranks = [positions[r] for r in targets if r in positions]
        hits = {str(k): sum(rank <= k for rank in ranks) for k in ks}
        stats[group] = {
            "positives": len(targets),
            "hits_at_k": hits,
            "recall_at_k": {k: h / len(targets) if targets else None for k, h in hits.items()},
        }

    # Keep inaccessible reference reactions in the denominator and mark their ranks blank.
    missing = reference - positions.keys()
    ap = None
    if reference:
        labels = [r in reference for r, _ in ranked]
        ap = average_precision(labels, [s for _, s in ranked]) * sum(labels) / len(reference)
    rows = [(positions[r], format_equation(r), s, names.get(r, "unlisted"), int(r in listed))
            for r, s in ranked]
    rows.extend(("", format_equation(r), "", names[r], int(r in listed)) for r in sorted(missing))
    write_csv(out / f"{name}_recovery.csv",
              ["rank", "equation", "score", "group", "source_listed"], rows)
    return dict(candidates=len(ranked), positives=len(reference), average_precision=ap, groups=stats)


def evaluate(out: Path, ranked, reference, listed, train_species, ks, plots=True):
    """Evaluate full retrieval and discovery using the same ordering and scores."""
    if len({r for r, _ in ranked}) != len(ranked):
        raise ValueError("Duplicate equations in the target ranking")
    scores = np.asarray([s for _, s in ranked])
    if not np.isfinite(scores).all() or (np.diff(scores) > 0).any():
        raise ValueError("Expected finite scores sorted in descending order")
    if not ks or min(ks) < 1:
        raise ValueError("At least one positive recall budget is required")
    train_species = set(train_species)
    discovery = [(r, s) for r, s in ranked if r not in listed]
    report = {
        "full": _protocol(out, "full", ranked, reference, listed, train_species, ks),
        "unseen": _protocol(out, "unseen", discovery, reference - listed, listed, train_species, ks),
    }
    write_json(out / "metrics.json", report)
    if plots:
        from .plotting import plot_reports
        plot_reports(out / "figures", {out.name: out}, ks)
    return report


def _target_ranks(directory, protocol):
    with (directory / f"{protocol}_recovery.csv").open(encoding="utf-8", newline="") as f:
        return {row["equation"]: (row["group"], int(row["rank"]) if row["rank"] else None)
                for row in csv.DictReader(f) if row["group"] != "unlisted"}


def compare(outputs: Path, ks, plots=True):
    """Write side-by-side retrieval results and identify hits unique to each model."""
    runs = {m: outputs / f"model_{m}" for m in ("I", "II")}
    out = outputs / "comparison"
    summary, reactions = [], []
    for method, folder in runs.items():
        report = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
        for protocol, section in report.items():
            for group, values in section["groups"].items():
                if not values["positives"]:
                    continue
                for k in ks:
                    summary.append([method, protocol, section["candidates"], section["average_precision"],
                                    group, k, values["positives"], values["hits_at_k"][str(k)],
                                    values["recall_at_k"][str(k)]])
    for protocol in ("full", "unseen"):
        a, b = (_target_ranks(d, protocol) for d in runs.values())
        if a.keys() != b.keys() or any(a[r][0] != b[r][0] for r in a):
            raise ValueError(f"Models have different {protocol} reference sets")
        for k in ks:
            for eq, (group, i) in a.items():
                j = b[eq][1]
                hit_i, hit_ii = i is not None and i <= k, j is not None and j <= k
                if hit_i:
                    hits = "both" if hit_ii else "I_only"
                else:
                    hits = "II_only" if hit_ii else "neither"
                reactions.append([protocol, k, eq, group, i, j, hits])
    write_csv(out / "performance_summary.csv",
              ["method", "protocol", "candidates", "global_ap", "group", "k",
               "positives", "hits", "recall"], summary)
    write_csv(out / "reaction_comparison.csv",
              ["protocol", "k", "equation", "group", "rank_I", "rank_II", "recovered_by"],
              reactions)
    if plots:
        from .plotting import plot_reports
        plot_reports(out, runs, ks)
