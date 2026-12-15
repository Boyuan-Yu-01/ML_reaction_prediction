"""Orchestrate preparation, independent fitting, blind ranking and evaluation."""
from copy import copy
from datetime import datetime, timezone

import numpy as np
import torch

import config
from src.checkpoint import load_model
from src.chemistry.atom_mapping import FEATURE_NAMES
from src.data.dataset import format_equation
from src.data.preparation import add_edits, mechanism_labels, prepare
from src.evaluation.evaluator import compare, evaluate
from src.files import write_csv
from src.models.ranker import make_batch
from src.prediction import ReactionPredictor
from src.training.experiment import train
from src.study import fixed_refit, refit_needed, summarize

__all__ = ["ReactionPredictor", "run"]


def _export_edits(path, pool):
    write_csv(path, ["equation", "direction", *FEATURE_NAMES],
              ((format_equation(eq), direction, *values)
               for eq, pair in zip(pool.equations, pool.edits)
               for direction, values in zip(("forward", "reverse"), pair)))


@torch.inference_mode()
def rank_target(out, study, method, device):
    """Restore the actual final checkpoint and save scores before target matching."""
    model, info = load_model(out / "checkpoints" / "final_model.pt", device)
    if model.method != method or info["training_fingerprint"] != study.digest:
        raise ValueError("Checkpoint method or training data mismatch")
    pool = study.target
    batch = make_batch(pool.graphs, pool.equations, pool.edits if method == "II" else None, device)
    scores = model(batch).cpu().numpy()
    if not np.isfinite(scores).all():
        raise FloatingPointError("Nonfinite target scores")
    ranked = sorted(zip(pool.equations, scores.tolist()), key=lambda pair: (-pair[1], pair[0]))
    write_csv(out / "ranked_reactions.csv", ["rank", "equation", "score"],
              ((i, format_equation(eq), s) for i, (eq, s) in enumerate(ranked, 1)))
    vectors = model.encode(batch).cpu().numpy()
    write_csv(out / "molecular_embeddings.csv", ["species", *[f"h{i}" for i in range(vectors.shape[1])]],
              ((s, *row) for s, row in zip(sorted(pool.graphs), vectors)))
    if method == "II":
        _export_edits(out / "reaction_edit_features.csv", pool)
    return ranked


def _report(study, rankings, args):
    if len(rankings) == 2:
        splits = [args.output_dir / f"model_{m}" / "splits.csv" for m in rankings]
        if splits[0].read_bytes() != splits[1].read_bytes():
            raise ValueError("Use identical training folds for a controlled comparison.")
    reference = mechanism_labels([config.TEST_MECHANISM], args.cache_dir / "evaluation")
    for method, ranked in rankings.items():
        report = evaluate(args.output_dir / f"model_{method}", ranked, reference, study.listed,
                          set(study.train.graphs), config.RECALL_K, plots=args.plots)
        for protocol, k in (("full", 217), ("unseen", 85)):
            result = report[protocol]
            if k not in config.RECALL_K:
                k = min(config.RECALL_K, key=lambda x: abs(k - x))
            hits = result["groups"]["all"]["hits_at_k"][str(k)]
            ap = result["average_precision"]
            label = f"{ap:.4f}" if ap is not None else "n/a"
            print(f"Model {method} {protocol}: Recall@{k} = {hits}/{result['positives']}, "
                  f"AP = {label}", flush=True)
    if len(rankings) == 2:
        compare(args.output_dir, config.RECALL_K, plots=args.plots)


def _archive_previous(outputs, methods):
    """Keep a previous run together when retraining in the same output directory."""
    archive = outputs / "history" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    previous = [outputs / f"model_{m}" for m in methods] + [outputs / "comparison"]
    for folder in previous:
        if (folder / "config.json").exists() or (folder / "performance_summary.csv").exists():
            archive.mkdir(parents=True, exist_ok=True)
            folder.rename(archive / folder.name)
    if archive.exists():
        print(f"Preserved previous results in {archive}", flush=True)


def run(args, world):
    methods = ("I", "II") if args.method == "both" else (args.method,)
    world.log(f"Stage {args.stage}, methods {methods}, {world.size} MPI rank(s)")
    data = prepare(args.cache_dir, args.folds, args.seed, args.stage) if world.root else None
    study = world.broadcast(data)
    world.log(f"Training: {len(study.train.equations):,} candidates, {len(study.listed)} listed.")
    if study.target.graphs:
        world.log(f"Target: {len(study.target.equations):,} candidates")
    if "II" in methods:
        add_edits(study, args.cache_dir, world, args.stage)
    if args.stage == "prepare":
        return

    device = world.device(args.device)
    if args.stage in ("all", "train"):
        if world.root:
            _archive_previous(args.output_dir, methods)
        world.barrier()
        train(study, methods, args, world, device)
    runs = [args]
    if getattr(args, "fixed_dir", None):
        needed = world.broadcast(refit_needed(args, methods) if world.root else None)
        if needed:
            fixed = copy(args)
            fixed.output_dir = args.fixed_dir
            if args.stage in ("all", "train"):
                if world.root:
                    _archive_previous(fixed.output_dir, methods)
                world.barrier()
                world.log(f"Additional full-data refits at exactly {args.epochs} epochs")
                for method in methods[world.rank::world.size]:
                    fixed_refit(study, method, args.output_dir / f"model_{method}", fixed, device)
                world.barrier()
            runs.append(fixed)

    if args.stage in ("all", "evaluate"):
        # Freeze every ranking before reading the target labels.
        rankings = []
        for settings in runs:
            local = {m: rank_target(settings.output_dir / f"model_{m}", study, m, device)
                     for m in methods[world.rank::world.size]}
            parts = world.gather(local)
            if world.root:
                rankings.append({m: r for part in parts for m, r in part.items()})
        if world.root:
            for settings, ranked in zip(runs, rankings):
                world.log(f"Evaluating {settings.output_dir}")
                _report(study, ranked, settings)
            if getattr(args, "summary_file", None):
                summarize(args.summary_file, runs, methods, args.summary_k)
        world.barrier()
    world.log(f"Results: {args.output_dir}")
