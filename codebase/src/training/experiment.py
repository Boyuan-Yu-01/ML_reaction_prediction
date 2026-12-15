"""Schedule independent validation folds and final models across MPI ranks."""

import numpy as np
import torch

import config
from src.checkpoint import save_model
from src.data.dataset import format_equation
from src.files import write_csv, write_json
from src.models.ranker import make_batch
from .trainer import fit, select_epoch


def _metadata(method, args, study):
    return dict(method=method, architecture=config.architecture(method),
                max_reactants=config.MAX_REACTANTS, max_products=config.MAX_PRODUCTS,
                sources=config.TRAIN_MECHANISMS, training_fingerprint=study.digest,
                seed=args.seed, folds=args.folds, epochs=args.epochs, optimizer="Adam",
                learning_rate=args.lr, weight_decay=config.WEIGHT_DECAY,
                loss="pairwise_logistic", torch_version=str(torch.__version__))


def _save_history(out, histories, final, selected):
    columns = ["fold", "epoch", "train_loss", "validation_ap"]
    write_csv(out / "training_history.csv", columns,
              ([row[k] for k in columns] for hist in histories + [final] for row in hist))
    best = [max(hist, key=lambda x: x["validation_ap"]) for hist in histories]
    write_csv(out / "cross_validation.csv",
              ["fold", "best_epoch", "best_ap", "selected_epoch", "ap_at_selected"],
              ((r["fold"], r["epoch"], r["validation_ap"], selected, h[selected - 1]["validation_ap"])
               for r, h in zip(best, histories)))
    mean_ap = np.mean([h[selected - 1]["validation_ap"] for h in histories])
    summary = (f"Refit for {selected} epochs. Mean validation AP {mean_ap:.6f}. "
               f"Final training loss {final[-1]['train_loss']:.6f}.")
    (out / "training.log").write_text(summary + "\n", encoding="utf-8")
    print(f"{out.name}: {summary}", flush=True)


def train(study, methods, args, world, device):
    pool = study.train
    batches = {}

    def fit_one(method, fold, epochs):
        if method not in batches:
            edits = pool.edits if method == "II" else None
            batches[method] = make_batch(pool.graphs, pool.equations, edits, device)
        info = _metadata(method, args, study)
        model, history = fit(batches[method], study.labels, study.folds, fold, info["architecture"],
                             epochs, args.lr, args.seed, config.WEIGHT_DECAY, device)
        selected = max(history, key=lambda x: x["validation_ap"])["epoch"] if fold else epochs
        info.update(fold=fold or "final", selected_epoch=selected)
        tag = f"fold_{fold}" if fold else "final_model"
        out = args.output_dir / f"model_{method}"
        save_model(out / "checkpoints" / f"{tag}.pt", model, info)
        if not fold:
            write_json(out / "config.json", info)
            write_csv(out / "splits.csv", ["equation", "listed", "fold"],
                      ((format_equation(r), int(y), f) for r, y, f in
                       zip(pool.equations, study.labels, study.folds)))
        return history

    # Assign whole fits, never split the pairs contributing to a gradient.
    tasks = [(m, f) for f in range(1, args.folds + 1) for m in methods]
    local = {}
    for method, fold in tasks[world.rank::world.size]:
        print(f"[{world.host} rank {world.rank}] Model {method}, fold {fold}", flush=True)
        local[method, fold] = fit_one(method, fold, args.epochs)

    parts = world.gather(local)
    selected = None
    if world.root:
        results = {key: value for part in parts for key, value in part.items()}
        cv = {m: [results[m, f] for f in range(1, args.folds + 1)] for m in methods}
        selected = {m: select_epoch(cv[m]) for m in methods}
    selected = world.broadcast(selected)
    final = {m: fit_one(m, 0, selected[m]) for m in methods[world.rank::world.size]}
    parts = world.gather(final)
    if world.root:
        for part in parts:
            for method, history in part.items():
                _save_history(args.output_dir / f"model_{method}", cv[method], history, selected[method])
    world.barrier()
