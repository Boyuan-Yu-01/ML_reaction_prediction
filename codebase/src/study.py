"""Network inspection and optional full-duration refits for the ranking pipeline."""
import csv
import json
import shutil

import torch

import config
from .checkpoint import save_model
from .data.dataset import SCHEMA
from .files import write_csv, write_json
from .models.ranker import ReactionRanker, make_batch
from .training.experiment import _save_history
from .training.trainer import fit


def describe_networks(args):
    """Show actual PyTorch dimensions without loading data or altering the training seed."""
    print(f"Source mechanisms: {', '.join(config.TRAIN_MECHANISMS)}")
    print(f"Up to {config.MAX_REACTANTS} reactants and {config.MAX_PRODUCTS} products")
    print(f"{args.folds} folds, {args.epochs} epochs per fold, seed {args.seed}, {config.DEVICE}")
    print(f"Adam, lr={args.lr:g}, weight decay={config.WEIGHT_DECAY:g}, full-batch pairwise loss")
    print("Select the refit duration by mean validation AP")
    if args.stage in ("all", "evaluate"):
        print(f"Evaluation on {config.TEST_MECHANISM}  |  Recall at K = {config.RECALL_K}")
    with torch.random.fork_rng(devices=[]):
        for method in (("I", "II") if args.method == "both" else (args.method,)):
            model = ReactionRanker(**config.architecture(method))
            count = sum(p.numel() for p in model.parameters() if p.requires_grad)
            print(f"\nModel {method}  |  {count:,} trainable parameters")
            states = [len(SCHEMA["node_features"])] + [m.out_features for m in model.encoder.messages]
            print("Atom states     " + " -> ".join(map(str, states)))
            print("GNN linear maps after concatenating self and three neighbor sums")
            for i, layer in enumerate(model.encoder.messages, 1):
                print(f"  Layer {i}   {layer.in_features} -> {layer.out_features} -> ReLU")
            for name, mlp in (("Molecular MLP", model.encoder.readout), ("Reaction MLP", model.scorer)):
                widths = [mlp[0].in_features]
                widths.extend(m.out_features for m in mlp if isinstance(m, torch.nn.Linear))
                print(f"{name}   " + " -> ".join(map(str, widths)))
            side = model.encoder.readout[-1].out_features + 1
            edits = model.scorer[0].in_features - 2 * side
            print(f"Reaction input   2 x {side} side features + {edits} directional edit features")
    print("\nBoth MLPs use ReLU in hidden layers and linear outputs.")
    print("The reaction score averages forward and reverse predictions.")


def fixed_refit(study, method, source, args, device):
    """Reuse validation histories and refit from scratch for exactly the requested duration."""
    folder = args.output_dir / f"model_{method}"
    info = json.loads((source / "config.json").read_text())
    pool = study.train
    batch = make_batch(pool.graphs, pool.equations, pool.edits if method == "II" else None, device)
    model, history = fit(batch, study.labels, study.folds, 0, info["architecture"],
                         args.epochs, args.lr, args.seed, config.WEIGHT_DECAY, device)
    info.update(selected_epoch=args.epochs, selection="fixed")
    save_model(folder / "checkpoints/final_model.pt", model, info)
    write_json(folder / "config.json", info)
    shutil.copyfile(source / "splits.csv", folder / "splits.csv")
    folds = [[] for _ in range(args.folds)]
    with (source / "training_history.csv").open() as stream:
        for row in csv.DictReader(stream):
            if row["fold"] != "final":
                row["validation_ap"] = float(row["validation_ap"])
                folds[int(row["fold"]) - 1].append(row)
    _save_history(folder, folds, history, args.epochs)


def refit_needed(args, methods):
    """Use the stored training budgets for evaluation of a previous run."""
    for method in methods:
        info = json.loads((args.output_dir / f"model_{method}/config.json").read_text())
        if info["selected_epoch"] != info["epochs"]:
            return True
    return False


def summarize(path, runs, methods, k):
    """Read the reporting budget from the run script and preserve the original CSV layout."""
    rows = []
    for run in runs:
        for method in methods:
            out = run.output_dir / f"model_{method}"
            info = json.loads((out / "config.json").read_text())
            metrics = json.loads((out / "metrics.json").read_text())
            full, discovery = metrics["full"]["groups"], metrics["unseen"]["groups"]
            rows.append([run.output_dir.name, method, info["epochs"], info["selected_epoch"],
                         full["all"]["hits_at_k"][str(k)], full["unseen"]["hits_at_k"][str(k)],
                         discovery["all"]["hits_at_k"][str(k)], metrics["unseen"]["average_precision"]])
    write_csv(path, ["results_folder", "model", "budget", "refit_epochs", f"full_hits_at_{k}",
                     f"unseen_hits_in_full_top_{k}", f"discovery_hits_at_{k}",
                     "discovery_average_precision"], rows)
