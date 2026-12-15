"""Run a parameter dictionary with optional command-line overrides."""
import argparse
from contextlib import contextmanager
import math
import os
from pathlib import Path
import sys
import traceback

import config
from .parallel import World


# These are the shared settings used by preparation, training and evaluation.
_CONFIG = ("species", "mechanisms", "train_mechanisms", "test_mechanism",
           "max_reactants", "max_products", "num_gnn_layers", "gnn_hidden_dim",
           "molecular_mlp_hidden", "molecular_embedding_dim", "reaction_mlp_hidden",
           "weight_decay", "recall_k", "device")


@contextmanager
def _settings(args):
    """Keep overrides local to one run, including when an experiment raises."""
    previous = {key.upper(): getattr(config, key.upper()) for key in _CONFIG}
    try:
        for key in _CONFIG:
            setattr(config, key.upper(), getattr(args, key))
        yield
    finally:
        vars(config).update(previous)


def _options(folder, settings, argv):
    parser = argparse.ArgumentParser(description="Train and evaluate combustion reaction rankers.")
    parser.add_argument("--method", choices=("I", "II", "both"))
    parser.add_argument("--stage", choices=("all", "prepare", "train", "evaluate"))
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--folds", type=int)
    parser.add_argument("--lr", type=float, dest="learning_rate")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", choices=("cpu", "cuda", "auto", "mps"))
    parser.add_argument("--threads", type=int)
    parser.add_argument("--mpi", action="store_true")
    parser.add_argument("--plots", action=argparse.BooleanOptionalAction)
    parser.add_argument("--describe", action="store_true", help="Preview both network sizes and exit")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--cache-dir", type=Path)

    defaults = {key: getattr(config, key.upper()) for key in _CONFIG}
    defaults.update(method="both", stage="train", epochs=config.MAX_EPOCHS, folds=config.NUM_FOLDS,
                    learning_rate=config.LEARNING_RATE, seed=config.RANDOM_SEED, threads=1,
                    plots=config.SAVE_PLOTS, mpi=False, describe=False, summary_k=100,
                    summary_file=None, fixed_dir=None, output_dir="outputs", cache_dir="datasets")
    unknown = settings.keys() - defaults.keys()
    if unknown:
        parser.error(f"Unknown parameter(s) in run.py: {sorted(unknown)}")
    defaults.update(settings)
    # File settings travel with the script. Explicit CLI paths retain shell semantics.
    for key in ("output_dir", "cache_dir", "fixed_dir", "summary_file"):
        if defaults[key] is not None:
            defaults[key] = (folder / defaults[key]).resolve()
    for key in ("species", "mechanisms"):
        defaults[key] = (config.PROJECT / defaults[key]).resolve()
    parser.set_defaults(**defaults)
    args = parser.parse_args(argv)
    args.lr = args.learning_rate

    if args.method not in ("I", "II", "both") or args.stage not in ("all", "prepare", "train", "evaluate"):
        parser.error("Check method and stage in run.py")
    if args.device not in ("auto", "cpu", "cuda", "mps"):
        parser.error("Choose auto, cpu, cuda or mps for device")
    if min(args.epochs, args.threads) < 1 or args.seed < 0 or args.folds < 2:
        parser.error("Require positive epochs and threads, seed >= 0 and folds >= 2")
    if not math.isfinite(args.lr) or args.lr <= 0 or not math.isfinite(args.weight_decay) or args.weight_decay < 0:
        parser.error("Use a positive learning rate and nonnegative weight decay")
    if args.stage in ("all", "evaluate"):
        if not args.recall_k or min(args.recall_k) < 1:
            parser.error("Specify positive integers in recall_k")
        if args.summary_file and args.summary_k not in args.recall_k:
            parser.error("Include summary_k in recall_k")
    if args.fixed_dir == args.output_dir.resolve():
        parser.error("Use separate folders for fixed and validation-selected models")
    return args


def run_study(folder, parameters, argv=()):
    """Use from Python with explicit options, independent of the calling process's flags."""
    args = _options(Path(folder).resolve(), parameters, argv)
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[name] = str(args.threads)
    with _settings(args):
        import torch
        from .study import describe_networks

        torch.set_num_threads(args.threads)
        if args.describe:
            describe_networks(args)
            return
        world = World(args.mpi)
        try:
            from .pipeline import run as execute
            if world.root:
                describe_networks(args)
            execute(args, world)
        except BaseException:
            if world.comm:
                traceback.print_exc()
                world.comm.Abort(1)
            raise


def run(script, parameters):
    """Launch the invoked file only. Importing its settings must never start a fit."""
    path = Path(script).resolve()
    if sys.argv and path == Path(sys.argv[0]).resolve():
        run_study(path.parent, parameters, sys.argv[1:])
