"""Score a species inventory with a trained checkpoint."""

import argparse
import traceback
from pathlib import Path

import torch

from src.data.dataset import format_equation
from src.files import write_csv
from src.parallel import World
from src.prediction import ReactionPredictor


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--species", type=Path, required=True, help="JSON or YAML species file")
    parser.add_argument("--pool", help="Restrict to one mechanism inventory")
    parser.add_argument("--top-k", type=int, help="Default: keep all candidates")
    parser.add_argument("--device", default="cpu", help="Torch device, e.g. cpu, cuda:0 or mps")
    parser.add_argument("--output", type=Path, default=Path("predictions.csv"))
    parser.add_argument("--mpi", action="store_true", help="Require distributed MPI execution")
    args = parser.parse_args(argv)
    if args.output.resolve() in (args.species.resolve(), args.checkpoint.resolve()):
        parser.error("Output must differ from the input files")
    world = World(args.mpi)
    try:
        torch.set_num_threads(1)
        predictor = ReactionPredictor.load(args.checkpoint, world.device(args.device))
        predictor.load_species(args.species, args.pool)
        ranked = predictor.rank_reactions(args.top_k, world=world)
        if world.root:
            rows = ((i, format_equation(eq), score) for i, (eq, score) in enumerate(ranked, 1))
            write_csv(args.output, ["rank", "equation", "score"], rows)
            print(f"Saved {len(ranked)} predictions to {args.output}")
    except BaseException:
        if world.comm is not None:
            traceback.print_exc()
            world.comm.Abort(1)
        raise


if __name__ == "__main__":
    main()
