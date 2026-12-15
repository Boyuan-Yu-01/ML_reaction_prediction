"""Run directly from the login shell of a local MPI installation, outside mpiexec."""
import argparse
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import torch


def check(base, ranks, epochs):
    root = Path(__file__).resolve().parents[1]
    launcher = ["mpiexec", "-n", str(ranks)]
    serial, parallel = base / "serial", base / "parallel"
    # Separate cache directories exercise distributed mapping on a cache miss.
    for output, prefix in [(serial, []), (parallel, launcher)]:
        cmd = prefix + [sys.executable, "run.py", "--stage", "all", "--method", "both",
                        "--epochs", str(epochs),
                        "--device", "cpu", "--no-plots", "--output-dir", str(output),
                        "--cache-dir", str(output / "cache")]
        subprocess.run(cmd + (["--mpi"] if prefix else []), cwd=root, check=True)

    for method in ("model_I", "model_II"):
        for name in ("training_history.csv", "splits.csv", "ranked_reactions.csv", "metrics.json"):
            assert (serial / method / name).read_bytes() == (parallel / method / name).read_bytes(), name
        for path in (serial / method / "checkpoints").glob("*.pt"):
            a = torch.load(path, weights_only=True)["weights"]
            b = torch.load(parallel / path.relative_to(serial), weights_only=True)["weights"]
            torch.testing.assert_close(a, b, atol=0, rtol=0)

    target = base / "predictions.csv"
    subprocess.run(launcher + [sys.executable, "predict.py", "--mpi", "--checkpoint",
                    str(parallel / "model_II/checkpoints/final_model.pt"), "--species",
                    "../species_dataset/species.yaml", "--pool", "Ethylene_30", "--output", str(target)],
                   cwd=root, check=True)
    assert target.read_bytes() == (serial / "model_II/ranked_reactions.csv").read_bytes()
    print(f"Serial and {ranks}-rank MPI runs agree, including standalone inference.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ranks", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=2)
    args = parser.parse_args()
    with TemporaryDirectory() as temp:
        check(Path(temp), args.ranks, args.epochs)
