"""Score saved networks first, then evaluate both reference sets on the same ranking."""
from pathlib import Path
from shutil import copyfile, which
import subprocess
import sys
from tempfile import TemporaryDirectory

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "codebase"))
import config
from src.data.dataset import format_equation, read_mechanism
from src.data.preparation import add_edits, prepare
from src.files import write_csv, write_json
from src.parallel import World
from src.pipeline import rank_target


def _score(experiment, scratch, study, folder, method, device):
    # rank_target writes auxiliary files beside its checkpoint. Isolate those writes.
    checkpoint = Path("checkpoints/final_model.pt")
    source = experiment / folder / f"model_{method}" / checkpoint
    local = scratch / checkpoint
    local.parent.mkdir(parents=True, exist_ok=True)
    copyfile(source, local)
    info = torch.load(local, map_location="cpu", weights_only=True)["metadata"]
    if info["fold"] != "final":
        raise ValueError(f"Expected a final fit in {source}")
    # rank_target checks the method and training fingerprint. ReactionRanker.forward
    # averages the raw scores in both directions. Higher scores rank first.
    ranked = rank_target(scratch, study, method, device)
    return info["selected_epoch"], ranked


def _annotations(study, reference):
    training = set(study.train.equations)
    new_species = study.target.graphs.keys() - study.train.graphs.keys()
    sources = {name: read_mechanism(config.MECHANISMS / f"{name}.yaml")
               for name in config.TRAIN_MECHANISMS}
    groups = {(True, True): "Both", (True, False): "Training only",
              (False, True): "Ethylene only", (False, False): "Neither"}
    table = {}
    for eq in study.target.equations:
        listed, ethylene = eq in study.listed, eq in reference
        status = "Listed" if listed else ("Unlabeled" if eq in training else "Absent")
        names = ", ".join(name for name, labels in sources.items() if eq in labels)
        new = ", ".join(sorted(set(eq[0] + eq[1]) & new_species))
        table[eq] = (format_equation(eq), status, "Yes" if ethylene else "No",
                     groups[listed, ethylene], names or None, new or None)
    return table


def _workbook(out, sheets, cutoffs, budget):
    """The optional renderer runs after all model and CSV work has finished."""
    runtime = Path.home() / ".cache/codex-runtimes/codex-primary-runtime/dependencies/node/bin/node"
    node = runtime if runtime.is_file() else which("node")
    if node is None:
        print("Excel export skipped. Install Node.js and @oai/artifact-tool to enable it.")
        return
    workbook = out / f"Ethylene_30_rankings_{budget}.xlsx"
    if workbook.with_name("~$" + workbook.name).exists():
        print(f"Excel appears to have {workbook} open. Skipped the workbook refresh.")
        return
    with TemporaryDirectory(dir=out) as temp:
        data = Path(temp) / "rankings.json"
        write_json(data, dict(sheets=sheets, cutoffs=cutoffs, budget=budget))
        builder = Path(__file__).with_name("ranking_workbook.mjs")
        process = subprocess.run([node, builder, data, workbook.name], cwd=temp)
        if process.returncode == 42:
            print("Excel export skipped. Install @oai/artifact-tool to enable it.")
            return
        process.check_returncode()
        (Path(temp) / workbook.name).replace(workbook)
        print(f"Saved {workbook}")


def run(script, parameters):
    test_dir = Path(script).resolve().parent
    out = test_dir / parameters["output_dir"]
    cutoffs = tuple(parameters["recall_k"])
    if not cutoffs or not parameters["methods"] or not parameters["folders"]:
        raise ValueError("Choose at least one checkpoint and recall cutoff")
    torch.set_num_threads(parameters["threads"])
    world = World()
    fits = []
    with TemporaryDirectory() as temp:
        scratch = Path(temp)
        study = prepare(scratch, config.NUM_FOLDS, config.RANDOM_SEED, stage="evaluate")
        if any(not isinstance(n, int) or not 1 <= n <= len(study.target.equations) for n in cutoffs):
            raise ValueError("Each recall cutoff must be a positive integer within the ranking")
        if "II" in parameters["methods"]:
            add_edits(study, scratch, world, stage="evaluate")
        if not world.root:
            return
        device = world.device(parameters["device"])
        for folder in parameters["folders"]:
            for method in parameters["methods"]:
                epoch, ranked = _score(test_dir.parent, scratch, study, folder, method, device)
                fits.append((folder, method, epoch, ranked))

    # Read the target mechanism only after every network has scored all candidates.
    reference = read_mechanism(config.MECHANISMS / f"{config.TEST_MECHANISM}.yaml")
    ethylene_only = reference - study.listed
    if not ethylene_only or not reference.issubset(study.target.equations):
        raise ValueError("Check the ethylene reference and candidate pool")
    table = _annotations(study, reference)
    sheets, metrics = [], []
    for folder, method, epoch, ranked in fits:
        rows = [[rank, score, *table[eq]] for rank, (eq, score) in enumerate(ranked, 1)]
        write_csv(out / f"{folder}_model_{method}.csv",
                  ["rank", "score", "equation", "training_row", "Ethylene_30",
                   "listed_in", "training_mechanisms", "new_species"], rows)
        for n in cutoffs:
            # Keep all training overlaps in the top n for both denominators.
            first = {eq for eq, score in ranked[:n]}
            hits = len(first & reference)
            novel = len(first & ethylene_only)
            metrics.append([method, epoch, folder, n, hits, len(reference), hits / len(reference),
                            novel, len(ethylene_only), novel / len(ethylene_only)])
        cv = folder == "outputs" and (test_dir.parent / "fixed_epochs").exists()
        name = f"{method} {epoch}" + (" CV" if cv else "")
        sheets.append(dict(name=name, method=method, epoch=epoch, folder=folder, rows=rows))
    write_csv(out / "recall.csv",
              ["method", "epoch", "folder", "n", "hits", "total", "recall",
               "ethylene_only_hits", "ethylene_only_total", "ethylene_only_recall"], metrics)
    print(f"Scored {len(table):,} equations using {len(fits)} checkpoints. Results in {out}")
    if parameters.get("plot_epochs"):
        from plot_rankings import plot_rankings
        plot_rankings(out, parameters["plot_epochs"])
    if parameters["excel"]:
        _workbook(out, sheets, cutoffs, test_dir.parent.name)
