"""Headless figures, imported only on the reporting rank when plots are enabled."""

import csv

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter


def _read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _save(fig, path):
    for ax in fig.axes:
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _training(folder, runs):
    histories = {m: _read(d / "training_history.csv") for m, d in runs.items()
                 if (d / "training_history.csv").exists()}
    if not histories:
        return
    combined = len(runs) == 2
    if combined:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    fields = (("train_loss", "Pairwise loss", "training_loss"),
              ("validation_ap", "Validation average precision", "validation_AP"))
    for i, (field, title, stem) in enumerate(fields):
        if combined:
            ax = axes[i]
        else:
            fig, ax = plt.subplots(figsize=(6, 4))
        for j, (method, rows) in enumerate(histories.items()):
            folds, final = {}, {}
            for row in rows:
                if row[field]:
                    epoch = int(row["epoch"])
                    if row["fold"] == "final":
                        final[epoch] = float(row[field])
                    else:
                        folds.setdefault(epoch, []).append(float(row[field]))
            epochs = sorted(folds)
            ax.plot(epochs, [np.mean(folds[e]) for e in epochs], color=f"C{j}",
                    marker="." if len(epochs) == 1 else "", label=f"{method} fold mean")
            if final:
                ax.plot(sorted(final), [final[e] for e in sorted(final)], "--", color=f"C{j}",
                        marker="." if len(final) == 1 else "", label=f"{method} refit")
        ax.set(title=title, xlabel="Epoch")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        if not combined:
            _save(fig, folder / f"{stem}.png")
    if combined:
        _save(fig, folder / "training_comparison.png")


def _recall(folder, tables, ks, subgroups=False):
    panels = (("full", None, "Complete mechanism"), ("unseen", None, "Unseen equations"))
    if subgroups:
        panels = (("unseen", "known_species", "Known species"), ("unseen", "new_species", "New species"))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, (protocol, group, title) in zip(axes, panels):
        for method, rows in tables[protocol].items():
            targets = [r for r in rows if r["group"] != "unlisted" and (not group or r["group"] == group)]
            ranks = sorted(int(r["rank"]) for r in targets if r["rank"])
            n = sum(bool(r["rank"]) for r in rows)
            limit = min(max(ks), n)
            if targets and limit:
                k = np.arange(limit + 1)
                ax.step(k, np.searchsorted(ranks, k, side="right") / len(targets), where="post", label=method)
        if targets and limit:
            ax.plot(k, k / n * len(ranks) / len(targets), "--", color="0.45", label="Random")
        else:
            ax.text(0.5, 0.5, "No eligible data", ha="center", transform=ax.transAxes)
        ax.set(title=f"{title} (n={len(targets)})", xlabel="Global rank K", ylabel="Recall", ylim=(0, 1.02))
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    _save(fig, folder / ("species_generalization.png" if subgroups else "recall_at_K.png"))


def plot_reports(folder, runs, ks):
    folder.mkdir(parents=True, exist_ok=True)
    runs = {f"Model {key.split('_')[-1]}": d for key, d in runs.items()}
    tables = {p: {m: _read(d / f"{p}_recovery.csv") for m, d in runs.items()} for p in ("full", "unseen")}
    _training(folder, runs)
    _recall(folder, tables, ks)
    if len(runs) == 2:
        _recall(folder, tables, ks, subgroups=True)
        return

    rows = [r for r in next(iter(tables["full"].values())) if r["score"]]
    fig, ax = plt.subplots(figsize=(6, 4))
    bins = np.histogram_bin_edges([float(r["score"]) for r in rows], bins=40)
    for listed, label in ((True, "Target listed"), (False, "Other candidates")):
        values = [float(r["score"]) for r in rows if (r["group"] != "unlisted") == listed]
        if values:
            ax.hist(values, bins=bins, density=True, histtype="step", linewidth=1.8, label=label)
    ax.set(title="Full candidate pool", xlabel="Raw equation score", ylabel="Density")
    _save(fig, folder / "score_distribution.png")
