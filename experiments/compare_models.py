"""Compare ethylene recovery at equal training lengths. Run python compare_models.py."""
import csv
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from plot_rankings import INK, MUTED, read_rows

ROOT = Path(__file__).resolve().parent
EPOCHS = (100, 500, 2000)
CUTOFFS = (100, 200, 500, 1000)
STYLES = {
    "I": dict(color="#195FA3", ls="-", marker="o"),
    "II": dict(color="#C54D0B", ls=(0, (4, 1.8)), marker="D"),
}


def load_curves():
    """Count hits cumulatively, keeping training reactions in both rankings."""
    curves, reference = {}, None
    for epoch in EPOCHS:
        results = ROOT / f"{epoch}_epochs/test/results"
        summaries = read_rows(results / "recall.csv")
        for model in STYLES:
            matches = [r for r in summaries if int(r["epoch"]) == epoch and r["method"] == model]
            # The validation-selected fit can itself end at the full budget.
            folder = "fixed_epochs" if any(r["folder"] == "fixed_epochs" for r in matches) else "outputs"
            rows = {int(r["n"]): r for r in matches if r["folder"] == folder}
            if not set(CUTOFFS).issubset(rows):
                raise ValueError(f"Missing recall data for Model {model} at {epoch} epochs")
            path = results / f"{folder}_model_{model}.csv"
            ranked = read_rows(path)
            membership = {r["equation"]: r["listed_in"] for r in ranked}
            if len(membership) != len(ranked) or any(
                    int(r["rank"]) != i for i, r in enumerate(ranked, 1)):
                raise ValueError(f"Duplicate equations or invalid rank order in {path}")
            if reference is None:
                reference = membership
            if membership != reference:
                raise ValueError(f"Candidate equations or labels differ in {path}")
            # Read the original labels, since the score plots group all training hits together.
            overall = np.array([r["Ethylene_30"] == "Yes" for r in ranked])
            only = np.array([r["listed_in"] == "Ethylene only" for r in ranked])
            for col, mask in enumerate((overall, only)):
                hits = np.r_[0, np.cumsum(mask)]
                prefix = "ethylene_only_" if col else ""
                for n in CUTOFFS:
                    if (hits[n] != int(rows[n][prefix + "hits"])
                            or hits[-1] != int(rows[n][prefix + "total"])):
                        raise ValueError(f"Recall mismatch in {path} at rank {n}")
                curves[epoch, col, model] = hits
    return curves


def write_comparison(curves, path):
    """Save paired counts and recall fractions for the same cutoffs as the plot."""
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["epochs", "reference", "total", "n", "model_I_hits", "model_II_hits",
                         "model_I_recall", "model_II_recall"])
        for epoch in EPOCHS:
            for col, label in enumerate(("All ethylene", "Ethylene only")):
                a, b = (curves[epoch, col, m] for m in ("I", "II"))
                for n in CUTOFFS:
                    writer.writerow([epoch, label, a[-1], n, a[n], b[n], a[n]/a[-1], b[n]/b[-1]])


def hit_table(ax, counts):
    """Show exact hit counts where the two curves nearly coincide."""
    rows = [[f"Model {model}", *hits[list(CUTOFFS)]] for model, hits in counts.items()]
    table = ax.table(cellText=rows, colLabels=["Hits", *(f"{n:,}" for n in CUTOFFS)],
                     colWidths=[.29, .16, .16, .17, .22], cellLoc="center",
                     bbox=[.386, .067, .61, .30], zorder=6)
    table.auto_set_font_size(False)
    for (i, j), cell in table.get_celld().items():
        color = MUTED if i == 0 else STYLES[list(counts)[i - 1]]["color"]
        cell.set_text_props(fontsize=10.5, color=color,
                            weight="bold" if i else "normal", ha="left" if j == 0 else "center")
        cell.set_linewidth(0)
        cell.set_facecolor("#F0F4F7" if i == 0 else "white")


def panel(ax, epoch, counts):
    ax.set_xlim(0, CUTOFFS[-1] + 12)
    ax.set_ylim(0, 102)
    ax.set_xticks([0, *CUTOFFS], ["0", *(f"{n:,}" for n in CUTOFFS)])
    ax.set_yticks(range(0, 101, 25), [f"{v}%" for v in range(0, 101, 25)])
    ax.tick_params(length=0, colors=MUTED, labelsize=10.5, pad=6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#C7D2DA")
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#DCE4E9", lw=.75)
    for n in CUTOFFS:
        ax.axvline(n, color="#A6B7C3", ls=(0, (3, 3)), lw=.85, zorder=1)
    ax.text(.027, .90, f"{epoch:,} epochs", transform=ax.transAxes,
            color=INK, weight="bold", fontsize=13, va="center",
            bbox=dict(facecolor="white", edgecolor="none", pad=2.5))
    for model, hits in counts.items():
        recall = hits[:CUTOFFS[-1] + 1] * 100 / hits[-1]
        ax.plot(recall, drawstyle="steps-post", lw=1.85, **STYLES[model],
                markevery=list(CUTOFFS), ms=7.5 if model == "I" else 5.2,
                markeredgecolor="white", markeredgewidth=.8)
    hit_table(ax, counts)


@mpl.rc_context({"font.family": ["Helvetica Neue", "DejaVu Sans", "sans-serif"],
                 "text.color": INK, "path.simplify": False,
                 "axes.labelcolor": MUTED, "svg.fonttype": "none", "svg.hashsalt": "model-comparison"})
def draw(curves):
    height = 2.2 + 3.6 * len(EPOCHS)
    fig = Figure(figsize=(13.6, height), facecolor="white")
    axes = fig.subplots(len(EPOCHS), 2, squeeze=False)
    fig.subplots_adjust(left=.083, right=.965, bottom=.84/height, top=1-2.08/height,
                        wspace=.18, hspace=.25)
    total, only = (curves[EPOCHS[0], col, "I"][-1] for col in (0, 1))
    size = len(curves[EPOCHS[0], 0, "I"]) - 1
    fig.text(.027, 1-.59/height, "Ethylene reaction recovery", fontsize=23, weight="bold")
    fig.text(.028, 1-.96/height, f"Both models rank the same {size:,} balanced equations.",
             color=MUTED, fontsize=12.5)
    labels = ("Molecular graphs and stoichiometry",
              "Adds bond changes and reaction-site multiplicity")
    for y, model, label in zip((1-.51/height, 1-.87/height), STYLES, labels):
        style = STYLES[model]
        fig.add_artist(Line2D([.483, .503, .523], [y] * 3, markevery=[1],
                              lw=2.2, ms=7, **style))
        fig.text(.536, y, f"Model {model}", color=style["color"], weight="bold",
                 fontsize=12, va="center")
        fig.text(.618, y, label, fontsize=12, va="center")
    fig.add_artist(Line2D([.028, .972], [1-1.24/height]*2, color="#CCD9E2", lw=1))
    titles = ("All ethylene reactions", "Ethylene-only reactions")
    captions = (f"{total} reactions, including {total - only} listed in training",
                f"{only} reactions absent from all three training mechanisms")
    for col, (title, caption) in enumerate(zip(titles, captions)):
        x = axes[0, col].get_position().x0
        fig.text(x, 1-1.63/height, title, fontsize=16, weight="bold")
        fig.text(x, 1-1.90/height, caption, fontsize=11.5, color=MUTED)
        for row, epoch in enumerate(EPOCHS):
            ax = axes[row, col]
            panel(ax, epoch, {model: curves[epoch, col, model] for model in STYLES})
            if col == 0:
                ax.set_ylabel("Recall@n", fontsize=12, labelpad=9)
            if row == len(EPOCHS) - 1:
                ax.set_xlabel("Rank cutoff (n)", fontsize=12, labelpad=10)
    out = ROOT / "comparison"
    out.mkdir(exist_ok=True)
    write_comparison(curves, out / "recall_comparison.csv")
    fig.savefig(out / "model_comparison.png", dpi=220)
    fig.savefig(out / "model_comparison.svg", metadata={"Date": None})


if __name__ == "__main__":
    draw(load_curves())
