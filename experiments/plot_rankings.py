"""Plot saved ethylene rankings. Run python plot_rankings.py without rescoring."""
import csv
from collections import defaultdict
from io import BytesIO
from pathlib import Path
from xml.etree import ElementTree as ET

import matplotlib as mpl
import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, StrMethodFormatter

CUTOFFS = (100, 200, 500)
ZOOM = 600
INK, MUTED = "#152E40", "#455C6D"
COLORS = ("#D02E38", "#008F50", "#A2A6AA")
LABELS = ("Listed in training", "Ethylene only", "Unlisted")
GROUP = {"Both": 0, "Training only": 0, "Ethylene only": 1, "Neither": 2}


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def ranking(path):
    rows = sorted(read_rows(path), key=lambda r: int(r["rank"]))
    rank = np.array([int(r["rank"]) for r in rows])
    score = np.array([float(r["score"]) for r in rows])
    group = np.array([GROUP[r["listed_in"]] for r in rows])
    equations = [r["equation"] for r in rows]
    if (len(rows) < ZOOM or len(set(equations)) != len(rows)
            or not np.array_equal(rank, np.arange(1, len(rows) + 1))
            or not np.isfinite(score).all() or np.any(np.diff(score) > 0)):
        raise ValueError(f"Invalid or incomplete ranking in {path}")
    return rank, score, group, equations


def scatter(ax, data, limit, bounds, detail, key, tips):
    rank, score, group, equations = data
    ax.set_xlim(1 - limit * .008, limit * 1.008)
    pad = (bounds[1] - bounds[0]) * .07
    ax.set_ylim(bounds[0] - pad, bounds[1] + pad)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10]))
    ticks = [1, *range(100, limit, 100), limit] if detail else [1, *range(2000, limit-500, 2000), limit]
    ax.set_xticks(ticks)
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#E1E7EA", linewidth=.7)
    ax.tick_params(length=0, pad=6, labelsize=10, colors=MUTED)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#C8D2D9")
    for n in CUTOFFS:
        ax.axvline(n, color="#516678", lw=1 if detail else .7,
                   linestyle=(0, (4, 3)), alpha=.85 if detail else .6, zorder=1)
    for tick, n in zip(ax.get_xticklabels(), ticks):
        if n in CUTOFFS:
            tick.set_color(INK)
            tick.set_fontweight("bold")
    # Small grey markers go behind the two listed classes. No score jitter.
    for cls in (2, 0, 1):
        idx = np.flatnonzero((rank <= limit) & (group == cls))
        if not idx.size:
            continue
        gid = f"points-{key}-{cls}"
        size = (2.1 if detail else .7) if cls == 2 else (12 if detail else 7)
        ax.scatter(rank[idx], score[idx], s=size, c=COLORS[cls], marker="o",
                   linewidths=0 if cls == 2 else .3, edgecolors="white", gid=gid,
                   zorder=2 if cls == 2 else 3)
        tips[gid] = [f"Rank {rank[i]:,}   {equations[i]}   Score {score[i]:.6f}   {LABELS[cls]}"
                     for i in idx]


def cutoff_counts(ax, group):
    """Count every dot once within each prefix of the unfiltered ranking."""
    counts = np.array([np.bincount(group[:n], minlength=3) for n in CUTOFFS])
    cells = [[label, *values] for label, values in zip(("Training", "Ethylene only", "Unlisted"), counts.T)]
    table = ax.table(cellText=cells, colLabels=["", *[f"Top {n}" for n in CUTOFFS]],
                     colWidths=[.36, .21, .21, .22], bbox=[.212, .695, .788, .305], zorder=5)
    table.auto_set_font_size(False)
    table.set_fontsize(9.5)
    for (row, col), cell in table.get_celld().items():
        cell.set_linewidth(0)
        cell.set_facecolor("white" if row else "#F0F4F6")
        cell.get_text().set(ha="right" if col else "left", weight="normal" if row else "bold",
                            color=INK if col else (INK, COLORS[0], "#007443", MUTED)[row])


def save_svg(fig, file, tips):
    """Embed a reaction label on each marker for browser inspection."""
    buf = BytesIO()
    fig.savefig(buf, format="svg", metadata={"Date": None})
    svg = "http://www.w3.org/2000/svg"
    ET.register_namespace("", svg)
    ET.register_namespace("xlink", "http://www.w3.org/1999/xlink")
    root = ET.fromstring(buf.getvalue())
    groups = {node.get("id"): node for node in root.iter(f"{{{svg}}}g")}
    for key, labels in tips.items():
        markers = list(groups[key].iter(f"{{{svg}}}use"))
        if len(markers) != len(labels):
            raise ValueError(f"Marker count mismatch for {key}")
        for marker, label in zip(markers, labels):
            ET.SubElement(marker, f"{{{svg}}}title").text = label
    ET.ElementTree(root).write(file, encoding="utf-8", xml_declaration=True)


@mpl.rc_context({"font.family": ["Helvetica Neue", "DejaVu Sans"], "text.color": INK,
                 "axes.labelcolor": MUTED, "svg.fonttype": "none", "svg.hashsalt": "ethylene"})
def draw(epoch, models, out):
    nrows = len(models)
    height = 1.65 + nrows * 4.35
    fig = Figure(figsize=(14.8, height), facecolor="white")
    axes = fig.subplots(nrows, 2, squeeze=False, width_ratios=[2.2, 1])
    fig.subplots_adjust(left=.068, right=.974, top=1-1.55/height, bottom=.76/height,
                        hspace=.39, wspace=.17)
    fig.text(.019, 1-.43/height, f"Ethylene reaction rankings at {epoch:,} epochs",
             va="center", fontsize=20, weight="bold")
    first = next(iter(models.values()))
    total = len(first[0])
    counts = np.bincount(first[2], minlength=3)
    membership = dict(zip(first[3], first[2]))
    if any(dict(zip(data[3], data[2])) != membership for data in models.values()):
        raise ValueError("The model rankings disagree on reaction membership")
    legend = [Line2D([], [], ls="none", marker="o", ms=8, color=color,
                     label=f"{label} ({count:,})")
              for label, color, count in zip(LABELS, COLORS, counts)]
    fig.legend(handles=legend, loc="center right", bbox_to_anchor=(.983, 1-.43/height),
               ncol=3, frameon=False, handlelength=.8, handletextpad=.45,
               columnspacing=1.5, fontsize=11)
    tips = {}
    for col, limit in enumerate((ZOOM, total)):
        bounds = (min(data[1][limit-1] for data in models.values()),
                  max(data[1][0] for data in models.values()))
        if col:
            # Leave room for the inset above the descending scores in both panels.
            highest_under_table = max(data[1][int(.19 * limit)] for data in models.values())
            top = bounds[0] + (highest_under_table - bounds[0]) / .68
            bounds = (bounds[0], max(bounds[1], top))
        for row, (method, data) in enumerate(models.items()):
            ax = axes[row, col]
            scatter(ax, data, limit, bounds, col == 0, f"{method}-{limit}", tips)
            title = f"Model {method}" if not col else "Full ranking"
            ax.set_title(title, loc="left", fontsize=14, weight="bold", pad=12, color=INK)
            ax.set_title(f"Ranks 1–{limit:,}", loc="right", fontsize=11, pad=12, color=MUTED)
            if not col:
                ax.set_ylabel("Raw network score", fontsize=11, labelpad=10)
            else:
                cutoff_counts(ax, data[2])
            if row == nrows - 1:
                ax.set_xlabel("Reaction rank", fontsize=11, labelpad=9)
    out.mkdir(parents=True, exist_ok=True)
    base = out / f"reaction_scores_{epoch}"
    fig.savefig(base.with_suffix(".png"), dpi=210)
    save_svg(fig, base.with_suffix(".svg"), tips)
    print(f"Plotted {total:,} reactions for {epoch} epochs, models {', '.join(models)} in {out}")


def plot_rankings(results, epochs):
    """Read true final epochs from the recall records, including validation-selected fits."""
    results = Path(results)
    files = defaultdict(dict)
    for row in read_rows(results / "recall.csv"):
        epoch, method = int(row["epoch"]), row["method"]
        if epoch in epochs:
            files[epoch][method] = results / f"{row['folder']}_model_{method}.csv"
    for epoch, paths in sorted(files.items()):
        models = {method: ranking(path) for method, path in sorted(paths.items())}
        draw(epoch, models, results / "figures")


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    plot_rankings(root / "100_epochs/test/results", (100,))
    plot_rankings(root / "500_epochs/test/results", (242, 500))
    plot_rankings(root / "2000_epochs/test/results", (2000,))

