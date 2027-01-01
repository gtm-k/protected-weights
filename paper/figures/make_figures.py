"""Rebuild the paper figures from paper/figures-data (Figures 1 and 3) and results/aggregate.json (Figures 2 and 4).

Run from the repository root: python -IB paper/figures/make_figures.py
Requires Matplotlib. Figure 4 is skipped while the aggregate holds no complete Qwen3-32B arm.
"""

import csv
import json
import os
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "figures-data"
RESULTS = HERE.parent.parent / "results"
_cache = tempfile.TemporaryDirectory(prefix=".mpl-")
os.environ["MPLCONFIGDIR"] = _cache.name
os.environ["MPLBACKEND"] = "Agg"

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK, MUTED, GUIDE = "#191919", "#666666", "#e3e3e3"
RECIPE, OTHER, LIMIT = "#257de0", "#6b7580", "#8a4b00"
NAMES = {"original": "Original", "magnitude": "Recipe (Magnitude)", "hqq4": "HQQ4", "hqq8": "HQQ8"}
MARKS = {"original": "s", "magnitude": "o", "hqq4": "^", "hqq8": "D"}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GUIDE, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "svg.hashsalt": "figures", "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left",
})


def rows(name: str) -> list[dict[str, str]] | None:
    with (DATA / name).open(encoding="utf-8", newline="") as handle:
        data = list(csv.DictReader(handle))
    if any("[[" in value for row in data for value in row.values()):
        return None
    return data


def save(fig: plt.Figure, stem: str) -> None:
    fig.savefig(HERE / f"{stem}.png", dpi=200, metadata={"Software": None})
    fig.savefig(HERE / f"{stem}.svg", metadata={"Date": None, "Creator": None})
    svg = HERE / f"{stem}.svg"
    svg.write_bytes(svg.read_bytes().replace(b"\r\n", b"\n"))  # same bytes on every platform
    plt.close(fig)


def limit_line(ax: plt.Axes, value: float, text: str, *, below: bool = False) -> None:
    ax.axhline(value, color=LIMIT, linewidth=1.2, linestyle=(0, (5, 3)))
    ax.annotate(text, (1, value), xycoords=("axes fraction", "data"), xytext=(-2, -4 if below else 4),
                textcoords="offset points", ha="right", va="top" if below else "bottom", color=LIMIT, fontsize=8)


def figure1() -> None:
    data = rows("fig1-0.6b-local-quality-vs-bytes.csv")
    if data is None:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2), constrained_layout=True)
    # Label offsets in points for each panel, set by hand so that no two labels collide.
    left = {
        "Original BF16": (-8, -11, "right"), "Prime": (-16, 12, "right"), "Fibonacci": (7, 0, "left"),
        "Prime OR Fibonacci": (8, -7, "left"), "HQQ3 preset": (7, 0, "left"), "HQQ4 preset": (7, -2, "left"),
        "Random3, seed 2129": (-7, 8, "right"), "Uniform3 fit10": (7, -8, "left"), "Golden3 fit10": (7, 8, "left"),
        "Prime + Uniform3 fit10": (-7, -10, "right"), "Prime + Golden3 fit10": (14, 14, "left"),
        "Magnitude + Uniform3 fit10": (-7, 9, "right"),
    }
    right = dict(left)
    right.update({
        "Original BF16": (-6, 9, "right"), "Prime": (-7, -7, "right"), "Prime + Uniform3 fit10": (-7, 7, "right"),
        "Prime OR Fibonacci": (7, 4, "left"), "Prime + Golden3 fit10": (7, 5, "left"),
        "Random3, seed 2129": (-7, -7, "right"), "Uniform3 fit10": (7, 2, "left"), "Golden3 fit10": (-7, 3, "right"),
        "HQQ3 preset": (7, -4, "left"),
    })
    panels = {"ppl_ratio_derived": left, "arc_change_pp_derived": right}
    for ax, key, title in ((axes[0], "ppl_ratio_derived", "Perplexity ratio to Original (log scale, lower is better)"),
                           (axes[1], "arc_change_pp_derived", "ARC-Easy change (points, higher is better)")):
        for row in data:
            version = row["version"]
            x, y = int(row["complete_bytes"]) / 1e9, float(row[key])
            recipe, original = version.startswith("Magnitude"), version.startswith("Original")
            if version == "Prime":  # hollow diamond: another point lies almost on this one
                ax.scatter([x], [y], s=58, marker="D", facecolor="none", edgecolor=INK, linewidth=1.1, zorder=4)
            else:
                ax.scatter([x], [y], s=62 if recipe else 40, marker="s" if original else "o",
                           color=RECIPE if recipe else OTHER, edgecolor="white", linewidth=1.2, zorder=3)
            dx, dy, align = panels[key][version]
            label = "Recipe: Magnitude + Uniform3 fit10" if recipe else version
            if recipe:
                label += "\n1.058, above the limit" if key == "ppl_ratio_derived" else "\n+2.69 points"
            ax.annotate(label, (x, y), xytext=(dx, dy), textcoords="offset points", ha=align, va="center",
                        fontsize=7.5, color=INK, fontweight="bold" if recipe else "normal",
                        arrowprops={"arrowstyle": "-", "color": OTHER, "linewidth": 0.5, "shrinkA": 0, "shrinkB": 3})
        ax.set_title(title)
        ax.set_xlabel("Complete package (GB)")
        ax.set_xlim(0.64, 1.62)
    axes[0].set_yscale("log")
    axes[0].set_yticks([1, 1.5, 2, 3, 5, 10])
    axes[0].set_yticklabels(["1", "1.5", "2", "3", "5", "10"])
    axes[0].minorticks_off()
    axes[0].set_ylim(0.8, 18)
    limit_line(axes[0], 1.05, "limit: ratio at most 1.05")
    limit_line(axes[1], -2.0, "limit: change at least -2 points", below=True)
    axes[1].set_ylim(-28, 6)
    save(fig, "figure1")


def quality_vs_storage(scale: str, stem: str, offsets: dict[str, tuple[int, int, str]]) -> None:
    """Figures 2 and 4 read the aggregate itself, so that no value is copied by hand."""
    path = RESULTS / "aggregate.json"
    if not path.exists():
        return
    arms = json.loads(path.read_text(encoding="utf-8"))["body"]["scales"][scale]["arms"]
    done = [arm for arm in ("original", "magnitude", "hqq4", "hqq8") if "ppl_ratio" in arms.get(arm, {})]
    if "original" not in done or len(done) < 2:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), constrained_layout=True)
    panels = ((axes[0], "ppl_ratio", "ppl_interval", "Perplexity ratio to Original (lower is better)"),
              (axes[1], "arc_delta_pp", "arc_interval", "ARC-Easy change (points, higher is better)"))
    for ax, key, interval, title in panels:
        for arm in done:
            record = arms[arm]
            x, y = float(record["bits_per_target_weight"]), float(record[key])
            color = RECIPE if arm == "magnitude" else OTHER
            bounds = record.get("comparisons", {}).get(interval)
            form = "{:.4f}" if key == "ppl_ratio" else "{:+.2f}"
            text = f"{NAMES[arm]}  {form.format(y)}"
            if bounds:
                ax.plot([x, x], bounds, color=color, linewidth=2, solid_capstyle="round", zorder=2)
                text += f"\ninterval {form.format(bounds[0])} to {form.format(bounds[1])}"
            ax.scatter([x], [y], s=60, marker=MARKS[arm], color=color, edgecolor="white", linewidth=1.2, zorder=3)
            dx, dy, align = offsets.get(f"{key}:{arm}", (9, 0, "left"))
            ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", ha=align, va="center",
                        fontsize=8, color=INK, fontweight="bold" if arm == "magnitude" else "normal", linespacing=1.35)
        ax.set_title(title)
        ax.set_xlabel("Bits per target weight (computed)")
        ax.set_xlim(2.5, 18.5)
        ax.set_xticks([4, 6, 8, 10, 12, 14, 16])
    low, high = axes[0].get_ylim()
    axes[0].set_ylim(min(low, 0.97), max(high, 1.09))
    low, high = axes[1].get_ylim()
    axes[1].set_ylim(min(low, -3.5), max(high, 1.5))
    limit_line(axes[0], 1.05, "limit: ratio at most 1.05")
    limit_line(axes[1], -2.0, "limit: change at least -2 points", below=True)
    save(fig, stem)


def figure3() -> None:
    data = rows("fig3-cross-device-0.6b.csv")
    if data is None:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
    arms = [row["arm"] for row in data]
    labels = [NAMES[arm].replace(" (Magnitude)", "") + ("\n(Magnitude)" if arm == "magnitude" else "") for arm in arms]
    colors = [RECIPE if arm == "magnitude" else OTHER for arm in arms]
    changed = [int(row["items_changed"]) for row in data]
    bars = axes[0].bar(labels, changed, width=0.5, color=colors)
    for bar, value in zip(bars, changed):
        axes[0].annotate(str(value), (bar.get_x() + bar.get_width() / 2, value), xytext=(0, 3), textcoords="offset points",
                         ha="center", fontsize=8.5, color=INK)
    axes[0].set_title("ARC-Easy items whose raw or normalized\nprediction changed, of 2,376")
    axes[0].set_ylim(0, 260)
    limit_line(axes[0], 237, "final rule: at most 237 items")
    axes[0].grid(axis="x", visible=False)
    moved = [(row["arm"], int(row["arc_delta_move"])) for row in data if row["arc_delta_move"]]
    names = [NAMES[arm].replace(" (Magnitude)", "") + ("\n(Magnitude)" if arm == "magnitude" else "") for arm, _ in moved]
    bars = axes[1].bar(names, [value for _, value in moved], width=0.5,
                       color=[RECIPE if arm == "magnitude" else OTHER for arm, _ in moved])
    for bar, (_, value) in zip(bars, moved):
        axes[1].annotate(f"{value:+d}", (bar.get_x() + bar.get_width() / 2, value), xytext=(0, -3),
                         textcoords="offset points", ha="center", va="top", fontsize=8.5, color=INK)
    axes[1].axhline(0, color=MUTED, linewidth=1)
    axes[1].axhspan(-21, 21, color=GUIDE, alpha=0.6, zorder=0)
    axes[1].annotate("reporting band: 21 items", (0.02, 21), xycoords=("axes fraction", "data"), xytext=(0, -4),
                     textcoords="offset points", va="top", fontsize=8, color=MUTED)
    limit_line(axes[1], -24, "final rule: move of at most 24 items", below=True)
    limit_line(axes[1], 24, "")
    axes[1].set_title("Move of each arm's difference from Original (items)")
    axes[1].set_ylim(-32, 32)
    axes[1].grid(axis="x", visible=False)
    save(fig, "figure3")


if __name__ == "__main__":
    OFFSETS = {"ppl_ratio:hqq8": (9, -14, "left"), "ppl_ratio:original": (-9, 10, "right"),
               "ppl_ratio:magnitude": (-9, 14, "right"), "arc_delta_pp:original": (-9, 10, "right"),
               "arc_delta_pp:hqq8": (10, -16, "left"), "arc_delta_pp:magnitude": (-10, 14, "right")}
    figure1()
    quality_vs_storage("qwen3-0.6b", "figure2", OFFSETS)
    quality_vs_storage("qwen3-32b", "figure4", {
        "ppl_ratio:magnitude": (10, 0, "left"), "ppl_ratio:original": (-9, 10, "right"), "ppl_ratio:hqq8": (9, -14, "left"),
        "arc_delta_pp:magnitude": (11, -20, "left"), "arc_delta_pp:hqq8": (10, 16, "left"),
        "arc_delta_pp:original": (-9, 10, "right")})
    figure3()
