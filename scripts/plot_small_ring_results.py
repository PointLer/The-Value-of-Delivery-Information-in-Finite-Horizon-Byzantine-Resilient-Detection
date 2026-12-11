"""Plot the released 216-cell small-ring certified gap intervals."""
from __future__ import annotations

import argparse
import csv
from fractions import Fraction
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle


ROOT = Path(__file__).resolve().parents[1]
P_GRID = (55, 60, 65, 70, 75, 80, 85, 90, 95)
MAIN_CONFIGS = ((10, 1, 1), (10, 2, 1), (10, 2, 2), (10, 2, 3))
BLUE = ("#E7EDF2", "#C4D9E9", "#98BED8", "#669AC0", "#39779F", "#174F76")
ROSE = ("#F2EAEC", "#E8CBD4", "#DDA4B5", "#C77D92", "#A54F6C", "#78344F")
BIN_ORDER = ("0", "(0,1]", "(1,5]", "(5,10]", "(10,20]", "(20,40]")
BIN_INDEX = {value: index for index, value in enumerate(BIN_ORDER)}
GRID = "#B9C2CA"
MARKER = "#68727B"
UNRESOLVED = "#F0F2F3"


def read(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def interval_bin(value: Fraction) -> int:
    if value <= 0:
        return 0
    for index, threshold in enumerate((1, 5, 10, 20, 40), start=1):
        if value <= threshold:
            return index
    return len(BIN_ORDER) - 1


def draw_cell(axis, x: int, y: int, row: dict[str, str], metric: str, palette) -> None:
    bin_name = row[f"{metric}_gap_bin"]
    certified = row[f"{metric}_gap_bin_certified"] == "1"
    if certified:
        if bin_name not in BIN_INDEX:
            raise AssertionError(f"unknown certified gap bin {bin_name!r}")
        face = palette[BIN_INDEX[bin_name]]
    else:
        lower = Fraction(row[f"{metric}_gap_lower_pp"])
        upper = Fraction(row[f"{metric}_gap_upper_pp"])
        if lower > upper:
            raise AssertionError(f"reversed interval in {metric}: {lower} > {upper}")
        if upper - lower > Fraction(1, 10**9) and interval_bin(lower) == interval_bin(upper):
            raise AssertionError(f"uncertified interval does not span bins: {lower}, {upper}")
        face = UNRESOLVED
    axis.add_patch(Rectangle((x - .5, y - .5), 1, 1, facecolor=face,
                             edgecolor=GRID, linewidth=.36, zorder=1))
    if not certified:
        axis.add_patch(Circle((x, y), radius=.105, facecolor="none",
                              edgecolor=MARKER, linewidth=.7, zorder=3))


def discrete_legend(fig, x0: float, x1: float, y: float,
                    colors, label: str) -> None:
    width = x1 - x0
    height = .016
    swatch_width = width / len(colors)
    for index, (color, bin_label) in enumerate(zip(colors, BIN_ORDER)):
        left = x0 + index * swatch_width
        fig.add_artist(Rectangle((left, y), swatch_width, height,
                                 transform=fig.transFigure, facecolor=color,
                                 edgecolor="white", linewidth=.35, clip_on=False))
        fig.text(left + swatch_width / 2, y - .008, bin_label,
                 ha="center", va="top", fontsize=6.7)
    fig.text((x0 + x1) / 2, y + height + .007, label,
             ha="center", va="bottom", fontsize=7.0)


def style_axis(axis, configs, row_labels: bool, xlabels: bool, labelsize: float = 7.2):
    axis.set_xlim(-.5, 8.5)
    axis.set_ylim(len(configs) - .5, -.5)
    axis.set_xticks((0, 2, 4, 6, 8), ("0.55", "0.65", "0.75", "0.85", "0.95"))
    axis.set_yticks(range(len(configs)))
    labels = [f"R({n},{a}), m={m}" for n, a, m in configs]
    axis.set_yticklabels(labels if row_labels else [""] * len(configs))
    axis.tick_params(axis="x", length=2, pad=1.7, labelbottom=xlabels, labelsize=7.0)
    axis.tick_params(axis="y", length=0, pad=2.1, labelsize=labelsize)
    for spine in axis.spines.values():
        spine.set_visible(False)


def make_main(output: Path) -> None:
    rows = [row for row in read(ROOT / "data" / "small_rings" / "main_figure_intervals.csv")
            if row["n"] == "10" and row["T"] in {"2", "3"}]
    lookup = {
        (int(row["a"]), int(row["m"]), int(row["T"]), int(round(100 * float(row["p"])) )): row
        for row in rows
    }
    expected = {
        (a, m, deadline, p)
        for a, m, deadline in ((1, 1, 2), (1, 1, 3), (2, 1, 2), (2, 1, 3),
                               (2, 2, 2), (2, 2, 3), (2, 3, 2), (2, 3, 3))
        for p in P_GRID
    }
    if set(lookup) != expected or len(rows) != 72:
        raise AssertionError(f"expected 72 main-grid records; found {len(rows)}")

    fig = plt.figure(figsize=(7.0, 4.9))
    grid = fig.add_gridspec(2, 2, left=.19, right=.99, top=.92, bottom=.47,
                            wspace=.13, hspace=.25)
    axes = [fig.add_subplot(grid[r, c]) for r in range(2) for c in range(2)]
    specs = (("identity", 2, BLUE), ("identity", 3, BLUE),
             ("WPEF", 2, ROSE), ("WPEF", 3, ROSE))
    for index, (axis, (metric, deadline, palette)) in enumerate(zip(axes, specs)):
        for y, (n, a, m) in enumerate(MAIN_CONFIGS):
            for x, p in enumerate(P_GRID):
                draw_cell(axis, x, y, lookup[(a, m, deadline, p)], metric, palette)
        style_axis(axis, MAIN_CONFIGS, row_labels=(index % 2 == 0), xlabels=(index >= 2))
        title = "Identity gain" if metric == "identity" else "WPEF optimality gap"
        panel = "abcd"[index]
        axis.set_title(f"({panel}) {title}, T={deadline}", fontsize=8.0,
                       fontweight="normal", pad=4.2, loc="left")

    fig.canvas.draw()
    top_left, bottom_left, bottom_right = axes[0].get_position(), axes[2].get_position(), axes[3].get_position()
    discrete_legend(fig, top_left.x0, axes[1].get_position().x1, .285,
                    BLUE, "Identity gain (pp)")
    discrete_legend(fig, bottom_left.x0, bottom_right.x1, .145,
                    ROSE, "WPEF optimality gap (pp)")
    fig.text(.5, .053, "○  interval spans multiple gap bins",
             ha="center", va="center", fontsize=6.8, color=MARKER)
    fig.supxlabel("Sensing accuracy p", y=.365, fontsize=7.8)
    fig.savefig(output / "figure4_small_ring_main.pdf", bbox_inches="tight", pad_inches=.025)
    fig.savefig(output / "figure4_small_ring_main.svg", bbox_inches="tight", pad_inches=.025)
    plt.close(fig)


def make_full(output: Path) -> None:
    rows = read(ROOT / "data" / "small_rings" / "full_grid_intervals.csv")
    if len(rows) != 216:
        raise AssertionError(f"expected 216 full-grid rows; found {len(rows)}")
    configs = sorted({(int(row["n"]), int(row["a"]), int(row["m"]), int(row["T"])) for row in rows})
    if len(configs) != 24:
        raise AssertionError(f"expected 24 structural configurations; found {len(configs)}")
    lookup = {
        (int(row["n"]), int(row["a"]), int(row["m"]), int(row["T"]), int(round(100 * float(row["p"])) )): row
        for row in rows
    }
    fig = plt.figure(figsize=(7.0, 6.0))
    grid = fig.add_gridspec(1, 2, left=.23, right=.99, top=.92, bottom=.25, wspace=.16)
    axes = [fig.add_subplot(grid[0, index]) for index in range(2)]
    for axis, metric, palette, title in (
        (axes[0], "identity", BLUE, "Identity gain"),
        (axes[1], "WPEF", ROSE, "WPEF optimality gap"),
    ):
        for y, config in enumerate(configs):
            for x, p in enumerate(P_GRID):
                draw_cell(axis, x, y, lookup[(*config, p)], metric, palette)
        axis.set_xlim(-.5, 8.5)
        axis.set_ylim(len(configs) - .5, -.5)
        axis.set_xticks((0, 2, 4, 6, 8), ("0.55", "0.65", "0.75", "0.85", "0.95"))
        axis.set_yticks(range(len(configs)))
        labels = [f"R({n},{a}), m={m}, T={deadline}" for n, a, m, deadline in configs]
        axis.set_yticklabels(labels if axis is axes[0] else [""] * len(configs))
        axis.tick_params(axis="x", length=2, pad=1.7, labelsize=7.0)
        axis.tick_params(axis="y", length=0, pad=1.8, labelsize=6.7)
        axis.set_title(title, fontsize=8.0, fontweight="normal", pad=7)
        for index in range(1, len(configs)):
            if configs[index][:3] != configs[index - 1][:3]:
                axis.axhline(index - .5, color="#909BA4", lw=.45, zorder=4)
        for spine in axis.spines.values():
            spine.set_visible(False)

    fig.canvas.draw()
    for axis, palette, label in (
        (axes[0], BLUE, "Identity gain (pp)"),
        (axes[1], ROSE, "WPEF optimality gap (pp)"),
    ):
        position = axis.get_position()
        discrete_legend(fig, position.x0, position.x1, .145, palette, label)
    fig.text(.5, .055, "○  interval spans multiple gap bins",
             ha="center", va="center", fontsize=6.8, color=MARKER)
    fig.supxlabel("Sensing accuracy p", y=.195, fontsize=7.8)
    fig.savefig(output / "supplementary_figure5_small_ring_full_grid.pdf",
                bbox_inches="tight", pad_inches=.025)
    fig.savefig(output / "supplementary_figure5_small_ring_full_grid.svg",
                bbox_inches="tight", pad_inches=.025)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "figures")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "Times New Roman", "font.size": 7.5,
                         "pdf.fonttype": 42, "ps.fonttype": 42,
                         "text.color": "#25282D"})
    make_main(args.output_dir)
    make_full(args.output_dir)
    print(f"wrote small-ring interval plots to {args.output_dir}")


if __name__ == "__main__":
    main()
