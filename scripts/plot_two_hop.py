"""Generate vector figures from the released two-hop CSV results."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
COLORS = {"Count": "#B56880", "Time": "#C39243", "ID/Full": "#2F6F9F",
          "Majority": "#77818C", "Drop-one": "#8C78A8", "theory": "#282D33"}


def read(name: str):
    with (ROOT / "data" / "two_hop" / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def style() -> None:
    plt.rcParams.update({
        "font.family": "Times New Roman", "font.size": 8.0,
        "axes.labelsize": 8.0, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5, "pdf.fonttype": 42, "ps.fonttype": 42,
        "text.color": "#25282D", "axes.linewidth": .6,
    })


def figure2(output: Path) -> None:
    risks = read("exact_information_risks.csv")
    orders = read("reliability_orders.csv")
    p = np.asarray([float(row["p"]) for row in risks])
    count = np.asarray([float(row["count_exact"]) for row in risks])
    time = np.asarray([float(row["time_exact"]) for row in risks])
    identity = np.asarray([float(row["id_full_exact"]) for row in risks])
    time_gap, count_gap = 100 * (time - identity), 100 * (count - time)
    if not np.allclose(count - identity, (time - identity) + (count - time), atol=1e-12, rtol=0):
        raise AssertionError("saved risk gap components do not add")

    fig, axes = plt.subplots(1, 2, figsize=(7.15, 3.15))
    axes[0].fill_between(p, 0, time_gap, color=COLORS["ID/Full"], linewidth=0,
                         label=r"$v_T-v_I$ (Time--ID)")
    axes[0].fill_between(p, time_gap, time_gap + count_gap, color=COLORS["Count"], linewidth=0,
                         label=r"$v_C-v_T$ (Count--Time)")
    axes[0].set(xlim=(2/3, .99), ylim=(0, 8.4), xlabel="Sensing accuracy p", ylabel="Minimax risk gap (pp)")
    axes[0].legend(frameon=False, loc="upper left", bbox_to_anchor=(0, 1.01))
    by_m = {int(row["m"]): row for row in orders}
    x = np.arange(6)
    for offset, key, label in ((-.25, "Count", "Count"), (0, "Time", "Time"), (.25, "ID_Full", "ID/Full")):
        axes[1].bar(x + offset, [int(by_m[m][key]) for m in x], width=.2, color=COLORS[label], label=label)
    axes[1].set(xlim=(-.5, 5.5), ylim=(0, 6.6), xlabel="Attack budget m", ylabel="Reliability order d")
    axes[1].set_xticks(x)
    axes[1].legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(.5, 1.16))
    for axis in axes:
        axis.grid(axis="y", linewidth=.4, alpha=.12)
        axis.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(output / "figure2_information_value.pdf", bbox_inches="tight")
    fig.savefig(output / "figure2_information_value.svg", bbox_inches="tight")
    plt.close(fig)


def figure3(output: Path) -> None:
    rows = read("ablation_risks.csv")
    configs = [(3, .7), (3, .8), (4, .7), (4, .8)]
    colors = {"Majority": COLORS["Majority"], "Drop1": COLORS["Drop-one"], "WPEF": COLORS["ID/Full"]}
    fig, axis = plt.subplots(figsize=(3.5, 2.9))
    x = np.arange(len(configs))
    labels = ("Majority", "Drop1", "WPEF")
    for offset, method, legend in ((-.24, "Majority", "Majority"), (0, "Drop1", "Drop-one"), (.24, "WPEF", "WPEF")):
        values = [float(next(row["max_risk"] for row in rows if int(row["q"]) == q and abs(float(row["p"]) - p) < 1e-12 and row["method"] == method)) for q, p in configs]
        axis.bar(x + offset, values, width=.2, label=legend, color=colors[method])
    refs = [float(next(row["reference"] for row in rows if int(row["q"]) == q and abs(float(row["p"]) - p) < 1e-12)) for q, p in configs]
    axis.scatter(x + .24, refs, marker="D", s=19, facecolors="white", edgecolors=COLORS["theory"], linewidths=.8, label="Saved theoretical benchmark", zorder=4)
    axis.set(xlim=(-.55, 3.55), ylim=(0, .76), ylabel="Worst-case detection risk")
    axis.set_xticks(x, [f"q={q}\np={p:.1f}" for q, p in configs])
    axis.grid(axis="y", linewidth=.4, alpha=.12)
    axis.set_axisbelow(True)
    axis.legend(frameon=False, fontsize=6.6, ncol=2, loc="upper center", bbox_to_anchor=(.5, 1.23))
    fig.tight_layout()
    fig.savefig(output / "figure3_two_hop_ablation.pdf", bbox_inches="tight")
    fig.savefig(output / "figure3_two_hop_ablation.svg", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "figures")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    style()
    figure2(args.output_dir)
    figure3(args.output_dir)
    print(f"wrote vector plots to {args.output_dir}")


if __name__ == "__main__":
    main()
