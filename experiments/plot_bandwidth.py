import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/hsa-tsp-matplotlib")

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.plotting import COLORS, LABELS, MARKERS, method_rows, read_summary, save, style


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", default="results")
    parser.add_argument("--figures", default="figures")
    args = parser.parse_args()
    results = ROOT / args.results_root
    figures = ROOT / args.figures
    figures.mkdir(parents=True, exist_ok=True)
    style()
    original = read_summary(results / "main/summary.csv")
    followup = read_summary(results / "bandwidth_followup/summary.csv")
    figure, axes = plt.subplots(2, 2, figsize=(7.1, 4.45), sharex="col", constrained_layout=True)
    for column, count in enumerate([2000, 8000]):
        for rows, line_style, opacity in [(original, "--", 0.5), (followup, "-", 1.0)]:
            for method in ["hsa", "moment", "grid"]:
                selected = method_rows(rows, count, method)
                b = np.array([row["transverse_strength"] for row in selected])
                errors = [row["median_error_degrees"] for row in selected]
                success = 100 * np.array([row["success_rate"] for row in selected])
                axes[0, column].plot(b, errors, color=COLORS[method], marker=MARKERS[method], linestyle=line_style, alpha=opacity)
                axes[1, column].plot(b, success, color=COLORS[method], marker=MARKERS[method], linestyle=line_style, alpha=opacity)
                if line_style == "-":
                    low = 100 * np.array([row["reference_bootstrap_low"] for row in selected])
                    high = 100 * np.array([row["reference_bootstrap_high"] for row in selected])
                    axes[1, column].errorbar(b, success, yerr=[success - low, high - success], color=COLORS[method], fmt="none", capsize=2, linewidth=0.8)
        axes[0, column].set_title(f"$N={count:,}$ per measurement")
        axes[0, column].set_yscale("log")
        axes[0, column].set_ylim(0.7, 210)
        axes[0, column].set_yticks([1, 5, 20, 90, 180])
        axes[0, column].yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
        axes[0, column].axhline(5, color="0.75", linewidth=0.6)
        axes[1, column].set_ylim(-5, 105)
        axes[1, column].set_yticks([0, 25, 50, 75, 100])
        axes[1, column].set_xlabel("Transverse strength $b$")
        axes[1, column].set_xticks([0, 0.1, 0.25])
        for row in [0, 1]:
            axes[row, column].grid(axis="y", alpha=0.2)
    axes[0, 0].set_ylabel("Median rotation error (degrees)")
    axes[1, 0].set_ylabel("Rotations within $5^\\circ$ (%)")
    methods = [Line2D([0], [0], color=COLORS[name], marker=MARKERS[name], label=LABELS[name]) for name in ["hsa", "moment", "grid"]]
    bands = [Line2D([0], [0], color="black", label="$L=4$ follow-up"), Line2D([0], [0], color="0.5", linestyle="--", label="$L=12$ original")]
    axes[0, 0].legend(handles=bands, frameon=False, loc="lower left", fontsize=7)
    figure.legend(handles=methods, loc="lower center", bbox_to_anchor=(0.52, -0.045), ncol=3, frameon=False)
    save(figure, figures, "bandwidth")


if __name__ == "__main__":
    main()
