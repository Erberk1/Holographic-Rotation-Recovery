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












def resolution_figure(rows, directory, formats=("pdf", "png")):
    figure, axes = plt.subplots(2, 2, figsize=(7.1, 4.2), sharex="col", constrained_layout=True)
    for column, sample_count in enumerate([8000, 64000]):
        for method in ["hsa", "moment", "grid"]:
            selected = method_rows(rows, sample_count, method)
            b = np.array([row["transverse_strength"] for row in selected])
            median = np.array([row["median_error_degrees"] for row in selected])
            p90 = np.array([row["p90_error_degrees"] for row in selected])
            success = 100 * np.array([row["success_rate"] for row in selected])
            low = 100 * np.array([row["reference_bootstrap_low"] for row in selected])
            high = 100 * np.array([row["reference_bootstrap_high"] for row in selected])
            axes[0, column].plot(b, median, color=COLORS[method], marker=MARKERS[method])
            axes[0, column].plot(b, p90, color=COLORS[method], linestyle=":", linewidth=1.0)
            axes[1, column].errorbar(b, success, yerr=[success - low, high - success], color=COLORS[method], marker=MARKERS[method], capsize=2)
        axes[0, column].set_title(f"$N={sample_count:,}$ per measurement")
        axes[0, column].set_yscale("log")
        axes[0, column].set_ylim(0.35, 220)
        axes[0, column].set_yticks([0.5, 1, 5, 20, 90, 180])
        axes[0, column].yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
        axes[0, column].axhline(5, color="0.75", linewidth=0.6)
        axes[1, column].set_ylim(-5, 105)
        axes[1, column].set_yticks([0, 25, 50, 75, 100])
        axes[1, column].set_xlabel("Transverse strength $b$")
        axes[1, column].set_xticks([0, 0.1, 0.25])
        for row in [0, 1]:
            axes[row, column].grid(axis="y", alpha=0.2)
    axes[0, 0].set_ylabel("Rotation error (degrees)")
    axes[1, 0].set_ylabel("Rotations within $5^\\circ$ (%)")
    axes[0, 0].legend(handles=[Line2D([0], [0], color="black", label="Median"), Line2D([0], [0], color="black", linestyle=":", label="90th percentile")], frameon=False, loc="lower left", fontsize=7)
    handles = [Line2D([0], [0], color=COLORS[name], marker=MARKERS[name], label=LABELS[name]) for name in ["hsa", "moment", "grid"]]
    figure.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.52, -0.048), ncol=3, frameon=False)
    save(figure, directory, "resolution", formats)








def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", default="results")
    parser.add_argument("--figures", default="figures")
    args = parser.parse_args()
    results = ROOT / args.results_root
    figures = ROOT / args.figures
    figures.mkdir(parents=True, exist_ok=True)
    resolution = read_summary(results / "resolution" / "summary.csv")
    style()
    resolution_figure(resolution, figures)
    print(f"Generated {figures / 'resolution.pdf'}")


if __name__ == "__main__":
    main()
