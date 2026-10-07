import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/hsa-tsp-matplotlib")

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.sampling import angular_density

COLORS = {"hsa": "#17678d", "moment": "#bb5b22", "grid": "#626765"}
LABELS = {"hsa": "HSA", "moment": "Moment frame", "grid": "SO(3) grid"}
MARKERS = {"hsa": "o", "moment": "s", "grid": "^"}


def style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 9,
        "legend.fontsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.6,
        "lines.linewidth": 1.25,
        "lines.markersize": 4,
        "savefig.bbox": "tight",
    })


def save(figure, destination, name, formats=("pdf", "png")):
    for extension in formats:
        path = destination / f"{name}.{extension}"
        if extension == "pgf":
            from experiments.vector_export import save_pgf
            save_pgf(figure, path)
        else:
            figure.savefig(path, dpi=220 if extension == "png" else 300)
    plt.close(figure)


def density_figure(destination):
    figure = plt.figure(figsize=(7.1, 2.55), constrained_layout=True)
    ax = figure.add_subplot(1, 2, 1, projection="mollweide")
    longitude = np.linspace(-np.pi, np.pi, 181)
    latitude = np.linspace(-np.pi / 2, np.pi / 2, 91)
    phi, latitude_mesh = np.meshgrid(longitude, latitude)
    normals = np.column_stack([
        (np.cos(latitude_mesh) * np.cos(phi)).ravel(),
        (np.cos(latitude_mesh) * np.sin(phi)).ravel(),
        np.sin(latitude_mesh).ravel(),
    ])
    values = angular_density(normals, 0.0).reshape(phi.shape)
    mesh = ax.pcolormesh(phi, latitude_mesh, values, cmap="cividis", shading="auto", rasterized=True)
    ax.set_xticklabels([])
    ax.set_yticklabels([])
    ax.grid(True, alpha=0.25, linewidth=0.5)
    ax.set_title("(a) Directional density, $b=0$")
    ax.text(0, 1.25, "$+z$", ha="center", color="white", fontsize=8)
    ax.text(0, -1.35, "$-z$", ha="center", color="white", fontsize=8)
    figure.colorbar(mesh, ax=ax, orientation="horizontal", fraction=0.05, pad=0.06, label="$4\\pi f(\\mathbf{n})$")
    ax = figure.add_subplot(1, 2, 2)
    phi = np.linspace(0, 2 * np.pi, 361)
    normals = np.column_stack([np.cos(phi), np.sin(phi), np.zeros(len(phi))])
    ax.plot(np.degrees(phi), angular_density(normals, 0.0), color=COLORS["hsa"], label="Full density")
    ax.axhline(0.7, color=COLORS["moment"], linestyle="--", label="Terms of degree $\\leq 2$")
    ax.set_xlim(0, 360)
    ax.set_ylim(0.35, 1.24)
    ax.set_xticks([0, 90, 180, 270, 360])
    ax.set_xlabel("Angle about the principal axis (degrees)")
    ax.set_ylabel("Equatorial density, $4\\pi f$")
    ax.set_title("(b) Higher orders distinguish the angle")
    ax.legend(frameon=False, loc="upper right", fontsize=7)
    ax.grid(axis="y", alpha=0.2)
    save(figure, destination, "density")


def read_summary(path):
    with path.open() as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        for key, value in row.items():
            if key not in ["dataset", "method", "stage"]:
                row[key] = float(value)
    return rows


def method_rows(rows, count, method, dataset="density", stage="refined"):
    return sorted([
        row for row in rows
        if row["dataset"] == dataset and row["sample_count"] == count
        and row["method"] == method and row["stage"] == stage
    ], key=lambda row: row["transverse_strength"])


def accuracy_figure(rows, destination):
    figure, axes = plt.subplots(2, 2, figsize=(7.1, 4.55), sharex="col", constrained_layout=True)
    for column, count in enumerate([2000, 8000]):
        for method in ["hsa", "moment", "grid"]:
            selected = method_rows(rows, count, method)
            b = np.array([row["transverse_strength"] for row in selected])
            median = np.array([row["median_error_degrees"] for row in selected])
            p90 = np.array([row["p90_error_degrees"] for row in selected])
            success = 100 * np.array([row["success_rate"] for row in selected])
            low = 100 * np.array([row["reference_bootstrap_low"] for row in selected])
            high = 100 * np.array([row["reference_bootstrap_high"] for row in selected])
            axes[0, column].plot(b, median, color=COLORS[method], marker=MARKERS[method], label=LABELS[method])
            axes[0, column].plot(b, p90, color=COLORS[method], linestyle=":", linewidth=0.9, alpha=0.8)
            axes[1, column].errorbar(b, success, yerr=[success - low, high - success], color=COLORS[method], marker=MARKERS[method], capsize=2)
        axes[0, column].set_title(f"$N={count:,}$ per measurement")
        axes[0, column].set_yscale("log")
        axes[0, column].set_ylim(0.3, 200)
        axes[0, column].set_yticks([1, 5, 20, 90, 180])
        axes[0, column].get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        axes[0, column].axhline(5, color="0.75", linewidth=0.6)
        axes[1, column].set_ylim(-5, 105)
        axes[1, column].set_yticks([0, 25, 50, 75, 100])
        axes[1, column].set_xlabel("Transverse strength $b$")
        axes[1, column].set_xticks([0, 0.1, 0.25])
        for row in [0, 1]:
            axes[row, column].grid(axis="y", alpha=0.2)
    axes[0, 0].set_ylabel("Rotation error (degrees)")
    axes[1, 0].set_ylabel("Rotations within $5^\\circ$ (%)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center" if matplotlib.__version__ >= "3.7" else "lower center", bbox_to_anchor=(0.52, -0.045), ncol=3, frameon=False)
    save(figure, destination, "accuracy")


def runtime_figure(rows, destination):
    figure, axes = plt.subplots(1, 2, figsize=(7.1, 2.7), sharey=True, constrained_layout=True)
    for column, count in enumerate([2000, 8000]):
        for method in ["hsa", "moment", "grid"]:
            selected = method_rows(rows, count, method)
            b = [row["transverse_strength"] for row in selected]
            milliseconds = [1000 * row["median_warm_query_seconds"] for row in selected]
            axes[column].plot(b, milliseconds, color=COLORS[method], marker=MARKERS[method], label=LABELS[method])
        axes[column].set_title(f"$N={count:,}$ per measurement")
        axes[column].set_xlabel("Transverse strength $b$")
        axes[column].set_xticks([0, 0.1, 0.25])
        axes[column].grid(axis="y", alpha=0.2)
    axes[0].set_ylabel("Median query time (ms)")
    axes[1].legend(frameon=False, loc="best")
    save(figure, destination, "runtime")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="results/main")
    parser.add_argument("--output", default="figures")
    args = parser.parse_args()
    destination = ROOT / args.output
    destination.mkdir(parents=True, exist_ok=True)
    style()
    density_figure(destination)
    summary = ROOT / args.results / "summary.csv"
    if summary.exists():
        rows = read_summary(summary)
        accuracy_figure(rows, destination)
        runtime_figure(rows, destination)


if __name__ == "__main__":
    main()
