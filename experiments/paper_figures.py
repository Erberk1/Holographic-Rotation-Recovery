import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/hsa-tsp-matplotlib")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, NullLocator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.plotting import method_rows, read_summary
from experiments.vector_export import save_pgf

BLUE, RED, GREEN = "#17678d", "#b64531", "#22816d"
METHODS = {
    "hsa": ("HSA", BLUE, "o", 3.0),
    "moment": ("Moment frame", RED, "s", 4.2),
    "grid": (r"$\mathrm{SO}(3)$ grid", GREEN, "^", 5.8),
}
FORMATS = ("pdf", "png", "pgf")
STYLE = {
    "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8.5,
    "axes.titlesize": 9, "axes.labelsize": 8.5, "axes.labelpad": 2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "axes.edgecolor": "#626262", "xtick.color": "#333333", "ytick.color": "#333333",
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "xtick.major.pad": 2, "ytick.major.pad": 2,
    "legend.frameon": False, "legend.fontsize": 8, "lines.linewidth": 1.15,
    "pdf.fonttype": 42, "savefig.bbox": None, "figure.facecolor": "white",
}


def save(figure, directory, name, formats):
    directory.mkdir(parents=True, exist_ok=True)
    for extension in formats:
        path = directory / f"{name}.{extension}"
        if extension == "pgf":
            save_pgf(figure, path, bbox_inches=None)
        else:
            figure.savefig(path, dpi=240)
    plt.close(figure)


def method_style(method):
    _, color, marker, size = METHODS[method]
    return dict(color=color, marker=marker, markersize=size, markeredgewidth=0.8,
                markerfacecolor=color if method == "hsa" else "none")


def horizontal_grid(axis):
    axis.grid(axis="y", color="#dedede", linewidth=0.4)
    axis.set_axisbelow(True)


@plt.rc_context(STYLE)
def resolution_figure(rows, directory, formats=("pdf", "png")):
    fig, axes = plt.subplots(1, 2, figsize=(6.10, 2.04), sharey=True)
    fig.subplots_adjust(left=0.088, right=0.98, bottom=0.21, top=0.76, wspace=0.15)
    offsets = {"hsa": -0.18, "moment": 0, "grid": 0.18}
    for axis, count in zip(axes, (8000, 64000)):
        for method, offset in offsets.items():
            group = method_rows(rows, count, method)
            strength = [r["transverse_strength"] for r in group]
            positions = np.arange(len(strength))
            rate = 100 * np.array([r["success_rate"] for r in group])
            lower = 100 * np.array([r["reference_bootstrap_low"] for r in group])
            upper = 100 * np.array([r["reference_bootstrap_high"] for r in group])
            axis.errorbar(positions + offset, rate, yerr=[rate - lower, upper - rate],
                          linestyle="none", capsize=2.2, elinewidth=1, **method_style(method))
        axis.set_xticks(positions, labels=[f"{b:.2f}" if b else "0" for b in strength])
        axis.set_xlim(-0.46, len(strength) - 0.54)
        axis.set_xlabel("Transverse strength $b$")
        axis.set_title(f"{count:,} normals per scan", pad=3)
        axis.set_ylim(-5, 106)
        axis.set_yticks([0, 25, 50, 75, 100])
        horizontal_grid(axis)
    axes[0].set_ylabel(r"Rotations within $5^\circ$ (%)")
    keys = [Line2D([], [], label=values[0], linestyle="none", **method_style(method))
            for method, values in METHODS.items()]
    fig.legend(handles=keys, loc="upper center", bbox_to_anchor=(0.53, 1.01),
               ncol=3, handlelength=1, columnspacing=2.4, handletextpad=0.4)
    save(fig, directory, "resolution", formats)


@plt.rc_context(STYLE)
def scaling_figure(rows, directory, formats=FORMATS):
    fig, (time, counts) = plt.subplots(1, 2, figsize=(6.10, 2.04))
    fig.subplots_adjust(left=0.10, right=0.98, bottom=0.21, top=0.87, wspace=0.36)
    bunny = [r for r in rows if r["dataset"] == "bunny"]
    for method in reversed(METHODS):
        group = sorted((r for r in bunny if r["method"] == method and r["stage"] == "refined"),
                       key=lambda r: r["bandlimit"])
        time.plot([r["bandlimit"] for r in group], [1000 * r["median_warm_query_seconds"] for r in group],
                  **method_style(method))
    time.set_title("Time per new observation", pad=4)
    time.set_xlabel("Bandwidth $L$")
    time.set_ylabel("Median time (ms)")
    time.set_yscale("log")
    time.set_yticks([10, 30, 100, 300, 1000])
    time.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    time.yaxis.set_minor_locator(NullLocator())
    time.set_ylim(9, 2400)
    time.set_xticks([8, 16, 24, 32, 48])
    time.set_xlim(6, 50)
    horizontal_grid(time)

    # The method symbols also identify the timing curves on the left.
    highest = max(r["bandlimit"] for r in bunny)
    counts.set_title(rf"Within $5^\circ$ at $L={highest:g}$", pad=4)
    counts.set(xlim=(0, 1), ylim=(0, 1))
    counts.axis("off")
    counts.text(0.64, 0.84, "Before", ha="center")
    counts.text(0.90, 0.84, "After", ha="center")
    counts.plot([0.03, 0.99], [0.76, 0.76], color="#9a9a9a", linewidth=0.5)
    for index, (method, (label, _, _, _)) in enumerate(METHODS.items()):
        y = 0.62 - 0.23 * index
        counts.plot([0.065], [y], linestyle="none", **method_style(method))
        counts.text(0.13, y, label, va="center")
        for x, stage in ((0.64, "raw"), (0.90, "refined")):
            result = next(r for r in bunny if (r["method"], r["stage"], r["bandlimit"])
                          == (method, stage, highest))
            count = int(result["successes_below_5_degrees"])
            total = int(result["trials"])
            counts.text(x, y, f"{count}/{total}", va="center", ha="center")
    save(fig, directory, "scaling", formats)


@plt.rc_context(STYLE)
def plot_information(rows, directory, formats=("pdf", "png")):
    values = {key: np.array([r[key] for r in rows]) for key in rows[0]}
    band = values["L"]
    fig, (loss, remainder) = plt.subplots(1, 2, figsize=(6.10, 1.89))
    fig.subplots_adjust(left=0.080, right=0.854, bottom=0.23, top=0.90, wspace=0.39)
    loss.plot(band, values["half_log_L_over_4"], "--", color=GREEN,
              label=r"$\frac{1}{2}\log(L/4)$", linewidth=1.25)
    loss.plot(band, values["D_nats"], linestyle="none", marker="o", markersize=3.3,
              markeredgewidth=0.65, markerfacecolor="none", color=BLUE, label="Mean loss $D_L$")
    handles, labels = loss.get_legend_handles_labels()
    loss.legend(handles[::-1], labels[::-1], loc="upper left", borderaxespad=0.15,
                handlelength=1.8, handletextpad=0.4, labelspacing=0.26)
    loss.set_ylabel("Loss (nats)")
    curves = (("rigorous_upper_bound", "Upper bound", RED, "--"),
              ("D_nats", "$L(D_L-r_L)$", BLUE, "-"),
              ("rigorous_lower_bound", "Lower bound", GREEN, ":"))
    for field, label, color, linestyle in curves:
        difference = band * (values[field] - values["half_log_mean_ratio"])
        remainder.plot(band, difference, color=color, linestyle=linestyle, linewidth=1.35)
        remainder.annotate(label, (band[-1], difference[-1]), xytext=(3, 0),
                           textcoords="offset points", ha="left", va="center", color=color)
    remainder.set_ylabel("$L(D_L-r_L)$ (nats)")
    remainder.set_ylim(-0.56, 0.84)
    remainder.set_yticks([-0.5, 0, 0.5])
    for axis in (loss, remainder):
        ticks = [v for v in (1, 4, 16, 64, 256, 1024) if v <= band.max()]
        axis.set_xscale("log", base=2)
        axis.set_xticks(ticks, labels=[str(v) for v in ticks])
        axis.set_xlim(1, band.max())
        axis.set_xlabel("Bandwidth $L$")
        horizontal_grid(axis)
    save(fig, directory, "information", formats)


@plt.rc_context(STYLE)
def alignment_figure(archive, directory, formats=FORMATS):
    from hsa.geometry import rotation_error

    with np.load(archive) as data:
        indices = data["display_indices"]
        samples = [data[key][indices] for key in ("reference_points", "observation_points", "aligned_points")]
        before = rotation_error(np.eye(3), data["true_rotation"])
        after = rotation_error(data["estimated_rotation"], data["true_rotation"])
    # All three views use the same orthographic camera, center and scale.
    azim, elev = np.deg2rad([-68, 12])
    camera = np.array([np.cos(elev) * np.sin(azim), np.sin(elev), np.cos(elev) * np.cos(azim)])
    right = np.cross([0, 1, 0], camera)
    right /= np.linalg.norm(right)
    projection = np.column_stack([right, np.cross(camera, right)])
    reference, observed, aligned = [points @ projection for points in samples]
    all_points = np.vstack((reference, observed, aligned))
    lo, hi = all_points.min(axis=0), all_points.max(axis=0)
    pad = 0.04 * (hi - lo).max()
    fig, axes = plt.subplots(1, 3, figsize=(6.00, 1.94))
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.11, top=0.87, wspace=0.05)
    titles = ("(a) Reference", rf"(b) Rotated by {before:.1f}$^\circ$", rf"(c) Aligned, {after:.2f}$^\circ$ error")
    for axis, other, title in zip(axes, (None, observed, aligned), titles):
        axis.scatter(*reference.T, c=BLUE, marker="o", s=1.4, alpha=0.76, linewidths=0)
        if other is not None:
            axis.scatter(*other.T, c=RED, marker="+", s=3, alpha=0.77, linewidths=0.43)
        axis.set(xlim=(lo[0] - pad, hi[0] + pad), ylim=(lo[1] - pad, hi[1] + pad), aspect="equal")
        axis.set_axis_off()
        axis.set_title(title, pad=2)
    handles = [Line2D([], [], color=c, label=name, marker=m, linestyle="none", markersize=s)
               for name, c, m, s in (("Reference", BLUE, "o", 3.4), ("Observation", RED, "+", 5.5))]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.012),
               ncol=2, handlelength=1, columnspacing=1.6)
    save(fig, directory, "alignment_demo", formats)


def main():
    parser = argparse.ArgumentParser(description="Draw the four paper figures from saved results.")
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--figures", type=Path, default=ROOT / "figures")
    parser.add_argument("--formats", nargs="+", choices=FORMATS, default=FORMATS)
    args = parser.parse_args()
    resolution_figure(read_summary(args.results / "resolution/summary.csv"), args.figures, args.formats)
    scaling_figure(read_summary(args.results / "scaling/summary.csv"), args.figures, args.formats)
    plot_information(read_summary(args.results / "information.csv"), args.figures, args.formats)
    alignment_figure(args.results / "demonstration/alignment_demo_data.npz", args.figures, args.formats)


if __name__ == "__main__":
    main()
