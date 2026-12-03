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
from matplotlib.ticker import FuncFormatter, LogLocator, NullLocator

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
    fig, axes = plt.subplots(1, 2, figsize=(6.1, 2.04), sharey=True)
    fig.subplots_adjust(left=0.105, right=0.975, bottom=0.225, top=0.74, wspace=0.13)
    # Separate the three intervals measured at the same transverse strength.
    offsets = {"hsa": 0.22, "moment": 0, "grid": -0.22}
    for axis, count in zip(axes, (8000, 64000)):
        for method, offset in offsets.items():
            group = method_rows(rows, count, method)
            strength = [row["transverse_strength"] for row in group]
            position = -np.arange(len(group))
            rate = 100 * np.array([row["success_rate"] for row in group])
            lower = 100 * np.array([row["reference_bootstrap_low"] for row in group])
            upper = 100 * np.array([row["reference_bootstrap_high"] for row in group])
            axis.errorbar(rate, position + offset, xerr=[rate - lower, upper - rate],
                          linestyle="none", capsize=1.8, elinewidth=0.95,
                          **method_style(method))
        axis.set_yticks(position, [f"{value:.2f}" if value else "0" for value in strength])
        axis.set_ylim(position[-1] - 0.5, 0.5)
        axis.set_xlim(-4, 104)
        axis.set_xticks([0, 25, 50, 75, 100])
        axis.set_xlabel(r"Rotations within $5^\circ$ (%)")
        axis.set_title(f"{count:,} normals per scan", loc="left", pad=4)
        axis.grid(axis="x", color="#dedede", linewidth=0.4)
        axis.set_axisbelow(True)
    axes[0].set_ylabel("Transverse strength $b$")
    handles = [Line2D([], [], label=values[0], linestyle="none", **method_style(method))
               for method, values in METHODS.items()]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.53, 1.005),
               ncol=3, handlelength=1, columnspacing=2, handletextpad=0.35)
    save(fig, directory, "resolution", formats)


@plt.rc_context(STYLE)
def scaling_figure(rows, directory, formats=FORMATS):
    fig, axis = plt.subplots(figsize=(3.22, 2.04))
    fig.subplots_adjust(left=0.17, right=0.75, bottom=0.23, top=0.96)
    bunny = [row for row in rows if row["dataset"] == "bunny" and row["stage"] == "refined"]
    labels = {"hsa": "HSA", "moment": "Moment frame", "grid": "Seminaive grid"}
    lines = {"hsa": "-", "moment": "--", "grid": "-."}
    label_offset = {"hsa": 5, "moment": -7, "grid": 0}
    for method in METHODS:
        selected = sorted((row for row in bunny if row["method"] == method),
                          key=lambda row: row["bandlimit"])
        degrees = [row["bandlimit"] for row in selected]
        times = [1000 * row["median_warm_query_seconds"] for row in selected]
        axis.plot(degrees, times, linestyle=lines[method], **method_style(method))
        color = METHODS[method][1]
        axis.annotate(labels[method], (degrees[-1], times[-1]),
                      xytext=(6, label_offset[method]), textcoords="offset points",
                      ha="left", va="center", color=color, fontsize=8,
                      arrowprops=dict(arrowstyle="-", color=color, linewidth=0.55,
                                      shrinkA=1.5, shrinkB=2.5))
    axis.set_xlabel("Bandwidth $L$")
    axis.set_ylabel("Time per observation (ms)")
    axis.set_yscale("log")
    axis.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 3)))
    axis.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    axis.yaxis.set_minor_locator(NullLocator())
    axis.set_xticks(sorted({row["bandlimit"] for row in bunny}))
    axis.margins(x=0.04, y=0.10)
    horizontal_grid(axis)
    save(fig, directory, "scaling", formats)


@plt.rc_context(STYLE)
def plot_information(rows, directory, formats=("pdf", "png")):
    values = {key: np.array([r[key] for r in rows]) for key in rows[0]}
    band = values["L"]
    fig, (loss, difference) = plt.subplots(1, 2, figsize=(6.1, 1.94))
    fig.subplots_adjust(left=0.084, right=0.87, bottom=0.235, top=0.845, wspace=0.43)
    loss.set_title("(a) Mean loss", loc="left", pad=4)
    difference.set_title("(b) Scaled difference", loc="left", pad=4)
    loss.plot(band, values["D_nats"], color=BLUE, linewidth=1.35,
              marker="o", markevery=list(range(0, len(band), 4)), markersize=3,
              label="$D_L$")
    loss.plot(band, values["half_log_L_over_4"], "--", color="#42484b",
              label=r"$\frac{1}{2}\log(L/4)$", linewidth=1.1)
    loss.legend(loc="upper left", handlelength=1.9, borderaxespad=0.18,
                handletextpad=0.45, labelspacing=0.18)
    loss.set_ylabel("Information loss")
    curves = (("rigorous_upper_bound", "Upper bound", "#4b5458", "--"),
              ("D_nats", "Difference", BLUE, "-"),
              ("rigorous_lower_bound", "Lower bound", "#4b5458", ":"))
    for field, label, color, line in curves:
        scaled = band * (values[field] - values["half_log_mean_ratio"])
        difference.plot(band, scaled, color=color, linestyle=line,
                        linewidth=1.4 if field == "D_nats" else 1.05)
        difference.annotate(label, (band[-1], scaled[-1]), xytext=(4, 0),
                            textcoords="offset points", va="center", color=color, fontsize=8)
    difference.set_ylabel("$L(D_L-r_L)$")
    difference.set_ylim(-0.57, 0.84)
    difference.set_yticks([-0.5, 0, 0.5])
    for axis in (loss, difference):
        ticks = [v for v in (1, 4, 16, 64, 256, 1024) if v <= band.max()]
        axis.set_xscale("log", base=2)
        axis.set_xticks(ticks, labels=[str(v) for v in ticks])
        axis.set_xlim(0.94, band.max() * 1.055)
        axis.set_xlabel("Bandwidth $L$")
        horizontal_grid(axis)
    save(fig, directory, "information", formats)


@plt.rc_context(STYLE)
def alignment_figure(archive, directory, formats=FORMATS):
    from hsa.geometry import rotation_error
    from matplotlib.colors import to_rgb

    with np.load(archive) as data:
        indices = data["display_indices"]
        samples = [data[key][indices] for key in ("reference_points", "observation_points", "aligned_points")]
        before = rotation_error(np.eye(3), data["true_rotation"])
        after = rotation_error(data["estimated_rotation"], data["true_rotation"])

    # Use one orthographic camera and one drawing scale for all three views.
    azim, elev = np.deg2rad([-35, 14])
    camera = np.array([np.cos(elev) * np.sin(azim), np.sin(elev), np.cos(elev) * np.cos(azim)])
    right = np.cross([0, 1, 0], camera)
    right /= np.linalg.norm(right)
    frame = np.column_stack((right, np.cross(camera, right), camera))
    views = [points @ frame for points in samples]
    low, high = np.vstack(views).min(axis=0), np.vstack(views).max(axis=0)
    pad = 0.045 * max(high[:2] - low[:2])

    fig, axes = plt.subplots(1, 3, figsize=(5.28, 1.87))
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.14, top=0.845, wspace=0.045)
    titles = ("(a)  Reference", rf"(b)  Turned by {before:.1f}$^\circ$",
              rf"(c)  Aligned, {after:.2f}$^\circ$ error")
    for axis, overlay, title in zip(axes, (None, views[1], views[2]), titles):
        layers = [(views[0], BLUE, "o", 1.75, 0)]
        if overlay is not None:
            layers.append((overlay, RED, "+", 4.1, 0.47))
        for points, color, marker, size, width in layers:
            # Darker points are closer to the camera.
            points = points[np.argsort(points[:, 2])]
            depth = (points[:, 2] - low[2]) / (high[2] - low[2])
            ink = 0.37 + 0.63 * depth
            colors = 1 - ink[:, None] * (1 - np.array(to_rgb(color)))
            axis.scatter(*points[:, :2].T, marker=marker, s=size, linewidths=width, c=colors)
        axis.set(xlim=(low[0] - pad, high[0] + pad), ylim=(low[1] - pad, high[1] + pad), aspect="equal")
        axis.set_axis_off()
        axis.set_title(title, fontsize=9.4, pad=3)

    handles = [
        Line2D([], [], color=BLUE, marker="o", linestyle="none", markersize=3.0, label="Reference"),
        Line2D([], [], color=RED, marker="+", linestyle="none", markersize=5.1, label="Observation"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0), ncol=2,
               fontsize=8.6, handlelength=0.7, handletextpad=0.4, columnspacing=1.6,
               borderaxespad=0.1)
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
