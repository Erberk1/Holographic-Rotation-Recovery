import argparse
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Polygon

BLUE = "#17678d"
RED = "#b64531"
INK = "#30383b"


def direction(angle):
    angle = np.deg2rad(angle)
    return np.array([np.cos(angle), np.sin(angle)])


def arrow(ax, start, end, color, *, open_tip=False, dashed=False, zorder=4):
    # Draw the stem separately so an open arrowhead keeps a continuous outline.
    delta = end - start
    unit = delta / np.linalg.norm(delta)
    head = min(0.14, np.linalg.norm(delta) / 3)
    base = end - head * unit
    side = np.array([-unit[1], unit[0]]) * head * 0.40
    ax.plot(*np.vstack((start, base)).T, color=color, lw=1.12,
            linestyle=(0, (2.6, 1.6)) if dashed else "-", zorder=zorder)
    ax.add_patch(Polygon([end, base + side, base - side], closed=True,
                         facecolor="white" if open_tip else color, edgecolor=color,
                         lw=0.85, joinstyle="round", zorder=zorder))


def draw_prism(ax, corners):
    height = 0.32
    azimuth, elevation = np.deg2rad([-68, 31])
    camera = np.array([np.cos(azimuth), np.sin(azimuth)])
    horizontal = np.array([-camera[1], camera[0]])
    xy = np.column_stack((corners @ horizontal, -np.sin(elevation) * (corners @ camera)))
    shift = np.array([0, 0.5 * height * np.cos(elevation)])
    top, bottom = xy + shift, xy - shift
    up = np.array([0, 1])

    arrow(ax, -shift, -1.10 * up, INK, zorder=1)
    for i in range(3):
        j = (i + 1) % 3
        normal = corners[i] + corners[j]
        if normal @ camera > 0:
            shade = "#adbec4" if normal @ horizontal > 0 else "#c9d6da"
            ax.add_patch(Polygon([bottom[i], bottom[j], top[j], top[i]], facecolor=shade,
                                 edgecolor=INK, linewidth=0.76, zorder=2))
    ax.add_patch(Polygon(top, facecolor="#e9f0f0", edgecolor=INK, linewidth=0.8, zorder=3))
    ax.plot(*shift, marker="o", markersize=2.0, color=INK, zorder=4)
    arrow(ax, shift, 1.14 * up, INK)
    ax.text(0.12, 1.06, r"$+\mathbf{u}$", va="center")
    ax.text(0.12, -1.02, r"$-\mathbf{u}$", va="center")
    ax.set(xlim=(-1.05, 1.05), ylim=(-1.22, 1.25))


def draw_end_view(ax, corners):
    # The unturned outline locates the side normals; directions are drawn from a common origin.
    ax.add_patch(Polygon(0.79 * corners, closed=True, facecolor="#edf2f3", edgecolor="#a1afb4",
                         linewidth=0.65, zorder=1))
    for angle in (0, 120, 240):
        arrow(ax, np.zeros(2), 1.03 * direction(angle), BLUE)
        arrow(ax, np.zeros(2), 1.03 * direction(angle + 60), RED, open_tip=True, dashed=True)

    radius = 0.61
    arc = np.linspace(2, 55.8, 41)
    xy = np.array([radius * direction(angle) for angle in arc])
    ax.plot(*xy.T, color=INK, linewidth=0.85, zorder=5)
    ax.add_patch(FancyArrowPatch(xy[-3], radius * direction(60), color=INK,
                                 arrowstyle="-|>", mutation_scale=5.8, linewidth=0.80,
                                 shrinkA=0, shrinkB=0, zorder=6))
    ax.text(*(0.77 * direction(28)), r"$60^\circ$", ha="left", va="center",
            fontsize=8.2, zorder=6)
    ax.plot(0, 0, "o", color=INK, markersize=2.3, zorder=7)
    ax.set(xlim=(-1.16, 1.20), ylim=(-1.05, 1.07))


def main():
    parser = argparse.ArgumentParser(description="Draw an equilateral prism and its outward normals.")
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).resolve().parents[1] / "figures" / "quadrupole_axis.pdf")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"],
                         "font.size": 8.2, "mathtext.fontset": "stix", "pdf.fonttype": 42})
    fig = plt.figure(figsize=(3.13, 1.58))
    prism = fig.add_axes([0.025, 0.14, 0.42, 0.69])
    end = fig.add_axes([0.545, 0.14, 0.43, 0.69])
    corners = np.array([direction(angle) for angle in (60, 180, 300)])
    draw_prism(prism, corners)
    draw_end_view(end, corners)
    for ax, title in ((prism, "(a)  End normals"), (end, "(b)  Side normals")):
        ax.set_aspect("equal")
        ax.set_axis_off()
        ax.set_title(title, fontsize=8.6, pad=2)
    legend = [
        Line2D([], [], color=BLUE, lw=1.15, label="Before turn"),
        Line2D([], [], color=RED, lw=1.15, linestyle=(0, (2.6, 1.6)), label="After turn"),
    ]
    fig.legend(handles=legend, loc="lower center", ncol=2, frameon=False, handlelength=1.8,
               handletextpad=0.45, columnspacing=1.3, bbox_to_anchor=(0.5, 0.005),
               fontsize=7.8, borderaxespad=0.02)
    fig.savefig(args.output, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
