import argparse
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Arc, Circle, Polygon

BLUE = "#17678d"
RED = "#b64531"
INK = "#293239"


def direction(degrees):
    angle = np.deg2rad(degrees)
    return np.array([np.cos(angle), np.sin(angle)])


def draw_prism(ax):
    vertices = np.array([direction(angle) for angle in (60, 180, 300)])
    height = 0.28
    camera = direction(-72)
    elevation = np.deg2rad(26)
    across = np.array([-camera[1], camera[0], 0])
    up = np.array([-np.sin(elevation) * camera[0],
                   -np.sin(elevation) * camera[1], np.cos(elevation)])
    view = np.array([across, up]).T
    top = np.column_stack([vertices, np.full(3, height / 2)]) @ view
    bottom = np.column_stack([vertices, np.full(3, -height / 2)]) @ view

    # Draw the lower normal first so the prism hides its inner part.
    arrow = dict(arrowstyle="-|>", color=INK, lw=1.15, mutation_scale=10,
                 shrinkA=0, shrinkB=0)
    ax.annotate("", (0, -0.95), (0, 0), arrowprops=arrow, zorder=1)
    for i in range(3):
        j = (i + 1) % 3
        normal = vertices[i] + vertices[j]
        if normal @ camera > 0:
            face = [bottom[i], bottom[j], top[j], top[i]]
            colour = "#afc4cb" if normal[0] > 0 else "#cfdee2"
            ax.add_patch(Polygon(face, facecolor=colour, edgecolor=INK, lw=0.9, zorder=2))
    ax.add_patch(Polygon(top, facecolor="#e8f1f2", edgecolor=INK, lw=1.05, zorder=3))
    centre = top.mean(axis=0)
    ax.plot(*centre, "o", ms=2.6, color=INK, zorder=4)
    ax.annotate("", (0, 1.00), centre, arrowprops=arrow, zorder=4)
    ax.text(0.10, 0.86, r"$+\mathbf{u}$", va="center")
    ax.text(0.10, -0.88, r"$-\mathbf{u}$", va="center")


def draw_side_normals(ax):
    ax.add_patch(Circle((0, 0), 0.91, fill=False, edgecolor="#c3cacc", lw=0.7))
    for offset, colour, style in [(0, BLUE, "-"), (60, RED, "--")]:
        for angle in (0, 120, 240):
            tip = 0.91 * direction(angle + offset)
            ax.annotate("", tip, (0, 0), arrowprops={
                "arrowstyle": "-|>", "lw": 1.2, "color": colour,
                "linestyle": style, "mutation_scale": 9,
                "shrinkA": 0, "shrinkB": 0,
            })
    # Mark the turn from the first blue normal to its rotated position.
    radius = 0.47
    ax.add_patch(Arc((0, 0), 2 * radius, 2 * radius, theta1=0, theta2=59,
                     color=INK, lw=0.8, zorder=4))
    ax.annotate("", radius * direction(60), radius * direction(55),
                arrowprops={"arrowstyle": "-|>", "lw": 0.65, "color": INK,
                            "mutation_scale": 6, "shrinkA": 0, "shrinkB": 0})
    ax.text(0.64, 0.30, r"$60^\circ$", ha="center", va="center")
    ax.plot(0, 0, "o", ms=2.5, color=INK)


def main():
    parser = argparse.ArgumentParser(description="Draw the prism and its three side normals.")
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).resolve().parents[1] / "figures" / "quadrupole_axis.pdf")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                         "mathtext.fontset": "dejavusans", "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(3.38, 1.84))
    fig.subplots_adjust(left=0.02, right=0.98, top=0.87, bottom=0.16, wspace=0.15)
    for ax, title in zip(axes, ("(a)  End normals", "(b)  Side normals")):
        ax.set_aspect("equal")
        ax.set_xlim(-1.14, 1.14)
        ax.set_ylim(-1.02, 1.05)
        ax.set_axis_off()
        ax.set_title(title, fontsize=8.2, pad=0.8)
    draw_prism(axes[0])
    draw_side_normals(axes[1])
    handles = [Line2D([], [], color=BLUE, lw=1.4, label="Before turn"),
               Line2D([], [], color=RED, lw=1.4, linestyle="--", label="After turn")]
    fig.legend(handles=handles, loc="lower right", bbox_to_anchor=(0.99, 0.005),
               ncol=2, frameon=False, handlelength=1.5, handletextpad=0.5,
               columnspacing=1.1, fontsize=7.5)
    fig.savefig(args.output, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
