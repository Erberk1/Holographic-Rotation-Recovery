import argparse
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Arc, Polygon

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
    head = min(0.13, np.linalg.norm(delta) / 3)
    base = end - head * unit
    side = np.array([-unit[1], unit[0]]) * head * 0.40
    ax.plot(*np.vstack((start, base)).T, color=color, lw=0.9,
            linestyle=(0, (2.6, 1.6)) if dashed else "-", zorder=zorder)
    ax.add_patch(Polygon([end, base + side, base - side], closed=True,
                         facecolor="white" if open_tip else color, edgecolor=color,
                         lw=0.8, joinstyle="round", zorder=zorder))


def draw_prism(ax, corners):
    height = 0.30
    azimuth, elevation = np.deg2rad([-68, 31])
    camera = np.array([np.cos(azimuth), np.sin(azimuth)])
    horizontal = np.array([-camera[1], camera[0]])
    xy = np.column_stack((corners @ horizontal, -np.sin(elevation) * (corners @ camera)))
    shift = np.array([0, 0.5 * height * np.cos(elevation)])
    top, bottom = xy + shift, xy - shift
    up = np.array([0, 1])

    arrow(ax, -shift, -0.99 * up, INK, zorder=1)
    for i in range(3):
        j = (i + 1) % 3
        normal = corners[i] + corners[j]
        if normal @ camera > 0:
            shade = "#adbec4" if normal @ horizontal > 0 else "#c9d6da"
            ax.add_patch(Polygon([bottom[i], bottom[j], top[j], top[i]], facecolor=shade,
                                 edgecolor=INK, linewidth=0.76, zorder=2))
    ax.add_patch(Polygon(top, facecolor="#e9f0f0", edgecolor=INK, linewidth=0.8, zorder=3))
    ax.plot(*shift, marker="o", markersize=2.0, color=INK, zorder=4)
    arrow(ax, shift, 1.02 * up, INK)
    ax.text(0.12, 0.94, r"$+\mathbf{u}$", va="center")
    ax.text(0.12, -0.91, r"$-\mathbf{u}$", va="center")
    ax.set(xlim=(-1.05, 1.05), ylim=(-1.07, 1.09))


def draw_end_view(ax, corners):
    ax.set(xlim=(-1.47, 1.49), ylim=(-1.40, 1.44))
    turn = np.deg2rad(60)
    rotation = np.array([[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]])
    for vertices, edge, dashed in ((corners, "#77a5b9", False),
                                   (corners @ rotation.T, "#d39282", True)):
        ax.add_patch(Polygon(vertices, closed=True, fill=False, edgecolor=edge,
                             linestyle=(0, (3, 1.5)) if dashed else "-", linewidth=0.68))
    for vertices, colour, dashed in ((corners, BLUE, False), (corners @ rotation.T, RED, True)):
        for i in range(3):
            midpoint = (vertices[i] + vertices[(i + 1) % 3]) / 2
            outward = midpoint / np.linalg.norm(midpoint)
            arrow(ax, midpoint, 1.25 * outward, colour, open_tip=dashed, dashed=dashed)

    ax.plot(0, 0, ".", color=INK, markersize=2)
    radius = 0.98
    ax.add_patch(Arc((0, 0), 2 * radius, 2 * radius, theta1=3, theta2=52, color=INK, lw=0.7))
    end = radius * direction(56)
    tangent = direction(146)
    base = end - 0.115 * tangent
    wing = 0.048 * direction(56)
    ax.add_patch(Polygon([end, base + wing, base - wing], color=INK, linewidth=0.25))
    ax.text(*(1.32 * direction(27)), r"$60^\circ$", ha="center", va="center")
    ax.text(-0.70, 1.23, "Before", color=BLUE, ha="center", va="bottom")
    ax.text(0.65, 1.23, "After", color=RED, ha="center", va="bottom")


def main():
    parser = argparse.ArgumentParser(description="Draw an equilateral prism and its outward normals.")
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).resolve().parents[1] / "figures" / "quadrupole_axis.pdf")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"],
                         "font.size": 8.2, "mathtext.fontset": "stix", "pdf.fonttype": 42})
    fig = plt.figure(figsize=(3.15, 1.50))
    prism = fig.add_axes([0.015, 0.07, 0.42, 0.88])
    end = fig.add_axes([0.455, 0.06, 0.53, 0.88])
    corners = np.array([direction(angle) for angle in (60, 180, 300)])
    draw_prism(prism, corners)
    draw_end_view(end, corners)
    for ax in (prism, end):
        ax.set_aspect("equal")
        ax.set_axis_off()
    fig.savefig(args.output, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
