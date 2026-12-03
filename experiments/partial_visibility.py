import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial.transform import Rotation
from threadpoolctl import threadpool_limits

from experiments.paper_figures import STYLE, horizontal_grid, method_style
from experiments.sampling import read_triangle_mesh
from experiments.statistics import save_csv, wilson_interval
from hsa import hsa_align, moment_align, normals_to_coefficients, refine_rotation, second_moment


ROOT = Path(__file__).resolve().parents[1]
LOSS = np.array([0, 5, 10, 15, 20, 25])
SAMPLES = 8000
BANDWIDTH = 12
PAIRS = 100
SEED = 481362


def surface_mesh(path):
    vertices, faces = read_triangle_mesh(path)
    corners = vertices[faces]
    cross = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    sizes = np.linalg.norm(cross, axis=1)
    keep = sizes > 0
    normals = cross[keep] / sizes[keep, None]
    area = sizes[keep] / sizes[keep].sum()
    faces = faces[keep]
    centers = corners[keep].mean(axis=1)

    # Neighbouring faces share an edge. Distances follow their centres.
    edges = np.sort(faces[:, [[0, 1], [1, 2], [2, 0]]], axis=2).reshape(-1, 2)
    keys = edges[:, 0] * len(vertices) + edges[:, 1]
    order = np.argsort(keys)
    equal = np.flatnonzero(keys[order][:-1] == keys[order][1:])
    if np.any(keys[order][:-2] == keys[order][2:]):
        raise ValueError("An edge has more than two incident faces.")
    left, right = order[equal] // 3, order[equal + 1] // 3
    lengths = np.linalg.norm(centers[left] - centers[right], axis=1)
    graph = csr_matrix((lengths, (left, right)), shape=(len(faces), len(faces)))
    graph = graph + graph.T
    _, groups = connected_components(graph, directed=False)
    main = groups == np.argmax(np.bincount(groups, weights=area))
    return centers, normals, area, graph, main


def patch_order(centers, area, graph, main, view):
    # Begin at the face furthest towards the viewer on the main surface.
    seed_face = int(np.argmax(np.where(main, centers @ view, -np.inf)))
    distance = dijkstra(graph, indices=seed_face)
    order = np.argsort(distance, kind="stable")
    cumulative = np.r_[0., np.cumsum(area[order])]
    if cumulative[np.isfinite(distance).sum()] < LOSS[-1] / 100:
        raise ValueError("The connected surface is too small for the largest patch.")
    counts = [int(np.argmin(np.abs(cumulative - fraction / 100))) for fraction in LOSS]
    ranks = np.empty_like(order)
    ranks[order] = np.arange(len(order))
    return ranks, counts, cumulative[counts], seed_face


def observed_stream(rng, area, ranks, largest_cut):
    # The first N unmasked draws are an area-uniform sample of the visible surface.
    blocks = []
    accepted = 0
    while accepted < SAMPLES:
        block = rng.choice(len(area), size=SAMPLES, p=area)
        blocks.append(block)
        accepted += np.count_nonzero(ranks[block] >= largest_cut)
    return np.concatenate(blocks)


def measurement(normals):
    return normals_to_coefficients(normals, BANDWIDTH), second_moment(normals)


def error_degrees(estimate, truth):
    return float(np.degrees(Rotation.from_matrix(estimate @ truth.T).magnitude()))


def run_pair(surface, index):
    centers, normals, area, graph, main = surface
    rng_ref, rng_obs, rng_pose, rng_view = [
        np.random.default_rng(s) for s in np.random.SeedSequence([SEED, index]).spawn(4)
    ]
    truth = Rotation.random(random_state=rng_pose)
    view = rng_view.normal(size=3)
    view /= np.linalg.norm(view)
    ranks, counts, removed, seed_face = patch_order(centers, area, graph, main, view)
    ref_coef, ref_moment = measurement(normals[rng_ref.choice(len(area), size=SAMPLES, p=area)])
    draws = observed_stream(rng_obs, area, ranks, counts[-1])
    rows = []
    for target, count, actual in zip(LOSS, counts, removed):
        visible = draws[ranks[draws] >= count][:SAMPLES]
        obs_coef, obs_moment = measurement(truth.apply(normals[visible]))
        for name, align in (("HSA", hsa_align), ("Moment frame", moment_align)):
            raw = align(ref_coef, obs_coef, ref_moment, obs_moment).rotation
            fitted = refine_rotation(ref_coef, obs_coef, raw).rotation
            rows.append(dict(pair=index, loss_pct=int(target), actual_loss_pct=100 * actual,
                             removed_faces=count, seed_face=seed_face, method=name,
                             raw_deg=error_degrees(raw, truth.as_matrix()),
                             refined_deg=error_degrees(fitted, truth.as_matrix())))
    return rows


def summarize(rows):
    results = []
    for loss in LOSS:
        for method in ("HSA", "Moment frame"):
            selected = [r for r in rows if r["loss_pct"] == loss and r["method"] == method]
            for field in ("raw_deg", "refined_deg"):
                errors = [r[field] for r in selected]
                hits = int(np.sum(np.asarray(errors) < 5))
                low, high = wilson_interval(hits, len(errors))
                results.append(dict(loss_pct=int(loss), method=method, stage=field[:-4],
                                    successes=hits, trials=len(errors), success=hits/len(errors),
                                    wilson_low=low, wilson_high=high,
                                    median_deg=np.median(errors), p90_deg=np.percentile(errors, 90)))
    return results


def paired_comparison(rows):
    # Reuse the same resampled trial IDs for both methods and all losses.
    rng = np.random.default_rng(SEED + 1)
    resamples = rng.integers(PAIRS, size=(10000, PAIRS))
    paired = []
    for loss in LOSS:
        by_method = {}
        for name in ("HSA", "Moment frame"):
            selected = sorted((r for r in rows if r["loss_pct"] == loss and r["method"] == name),
                              key=lambda row: row["pair"])
            by_method[name] = np.array([r["refined_deg"] < 5 for r in selected])
        hsa, moment = by_method["HSA"], by_method["Moment frame"]
        change = hsa.astype(float) - moment
        low, high = 100 * np.quantile(change[resamples].mean(axis=1), [.025, .975])
        paired.append(dict(loss_pct=int(loss), both=np.sum(hsa & moment),
                           hsa_only=np.sum(hsa & ~moment), moment_only=np.sum(moment & ~hsa),
                           neither=np.sum(~hsa & ~moment), difference_pp=100 * change.mean(),
                           bootstrap_low_pp=low, bootstrap_high_pp=high))
    return paired


@plt.rc_context(STYLE)
def draw_figure(summary, path):
    fig, axis = plt.subplots(figsize=(3.25, 2.13))
    fig.subplots_adjust(left=0.165, right=0.84, bottom=0.23, top=0.95)
    limits = []
    for name, method, shift in (("HSA", "hsa", -0.28), ("Moment frame", "moment", 0.28)):
        rows = sorted((r for r in summary if r["method"] == name and r["stage"] == "refined"),
                      key=lambda row: row["loss_pct"])
        removed = np.array([r["loss_pct"] for r in rows])
        success = 100 * np.array([r["success"] for r in rows])
        low = 100 * np.array([r["wilson_low"] for r in rows])
        high = 100 * np.array([r["wilson_high"] for r in rows])
        limits.extend(low)
        # Shift the markers slightly to show both intervals at full coverage.
        style = method_style(method)
        axis.errorbar(removed + shift, success, yerr=np.maximum(0, [success-low, high-success]),
                      capsize=2, elinewidth=0.9, linestyle="-" if method == "hsa" else "--",
                      **style, label=name)
        axis.annotate(f"{success[-1]:.0f}%", (removed[-1]+shift, success[-1]),
                      xytext=(5, 0), textcoords="offset points", va="center",
                      color=style["color"], fontsize=8)
    bottom = max(0, 10 * np.floor((min(limits) - 2) / 10))
    axis.set(xlabel="Surface area removed (%)", ylabel=r"Rotations within $5^\circ$ (%)",
             xticks=LOSS, yticks=np.arange(bottom, 101, 10),
             xlim=(-1.5, LOSS[-1] + 1), ylim=(bottom, 104))
    horizontal_grid(axis)
    axis.legend(loc="lower left", handlelength=2.1, borderaxespad=0.28, labelspacing=0.25)
    fig.savefig(path, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Rotation estimation from a bunny scan missing one surface patch.")
    parser.add_argument("--mesh", type=Path, default=ROOT / "data/bunny.ply")
    parser.add_argument("--output", type=Path, default=ROOT / "results/partial_visibility")
    parser.add_argument("--figure", type=Path, help="figure path (defaults to OUTPUT/PartialVisibility.pdf)")
    args = parser.parse_args()
    figure = args.figure or args.output / "PartialVisibility.pdf"
    files = ("trials.csv", "summary.csv", "paired.csv", "protocol.json")
    if figure.exists() or any((args.output / name).exists() for name in files):
        raise FileExistsError("Choose new output paths to preserve an earlier run.")
    args.output.mkdir(parents=True, exist_ok=True)
    figure.parent.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        surface = surface_mesh(args.mesh)
        rows = [r for index in range(PAIRS) for r in run_pair(surface, index)]
    summary = summarize(rows)
    save_csv(args.output / "trials.csv", rows)
    save_csv(args.output / "summary.csv", summary)
    save_csv(args.output / "paired.csv", paired_comparison(rows))
    protocol = dict(seed=SEED, pairs=PAIRS, normals_per_scan=SAMPLES, bandwidth=BANDWIDTH,
                    target_missing_percent=LOSS.tolist(), blas_threads=1,
                    mesh_sha256=hashlib.sha256(args.mesh.read_bytes()).hexdigest(),
                    largest_triangle_area_percent=100 * surface[2].max(),
                    main_component_area_fraction=surface[2][surface[-1]].sum())
    (args.output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    draw_figure(summary, figure)


if __name__ == "__main__":
    main()
