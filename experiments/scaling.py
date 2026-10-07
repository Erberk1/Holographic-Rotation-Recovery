import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/hsa-tsp-matplotlib")

import argparse
import csv
import hashlib
import json
import platform
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import scipy
from scipy.special import sph_harm_y
from scipy.spatial.transform import Rotation
from threadpoolctl import threadpool_info, threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.sampling import mesh_distribution, sample_mesh
from hsa import grid_align, hsa_align, moment_align, normals_to_coefficients, prepare_grid
from hsa import refine_rotation, rotate_coefficients, rotation_error, second_moment
from hsa.harmonics import _theta_basis, _y_basis, generators

METHODS = ("hsa", "moment", "grid")
BANDLIMITS = (8, 12, 16, 24, 32, 48)
COLORS = {"hsa": "#17678d", "moment": "#bb5b22", "grid": "#626765"}
LABELS = {"hsa": "Two-circle HSA", "moment": "Moment frame", "grid": "SO(3) grid"}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sources():
    paths = sorted((ROOT / "hsa").glob("*.py"))
    paths += [Path(__file__).resolve(), ROOT / "experiments/sampling.py"]
    return {str(path.relative_to(ROOT)): digest(path) for path in paths}


def save_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def exact_template(seed, bandlimit=48):
    rng = np.random.default_rng(seed)
    bands = [np.zeros(2 * ell + 1, dtype=complex) for ell in range(bandlimit + 1)]
    bands[0][0] = 1 / np.sqrt(4 * np.pi)
    quadratic = np.array([-0.5, -0.2, 0.7])
    bands[2][2] = quadratic[2] / (2 * np.sqrt(5 * np.pi))
    bands[2][0] = bands[2][4] = (quadratic[0] - quadratic[1]) / np.sqrt(120 * np.pi)
    envelope = 0.0
    for ell in range(3, bandlimit + 1):
        band = bands[ell]
        band[ell] = rng.normal()
        for m in range(1, ell + 1):
            band[ell + m] = (rng.normal() + 1j * rng.normal()) / np.sqrt(2)
            band[ell - m] = (-1) ** m * band[ell + m].conjugate()
        band /= np.linalg.norm(band) * (2 * ell + 1)
        envelope += np.linalg.norm(band) * np.sqrt((2 * ell + 1) / (4 * np.pi))
    # The higher orders change 4*pi*f by at most 0.2 everywhere.
    for band in bands[3:]:
        band *= 0.2 / (4 * np.pi * envelope)
    moment = np.eye(3) / 3 + np.diag(2 * quadratic / 15)
    return bands, moment


def control_checks():
    bands, moment = exact_template(2701, 8)
    z, weights = np.polynomial.legendre.leggauss(14)
    phi = np.arange(36) * 2 * np.pi / 36
    theta, azimuth = np.meshgrid(np.arccos(z), phi, indexing="ij")
    normals = np.column_stack((np.sin(theta).ravel() * np.cos(azimuth).ravel(),
                               np.sin(theta).ravel() * np.sin(azimuth).ravel(),
                               np.cos(theta).ravel()))
    density = np.zeros(theta.size, dtype=complex)
    for ell, band in enumerate(bands):
        values = sph_harm_y(ell, np.arange(-ell, ell + 1)[:, None], theta.ravel(), azimuth.ravel())
        density += band @ values
    area_weights = np.repeat(weights, len(phi)) * 2 * np.pi / len(phi)
    measured_moment = normals.T @ ((area_weights * density.real)[:, None] * normals)
    mass_error = abs(np.sum(area_weights * density.real) - 1)
    moment_error = np.max(abs(measured_moment - moment))
    assert mass_error < 1e-13 and moment_error < 1e-13
    assert np.max(abs(density.imag)) < 1e-14
    assert density.real.min() >= 0.3 / (4 * np.pi)
    truth = Rotation.from_rotvec([0.7, -0.4, 1.1]).as_matrix()
    result = hsa_align(bands, rotate_coefficients(bands, truth), moment, truth @ moment @ truth.T)
    error = rotation_error(result.rotation, truth)
    assert error < 1e-4
    return {"normalization_error": float(mass_error), "second_moment_error": float(moment_error),
            "checked_minimum_density": float(density.real.min()), "analytic_density_lower_bound": 0.3 / (4 * np.pi),
            "exact_control_rotation_error_degrees": error, "passed": True}


def make_inputs(protocol):
    archive = {}
    distribution = mesh_distribution(ROOT / "data/bunny.ply")
    templates, references, observations, truths, seeds = {}, {}, {}, {}, {}
    for group in range(protocol["reference_groups"]):
        template_seed, reference_seed = np.random.SeedSequence([protocol["seed"], group, 0]).generate_state(2)
        templates[group] = exact_template(int(template_seed))
        references[group] = sample_mesh(protocol["sample_count"], distribution, int(reference_seed))
        archive[f"coefficients_{group}"] = np.concatenate(templates[group][0])
        archive[f"moment_{group}"] = templates[group][1]
        archive[f"reference_normals_{group}"] = references[group]
        for pose in range(protocol["poses_per_reference"]):
            sample_seed, rotation_seed, order_seed = np.random.SeedSequence([protocol["seed"], group, pose + 1]).generate_state(3)
            truth = Rotation.random(random_state=np.random.default_rng(int(rotation_seed))).as_matrix()
            observations[group, pose] = sample_mesh(protocol["sample_count"], distribution, int(sample_seed)) @ truth.T
            truths[group, pose] = truth
            seeds[group, pose] = tuple(int(value) for value in [template_seed, reference_seed, sample_seed, rotation_seed, order_seed])
            archive[f"observation_normals_{group}_{pose}"] = observations[group, pose]
            archive[f"truth_{group}_{pose}"] = truth
            archive[f"seeds_{group}_{pose}"] = np.array(seeds[group, pose], dtype=np.uint32)
    return templates, references, observations, truths, seeds, archive


def prepare(normals, bandlimit):
    start = time.perf_counter()
    coefficients = normals_to_coefficients(normals, bandlimit)
    moment = second_moment(normals)
    return coefficients, moment, time.perf_counter() - start


def solve(name, reference, observation, moment_ref, moment_obs, grid):
    start = time.perf_counter()
    if name == "hsa":
        result = hsa_align(reference, observation, moment_ref, moment_obs)
    elif name == "moment":
        result = moment_align(reference, observation, moment_ref, moment_obs)
    else:
        result = grid_align(reference, observation, grid)
    return result, time.perf_counter() - start


def run(output):
    protocol_path = ROOT / "experiments/scaling_protocol.json"
    protocol = json.loads(protocol_path.read_text())
    if (output / "trials.csv").exists():
        raise FileExistsError("Choose a new output directory to preserve the recorded study.")
    output.mkdir(parents=True, exist_ok=True)
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    initial_sources = sources()
    for relative in initial_sources:
        target = output / "source" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / relative, target)
    templates, references, observations, truths, seeds, archive = make_inputs(protocol)
    np.savez_compressed(output / "inputs.npz", **archive)
    metadata = {"started_utc": datetime.now(timezone.utc).isoformat(), "python": sys.version,
                "numpy": np.__version__, "scipy": scipy.__version__, "platform": platform.platform(),
                "host_scheduling": os.environ.get("HSA_TIMING_NOTE", "Shared desktop host; competing activity was not automatically monitored."),
                "threadpools": threadpool_info(), "command": sys.argv, "source_sha256": initial_sources,
                "protocol_sha256": digest(output / "protocol.json"), "inputs_sha256": digest(output / "inputs.npz"),
                "mesh_sha256": digest(ROOT / "data/bunny.ply"), "control_checks": control_checks()}
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    rows, setup_rows = [], []
    with (output / "trials.csv").open("w", newline="") as handle:
        writer = None
        for bandlimit in protocol["bandlimits"]:
            generators.cache_clear()
            _y_basis.cache_clear()
            _theta_basis.cache_clear()
            start = time.perf_counter()
            for ell in range(bandlimit + 1):
                _y_basis(ell)
            rotation_setup = time.perf_counter() - start
            start = time.perf_counter()
            _theta_basis(bandlimit, 4 * bandlimit + 2)
            transform_setup = time.perf_counter() - start
            start = time.perf_counter()
            grid = prepare_grid(bandlimit)
            grid_setup = time.perf_counter() - start
            setup_rows.append({"bandlimit": bandlimit, "rotation_basis_seconds": rotation_setup,
                               "transform_basis_seconds": transform_setup, "grid_table_seconds": grid_setup,
                               "grid_table_bytes": sum(matrix.nbytes for tables in grid.tables for matrix in tables)})
            a, moment = templates[0]
            warm_a = a[:bandlimit + 1]
            warm_truth = Rotation.from_rotvec([0.17, -0.28, 0.31]).as_matrix()
            warm_b = rotate_coefficients(warm_a, warm_truth)
            for name in METHODS:
                result, _ = solve(name, warm_a, warm_b, moment, warm_truth @ moment @ warm_truth.T, grid)
                refine_rotation(warm_a, warm_b, result.rotation)
            for dataset in ("exact_coefficients", "bunny"):
                for group in range(protocol["reference_groups"]):
                    if dataset == "bunny":
                        a, moment_a, reference_seconds = prepare(references[group], bandlimit)
                    else:
                        a = templates[group][0][:bandlimit + 1]
                        moment_a, reference_seconds = templates[group][1], 0.0
                    for pose in range(protocol["poses_per_reference"]):
                        truth = truths[group, pose]
                        if dataset == "bunny":
                            b, moment_b, observation_seconds = prepare(observations[group, pose], bandlimit)
                        else:
                            b = rotate_coefficients(a, truth)
                            moment_b = truth @ moment_a @ truth.T
                            observation_seconds = 0.0
                        template_seed, reference_seed, sample_seed, rotation_seed, order_seed = seeds[group, pose]
                        order = np.random.default_rng(np.random.SeedSequence([order_seed, bandlimit, int(dataset == "bunny")])).permutation(METHODS)
                        for order_index, name in enumerate(order):
                            result, solve_seconds = solve(name, a, b, moment_a, moment_b, grid)
                            start = time.perf_counter()
                            refined = refine_rotation(a, b, result.rotation)
                            refine_seconds = time.perf_counter() - start
                            for stage, estimate, extra in (("raw", result, 0.0), ("refined", refined, refine_seconds)):
                                setup_seconds = rotation_setup + (transform_setup if dataset == "bunny" else 0.0) + (grid_setup if name == "grid" else 0.0)
                                row = {"dataset": dataset, "bandlimit": bandlimit, "reference_group": group,
                                       "pose_index": pose, "sample_count": protocol["sample_count"] if dataset == "bunny" else 0,
                                       "template_seed": template_seed, "reference_seed": reference_seed,
                                       "observation_seed": sample_seed, "pose_seed": rotation_seed, "order_seed": order_seed,
                                       "method": name, "stage": stage, "method_order": order_index,
                                       "error_degrees": rotation_error(estimate.rotation, truth), "cost": estimate.cost,
                                       "reference_preparation_seconds": reference_seconds, "observation_preparation_seconds": observation_seconds,
                                       "solver_seconds": solve_seconds, "refinement_seconds": extra,
                                       "alignment_seconds": solve_seconds + extra,
                                       "warm_query_seconds": observation_seconds + solve_seconds + extra,
                                       "setup_seconds": setup_seconds,
                                       "complete_pair_seconds": setup_seconds + reference_seconds + observation_seconds + solve_seconds + extra,
                                       "refinement_iterations": getattr(estimate, "iterations", 0),
                                       "refinement_converged": getattr(estimate, "converged", False)}
                                for i, value in enumerate(truth.flat):
                                    row[f"true_r{i // 3}{i % 3}"] = float(value)
                                for i, value in enumerate(estimate.rotation.flat):
                                    row[f"estimate_r{i // 3}{i % 3}"] = float(value)
                                if writer is None:
                                    writer = csv.DictWriter(handle, fieldnames=list(row))
                                    writer.writeheader()
                                writer.writerow(row)
                                rows.append(row)
                        handle.flush()
                print(f"L={bandlimit}: {dataset} complete", flush=True)
            save_csv(output / "setup.csv", setup_rows)
    metadata.update({"finished_utc": datetime.now(timezone.utc).isoformat(), "rows": len(rows),
                     "case_evaluations": len(rows) // 6, "sources_unchanged_during_run": initial_sources == sources(),
                     "trials_sha256": digest(output / "trials.csv")})
    assert metadata["sources_unchanged_during_run"]
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    summarize(output)


def read_rows(path):
    with path.open() as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        for key, value in row.items():
            if key not in ("dataset", "method", "stage", "refinement_converged"):
                row[key] = float(value)
    return rows


def summarize(output):
    rows = read_rows(output / "trials.csv")
    summary = []
    for dataset in ("exact_coefficients", "bunny"):
        for bandlimit in BANDLIMITS:
            for method in METHODS:
                for stage in ("raw", "refined"):
                    selected = [r for r in rows if (r["dataset"], r["bandlimit"], r["method"], r["stage"]) == (dataset, bandlimit, method, stage)]
                    errors = np.array([r["error_degrees"] for r in selected])
                    row = {"dataset": dataset, "bandlimit": bandlimit, "method": method, "stage": stage,
                           "trials": len(selected), "successes_below_5_degrees": int(np.sum(errors < 5)),
                           "median_error_degrees": float(np.median(errors)), "p90_error_degrees": float(np.quantile(errors, 0.9)),
                           "maximum_error_degrees": float(errors.max())}
                    for field in ("reference_preparation_seconds", "observation_preparation_seconds", "solver_seconds",
                                  "refinement_seconds", "alignment_seconds", "warm_query_seconds", "complete_pair_seconds"):
                        row["median_" + field] = float(np.median([r[field] for r in selected]))
                    summary.append(row)
    save_csv(output / "summary.csv", summary)
    return summary


def check(output):
    metadata = json.loads((output / "metadata.json").read_text())
    rows = read_rows(output / "trials.csv")
    pairs, shared_poses = {}, {}
    for row in rows:
        matrix = np.array([row[f"estimate_r{i}{j}"] for i in range(3) for j in range(3)]).reshape(3, 3)
        truth = np.array([row[f"true_r{i}{j}"] for i in range(3) for j in range(3)]).reshape(3, 3)
        assert np.linalg.norm(matrix.T @ matrix - np.eye(3)) < 1e-10 and np.linalg.det(matrix) > 0.999999
        assert abs(rotation_error(matrix, truth) - row["error_degrees"]) < 1e-8
        key = (row["dataset"], row["bandlimit"], row["reference_group"], row["pose_index"], row["method"])
        pairs.setdefault(key, {})[row["stage"]] = row
        pose_key = (row["reference_group"], row["pose_index"])
        if pose_key in shared_poses:
            assert np.array_equal(shared_poses[pose_key], truth)
        shared_poses[pose_key] = truth
    for pair in pairs.values():
        assert set(pair) == {"raw", "refined"}
        assert pair["refined"]["cost"] <= pair["raw"]["cost"] + 1e-12
    for relative, expected in metadata["source_sha256"].items():
        assert digest(output / "source" / relative) == expected
    assert digest(output / "inputs.npz") == metadata["inputs_sha256"]
    assert digest(output / "trials.csv") == metadata["trials_sha256"]
    assert metadata["sources_unchanged_during_run"]
    report = {"passed": True, "rows": len(rows), "shared_poses": len(shared_poses),
              "source_and_input_hashes_verified": True, "monotone_refinement": True,
              "all_rotations_and_recorded_errors_verified": True, "control_checks": control_checks()}
    (output / "checks.json").write_text(json.dumps(report, indent=2) + "\n")
    return report




def report(output, figures=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from experiments.vector_export import save_pgf

    rows = summarize(output)
    plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.titlesize": 9,
                         "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.8), constrained_layout=True)
    panels = ((axes[0, 0], "exact_coefficients", "median_alignment_seconds"),
              (axes[0, 1], "bunny", "median_alignment_seconds"),
              (axes[1, 0], "bunny", "median_warm_query_seconds"))
    for axis, dataset, field in panels:
        for method in METHODS:
            for stage, linestyle in (("raw", "--"), ("refined", "-")):
                chosen = [r for r in rows if r["dataset"] == dataset and r["method"] == method and r["stage"] == stage]
                axis.plot(BANDLIMITS, [1000 * r[field] for r in chosen], linestyle=linestyle,
                          color=COLORS[method], marker="o", markersize=2.5, linewidth=1)
        axis.set_ylabel("Median time (ms)")
    for method in METHODS:
        chosen = [r for r in rows if r["dataset"] == "bunny" and r["method"] == method and r["stage"] == "refined"]
        axes[1, 1].plot(BANDLIMITS, [r["median_error_degrees"] for r in chosen],
                       color=COLORS[method], marker="o", markersize=2.5, linewidth=1)
        axes[1, 1].plot(BANDLIMITS, [r["p90_error_degrees"] for r in chosen],
                       color=COLORS[method], linestyle=":", linewidth=1)
    for axis in axes.flat:
        axis.set_xscale("log", base=2)
        axis.set_xticks([8, 16, 32, 48], labels=["8", "16", "32", "48"])
        axis.set_yscale("log")
        axis.set_xlabel("Band limit $L$")
        axis.grid(alpha=0.18)
    axes[1, 1].set_ylabel("Refined angle error (degrees)")
    axes[1, 1].axhline(5, color="0.65", linewidth=0.5)
    axes[0, 0].set_title("(a) Exact coefficients: warm alignment")
    axes[0, 1].set_title("(b) Bunny normals: warm alignment")
    axes[1, 0].set_title("(c) Bunny normals: query + alignment")
    axes[1, 1].set_title("(d) Bunny normals: accuracy")
    handles = [Line2D([0], [0], color=COLORS[name], label=LABELS[name]) for name in METHODS]
    handles += [Line2D([0], [0], color="black", linestyle="--", label="Raw time"),
                Line2D([0], [0], color="black", label="Refined time / median error"),
                Line2D([0], [0], color="black", linestyle=":", label="90th error percentile")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.52, -0.06), ncol=3, frameon=False, fontsize=7)
    if figures is None:
        figures = ROOT / "figures" if output.resolve() == (ROOT / "results/scaling").resolve() else output / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    fig.savefig(figures / "scaling.pdf", bbox_inches="tight")
    fig.savefig(figures / "scaling.png", bbox_inches="tight", dpi=220)
    save_pgf(fig, figures / "scaling.pgf")
    plt.close(fig)
    print(json.dumps(check(output), indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("run", "report", "check"))
    parser.add_argument("--output", default="results/scaling")
    parser.add_argument("--figures", type=Path)
    arguments = parser.parse_args()
    output = ROOT / arguments.output
    with threadpool_limits(limits=1):
        if arguments.action == "run":
            run(output)
            report(output, arguments.figures)
        elif arguments.action == "report":
            report(output, arguments.figures)
        else:
            print(json.dumps(check(output), indent=2))


if __name__ == "__main__":
    main()
