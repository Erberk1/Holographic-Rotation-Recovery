import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMBA_NUM_THREADS", "1")

import argparse
import csv
from datetime import datetime, timezone
import gc
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import resource
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from scipy.spatial.transform import Rotation
from threadpoolctl import threadpool_info, threadpool_limits

from experiments.joint_comparators import prepare_soft, soft_align
from hsa import normals_to_coefficients, refine_rotation, rotation_error
from hsa.harmonics import _theta_basis, _y_basis, generators


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + "\n")


def write_csv(path, rows):
    with Path(path).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def source_paths():
    import pysofft

    files = {str(path.relative_to(ROOT)): path for path in sorted((ROOT / "hsa").glob("*.py"))}
    for name in ("joint_comparators.py", "joint_resolution_check.py"):
        files["experiments/" + name] = ROOT / "experiments" / name
    package = Path(pysofft.__file__).resolve().parent
    for path in sorted(package.glob("*.py")):
        files["vendor_pysofft/" + path.name] = path
    return files


def freeze(output, baseline):
    if output.exists():
        raise FileExistsError("Use a new output directory; existing comparison files are preserved.")
    original = json.loads((baseline / "metadata.json").read_text())
    originals = {name: sha256(baseline / name) for name in
                 ("protocol.json", "trials.csv", "metadata.json", "input_manifest.json")}
    assert originals["protocol.json"] == original["protocol_sha256"]
    assert originals["trials.csv"] == original["trials_sha256"]
    manifest = json.loads((baseline / "input_manifest.json").read_text())
    # Reuse every degenerate pair; this comparison adds no independent measurements.
    inputs = sorted((row for row in manifest if row["condition"] == "degenerate"),
                    key=lambda row: row["pair_index"])
    assert [row["pair_index"] for row in inputs] == list(range(24))
    for row in inputs:
        assert sha256(baseline / row["input_file"]) == row["sha256"]
    files = source_paths()
    for name, path in files.items():
        if name in original["source_sha256"]:
            assert sha256(path) == original["source_sha256"][name], name
    protocol = {
        "name": "Post-hoc SOFT rotation-grid resolution comparison",
        "frozen_utc": utc_now(),
        "status": "Diagnostic selected after examining the original benchmark; not prespecified evidence or new independent pairs.",
        "baseline_relative_to_output": os.path.relpath(baseline, output),
        "baseline_hashes": originals,
        "condition": "degenerate",
        "pair_indices": list(range(24)),
        "bandlimits": [24, 48],
        "oversample": 2,
        "grid": "B=2*(L+1), 2B nodes per Euler angle; higher harmonic degrees are zero-padded.",
        "refinement": {"max_iterations": 30, "tolerance": 1e-9},
        "success_threshold_degrees": 5.0,
        "independent_pairs": 24,
        "bandwidth_evaluations": 48,
        "selection": "All 24 original degenerate pairs at both degrees, including successes and failures.",
        "timing": "Fresh harmonic preparation of both measured inputs; solve and common refinement timed separately. File IO, truth evaluation, planning, and warmup excluded from warm pair cost. Original timing comparisons come from the earlier run and are not simultaneous paired measurements.",
        "warmup": "Independent fixed synthetic cloud, seed 74182, 2048 directions, only for setup and first-call warmup.",
        "resources": "One plan at a time. Actual peak process RSS is recorded.",
        "host": "BLAS/OpenMP/Numba limits one; unrelated host activity is not monitored.",
        "qualification": "The grid maximum and subsequent local refinement do not provide a continuous SO(3) global certificate.",
        "source_sha256": {name: sha256(path) for name, path in files.items()},
    }
    output.mkdir(parents=True)
    for name, path in files.items():
        destination = output / "source" / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination)
    write_json(output / "protocol.json", protocol)
    write_json(output / "input_manifest.json", inputs)
    print(f"Frozen diagnostic: {output / 'protocol.json'}", flush=True)


def timed(function, *args, **kwargs):
    started = time.perf_counter()
    result = function(*args, **kwargs)
    return result, time.perf_counter() - started


def peak_rss_mib():
    maximum = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return maximum / (1024 * 1024) if sys.platform == "darwin" else maximum / 1024


def rotation_fields(matrix):
    assert np.all(np.isfinite(matrix))
    assert np.linalg.norm(matrix.T @ matrix - np.eye(3)) < 1e-8
    assert abs(np.linalg.det(matrix) - 1) < 1e-8
    return {f"estimate_r{i}{j}": float(matrix[i, j]) for i in range(3) for j in range(3)}


def summarize(output, original, comparison):
    summary = []
    for degree in (24, 48):
        for stage in ("raw", "refined"):
            groups = [("SOFT doubled grid", [r for r in comparison if r["bandlimit"] == degree and r["stage"] == stage], "resolution comparison")]
            for method in ("soft", "hsa"):
                rows = [r for r in original if int(r["bandlimit"]) == degree and r["stage"] == stage and r["method"] == method]
                groups.append(("SOFT original grid" if method == "soft" else "HSA original", rows, "original benchmark"))
            for label, rows, timing_run in groups:
                errors = np.array([float(row["error_degrees"]) for row in rows])
                summary.append({"bandlimit": degree, "stage": stage, "method": label,
                                "pairs": len(rows), "successes": int(np.sum(errors < 5)),
                                "median_error_degrees": float(np.median(errors)),
                                "p90_error_degrees": float(np.percentile(errors, 90)),
                                "median_pair_seconds": float(np.median([float(row["complete_pair_seconds"]) for row in rows])),
                                "timing_run": timing_run})
    write_csv(output / "summary.csv", summary)
    lines = ["Post-hoc SOFT resolution comparison", "", "All 24 original degenerate pairs were reused at L=24 and L=48. There are no new independent pairs.", "The doubled grid was fixed before this diagnostic and does not provide a global certificate.", "Original and diagnostic runtime measurements were made in separate runs.", ""]
    for row in summary:
        lines.append(f"L={row['bandlimit']}, {row['stage']}, {row['method']}: {row['successes']}/{row['pairs']} below5deg; median {row['median_error_degrees']:.3f}deg; p90 {row['p90_error_degrees']:.3f}deg; pair {1000*row['median_pair_seconds']:.2f}ms ({row['timing_run']}).")
    for degree in (24, 48):
        rows = [row for row in comparison if row["bandlimit"] == degree and row["stage"] == "refined"]
        better = sum(row["common_cost"] < row["original_soft_common_cost"] - 1e-12 for row in rows)
        worse = sum(row["common_cost"] > row["original_soft_common_cost"] + 1e-12 for row in rows)
        failures = [row["pair_index"] for row in rows if row["error_degrees"] >= 5]
        lines.append(f"L={degree} refined: lower common cost on {better}/24, higher on {worse}/24, equal within1e-12 on {24-better-worse}/24; remaining failed pair indices {failures}.")
    (output / "report.txt").write_text("\n".join(lines) + "\n")


def run(output):
    protocol = json.loads((output / "protocol.json").read_text())
    if (output / "trials.csv").exists():
        raise FileExistsError("This frozen diagnostic already has trials; use a new output directory.")
    baseline = (output / protocol["baseline_relative_to_output"]).resolve()
    for name, expected in protocol["baseline_hashes"].items():
        assert sha256(baseline / name) == expected, name
    files = source_paths()
    for name, expected in protocol["source_sha256"].items():
        assert sha256(files[name]) == expected, name
    inputs = json.loads((output / "input_manifest.json").read_text())
    with (baseline / "trials.csv").open(newline="") as handle:
        original = [row for row in csv.DictReader(handle) if row["condition"] == "degenerate"
                    and int(row["bandlimit"]) in (24, 48) and row["method"] in ("soft", "hsa")]
    original_index = {(int(r["pair_index"]), int(r["bandlimit"]), r["method"], r["stage"]): r for r in original}
    write_csv(output / "baseline_subset.csv", original)
    metadata = {"started_utc": utc_now(), "protocol_sha256": sha256(output / "protocol.json"),
                "source_sha256": protocol["source_sha256"], "input_manifest_sha256": sha256(output / "input_manifest.json"),
                "python": sys.version, "platform": platform.platform(), "command": sys.argv,
                "versions": {name: importlib.metadata.version(name) for name in
                             ("numpy", "scipy", "pysofft", "numba", "llvmlite", "threadpoolctl")}}
    write_json(output / "metadata.json", metadata)
    rng = np.random.default_rng(74182)
    warm_ref = rng.normal(size=(2048, 3))
    warm_ref /= np.linalg.norm(warm_ref, axis=1)[:, None]
    warm_obs = warm_ref @ Rotation.from_rotvec([0.17, -0.28, 0.31]).as_matrix().T
    rows, setup_rows = [], []
    with threadpool_limits(limits=1):
        metadata["threadpools_during_measurements"] = threadpool_info()
        with (output / "trials.csv").open("w", newline="") as handle:
            writer = None
            for degree in protocol["bandlimits"]:
                generators.cache_clear()
                _y_basis.cache_clear()
                _theta_basis.cache_clear()
                started = time.perf_counter()
                for ell in range(degree + 1):
                    _y_basis(ell)
                _theta_basis(degree, 4 * degree + 2)
                common_setup = time.perf_counter() - started
                # Increase the rotation grid while retaining the same harmonic degree.
                plan, plan_seconds = timed(prepare_soft, degree, protocol["oversample"])
                a = normals_to_coefficients(warm_ref, degree)
                b = normals_to_coefficients(warm_obs, degree)
                warm, first_seconds = timed(soft_align, a, b, plan)
                _, refinement_warmup = timed(refine_rotation, a, b, warm.rotation, max_iter=30, tolerance=1e-9)
                plan_bytes = sum(array.nbytes for array in (plan.transform.wigners,
                    plan.transform.wigners_transposed, plan.transform.grid, plan.transform.coeff_grid,
                    plan.transform.legendre_weights, plan.indices, plan.reference_indices,
                    plan.observation_indices, plan.factors))
                setup_rows.append({"bandlimit": degree, "transform_bandwidth": plan.transform.bw,
                                   "grid_nodes_per_angle": 2 * plan.transform.bw,
                                   "common_basis_seconds": common_setup, "plan_seconds": plan_seconds,
                                   "first_call_seconds": first_seconds, "refinement_warmup_seconds": refinement_warmup,
                                   "plan_array_bytes": plan_bytes, "peak_process_rss_mib": peak_rss_mib()})
                write_csv(output / "setup.csv", setup_rows)
                print(f"Setup L={degree}, B={plan.transform.bw}, plan {plan_bytes / 2**20:.1f}MiB; peakRSS {peak_rss_mib():.1f}MiB", flush=True)
                for item in inputs:
                    path = baseline / item["input_file"]
                    assert sha256(path) == item["sha256"]
                    with np.load(path) as archive:
                        normals_ref = archive["reference_normals"]
                        normals_obs = archive["observation_normals"]
                        truth = archive["truth"]
                    a, reference_seconds = timed(normals_to_coefficients, normals_ref, degree)
                    b, observation_seconds = timed(normals_to_coefficients, normals_obs, degree)
                    estimate, solve_seconds = timed(soft_align, a, b, plan)
                    refined, refinement_seconds = timed(refine_rotation, a, b, estimate.rotation,
                                                       max_iter=30, tolerance=1e-9)
                    for stage, result, ref_seconds in (("raw", estimate, 0.0), ("refined", refined, refinement_seconds)):
                        old = original_index[item["pair_index"], degree, "soft", stage]
                        old_hsa = original_index[item["pair_index"], degree, "hsa", stage]
                        setup_seconds = common_setup + plan_seconds + first_seconds
                        if stage == "refined":
                            setup_seconds += refinement_warmup
                        error = float(rotation_error(result.rotation, truth))
                        row = {"condition": "degenerate", "pair_index": item["pair_index"],
                               "bandlimit": degree, "method": "soft_oversample2", "stage": stage,
                               "status": "ok", "error_degrees": error, "success": error < 5.0,
                               "native_cost": float(estimate.cost), "common_cost": float(result.cost),
                               "reference_preparation_seconds": reference_seconds,
                               "observation_preparation_seconds": observation_seconds,
                               "solver_seconds": solve_seconds, "refinement_seconds": ref_seconds,
                               "warm_query_seconds": observation_seconds + solve_seconds + ref_seconds,
                               "complete_pair_seconds": reference_seconds + observation_seconds + solve_seconds + ref_seconds,
                               "setup_seconds": setup_seconds,
                               "cold_pair_seconds": setup_seconds + reference_seconds + observation_seconds + solve_seconds + ref_seconds,
                               "refinement_iterations": getattr(result, "iterations", 0),
                               "refinement_converged": getattr(result, "converged", False),
                               "input_file": item["input_file"], "input_sha256": item["sha256"],
                               "original_soft_error_degrees": float(old["error_degrees"]),
                               "original_soft_common_cost": float(old["common_cost"]),
                               "original_hsa_error_degrees": float(old_hsa["error_degrees"]),
                               "original_hsa_common_cost": float(old_hsa["common_cost"]),
                               "common_cost_change_from_original_soft": float(result.cost) - float(old["common_cost"])}
                        row.update(rotation_fields(result.rotation))
                        if writer is None:
                            writer = csv.DictWriter(handle, fieldnames=list(row))
                            writer.writeheader()
                        writer.writerow(row)
                        handle.flush()
                        rows.append(row)
                    print(f"L={degree}, pair={item['pair_index']:02d}, raw={rotation_error(estimate.rotation, truth):.3f}, refined={rotation_error(refined.rotation, truth):.3f}, peakRSS={peak_rss_mib():.1f}MiB", flush=True)
                del plan
                gc.collect()
    for name, expected in protocol["baseline_hashes"].items():
        assert sha256(baseline / name) == expected
    for name, expected in protocol["source_sha256"].items():
        assert sha256(files[name]) == expected
    metadata.update({"finished_utc": utc_now(), "rows": len(rows), "independent_pairs_reused": 24,
                     "baseline_unchanged": True, "sources_unchanged": True,
                     "peak_process_rss_mib": peak_rss_mib(), "trials_sha256": sha256(output / "trials.csv")})
    assert len(rows) == 96
    write_json(output / "metadata.json", metadata)
    summarize(output, original, rows)
    print((output / "report.txt").read_text(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("freeze", "run"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, default=ROOT / "results" / "joint")
    args = parser.parse_args()
    if args.action == "freeze":
        freeze(args.output.resolve(), args.baseline.resolve())
    else:
        run(args.output.resolve())
