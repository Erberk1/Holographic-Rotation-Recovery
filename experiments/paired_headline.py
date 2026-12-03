import os

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[variable] = "1"

import argparse
import csv
import hashlib
import json
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from threadpoolctl import threadpool_info, threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.joint_sampling import sample_noisy_density

SEED, PAIRS, DEGREE, COUNT = 2026120306, 200, 24, 64000
METHODS = {2: ("hsa", "moment", "soft", "soft2", "rings"), 5: ("hsa", "rings")}
PROTOCOL = {
    "seed": SEED, "pairs_per_condition": PAIRS, "bandwidth": DEGREE, "normals_per_scan": COUNT,
    "leading_strength": 0.6, "transverse_strength": 0.0, "noise_degrees": [2, 5],
    "primary_methods": list(METHODS[2]), "secondary_methods": list(METHODS[5]),
    "methods_order": "Each pair has its own predetermined random order.",
    "soft_grid_nodes_per_angle": [50, 100], "ring_cells": [50, 196],
    "raw_ring_comparison": "Equal-area z rings, bilinear allocation, both measured axis signs, orders through 24, identical azimuth maximizer. Reverse the reference histogram for the sign change.",
    "refinement": {"max_iter": 30, "tolerance": 1e-9, "cost": "same squared coefficient difference"},
    "timing": "One numerical thread. Each method prepares a fresh pair from the same raw normals. Median pair time includes solver, both input transforms when required, and refinement. Sampling, disk, plans and first calls excluded.",
    "success_degrees_strictly_below": 5, "bootstrap_draws": 10000, "bootstrap_seed": 70843,
    "paired_statistics": "Paired resampling by independent pair. Two-sided empirical percentile interval for difference in success rates and ratio of median pair times. Wilson intervals for individual methods.",
    "objective_tie_tolerance": 1e-12, "failure": "Report all failures in the denominator with angle 180 degrees.",
}


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def hash_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def prepare_pair(task):
    directory, noise, index = task
    seeds = np.random.SeedSequence([SEED, noise, index]).generate_state(6).tolist()
    truth = Rotation.random(random_state=np.random.default_rng(seeds[0])).as_matrix()
    reference = sample_noisy_density(COUNT, 0, noise, seeds[1], seeds[2], 0.6)
    observed = sample_noisy_density(COUNT, 0, noise, seeds[3], seeds[4], 0.6) @ truth.T
    name = f"noise{noise}_{index:03d}.npz"
    path = directory / name
    np.savez(path, reference=reference, observed=observed, truth=truth)
    digest = hashlib.sha256()
    for array in (reference, observed, truth):
        digest.update(array.tobytes())
    return {"noise": noise, "pair": index, "file": name, "data_sha256": digest.hexdigest(),
            "rotation_seed": seeds[0], "reference_seed": seeds[1], "reference_noise_seed": seeds[2],
            "observation_seed": seeds[3], "observation_noise_seed": seeds[4], "order_seed": seeds[5]}


def prepare(output, inputs, workers):
    if (output / "protocol.json").exists():
        raise FileExistsError("Choose a new results directory or run the prepared measurements.")
    output.mkdir(parents=True, exist_ok=True)
    inputs.mkdir(parents=True, exist_ok=True)
    if any(inputs.glob("noise*_*.npz")):
        raise FileExistsError("Choose an empty input directory.")
    write_json(output / "protocol.json", {"frozen_utc": utc_now(), **PROTOCOL})
    tasks = [(inputs, noise, index) for noise in METHODS for index in range(PAIRS)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        manifest = list(pool.map(prepare_pair, tasks, chunksize=4))
    write_csv(output / "inputs.csv", manifest)
    print(f"Prepared {len(manifest)} independent scan pairs.", flush=True)


def optimized_ring_histogram(normals, n_polar, n_azimuth):
    from hsa.geometry import unit_directions

    directions = unit_directions(normals)
    z = np.clip((directions[:, 2] + 1) * (n_polar / 2) - 0.5, 0, n_polar - 1)
    phi = np.mod(np.arctan2(directions[:, 1], directions[:, 0]), 2 * np.pi)
    phi *= n_azimuth / (2 * np.pi)
    i, j = np.floor(z).astype(int), np.floor(phi).astype(int)
    dz, dp = z - i, phi - j
    histogram = np.zeros(n_polar * n_azimuth)
    for di, wz in ((0, 1 - dz), (1, dz)):
        for dj, wp in ((0, 1 - dp), (1, dp)):
            cell = np.minimum(i + di, n_polar - 1) * n_azimuth + (j + dj) % n_azimuth
            histogram += np.bincount(cell, weights=wz * wp, minlength=histogram.size)
    return histogram.reshape(n_polar, n_azimuth) / len(normals)


def rings_align(reference, observed, moment_ref, moment_obs, degree):
    from experiments.joint_axis_control import PolarBinResult
    from hsa.alignment import matched_azimuth
    from hsa.geometry import axis_frame, moment_frame, rotation_y, rotation_z

    _, frame_a = moment_frame(moment_ref)
    _, frame_b = moment_frame(moment_obs)
    a, b = axis_frame(frame_a[:, -1]), axis_frame(frame_b[:, -1])
    n_polar, n_azimuth = 2 * degree + 2, 8 * degree + 4
    m = np.arange(-degree, degree + 1)
    hist_a = optimized_ring_histogram(reference @ a.T, n_polar, n_azimuth)
    hist_b = optimized_ring_histogram(observed @ b.T, n_polar, n_azimuth)
    fa = np.fft.fft(hist_a, axis=1)[:, m % n_azimuth]
    fb = np.fft.fft(hist_b, axis=1)[:, m % n_azimuth]
    # The half-turn maps (z, phi) to (-z, pi-phi).
    flipped = (-1.0)**m * fa[::-1].conj()
    energy = float(np.sum(abs(fa)**2) + np.sum(abs(fb)**2))
    best = None
    for sign, band in enumerate((fa, flipped)):
        cross = np.sum(fb * band.conj(), axis=0)
        alpha = matched_azimuth(cross)
        cost = max(0.0, energy - 2 * float(np.sum(cross * np.exp(1j * m * alpha)).real))
        if best is None or cost < best.cost:
            branch = rotation_y(np.pi) if sign else np.eye(3)
            rotation = b.T @ rotation_z(alpha) @ branch @ a
            best = PolarBinResult(rotation, cost, n_polar, n_azimuth, degree, sign)
    return best


def timed(function, *args, **kwargs):
    started = time.perf_counter()
    result = function(*args, **kwargs)
    return result, time.perf_counter() - started


def run_method(method, ref, obs, truth, plans, degree=DEGREE):
    from hsa import hsa_align, moment_align, normals_to_coefficients, refine_rotation
    from hsa import rotation_error, second_moment, spectral_cost
    from experiments.joint_comparators import soft_align

    harmonic_seconds = moment_seconds = 0.0
    if method != "rings":
        a, t1 = timed(normals_to_coefficients, ref, degree)
        b, t2 = timed(normals_to_coefficients, obs, degree)
        harmonic_seconds = t1 + t2
    if method in ("hsa", "moment", "rings"):
        mr, t1 = timed(second_moment, ref)
        mo, t2 = timed(second_moment, obs)
        moment_seconds = t1 + t2
    if method == "rings":
        raw, solver_time = timed(rings_align, ref, obs, mr, mo, degree)
    elif method in ("soft", "soft2"):
        raw, solver_time = timed(soft_align, a, b, plans[method])
    else:
        algorithm = hsa_align if method == "hsa" else moment_align
        raw, solver_time = timed(algorithm, a, b, mr, mo)
    raw_time = harmonic_seconds + moment_seconds + solver_time
    if method == "rings":
        a, t1 = timed(normals_to_coefficients, ref, degree)
        b, t2 = timed(normals_to_coefficients, obs, degree)
        harmonic_seconds = t1 + t2
    refined, refine_time = timed(refine_rotation, a, b, raw.rotation, max_iter=30, tolerance=1e-9)
    rows = []
    for stage, fit in (("raw", raw), ("refined", refined)):
        matrix = fit.rotation
        if not np.all(np.isfinite(matrix)) or not np.allclose(matrix.T @ matrix, np.eye(3), atol=1e-10) or abs(np.linalg.det(matrix) - 1) > 1e-9:
            raise ArithmeticError("Invalid estimated rotation.")
        refined_stage = stage == "refined"
        angle = rotation_error(matrix, truth)
        rows.append({"stage": stage, "status": "ok", "error_degrees": angle, "success": int(angle < 5),
                     "native_cost": fit.cost, "common_cost": spectral_cost(a, b, matrix),
                     "moment_seconds": moment_seconds,
                     "harmonic_seconds": harmonic_seconds if refined_stage or method != "rings" else 0.0,
                     "solver_seconds": solver_time, "refinement_seconds": refine_time if refined_stage else 0.0,
                     "pair_seconds": (harmonic_seconds + moment_seconds + solver_time + refine_time) if refined_stage else raw_time,
                     **{f"r{i}{j}": matrix[i, j] for i in range(3) for j in range(3)}})
    if rows[-1]["common_cost"] > rows[0]["common_cost"] + 1e-12:
        raise ArithmeticError("Refinement increased the common objective.")
    return rows


def warmup(output):
    from experiments.joint_comparators import prepare_soft
    from experiments.joint_axis_control import polar_histogram, polar_bin_align
    from hsa import rotation_error, second_moment

    ref = sample_noisy_density(4096, 0, 2, 105, 217)
    obs0 = sample_noisy_density(4096, 0, 2, 241, 391)
    probe = optimized_ring_histogram(ref, 50, 196)
    assert np.allclose(probe, polar_histogram(ref, 50, 196), atol=1e-15, rtol=0)
    checks = []
    for index in range(8):
        rot = Rotation.random(random_state=np.random.default_rng(1280 + index)).as_matrix()
        obs = obs0 @ rot.T
        args = (ref, obs, second_moment(ref), second_moment(obs), DEGREE)
        fast, direct = rings_align(*args), polar_bin_align(*args)
        error = rotation_error(fast.rotation, direct.rotation)
        assert fast.sign_branch == direct.sign_branch and error < 1e-4 and abs(fast.cost-direct.cost) < 1e-12
        checks.append({"sign": fast.sign_branch, "difference_degrees": error, "difference_cost": abs(fast.cost-direct.cost)})
    assert {case["sign"] for case in checks} == {0, 1}
    plans, setup = {}, {}
    for method, multiplier in (("soft", 1), ("soft2", 2)):
        plans[method], setup[method] = timed(prepare_soft, DEGREE, multiplier)
    for method in METHODS[2]:
        _, seconds = timed(run_method, method, ref, obs, rot, plans)
        setup[method + "_first_pair"] = seconds
    write_json(output / "setup.json", {"seconds": setup, "ring_checks": checks})
    return plans


def run(output, inputs):
    from experiments.joint_benchmark import package_versions

    manifest = read_csv(output / "inputs.csv")
    protocol = json.loads((output / "protocol.json").read_text())
    assert {k: v for k, v in protocol.items() if k != "frozen_utc"} == PROTOCOL
    assert len(manifest) == PAIRS * len(METHODS)
    if (output / "trials.csv").exists() or (output / "trials.partial.csv").exists():
        raise FileExistsError("This directory already has measurements.")
    metadata = {"start_utc": utc_now(), "platform": platform.platform(), "python": sys.version,
                "executable": sys.executable, "versions": package_versions(), "setup_excluded": True,
                "shared_desktop": True, "source_sha256": hash_file(Path(__file__)),
                "protocol_sha256": hash_file(output / "protocol.json"),
                "manifest_sha256": hash_file(output / "inputs.csv")}
    path = output / "trials.partial.csv"
    order = np.random.default_rng([SEED, 614]).permutation(len(manifest))
    with threadpool_limits(1):
        plans = warmup(output)
        metadata["threadpools"] = threadpool_info()
        metadata["timing_start_utc"] = utc_now()
        metadata["load_at_start"] = os.getloadavg()
        write_json(output / "metadata.json", metadata)
        print("Timing started.", flush=True)
        with path.open("x", newline="") as stream:
            writer = None
            for number, item_id in enumerate(order, 1):
                item = manifest[item_id]
                noise, pair = int(item["noise"]), int(item["pair"])
                with np.load(inputs / item["file"]) as bundle:
                    ref, obs, truth = (bundle[key] for key in ("reference", "observed", "truth"))
                digest = hashlib.sha256()
                for array in (ref, obs, truth):
                    digest.update(array.tobytes())
                assert digest.hexdigest() == item["data_sha256"]
                methods = np.random.default_rng(int(item["order_seed"])).permutation(METHODS[noise])
                for position, method in enumerate(methods):
                    try:
                        rows = run_method(method, ref, obs, truth, plans)
                    except (ArithmeticError, np.linalg.LinAlgError) as error:
                        rows = [{"stage": stage, "status": str(error), "error_degrees": 180.0, "success": 0}
                                for stage in ("raw", "refined")]
                    for row in rows:
                        row.update({"noise": noise, "pair": pair, "method": method, "method_order": position})
                        if writer is None:
                            columns = ["noise", "pair", "method", "method_order", "stage", "status", "error_degrees",
                                       "success", "native_cost", "common_cost", "moment_seconds", "harmonic_seconds",
                                       "solver_seconds", "refinement_seconds", "pair_seconds"]
                            columns += [f"r{i}{j}" for i in range(3) for j in range(3)]
                            writer = csv.DictWriter(stream, fieldnames=columns)
                            writer.writeheader()
                        writer.writerow(row)
                stream.flush()
                if number % 25 == 0:
                    print(f"Completed {number}/{len(manifest)} pairs.", flush=True)
    path.rename(output / "trials.csv")
    metadata.update({"finished_utc": utc_now(), "load_at_end": os.getloadavg(),
                     "trials_sha256": hash_file(output / "trials.csv")})
    write_json(output / "metadata.json", metadata)
    check(output)


def check(output):
    from experiments.joint_report import wilson
    from hsa import rotation_error
    from scipy.stats import binomtest

    rows = read_csv(output / "trials.csv")
    inputs = read_csv(output / "inputs.csv")
    assert len(inputs) == len({row["data_sha256"] for row in inputs}) == PAIRS * len(METHODS)
    assert len(rows) == 2 * PAIRS * sum(len(methods) for methods in METHODS.values())
    metadata = json.loads((output / "metadata.json").read_text())
    assert metadata["trials_sha256"] == hash_file(output / "trials.csv")
    assert metadata["protocol_sha256"] == hash_file(output / "protocol.json")
    assert metadata["manifest_sha256"] == hash_file(output / "inputs.csv")
    truth = {(int(r["noise"]), int(r["pair"])):
             Rotation.random(random_state=np.random.default_rng(int(r["rotation_seed"]))).as_matrix()
             for r in inputs}
    lookup = {(int(r["noise"]), r["method"], r["stage"], int(r["pair"])): r for r in rows}
    assert len(rows) == len(lookup)
    for (noise, method, stage, index), row in lookup.items():
        assert method in METHODS[noise] and stage in ("raw", "refined") and 0 <= index < PAIRS
        if row["status"] != "ok":
            assert float(row["error_degrees"]) == 180 and int(row["success"]) == 0
            continue
        matrix = np.array([[float(row[f"r{i}{j}"]) for j in range(3)] for i in range(3)])
        assert np.allclose(matrix.T @ matrix, np.eye(3), atol=1e-9) and abs(np.linalg.det(matrix)-1) < 1e-9
        assert abs(rotation_error(matrix, truth[noise, index]) - float(row["error_degrees"])) < 1e-8
        assert int(row["success"]) == (float(row["error_degrees"]) < 5)
        assert abs(float(row["pair_seconds"]) - sum(float(row[field]) for field in
                   ("moment_seconds", "harmonic_seconds", "solver_seconds", "refinement_seconds"))) < 1e-9
        if stage == "refined":
            assert float(row["common_cost"]) <= float(lookup[noise, method, "raw", index]["common_cost"]) + 1e-12

    summaries, comparisons = [], []
    rng = np.random.default_rng(PROTOCOL["bootstrap_seed"])
    for noise, methods in METHODS.items():
        draws = rng.integers(PAIRS, size=(PROTOCOL["bootstrap_draws"], PAIRS))
        for stage in ("raw", "refined"):
            arrays = {}
            for method in methods:
                group = [lookup[noise, method, stage, i] for i in range(PAIRS)]
                errors = np.array([float(r["error_degrees"]) for r in group])
                success = np.array([int(r["success"]) for r in group])
                times = np.array([float(r["pair_seconds"] or "nan") for r in group])
                costs = np.array([float(r["common_cost"] or "nan") for r in group])
                n = int(success.sum())
                lo, hi = wilson(n, PAIRS)
                summaries.append({"noise": noise, "method": method, "stage": stage, "pairs": PAIRS,
                                  "successes": n, "wilson_low": lo, "wilson_high": hi,
                                  "median_degrees": np.median(errors), "p90_degrees": np.quantile(errors, 0.9),
                                  "median_pair_ms": 1000*np.nanmedian(times),
                                  "failures": sum(r["status"] != "ok" for r in group)})
                arrays[method] = success, times, costs
            hsa, ht, hc = arrays["hsa"]
            for method in methods[1:]:
                other, ot, oc = arrays[method]
                diff = hsa - other
                d1, d2 = int((diff > 0).sum()), int((diff < 0).sum())
                lo, hi = np.quantile(diff[draws].mean(axis=1), [.025, .975])
                ratio = np.nanmedian(ot) / np.nanmedian(ht)
                ratios = np.nanmedian(ot[draws], axis=1) / np.nanmedian(ht[draws], axis=1)
                rl, rh = np.quantile(ratios, [.025,.975])
                tolerance = PROTOCOL["objective_tie_tolerance"]
                gap = hc - oc
                comparisons.append({"noise": noise, "stage": stage, "alternative": method,
                                    "both_succeeded": int(np.sum((hsa == 1) & (other == 1))),
                                    "only_hsa": d1, "only_other": d2,
                                    "both_missed": int(np.sum((hsa == 0) & (other == 0))),
                                    "success_difference": diff.mean(), "difference_low": lo, "difference_high": hi,
                                    "mcnemar_exact_p": binomtest(d1, d1+d2).pvalue if d1+d2 else 1.0,
                                    "median_pair_time_ratio_other_over_hsa": ratio, "time_ratio_low": rl, "time_ratio_high": rh,
                                    "hsa_lower_objective": int(np.sum(gap < -tolerance)),
                                    "objective_tie": int(np.sum(abs(gap) <= tolerance)),
                                    "other_lower_objective": int(np.sum(gap > tolerance)),
                                    "hsa_only_success_other_lower_objective": int(np.sum((diff > 0) & (gap > tolerance)))})
    write_csv(output / "summary.csv", summaries)
    write_csv(output / "paired_comparisons.csv", comparisons)
    write_json(output / "checks.json", {"pairs": len(inputs), "stage_rows": len(rows),
                                         "failures": sum(r["status"] != "ok" for r in rows), "passed": True})
    print(f"Verified {len(rows)} estimates from {len(inputs)} independent pairs.", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Paired comparison of rotation estimators at L=24.")
    parser.add_argument("action", choices=("prepare", "run", "check"))
    parser.add_argument("--output", type=Path, default=ROOT / "results/paired_headline")
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    inputs = args.inputs or args.output / "inputs"
    if args.action == "prepare":
        prepare(args.output, inputs, args.workers)
    elif args.action == "run":
        if not (args.output / "inputs.csv").exists():
            prepare(args.output, inputs, args.workers)
        run(args.output, inputs)
    else:
        check(args.output)


if __name__ == "__main__":
    main()
