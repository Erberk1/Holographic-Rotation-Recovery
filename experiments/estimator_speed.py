import os

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[variable] = "1"

import argparse
import csv
import hashlib
import json
import multiprocessing as mp
import platform
import subprocess
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
BASELINE = "f6948caf4f99780c859f021b1a626ecae6342c56"
SEED = 2026120371
N = 200
METHODS = {2: ("hsa", "moment", "soft", "soft2", "rings"), 5: ("hsa", "rings")}
VERSIONS = ("original", "optimized")


def utc():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2) + "\n")


def sample_pair(task):
    from experiments.joint_sampling import sample_noisy_density

    inputs, noise, index = task
    seeds = np.random.SeedSequence([SEED, noise, index]).generate_state(6).tolist()
    truth = Rotation.random(random_state=np.random.default_rng(seeds[0])).as_matrix()
    ref = sample_noisy_density(64000, 0, noise, seeds[1], seeds[2], 0.6)
    obs = sample_noisy_density(64000, 0, noise, seeds[3], seeds[4], 0.6) @ truth.T
    name = f"n{noise}_{index:03d}.npz"
    digest = hashlib.sha256()
    for array in (ref, obs, truth):
        digest.update(array.tobytes())
    np.savez(inputs / name, reference=ref, observed=obs, truth=truth)
    return {"noise": noise, "pair": index, "file": name, "data_sha256": digest.hexdigest(),
            "rotation_seed": seeds[0], "reference_seed": seeds[1], "reference_noise_seed": seeds[2],
            "observation_seed": seeds[3], "observation_noise_seed": seeds[4], "order_seed": seeds[5]}


def source_paths():
    return [
        *[Path("hsa") / name for name in ("__init__.py", "alignment.py", "geometry.py", "harmonics.py", "refinement.py")],
        *[Path("experiments") / name for name in ("__init__.py", "paired_headline.py", "joint_sampling.py",
          "joint_axis_control.py", "joint_comparators.py", "joint_benchmark.py", "joint_report.py", "joint_surfaces.py")],
    ]


def prepare(output, inputs, repository):
    if (output / "protocol.json").exists():
        raise FileExistsError("Choose a new results directory.")
    original, optimized = output / "original", output / "optimized"
    files = source_paths()
    for relative in files:
        old = subprocess.check_output(["git", "-C", str(repository), "show", f"{BASELINE}:{relative.as_posix()}"])
        for tree, data in ((original, old), (optimized, (ROOT / relative).read_bytes())):
            path = tree / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
    for tree in (original, optimized):
        (tree / "experiments/estimator_speed.py").write_bytes(Path(__file__).read_bytes())
    inputs.mkdir(parents=True, exist_ok=True)
    if any(inputs.glob("n*_*.npz")):
        raise FileExistsError("Choose an empty input directory.")
    from experiments.paired_headline import PROTOCOL
    protocol = dict(PROTOCOL, seed=SEED, pairs_per_condition=N, bootstrap_seed=29101)
    protocol.update({"frozen_utc": utc(), "baseline_git": BASELINE,
                     "primary_methods": list(METHODS[2]), "secondary_methods": list(METHODS[5]),
                     "primary_versions": list(VERSIONS), "pair_order_seed": [SEED, 918],
                     "timing": "One persistent, warmed worker per version. Ordered calls never overlap. Methods and versions are jointly permuted for each pair. The pair timer covers preparing both measurements, fitting and common refinement; raw pair time excludes refinement and the harmonics it alone requires. Sampling, loading and setup are excluded.",
                     "sources": {name: {p.as_posix(): sha(output / name / p) for p in files} for name in VERSIONS}})
    write_json(output / "protocol.json", protocol)
    tasks = [(inputs, noise, index) for noise in METHODS for index in range(N)]
    with ProcessPoolExecutor(max_workers=4) as pool:
        manifest = list(pool.map(sample_pair, tasks, chunksize=4))
    write_csv(output / "inputs.csv", manifest)
    print(f"Prepared {len(manifest)} pairs.", flush=True)


def worker(tree, inputs, pipe):
    try:
        # Each process imports exactly one frozen copy of the estimators.
        sys.path.insert(0, str(tree))
        from experiments.paired_headline import run_method, warmup
        from threadpoolctl import threadpool_info, threadpool_limits

        with threadpool_limits(1):
            plans = warmup(tree)
            pipe.send(("ready", threadpool_info()))
            loaded = None
            while True:
                job = pipe.recv()
                if job is None:
                    break
                item, method = job
                if loaded != item["file"]:
                    with np.load(inputs / item["file"]) as bundle:
                        ref, obs, truth = (bundle[key] for key in ("reference", "observed", "truth"))
                    digest = hashlib.sha256()
                    for array in (ref, obs, truth):
                        digest.update(array.tobytes())
                    if digest.hexdigest() != item["data_sha256"]:
                        raise ValueError("The pair differs from its manifest.")
                    loaded = item["file"]
                pipe.send(("result", run_method(method, ref, obs, truth, plans)))
    except Exception:
        pipe.send(("error", traceback.format_exc()))
    finally:
        pipe.close()


def receive(pipe, tag):
    result, data = pipe.recv()
    if result != tag:
        raise RuntimeError(data)
    return data


def run(output, inputs):
    from importlib.metadata import version

    if (output / "trials.csv").exists() or (output / "trials.partial.csv").exists():
        raise FileExistsError("This run already contains measurements.")
    data = read_csv(output / "inputs.csv")
    order = np.random.default_rng([SEED, 918]).permutation(len(data))
    protocol = json.loads((output / "protocol.json").read_text())
    for name in VERSIONS:
        assert all(sha(output / name / path) == digest for path, digest in protocol["sources"][name].items())
    context = mp.get_context("spawn")
    workers, controls = {}, {}
    metadata = {"start_utc": utc(), "platform": platform.platform(), "python": sys.version,
                "versions": {n: version(n) for n in ("numpy", "scipy", "pysofft", "numba", "threadpoolctl")},
                "source_sha256": sha(Path(__file__)), "protocol_sha256": sha(output / "protocol.json"),
                "manifest_sha256": sha(output / "inputs.csv"), "threadpools": {}}
    try:
        for name in VERSIONS:
            parent, child = context.Pipe()
            process = context.Process(target=worker, args=(output / name, inputs, child))
            process.start()
            child.close()
            controls[name], workers[name] = parent, process
            metadata["threadpools"][name] = receive(parent, "ready")
        metadata["timing_start_utc"], metadata["load_at_start"] = utc(), os.getloadavg()
        write_json(output / "metadata.json", metadata)
        print("Timing started.", flush=True)
        with (output / "trials.partial.csv").open("x", newline="") as stream:
            writer = None
            for number, item_id in enumerate(order, 1):
                item = data[item_id]
                noise, pair = int(item["noise"]), int(item["pair"])
                jobs = [(name, method) for name in VERSIONS for method in METHODS[noise]]
                chooser = np.random.default_rng(int(item["order_seed"]))
                for position, job in enumerate(chooser.permutation(len(jobs))):
                    name, method = jobs[job]
                    controls[name].send((item, method))
                    for result in receive(controls[name], "result"):
                        row = {"noise": noise, "pair": pair, "version": name, "method": method,
                               "method_order": position, **result}
                        if writer is None:
                            writer = csv.DictWriter(stream, fieldnames=row)
                            writer.writeheader()
                        writer.writerow(row)
                stream.flush()
                if number % 25 == 0:
                    print(f"Completed {number}/{len(order)} pairs.", flush=True)
        (output / "trials.partial.csv").rename(output / "trials.csv")
    finally:
        for name, process in workers.items():
            if process.is_alive():
                try:
                    controls[name].send(None)
                except (BrokenPipeError, OSError):
                    pass
            controls[name].close()
            process.join()
    metadata.update({"finished_utc": utc(), "load_at_end": os.getloadavg(), "trials_sha256": sha(output / "trials.csv")})
    write_json(output / "metadata.json", metadata)
    analyze(output)


def analyze(output):
    from experiments.joint_report import wilson
    from hsa import rotation_error
    from scipy.stats import binomtest

    data = read_csv(output / "trials.csv")
    manifest = read_csv(output / "inputs.csv")
    meta = json.loads((output / "metadata.json").read_text())
    for name in ("trials", "protocol", "manifest"):
        filename = {"trials": "trials.csv", "protocol": "protocol.json", "manifest": "inputs.csv"}[name]
        assert meta[name + "_sha256"] == sha(output / filename)
    truth = {(int(r["noise"]), int(r["pair"])): Rotation.random(
        random_state=np.random.default_rng(int(r["rotation_seed"]))).as_matrix() for r in manifest}
    assert len(truth) == len({r["data_sha256"] for r in manifest}) == N * len(METHODS)
    assert len(data) == 2 * len(VERSIONS) * N * sum(len(m) for m in METHODS.values())
    indexed = {}
    for row in data:
        noise, idx = int(row["noise"]), int(row["pair"])
        method, stage, version = row["method"], row["stage"], row["version"]
        assert method in METHODS[noise] and 0 <= idx < N and version in VERSIONS and stage in ("raw", "refined")
        matrix = np.array([[float(row[f"r{i}{j}"]) for j in range(3)] for i in range(3)])
        assert np.allclose(matrix.T @ matrix, np.eye(3), atol=1e-10) and abs(np.linalg.det(matrix) - 1) < 1e-9
        assert abs(rotation_error(matrix, truth[noise, idx]) - float(row["error_degrees"])) < 1e-8
        assert int(row["success"]) == (float(row["error_degrees"]) < 5)
        assert abs(float(row["pair_seconds"]) - sum(float(row[field]) for field in
                   ("moment_seconds", "harmonic_seconds", "solver_seconds", "refinement_seconds"))) < 1e-9
        indexed[noise, idx, version, method, stage] = (row, matrix)
    assert len(indexed) == len(data)

    rng = np.random.default_rng(29101)
    summaries, contrasts, agreement = [], [], []
    for noise, methods in METHODS.items():
        draw = rng.integers(N, size=(10000, N))
        for stage in ("raw", "refined"):
            values = {}
            for version in VERSIONS:
                for method in methods:
                    group = [indexed[noise, i, version, method, stage][0] for i in range(N)]
                    errors = np.array([float(r["error_degrees"]) for r in group])
                    success = np.array([int(r["success"]) for r in group])
                    times = np.array([float(r["pair_seconds"]) for r in group])
                    costs = np.array([float(r["common_cost"]) for r in group])
                    wl, wh = wilson(int(success.sum()), N)
                    summary = {"noise": noise, "version": version, "method": method, "stage": stage,
                               "pairs": N, "successes": int(success.sum()), "wilson_low": wl, "wilson_high": wh,
                               "median_error": np.median(errors), "p90_error": np.quantile(errors,.9),
                               "near_half_turns": int((errors > 170).sum())}
                    for field in ("moment_seconds", "harmonic_seconds", "solver_seconds", "refinement_seconds", "pair_seconds"):
                        summary["median_" + field.replace("_seconds", "_ms")] = 1000 * np.median([float(r[field]) for r in group])
                    summaries.append(summary)
                    search_times = np.array([float(r["solver_seconds"]) for r in group])
                    values[version, method] = (success, times, costs, errors, search_times)
            for method in methods:
                old, new = values["original", method], values["optimized", method]
                distances = [rotation_error(indexed[noise,i,"original",method,stage][1],
                                            indexed[noise,i,"optimized",method,stage][1]) for i in range(N)]
                agreement.append({"noise": noise, "method": method, "stage": stage,
                                  "changed_successes": int(np.count_nonzero(old[0] != new[0])),
                                  "max_rotation_difference_deg": max(distances),
                                  "max_error_difference_deg": np.max(abs(old[3]-new[3])),
                                  "max_objective_difference": np.max(abs(old[2]-new[2]))})
            comparisons = [(("optimized", method), ("original", method)) for method in methods]
            comparisons += [(("optimized", "hsa"), ("optimized", method)) for method in methods if method != "hsa"]
            for akey, bkey in comparisons:
                sa, ta, ca, _, search_a = values[akey]
                sb, tb, cb, _, search_b = values[bkey]
                dif = sa - sb
                a_only, b_only = int((dif > 0).sum()), int((dif < 0).sum())
                lo, hi = np.quantile(dif[draw].mean(axis=1), [.025, .975])
                ratios = np.median(tb[draw], axis=1) / np.median(ta[draw], axis=1)
                rl, rh = np.quantile(ratios, [.025, .975])
                search_ratios = np.median(search_b[draw], axis=1) / np.median(search_a[draw], axis=1)
                sl, sh = np.quantile(search_ratios, [.025, .975])
                contrasts.append({"noise": noise, "stage": stage, "a_version": akey[0], "a_method": akey[1],
                                  "b_version": bkey[0], "b_method": bkey[1], "only_a": a_only, "only_b": b_only,
                                  "success_difference_a_minus_b": dif.mean(), "success_low": lo, "success_high": hi,
                                  "mcnemar_exact_p": binomtest(a_only, a_only+b_only).pvalue if a_only+b_only else 1.0,
                                  "time_ratio_b_over_a": np.median(tb)/np.median(ta), "time_ratio_low": rl, "time_ratio_high": rh,
                                  "search_time_ratio_b_over_a": np.median(search_b) / np.median(search_a),
                                  "search_time_ratio_low": sl, "search_time_ratio_high": sh,
                                  "a_lower_objective": int(((ca-cb)<-1e-12).sum()), "b_lower_objective": int(((cb-ca)<-1e-12).sum()),
                                  "objective_tie": int((abs(ca-cb)<=1e-12).sum())})
    write_csv(output / "summary.csv", summaries)
    write_csv(output / "paired_comparisons.csv", contrasts)
    write_csv(output / "agreement.csv", agreement)
    write_json(output / "analysis_metadata.json", {"timed_source_sha256": meta["source_sha256"],
               "analysis_source_sha256": sha(Path(__file__)), "trials_sha256": meta["trials_sha256"],
               "bootstrap_seed": 29101, "bootstrap_draws_per_noise": 10000})
    write_json(output / "checks.json", {"stage_rows": len(data), "pairs":len(manifest),
               "returned_rotations": len(indexed), "changed_successes": sum(r["changed_successes"] for r in agreement),
               "max_rotation_difference_deg": max(r["max_rotation_difference_deg"] for r in agreement),
               "max_objective_difference": max(r["max_objective_difference"] for r in agreement)})
    print(f"Checked {len(data)} estimates on {len(manifest)} pairs.", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Compare measured rotation estimators against the preceding implementation.")
    parser.add_argument("action", choices=("prepare", "run", "check"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--baseline-repo", type=Path, default=ROOT)
    args = parser.parse_args()
    output = args.output.resolve()
    inputs = (args.inputs or output / "inputs").resolve()
    if args.action == "prepare":
        prepare(output, inputs, args.baseline_repo)
    elif args.action == "run":
        if not (output / "inputs.csv").exists():
            prepare(output, inputs, args.baseline_repo)
        run(output, inputs)
    else:
        analyze(output)


if __name__ == "__main__":
    main()
