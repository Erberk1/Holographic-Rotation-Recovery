import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/hsa-tsp-matplotlib")

import argparse
import csv
import hashlib
import importlib.metadata
import json
import platform
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import scipy
from scipy.spatial.transform import Rotation
from threadpoolctl import threadpool_info, threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.joint_axis_control import polar_bin_align
from experiments.joint_comparators import native_align, native_module, prepare_soft, soft_align
from experiments.joint_sampling import sample_noisy_density
from experiments.joint_surfaces import sample_surface, surface_definition
from hsa import hsa_align, moment_align, normals_to_coefficients, refine_rotation
from hsa import rotation_error, second_moment, spectral_cost
from hsa.harmonics import _theta_basis, _y_basis, generators


METHODS = ("hsa", "moment", "soft", "polar", "spmc", "frs", "spmc_frs")
SPECTRAL_METHODS = {"hsa", "moment", "soft"}
MOMENT_METHODS = {"hsa", "moment", "polar"}
NATIVE_METHODS = {"spmc", "frs", "spmc_frs"}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + "\n")


def save_csv(path, rows):
    if rows:
        with Path(path).open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def source_files():
    paths = {str(path.relative_to(ROOT)): path for path in sorted((ROOT / "hsa").glob("*.py"))}
    names = ("joint_benchmark.py", "joint_sampling.py", "joint_axis_control.py",
             "joint_surfaces.py", "joint_comparators.py")
    paths.update({"experiments/" + name: ROOT / "experiments" / name for name in names})
    vendor = ROOT / "vendor/vector_alignment_utils.py"
    if vendor.exists():
        paths["vendor/vector_alignment_utils.py"] = vendor
    import pysofft

    package = Path(pysofft.__file__).resolve().parent
    for path in sorted(package.rglob("*.py")):
        paths["vendor_pysofft/" + str(path.relative_to(package))] = path
    return paths


def validate_protocol(protocol):
    if set(protocol["methods"]) != set(METHODS):
        raise ValueError("This runner requires the seven prespecified methods.")
    if protocol["pairs_per_condition"] < 1:
        raise ValueError("At least one independent pair is required.")
    conditions = protocol["conditions"]
    if len({item["id"] for item in conditions}) != len(conditions):
        raise ValueError("Condition names must be unique.")
    for item in conditions:
        if item["kind"] not in {"density", "surface"}:
            raise ValueError("Unknown measurement family.")
        if not item["bandlimits"] or min(item["bandlimits"]) < 1:
            raise ValueError("Each condition requires a positive bandwidth.")
    return sorted({int(value) for item in conditions for value in item["bandlimits"]})


def package_versions():
    versions = {"numpy": np.__version__, "scipy": scipy.__version__}
    for name in ("pysofft", "numba", "llvmlite", "threadpoolctl"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "unavailable"
    return versions


def prepare_inputs(output, protocol):
    directory = output / "inputs"
    directory.mkdir()
    records = []
    for condition_index, condition in enumerate(protocol["conditions"]):
        for pair_index in range(protocol["pairs_per_condition"]):
            # Separate seeds control rotation, each sample, each noise draw, and method order.
            seeds = np.random.SeedSequence([protocol["seed"], condition_index, pair_index]).generate_state(6)
            truth = Rotation.random(random_state=np.random.default_rng(int(seeds[0]))).as_matrix()
            archive = {"truth": truth, "seeds": seeds}
            if condition["kind"] == "density":
                arguments = (condition["sample_count"], condition["transverse_strength"],
                             condition["noise_degrees"])
                reference = sample_noisy_density(*arguments, int(seeds[1]), int(seeds[2]),
                                                 condition["leading_strength"])
                observed = sample_noisy_density(*arguments, int(seeds[3]), int(seeds[4]),
                                                condition["leading_strength"]) @ truth.T
                reference_normal_seconds = observation_normal_seconds = 0.0
            else:
                arguments = {"sample_count": condition["sample_count"],
                             "noise_fraction": condition["point_noise_fraction"],
                             "neighbours": condition["normal_neighbours"]}
                reference_measurement = sample_surface(condition["shape"], int(seeds[1]), **arguments)
                observation_measurement = sample_surface(condition["shape"], int(seeds[3]),
                                                         rotation=truth, **arguments)
                reference, observed = reference_measurement.normals, observation_measurement.normals
                reference_normal_seconds = reference_measurement.normal_preprocessing_seconds
                observation_normal_seconds = observation_measurement.normal_preprocessing_seconds
                archive.update({"reference_points": reference_measurement.points,
                                "observation_points": observation_measurement.points,
                                "point_noise_std": reference_measurement.point_noise_std,
                                "bounding_radius": reference_measurement.bounding_radius})
            archive.update({"reference_normals": reference, "observation_normals": observed,
                            "reference_normal_seconds": reference_normal_seconds,
                            "observation_normal_seconds": observation_normal_seconds})
            path = directory / f"{condition['id']}_{pair_index:04d}.npz"
            np.savez_compressed(path, **archive)
            records.append({"condition": condition["id"], "pair_index": pair_index,
                            "input_file": str(path.relative_to(output)), "sha256": digest(path)})
        print(f"Inputs: {condition['id']} ({protocol['pairs_per_condition']} independent pairs)", flush=True)
    save_json(output / "input_manifest.json", records)
    return records


def timed(function, *args, **kwargs):
    started = time.perf_counter()
    value = function(*args, **kwargs)
    return value, time.perf_counter() - started


def solve(method, reference, observation, moment_ref, moment_obs, normals_ref, normals_obs, plan, bandlimit):
    if method == "hsa":
        return hsa_align(reference, observation, moment_ref, moment_obs)
    if method == "moment":
        return moment_align(reference, observation, moment_ref, moment_obs)
    if method == "soft":
        return soft_align(reference, observation, plan)
    if method == "polar":
        return polar_bin_align(normals_ref, normals_obs, moment_ref, moment_obs, bandlimit)
    native_name = "SPMC+FRS" if method == "spmc_frs" else method.upper()
    return native_align(normals_ref, normals_obs, method=native_name)


def valid_rotation(rotation):
    matrix = np.asarray(rotation, dtype=float)
    if (matrix.shape != (3, 3) or not np.all(np.isfinite(matrix))
            or np.linalg.norm(matrix.T @ matrix - np.eye(3)) > 1e-8
            or abs(np.linalg.det(matrix) - 1.0) > 1e-8):
        raise ArithmeticError("The estimator did not return a finite proper rotation.")
    return matrix


def prepare_setups(output, protocol, bandlimits):
    _, native_import_seconds = timed(native_module)
    plans, rows = {}, []
    warm_normals = sample_noisy_density(4096, 0.05, 0.0, 7611, 7612)
    warm_truth = Rotation.from_rotvec([0.17, -0.28, 0.31]).as_matrix()
    warm_observed = warm_normals @ warm_truth.T
    moment_ref, moment_obs = second_moment(warm_normals), second_moment(warm_observed)
    # Keep every bandwidth's basis cached for the later timed transforms.
    _theta_basis.cache_clear()
    for bandlimit in bandlimits:
        generators.cache_clear()
        _y_basis.cache_clear()
        started = time.perf_counter()
        for ell in range(bandlimit + 1):
            _y_basis(ell)
        rotation_seconds = time.perf_counter() - started
        _, harmonic_seconds = timed(_theta_basis, bandlimit, 4 * bandlimit + 2)
        plan, soft_seconds = timed(prepare_soft, bandlimit, protocol["soft"]["oversample"])
        plans[bandlimit] = plan
        reference = normals_to_coefficients(warm_normals, bandlimit)
        observation = normals_to_coefficients(warm_observed, bandlimit)
        for method in protocol["methods"]:
            result, first_call_seconds = timed(solve, method, reference, observation,
                                               moment_ref, moment_obs, warm_normals,
                                               warm_observed, plan, bandlimit)
            valid_rotation(result.rotation)
            _, refinement_warmup_seconds = timed(refine_rotation, reference, observation,
                                                 result.rotation, max_iter=protocol["refinement"]["max_iterations"])
            shared = rotation_seconds + harmonic_seconds
            specific = soft_seconds if method == "soft" else native_import_seconds if method in NATIVE_METHODS else 0.0
            rows.append({"method": method, "bandlimit": bandlimit,
                         "rotation_basis_seconds": rotation_seconds,
                         "harmonic_basis_seconds": harmonic_seconds,
                         "soft_plan_seconds": soft_seconds if method == "soft" else 0.0,
                         "native_import_seconds": native_import_seconds if method in NATIVE_METHODS else 0.0,
                         "first_call_seconds": first_call_seconds,
                         "refinement_warmup_seconds": refinement_warmup_seconds,
                         "raw_setup_seconds": ((shared if method in SPECTRAL_METHODS else 0.0)
                                               + specific + first_call_seconds),
                         "refined_setup_seconds": shared + specific + first_call_seconds + refinement_warmup_seconds,
                         "soft_transform_bandwidth": plan.transform.bw if method == "soft" else 0,
                         "soft_grid_nodes_per_angle": 2 * plan.transform.bw if method == "soft" else 0})
        save_csv(output / "setup.csv", rows)
        print(f"Setup and first-call warmup: L={bandlimit}", flush=True)
    return plans, {(row["method"], row["bandlimit"]): row for row in rows}


def preparation_costs(method, refined, components):
    reference = components["reference_normal_seconds"]
    observation = components["observation_normal_seconds"]
    # Charge harmonic preparation only when the method or refinement needs it.
    if method in SPECTRAL_METHODS or refined:
        reference += components["reference_harmonic_seconds"]
        observation += components["observation_harmonic_seconds"]
    if method in MOMENT_METHODS:
        reference += components["reference_moment_seconds"]
        observation += components["observation_moment_seconds"]
    return reference, observation


def matrix_entries(prefix, matrix):
    return {f"{prefix}_r{i}{j}": float(matrix[i, j]) if matrix is not None else ""
            for i in range(3) for j in range(3)}


def make_row(condition, pair_index, bandlimit, method, order_index, stage, status, failure,
             result, truth, native_cost, common_cost, solver_seconds, refinement_seconds,
             components, setup, input_record, seeds, moment_ref, moment_obs, threshold):
    refined = stage == "refined"
    reference_seconds, observation_seconds = preparation_costs(method, refined, components)
    setup_seconds = setup["refined_setup_seconds" if refined else "raw_setup_seconds"]
    # A failed solve has no estimated matrix; 180 degrees is a summary penalty.
    error = rotation_error(result.rotation, truth) if result is not None else 180.0
    eigenvalues_ref, eigenvalues_obs = np.linalg.eigvalsh(moment_ref), np.linalg.eigvalsh(moment_obs)
    row = {"condition": condition["id"], "kind": condition["kind"], "pair_index": pair_index,
           "bandlimit": bandlimit, "sample_count": condition["sample_count"],
           "leading_strength": condition.get("leading_strength", ""),
           "transverse_strength": condition.get("transverse_strength", ""),
           "noise_degrees": condition.get("noise_degrees", ""),
           "point_noise_fraction": condition.get("point_noise_fraction", ""),
           "method": method, "method_order": order_index, "stage": stage, "status": status,
           "failure": failure, "error_degrees": error, "success": bool(status == "ok" and error < threshold),
           "native_cost": native_cost, "common_cost": common_cost,
           "reference_preparation_seconds": reference_seconds,
           "observation_preparation_seconds": observation_seconds,
           "solver_seconds": solver_seconds, "refinement_seconds": refinement_seconds,
           "alignment_seconds": solver_seconds + refinement_seconds,
           "warm_query_seconds": observation_seconds + solver_seconds + refinement_seconds,
           "complete_pair_seconds": reference_seconds + observation_seconds + solver_seconds + refinement_seconds,
           "setup_seconds": setup_seconds,
           "cold_pair_seconds": setup_seconds + reference_seconds + observation_seconds + solver_seconds + refinement_seconds,
           "refinement_iterations": getattr(result, "iterations", 0) if refined else 0,
           "refinement_converged": bool(getattr(result, "converged", False)) if refined else False,
           "reference_measured_leading_gap": float(eigenvalues_ref[2] - eigenvalues_ref[1]),
           "reference_measured_transverse_gap": float(eigenvalues_ref[1] - eigenvalues_ref[0]),
           "observation_measured_leading_gap": float(eigenvalues_obs[2] - eigenvalues_obs[1]),
           "observation_measured_transverse_gap": float(eigenvalues_obs[1] - eigenvalues_obs[0]),
           "input_file": input_record["input_file"], "input_sha256": input_record["sha256"],
           "rotation_seed": int(seeds[0]), "reference_sample_seed": int(seeds[1]),
           "reference_noise_seed": int(seeds[2]), "observation_sample_seed": int(seeds[3]),
           "observation_noise_seed": int(seeds[4]), "order_seed": int(seeds[5])}
    row.update(components)
    row.update(matrix_entries("true", truth))
    row.update(matrix_entries("estimate", result.rotation if result is not None else None))
    return row


def evaluate(output, protocol, plans, setup_rows, input_records):
    conditions = {item["id"]: item for item in protocol["conditions"]}
    row_count = 0
    with (output / "trials.csv").open("w", newline="") as handle:
        writer = None
        for bandlimit in sorted(plans):
            for input_record in input_records:
                condition = conditions[input_record["condition"]]
                if bandlimit not in condition["bandlimits"]:
                    continue
                with np.load(output / input_record["input_file"]) as archive:
                    normals_ref, normals_obs = archive["reference_normals"], archive["observation_normals"]
                    truth, seeds = archive["truth"], archive["seeds"]
                    components = {"reference_normal_seconds": float(archive["reference_normal_seconds"]),
                                  "observation_normal_seconds": float(archive["observation_normal_seconds"])}
                normals_ref.setflags(write=False)
                normals_obs.setflags(write=False)
                reference, components["reference_harmonic_seconds"] = timed(normals_to_coefficients, normals_ref, bandlimit)
                observation, components["observation_harmonic_seconds"] = timed(normals_to_coefficients, normals_obs, bandlimit)
                moment_ref, components["reference_moment_seconds"] = timed(second_moment, normals_ref)
                moment_obs, components["observation_moment_seconds"] = timed(second_moment, normals_obs)
                order_rng = np.random.default_rng(np.random.SeedSequence([int(seeds[5]), bandlimit]))
                for order_index, method in enumerate(order_rng.permutation(protocol["methods"])):
                    started = time.perf_counter()
                    result, status, failure = None, "ok", ""
                    try:
                        result = solve(method, reference, observation, moment_ref, moment_obs,
                                       normals_ref, normals_obs, plans[bandlimit], bandlimit)
                        solver_seconds = time.perf_counter() - started
                        valid_rotation(result.rotation)
                    except Exception as error:
                        solver_seconds = time.perf_counter() - started
                        result, status, failure = None, "solver_failure", f"{type(error).__name__}: {error}"
                    native_cost = float(result.cost) if result is not None else np.nan
                    # Evaluate the shared objective outside the native solver timer.
                    common_cost = spectral_cost(reference, observation, result.rotation) if result is not None else np.nan
                    arguments = (condition, input_record["pair_index"], bandlimit, method, order_index)
                    trailing = (truth, native_cost, common_cost, solver_seconds, 0.0,
                                components, setup_rows[method, bandlimit], input_record,
                                seeds, moment_ref, moment_obs, protocol["success_threshold_degrees"])
                    # Preserve the native estimate before applying common refinement.
                    raw = make_row(*arguments, "raw", status, failure, result, *trailing)
                    refined, refinement_seconds = None, 0.0
                    refined_status, refined_failure = status, failure
                    refined_cost = np.nan
                    if result is not None:
                        started = time.perf_counter()
                        try:
                            refined = refine_rotation(reference, observation, result.rotation,
                                                      max_iter=protocol["refinement"]["max_iterations"])
                            refinement_seconds = time.perf_counter() - started
                            valid_rotation(refined.rotation)
                            refined_cost = spectral_cost(reference, observation, refined.rotation)
                            if refined_cost > common_cost + 1e-10:
                                raise ArithmeticError("Common refinement increased the spectral objective.")
                        except Exception as error:
                            refinement_seconds = time.perf_counter() - started
                            refined, refined_status = None, "refinement_failure"
                            refined_failure = f"{type(error).__name__}: {error}"
                    refined_row = make_row(*arguments, "refined", refined_status, refined_failure,
                                           refined, truth, native_cost, refined_cost, solver_seconds,
                                           refinement_seconds, components, setup_rows[method, bandlimit],
                                           input_record, seeds, moment_ref, moment_obs,
                                           protocol["success_threshold_degrees"])
                    if writer is None:
                        writer = csv.DictWriter(handle, fieldnames=list(raw))
                        writer.writeheader()
                    writer.writerows((raw, refined_row))
                    row_count += 2
                handle.flush()
                if (input_record["pair_index"] + 1) % 6 == 0:
                    print(f"L={bandlimit}, {condition['id']}: pair {input_record['pair_index'] + 1}/{protocol['pairs_per_condition']}", flush=True)
    return row_count


def run(output, protocol):
    output = Path(output).resolve()
    protocol_path = Path(protocol).resolve() if not isinstance(protocol, dict) else None
    protocol = json.loads(protocol_path.read_text()) if protocol_path is not None else protocol
    bandlimits = validate_protocol(protocol)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Choose a new empty output directory to preserve previous studies.")
    output.mkdir(parents=True, exist_ok=True)
    if protocol_path is None:
        save_json(output / "protocol.json", protocol)
    else:
        shutil.copy2(protocol_path, output / "protocol.json")
    # Snapshot the source before generating any test rotations.
    sources = source_files()
    initial_hashes = {name: digest(path) for name, path in sources.items()}
    for name, path in sources.items():
        target = output / "source" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    metadata = {"started_utc": datetime.now(timezone.utc).isoformat(),
                "frozen_before_test_input_generation": True,
                "protocol_sha256": digest(output / "protocol.json"),
                "source_sha256": initial_hashes, "python": sys.version,
                "executable": sys.executable, "versions": package_versions(),
                "platform": platform.platform(), "command": sys.argv,
                "host_scheduling": os.environ.get("HSA_TIMING_NOTE", protocol["timing"]["host"]),
                "timing_definitions": protocol["timing"],
                "setup_note": "First-call and refinement warmup times include execution as well as any lazy compilation; they are reported separately from warm pair/query times.",
                "native_cost_note": "SPMC/FRS do not return this study's objective and have native_cost=NaN. Polar native_cost is polar-bin Fourier SSE; harmonic methods return coefficient SSE.",
                "shared_refinement": protocol["refinement"],
                "surface_definitions": [surface_definition(item["shape"]) for item in protocol["conditions"] if item["kind"] == "surface"]}
    save_json(output / "metadata.json", metadata)
    with threadpool_limits(limits=protocol["timing"]["blas_threads"]):
        metadata["threadpools_during_measurements"] = threadpool_info()
        plans, setup_rows = prepare_setups(output, protocol, bandlimits)
        input_records = prepare_inputs(output, protocol)
        metadata["input_manifest_sha256"] = digest(output / "input_manifest.json")
        metadata["inputs_generated_utc"] = datetime.now(timezone.utc).isoformat()
        save_json(output / "metadata.json", metadata)
        row_count = evaluate(output, protocol, plans, setup_rows, input_records)
    metadata.update({"finished_utc": datetime.now(timezone.utc).isoformat(), "rows": row_count,
                     "independent_pairs": len(input_records),
                     "bandwidth_evaluations": row_count // (2 * len(protocol["methods"])),
                     "trials_sha256": digest(output / "trials.csv"),
                     "sources_unchanged_during_run": initial_hashes == {name: digest(path) for name, path in sources.items()}})
    save_json(output / "metadata.json", metadata)
    if not metadata["sources_unchanged_during_run"]:
        raise RuntimeError("Source code changed during the experiment; retain this run as invalid.")
    return metadata


def check(output):
    output = Path(output)
    metadata = json.loads((output / "metadata.json").read_text())
    protocol = json.loads((output / "protocol.json").read_text())
    inputs = json.loads((output / "input_manifest.json").read_text())
    assert digest(output / "protocol.json") == metadata["protocol_sha256"]
    assert digest(output / "input_manifest.json") == metadata["input_manifest_sha256"]
    assert digest(output / "trials.csv") == metadata["trials_sha256"]
    assert metadata["sources_unchanged_during_run"]
    for relative, expected in metadata["source_sha256"].items():
        assert digest(output / "source" / relative) == expected
    for record in inputs:
        assert digest(output / record["input_file"]) == record["sha256"]
        with np.load(output / record["input_file"]) as archive:
            valid_rotation(archive["truth"])
            assert not np.array_equal(archive["reference_normals"], archive["observation_normals"])
    with (output / "trials.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    expected_rows = (2 * len(protocol["methods"]) * protocol["pairs_per_condition"]
                     * sum(len(item["bandlimits"]) for item in protocol["conditions"]))
    assert len(rows) == expected_rows == metadata["rows"]
    pairs = {}
    failures = 0
    for row in rows:
        key = (row["condition"], row["pair_index"], row["bandlimit"], row["method"])
        assert row["stage"] not in pairs.setdefault(key, {})
        pairs[key][row["stage"]] = row
        truth = np.array([float(row[f"true_r{i}{j}"]) for i in range(3) for j in range(3)]).reshape(3, 3)
        valid_rotation(truth)
        if row["status"] == "ok":
            estimate = np.array([float(row[f"estimate_r{i}{j}"]) for i in range(3) for j in range(3)]).reshape(3, 3)
            valid_rotation(estimate)
            assert abs(rotation_error(estimate, truth) - float(row["error_degrees"])) < 1e-8
            assert np.isfinite(float(row["common_cost"]))
        else:
            failures += 1
            assert float(row["error_degrees"]) == 180.0
            assert all(row[f"estimate_r{i}{j}"] == "" for i in range(3) for j in range(3))
            assert row["failure"]
        expected_success = row["status"] == "ok" and float(row["error_degrees"]) < protocol["success_threshold_degrees"]
        assert (row["success"] == "True") == expected_success
        reference = float(row["reference_preparation_seconds"])
        observation = float(row["observation_preparation_seconds"])
        solver = float(row["solver_seconds"])
        refinement = float(row["refinement_seconds"])
        assert min(reference, observation, solver, refinement) >= 0
        assert abs(float(row["warm_query_seconds"]) - observation - solver - refinement) < 1e-10
        assert abs(float(row["complete_pair_seconds"]) - reference - observation - solver - refinement) < 1e-10
        if row["method"] in NATIVE_METHODS | {"polar"} and row["stage"] == "raw":
            expected = float(row["reference_normal_seconds"])
            if row["method"] == "polar":
                expected += float(row["reference_moment_seconds"])
            assert abs(reference - expected) < 1e-10
    for pair in pairs.values():
        assert set(pair) == {"raw", "refined"}
        if pair["refined"]["status"] == "ok":
            assert float(pair["refined"]["common_cost"]) <= float(pair["raw"]["common_cost"]) + 1e-10
    report = {"passed": True, "rows": len(rows), "independent_pairs": len(inputs),
              "bandwidth_evaluations": len(rows) // (2 * len(protocol["methods"])),
              "failure_rows": failures, "source_and_input_hashes_verified": True,
              "timing_arithmetic_verified": True, "proper_rotations_verified": True}
    save_json(output / "checks.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description="Run the fixed joint recovery and computation benchmark.")
    parser.add_argument("command", choices=("run", "check"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, default=ROOT / "experiments/joint_protocol.json")
    args = parser.parse_args()
    result = run(args.output, args.protocol) if args.command == "run" else check(args.output)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
