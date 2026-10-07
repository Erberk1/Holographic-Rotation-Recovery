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
from scipy.spatial.transform import Rotation
from threadpoolctl import threadpool_info, threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.sampling import mesh_distribution, rotation_error_degrees, sample_density, sample_mesh
from experiments.statistics import write_summary
from hsa import grid_align, hsa_align, moment_align, normals_to_coefficients, prepare_grid, refine_rotation, rotate_coefficients, second_moment


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_hashes():
    return {
        str(path.relative_to(ROOT)): digest(path)
        for directory in [ROOT / "hsa", ROOT / "experiments"]
        for path in sorted(directory.rglob("*.py"))
    }


def prepare(normals, bandlimit):
    start = time.perf_counter()
    coefficients = normals_to_coefficients(normals, bandlimit)
    moment = second_moment(normals)
    return coefficients, moment, time.perf_counter() - start


def run_method(name, ref, obs, moment_ref, moment_obs, grid):
    start = time.perf_counter()
    if name == "hsa":
        result = hsa_align(ref, obs, moment_ref, moment_obs)
    elif name == "moment":
        result = moment_align(ref, obs, moment_ref, moment_obs)
    else:
        result = grid_align(ref, obs, grid)
    return result, time.perf_counter() - start


def configurations(protocol, mesh_path, selected_dataset):
    output = []
    if selected_dataset in ("all", "density"):
        for count in protocol["sample_counts"]:
            for strength in protocol["transverse_strengths"]:
                output.append(("density", count, strength, None))
    if mesh_path is not None and selected_dataset in ("all", "bunny"):
        count = protocol["cross_shape"]["sample_count"]
        output.append(("bunny", count, -1.0, mesh_distribution(mesh_path)))
    return output


def case_seeds(master_seed, configuration_index, group, pose):
    state = np.random.SeedSequence([master_seed, configuration_index, group, pose + 1]).generate_state(3)
    return tuple(int(value) for value in state)


def run(arguments):
    protocol_path = ROOT / "experiments" / "protocol.json"
    protocol = json.loads(protocol_path.read_text())
    if arguments.bandlimit is not None:
        protocol["bandlimit"] = arguments.bandlimit
        protocol["frozen_before_results"] = False
        protocol["followup"] = "Post-run bandwidth diagnosis. Repeat identical data and poses after the original L=12 run, using L=4, the known maximum degree of the synthetic density. Original results remain available."
        protocol["followup_label"] = arguments.label
    if arguments.sample_counts is not None:
        protocol["sample_counts"] = arguments.sample_counts
    if arguments.grid_count is not None:
        protocol["grid_count"] = arguments.grid_count
    if arguments.label == "resolution-study":
        protocol["frozen_before_results"] = False
        protocol["exploratory_study"] = True
        protocol["settings_fixed_before_this_study"] = True
        protocol["followup"] = "One final exploratory resolution study, fixed after the L=12 and L=4 runs. Use L=4, N in [8000,64000], b in [0,.10,.25], five reference groups and eight poses each, and 25 grid nodes on every SO(3) angle. Retain every prior result and do not tune further."
        protocol["history"] = ["Original L=12 study with N=2000,8000 and a 25-node grid", "Same-data L=4 bandwidth diagnosis with the default nine-node grid", "Final L=4 resolution study with N=8000,64000 and a fixed 25-node grid"]
    output = ROOT / arguments.output
    output.mkdir(parents=True, exist_ok=True)
    if (output / "trials.csv").exists() and not arguments.overwrite:
        raise FileExistsError(f"Results already exist in {output}; choose a new --output or explicitly use --overwrite.")
    initial_hashes = source_hashes()
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    for relative_path in initial_hashes:
        destination = output / "source" / relative_path
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / relative_path, destination)
    metadata = {
        "protocol_sha256": digest(protocol_path),
        "effective_protocol_sha256": digest(output / "protocol.json"),
        "source_sha256": initial_hashes,
        "python": sys.version,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "threadpools": threadpool_info(),
        "command": sys.argv,
        "mesh_file": str(arguments.mesh) if arguments.mesh is not None else None,
        "mesh_sha256": digest(arguments.mesh) if arguments.mesh is not None else None,
    }
    start = time.perf_counter()
    example = normals_to_coefficients(np.eye(3), protocol["bandlimit"])
    rotate_coefficients(example, np.eye(3))
    shared_setup = time.perf_counter() - start
    metadata["shared_harmonic_and_rotation_setup_seconds"] = shared_setup
    start = time.perf_counter()
    grid_count = protocol.get("grid_count")
    grid = prepare_grid(protocol["bandlimit"], n_beta=grid_count, n_azimuth=grid_count)
    grid_setup = time.perf_counter() - start
    metadata["grid_setup_seconds"] = grid_setup
    metadata["grid_setup_is_in_addition_to_shared_setup"] = True
    warm_ref = sample_density(256, 0.1, 701)
    warm_obs = warm_ref @ Rotation.from_rotvec([0.2, -0.3, 0.1]).as_matrix().T
    warm_start = time.perf_counter()
    ref, moment_ref, _ = prepare(warm_ref, protocol["bandlimit"])
    obs, moment_obs, _ = prepare(warm_obs, protocol["bandlimit"])
    for name in protocol["methods"]:
        result, _ = run_method(name, ref, obs, moment_ref, moment_obs, grid)
        refine_rotation(ref, obs, result.rotation)
    metadata["unmeasured_example_warmup_seconds"] = time.perf_counter() - warm_start
    metadata["complete_pair_excludes_imports_and_warmup"] = True
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    all_rows = []
    writer = None
    metadata["run_started_utc"] = datetime.now(timezone.utc).isoformat()
    run_start = time.perf_counter()
    with (output / "trials.csv").open("w", newline="") as handle:
        for dataset, count, strength, distribution in configurations(protocol, arguments.mesh, arguments.dataset):
            config_index = count + int(round(1000 * strength)) if dataset == "density" else 100000 + count
            groups = protocol["reference_groups"]
            poses = protocol["poses_per_reference"]
            for group in range(groups):
                reference_seed, _, _ = case_seeds(protocol["seed"], config_index, group, -1)
                if dataset == "density":
                    reference_normals = sample_density(count, strength, reference_seed)
                else:
                    reference_normals = sample_mesh(count, distribution, reference_seed)
                ref, moment_ref, reference_seconds = prepare(reference_normals, protocol["bandlimit"])
                for pose in range(poses):
                    observation_seed, pose_seed, order_seed = case_seeds(protocol["seed"], config_index, group, pose)
                    if dataset == "density":
                        observation_normals = sample_density(count, strength, observation_seed)
                    else:
                        observation_normals = sample_mesh(count, distribution, observation_seed)
                    truth = Rotation.random(random_state=np.random.default_rng(pose_seed)).as_matrix()
                    observation_normals = observation_normals @ truth.T
                    obs, moment_obs, observation_seconds = prepare(observation_normals, protocol["bandlimit"])
                    order = np.random.default_rng(order_seed).permutation(protocol["methods"])
                    for order_index, name in enumerate(order):
                        result, solver_seconds = run_method(name, ref, obs, moment_ref, moment_obs, grid)
                        refine_start = time.perf_counter()
                        refined = refine_rotation(ref, obs, result.rotation)
                        refinement_seconds = time.perf_counter() - refine_start
                        for stage, estimate, refine_seconds in [("raw", result, 0.0), ("refined", refined, refinement_seconds)]:
                            row = {
                                "dataset": dataset,
                                "sample_count": count,
                                "transverse_strength": strength,
                                "reference_group": group,
                                "pose_index": pose,
                                "reference_seed": reference_seed,
                                "observation_seed": observation_seed,
                                "pose_seed": pose_seed,
                                "order_seed": order_seed,
                                "method_order": order_index,
                                "bandlimit": protocol["bandlimit"],
                                "method": name,
                                "stage": stage,
                                "error_degrees": rotation_error_degrees(estimate.rotation, truth),
                                "cost": float(estimate.cost),
                                "reference_preparation_seconds": reference_seconds,
                                "observation_preparation_seconds": observation_seconds,
                                "setup_seconds": shared_setup + (grid_setup if name == "grid" else 0.0),
                                "solver_seconds": solver_seconds,
                                "refinement_seconds": refine_seconds,
                                "warm_query_seconds": observation_seconds + solver_seconds + refine_seconds,
                                "complete_pair_seconds": shared_setup + reference_seconds + observation_seconds + solver_seconds + refine_seconds + (grid_setup if name == "grid" else 0.0),
                                "refinement_iterations": int(getattr(estimate, "iterations", 0)),
                                "refinement_converged": bool(getattr(estimate, "converged", False)),
                            }
                            for index, value in enumerate(truth.flat):
                                row[f"true_r{index // 3}{index % 3}"] = float(value)
                            for index, value in enumerate(estimate.rotation.flat):
                                row[f"estimate_r{index // 3}{index % 3}"] = float(value)
                            if writer is None:
                                writer = csv.DictWriter(handle, fieldnames=list(row))
                                writer.writeheader()
                            writer.writerow(row)
                            all_rows.append(row)
                    handle.flush()
                print(f"{dataset}: N={count}, b={strength:g}, reference {group + 1}/{groups} complete", flush=True)
    metadata["run_seconds"] = time.perf_counter() - run_start
    metadata["run_finished_utc"] = datetime.now(timezone.utc).isoformat()
    metadata["sources_unchanged_during_run"] = initial_hashes == source_hashes()
    metadata["rows"] = len(all_rows)
    metadata["paired_cases"] = len(all_rows) // (2 * len(protocol["methods"]))
    if not metadata["sources_unchanged_during_run"]:
        raise RuntimeError("Source files changed during the timed run; results require a fresh run.")
    write_summary(output, all_rows)
    metadata["trials_sha256"] = digest(output / "trials.csv")
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Saved {metadata['paired_cases']} cases in {output}", flush=True)


def arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="results/main")
    parser.add_argument("--mesh", type=Path)
    parser.add_argument("--dataset", choices=["all", "density", "bunny"], default="all")
    parser.add_argument("--bandlimit", type=int)
    parser.add_argument("--sample-counts", type=int, nargs="+")
    parser.add_argument("--grid-count", type=int)
    parser.add_argument("--label", default="bandwidth-followup")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run(arguments())
