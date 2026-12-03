import os
for library in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[library] = "1"

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.run_experiments import case_seeds
from experiments.sampling import sample_density
from hsa.geometry import second_moment


COUNT = 8000


def scan(seed):
    normals = sample_density(COUNT, 0.0, seed)
    moment = second_moment(normals)
    eigenvalues, vectors = np.linalg.eigh(moment)
    gap = eigenvalues[-1] - eigenvalues[-2]
    error_scale = np.sqrt((1 - np.sum(moment**2)) / (COUNT - 1))
    angle_scale = np.arcsin(error_scale / (gap - error_scale)) if gap > 2 * error_scale else np.inf
    return vectors[:, -1], gap, error_scale, angle_scale


def archived_pairs(path):
    if path:
        with path.open() as stream:
            return [(int(r["reference_group"]), int(r["pose_index"]), int(r["reference_seed"]),
                     int(r["observation_seed"]), int(r["pose_seed"])) for r in csv.DictReader(stream)
                    if r["dataset"] == "density" and int(r["sample_count"]) == COUNT
                    and float(r["transverse_strength"]) == 0 and r["method"] == "hsa" and r["stage"] == "raw"]
    protocol = json.loads((ROOT / "experiments/protocol.json").read_text())
    pairs = []
    for group in range(protocol["reference_groups"]):
        ref_seed = case_seeds(protocol["seed"], COUNT, group, -1)[0]
        for pose in range(protocol["poses_per_reference"]):
            obs_seed, truth_seed, _ = case_seeds(protocol["seed"], COUNT, group, pose)
            pairs.append((group, pose, ref_seed, obs_seed, truth_seed))
    return pairs


def main():
    parser = argparse.ArgumentParser(description="Measure the axis-error scale on the archived b=0 samples.")
    parser.add_argument("--trials", type=Path, help="Use seeds from an archived trials.csv.")
    parser.add_argument("--output", type=Path, default=ROOT / "results/axis_sampling_scale.csv")
    args = parser.parse_args()
    pairs = archived_pairs(args.trials)
    assert len(pairs) == 40 and len(set(pairs)) == 40
    refs = {seed: scan(seed) for seed in sorted({p[2] for p in pairs})}
    records = []
    for group, pose, ref_seed, obs_seed, truth_seed in pairs:
        u, g_ref, eps_ref, eta_ref = refs[ref_seed]
        v, g_obs, eps_obs, eta_obs = scan(obs_seed)
        # Undoing the known rotation leaves both sampled axes in the original frame.
        actual_tilt = np.arccos(np.clip(abs(u @ v), 0, 1))
        records.append(dict(group=group, pose=pose, reference_seed=ref_seed, observation_seed=obs_seed, pose_seed=truth_seed,
                            reference_gap=g_ref, observation_gap=g_obs, reference_frobenius_rms=eps_ref,
                            observation_frobenius_rms=eps_obs, eta_rad=eta_ref + eta_obs,
                            measured_axis_mismatch_rad=actual_tilt))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    for name in ("eta_rad", "measured_axis_mismatch_rad"):
        print(name, np.median([r[name] for r in records]))


if __name__ == "__main__":
    main()
