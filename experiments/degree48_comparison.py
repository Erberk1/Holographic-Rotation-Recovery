import os

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"

import argparse
import hashlib
import platform
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from threadpoolctl import threadpool_info, threadpool_limits

from experiments.joint_benchmark import package_versions
from experiments.joint_comparators import prepare_soft
from experiments.joint_sampling import sample_noisy_density
from experiments.paired_headline import run_method, timed, utc_now, write_csv, write_json

DEGREE = 48
METHODS = ("hsa", "moment", "soft", "soft2", "rings")
PAIR_COUNT = 24
SEED = 2026100719
INPUT_SHA = "c0191f7a6c81922ed344e6a638cf3dbfd3e74ae39301a4d7487f8aec7493a596"
# Reference, observation and rotation for each of the 24 pairs.
INPUT_MEANS = (
    (-0.0124377168288, 0.0106079869802, 0.6538297090965),
    (-0.0122528976962, -0.0070175815375, -1.7322404634007),
    (-0.0081079351352, 0.0018137589612, 0.3868278778138),
    (-0.0169407868428, 0.0014973086900, -1.7231826547576),
    (-0.0077478356835, 0.0014294860801, 2.1905713230578),
    (0.0075652333970, 0.0012369139310, -1.5421195501536),
    (-0.0000663609439, -0.0159684305427, 0.0473329146742),
    (-0.0115051382485, -0.0049516659543, -0.6046108380574),
    (-0.0037966927182, 0.0129526910559, 1.8737946871281),
    (-0.0089145739154, -0.0128518095560, 1.5159517004524),
    (-0.0085584404731, 0.0072374651609, 1.2090918980540),
    (0.0033085744325, 0.0115287240182, 1.4583374314124),
    (0.0164818920794, -0.0032012765034, -0.0917348234751),
    (-0.0029753323370, 0.0090945143790, 1.5852174513383),
    (-0.0088943030796, -0.0073982398102, 1.5897808925901),
    (-0.0133782939869, 0.0153176869227, -1.1334281647248),
    (-0.0114642140925, 0.0050865782788, -2.1887784269933),
    (0.0127860890963, 0.0087520827984, 0.9379628593298),
    (-0.0051665471242, -0.0088434774964, -0.2755401621708),
    (-0.0043324743231, 0.0062815949466, 1.0735038489378),
    (0.0132910229556, 0.0124579954267, 1.4683526896094),
    (-0.0025787879838, -0.0034538409245, -1.6298817238459),
    (0.0093202912928, -0.0186562203120, -1.5789924159093),
    (-0.0008417371631, -0.0110265222764, 0.5893069392447),
)


def measured_pair(index):
    # Condition zero is the original test with equal transverse moments.
    seeds = np.random.SeedSequence([SEED, 0, index]).generate_state(6)
    truth = Rotation.random(random_state=np.random.default_rng(int(seeds[0]))).as_matrix()
    reference = sample_noisy_density(64000, 0, 2, int(seeds[1]), int(seeds[2]), 0.6)
    observation = sample_noisy_density(64000, 0, 2, int(seeds[3]), int(seeds[4]), 0.6) @ truth.T
    return reference, observation, truth


def check_inputs(scans, strict=False):
    digest = hashlib.sha256()
    means = []
    for reference, observed, truth in scans:
        pair_means = []
        for array in (reference, observed, truth):
            digest.update(array.tobytes())
            # The weights depend on the row so the check also sees row order.
            values = array @ [1.0, 2.0, 3.0]
            pair_means.append(np.average(values, weights=np.linspace(1.0, 2.0, len(array))))
        means.append(pair_means)
    if len(means) != len(INPUT_MEANS) or not np.allclose(means, INPUT_MEANS, rtol=0, atol=1e-10):
        raise ValueError("The regenerated inputs do not match the recorded numerical check.")
    observed_hash = digest.hexdigest()
    if strict and observed_hash != INPUT_SHA:
        raise ValueError("The regenerated inputs differ from the original arrays at the byte level.")
    return {"input_sha256": observed_hash, "archived_input_sha256": INPUT_SHA,
            "exact_input_match": observed_hash == INPUT_SHA,
            "max_input_mean_difference": float(np.max(np.abs(np.asarray(means) - INPUT_MEANS)))}


def warm_plans(output):
    plans, setup = {}, {}
    for method, multiplier in (("soft", 1), ("soft2", 2)):
        plans[method], setup[method] = timed(prepare_soft, DEGREE, multiplier)
    # Use a separate input for first calls, including both native grids.
    ref = sample_noisy_density(4096, 0, 2, 47310, 47311)
    obs = sample_noisy_density(4096, 0, 2, 47312, 47313)
    for method in METHODS:
        _, setup[method + "_first_pair"] = timed(run_method, method, ref, obs, np.eye(3), plans, DEGREE)
    write_json(output / "setup_seconds.json", setup)
    return plans


def summarize(rows):
    summaries = []
    for method in METHODS:
        for stage in ("raw", "refined"):
            group = [r for r in rows if r["method"] == method and r["stage"] == stage]
            assert sorted(r["pair"] for r in group) == list(range(PAIR_COUNT))
            assert all(r["status"] == "ok" for r in group)
            errors = np.array([r["error_degrees"] for r in group])
            summary = dict(method=method, stage=stage, trials=len(group), below_5=int(sum(errors < 5)),
                           median_deg=float(np.median(errors)), p90_deg=float(np.percentile(errors, 90)))
            for part in ("harmonic", "moment", "solver", "refinement", "pair"):
                summary[part + "_ms"] = 1000 * np.median([r[part + "_seconds"] for r in group])
            summaries.append(summary)
    return summaries


def run(output, strict_inputs=False):
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    scans = [measured_pair(k) for k in range(PAIR_COUNT)]
    input_check = check_inputs(scans, strict_inputs)
    output.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[1]
    sources = ([Path(__file__)] + sorted((root / "hsa").glob("*.py")) +
               [root / "experiments" / file for file in ("joint_sampling.py", "joint_comparators.py",
                  "joint_axis_control.py", "joint_benchmark.py", "paired_headline.py")])
    protocol = dict(started=utc_now(), degree=DEGREE, pairs=PAIR_COUNT, seed=SEED, conditions="a=0.6,b=0",
                    normals_per_scan=64000, rms_noise_deg=2, success_below_deg=5,
                    strict_input_check=strict_inputs, **input_check, grid_nodes_per_angle=[98, 196], methods=METHODS,
                    order_seed=482612, hardware=platform.platform(), python=sys.version, versions=package_versions(),
                    source_sha256={str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
                    timing="One thread. Methods are shuffled for each pair and timed serially. Each method prepares both scans. Pair times include common refinement. Sampling, file I/O, planning and first calls are excluded.")
    write_json(output / "protocol.json", protocol)
    rows = []
    rng = np.random.default_rng(protocol["order_seed"])
    with threadpool_limits(limits=1):
        plans = warm_plans(output)
        pools = threadpool_info()
        assert all(p["num_threads"] == 1 for p in pools)
        for k in rng.permutation(PAIR_COUNT):
            for position, method in enumerate(rng.permutation(METHODS)):
                for record in run_method(method, *scans[k], plans, DEGREE):
                    rows.append(dict(pair=int(k), method=str(method), order=position, **record))
            print(f"{len(rows) // (2 * len(METHODS))}/{PAIR_COUNT} pairs", flush=True)
    write_csv(output / "trials.csv", rows)
    write_csv(output / "summary.csv", summarize(rows))
    write_json(output / "checks.json", dict(completed=utc_now(), **input_check,
               trials_sha256=hashlib.sha256((output / "trials.csv").read_bytes()).hexdigest(),
               timed_fits=len(rows) // 2, threadpools=pools))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Repeat the 24-pair high-bandwidth rotation comparison.")
    parser.add_argument("--output", type=Path, default=Path("degree48-comparison"))
    parser.add_argument("--strict-inputs", action="store_true", help="also require the original input byte hash")
    args = parser.parse_args()
    run(args.output, args.strict_inputs)
