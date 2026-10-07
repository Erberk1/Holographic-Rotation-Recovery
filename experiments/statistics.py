import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def save_csv(path, rows):
    if not rows:
        return
    with Path(path).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def wilson_interval(successes, count):
    z = 1.959963984540054
    proportion = successes / count
    denominator = 1.0 + z * z / count
    midpoint = (proportion + z * z / (2.0 * count)) / denominator
    radius = z * np.sqrt(proportion * (1.0 - proportion) / count + z * z / (4.0 * count * count)) / denominator
    return max(0.0, midpoint - radius), min(1.0, midpoint + radius)


def summarize(rows, seed=920310):
    groups = defaultdict(list)
    for row in rows:
        key = (row["dataset"], row["sample_count"], row["transverse_strength"], row["method"], row["stage"])
        groups[key].append(row)
    output = []
    for key, cases in sorted(groups.items(), key=lambda pair: str(pair[0])):
        errors = np.array([row["error_degrees"] for row in cases])
        success = errors < 5.0
        low, high = wilson_interval(int(success.sum()), len(success))
        reference_ids = sorted(set(row["reference_group"] for row in cases))
        rates = np.array([
            np.mean([row["error_degrees"] < 5.0 for row in cases if row["reference_group"] == index])
            for index in reference_ids
        ])
        rng = np.random.default_rng(seed)
        boot = rates[rng.integers(0, len(rates), size=(10000, len(rates)))].mean(axis=1)
        boot_low, boot_high = np.quantile(boot, [0.025, 0.975])
        row = dict(zip(["dataset", "sample_count", "transverse_strength", "method", "stage"], key))
        row.update({
            "trials": len(cases),
            "reference_groups": len(reference_ids),
            "successes": int(success.sum()),
            "success_rate": float(success.mean()),
            "reference_bootstrap_low": float(boot_low),
            "reference_bootstrap_high": float(boot_high),
            "pooled_wilson_low": low,
            "pooled_wilson_high": high,
            "median_error_degrees": float(np.median(errors)),
            "p90_error_degrees": float(np.quantile(errors, 0.9)),
            "maximum_error_degrees": float(np.max(errors)),
            "median_reference_preparation_seconds": float(np.median([item["reference_preparation_seconds"] for item in cases])),
            "median_observation_preparation_seconds": float(np.median([item["observation_preparation_seconds"] for item in cases])),
            "median_solver_seconds": float(np.median([item["solver_seconds"] for item in cases])),
            "median_refinement_seconds": float(np.median([item["refinement_seconds"] for item in cases])),
            "median_alignment_seconds": float(np.median([item["solver_seconds"] + item["refinement_seconds"] for item in cases])),
            "median_warm_query_seconds": float(np.median([item["warm_query_seconds"] for item in cases])),
            "median_complete_pair_seconds": float(np.median([item["complete_pair_seconds"] for item in cases])),
            "median_final_cost": float(np.median([item["cost"] for item in cases])),
        })
        output.append(row)
    return output


def write_summary(directory, rows):
    summary = summarize(rows)
    save_csv(Path(directory) / "summary.csv", summary)
    (Path(directory) / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary
