import argparse
import csv
import json
from pathlib import Path

import numpy as np


LABELS = {"hsa": "HSA", "moment": "Moment frame", "soft": "PySOFFT (base grid)",
          "polar": "Same-axis polar bins", "spmc": "Native SPMC", "frs": "Native FRS", "spmc_frs": "Native SPMC+FRS"}
COLORS = {"hsa": "#17678d", "moment": "#bd6a29", "soft": "#343a40",
          "polar": "#8a4ba8", "spmc": "#5d8b4c", "frs": "#ac4774", "spmc_frs": "#97743c"}


def read_csv(path):
    with Path(path).open() as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    with Path(path).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def values(rows, field):
    return np.array([float(row[field]) for row in rows])


def wilson(successes, count):
    z = 1.959963984540054
    proportion = successes / count
    denominator = 1 + z * z / count
    center = (proportion + z * z / (2 * count)) / denominator
    radius = z * np.sqrt(proportion * (1 - proportion) / count + z * z / (4 * count**2)) / denominator
    return max(0., center - radius), min(1., center + radius)


def summarize(output):
    protocol = json.loads((output / "protocol.json").read_text())
    trials = read_csv(output / "trials.csv")
    rng = np.random.default_rng(protocol["analysis"]["bootstrap_seed"])
    repetitions = protocol["analysis"]["bootstrap_replicates"]
    summaries, comparisons = [], []
    for condition in protocol["conditions"]:
        for bandlimit in condition["bandlimits"]:
            for stage in ("raw", "refined"):
                selected = {}
                for method in protocol["methods"]:
                    rows = sorted([r for r in trials if r["condition"] == condition["id"]
                                   and int(r["bandlimit"]) == bandlimit
                                   and r["method"] == method and r["stage"] == stage],
                                  key=lambda r: int(r["pair_index"]))
                    assert len(rows) == protocol["pairs_per_condition"], (condition["id"], bandlimit, method, stage, len(rows))
                    selected[method] = rows
                    errors = values(rows, "error_degrees")
                    count = len(rows)
                    successes = int(np.sum(errors < protocol["success_threshold_degrees"]))
                    low, high = wilson(successes, count)
                    # Resample independent pairs within this condition and bandwidth.
                    sample = rng.integers(0, count, size=(repetitions, count))
                    record = {"condition": condition["id"], "bandlimit": bandlimit,
                              "stage": stage, "method": method, "pairs": count,
                              "successes": successes, "success_fraction": successes / count,
                              "success_ci_low": low, "success_ci_high": high,
                              "median_error_degrees": float(np.median(errors)),
                              "p90_error_degrees": float(np.quantile(errors, .9)),
                              "maximum_error_degrees": float(np.max(errors)),
                              "recorded_failures": sum(r["status"] != "ok" for r in rows)}
                    for name, q in (("median", .5), ("p90", .9)):
                        interval = np.quantile(np.quantile(errors[sample], q, axis=1), [.025, .975])
                        record[f"{name}_error_ci_low"], record[f"{name}_error_ci_high"] = interval
                    for field in ("warm_query_seconds", "complete_pair_seconds", "solver_seconds",
                                  "reference_preparation_seconds", "observation_preparation_seconds",
                                  "refinement_seconds"):
                        timing = values(rows, field)
                        record[f"median_{field}"] = float(np.median(timing))
                        interval = np.quantile(np.median(timing[sample], axis=1), [.025, .975])
                        record[f"{field}_ci_low"], record[f"{field}_ci_high"] = interval
                    summaries.append(record)
                hsa = selected["hsa"]
                hsa_error = values(hsa, "error_degrees")
                # Use the same resampled pairs for HSA and each comparator.
                sample = rng.integers(0, len(hsa), size=(repetitions, len(hsa)))
                for method, other in selected.items():
                    if method == "hsa":
                        continue
                    assert [r["pair_index"] for r in hsa] == [r["pair_index"] for r in other]
                    other_error = values(other, "error_degrees")
                    success_delta = (hsa_error < 5).astype(float) - (other_error < 5).astype(float)
                    record = {"condition": condition["id"], "bandlimit": bandlimit, "stage": stage,
                              "comparator": method, "pairs": len(hsa),
                              "hsa_minus_comparator_success_fraction": float(np.mean(success_delta)),
                              "hsa_minus_comparator_median_error": float(np.median(hsa_error) - np.median(other_error))}
                    delta_boot = np.mean(success_delta[sample], axis=1)
                    record["success_delta_ci_low"], record["success_delta_ci_high"] = np.quantile(delta_boot, [.025, .975])
                    error_boot = np.median(hsa_error[sample], axis=1) - np.median(other_error[sample], axis=1)
                    record["median_error_delta_ci_low"], record["median_error_delta_ci_high"] = np.quantile(error_boot, [.025, .975])
                    for field in ("warm_query_seconds", "complete_pair_seconds"):
                        numerator, denominator = values(other, field), values(hsa, field)
                        ratio = np.median(numerator) / np.median(denominator)
                        boot = np.median(numerator[sample], axis=1) / np.median(denominator[sample], axis=1)
                        record[f"comparator_over_hsa_{field}"] = ratio
                        record[f"ratio_{field}_ci_low"], record[f"ratio_{field}_ci_high"] = np.quantile(boot, [.025, .975])
                    comparisons.append(record)
    write_csv(output / "summary.csv", summaries)
    write_csv(output / "paired_comparisons.csv", comparisons)
    lines = ["JOINT BENCHMARK: COMPLETE NUMERICAL REPORT", "",
             f"Independent measurement pairs: {len(protocol['conditions']) * protocol['pairs_per_condition']}",
             f"Bandwidth evaluations: {sum(len(c['bandlimits']) for c in protocol['conditions']) * protocol['pairs_per_condition']}",
             f"Raw/refined method records: {len(trials)}", "",
             "Settings were fixed before the test rotations. All pairs and failures are retained.",
             "Solver/refinement exceptions use a 180-degree worst-case summary penalty, not a measured rotation error.",
             "Each row below uses 24 independent pairs. Reused bandwidths are not additional independent pairs.",
             "Success means error below 5 degrees. Success intervals are Wilson 95% intervals.",
             "Cost includes both input preparations and optional common refinement, excluding setup and sampling.",
             "Query costs assume a prepared reference but include reference work repeated inside the current solvers.",
             "Raw native methods retain their own objectives; refinement uses the common spectral objective.",
             "No formal noninferiority margin was specified, so this study cannot establish statistical equivalence.",
             "Paired bootstrap success intervals are descriptive and can collapse when every observed pair agrees.",
             "Native SPMC uses a centroid axis, which is poorly defined for these mean-zero directional populations.",
             "Failures of native SPMC/FRS on this input class alone do not establish general superiority or novelty.",
             "All timings describe these pinned implementations on this shared desktop.", ""]
    for condition in protocol["conditions"]:
        lines.extend([condition["id"].upper(), "L  stage    method                   success [95% interval]   median/p90 deg    pair/query ms"])
        for row in summaries:
            if row["condition"] != condition["id"]:
                continue
            lines.append(f"{row['bandlimit']:2} {row['stage']:8} {LABELS[row['method']]:24} "
                         f"{row['successes']:2}/{row['pairs']} [{row['success_ci_low']:.2f},{row['success_ci_high']:.2f}] "
                         f"{row['median_error_degrees']:7.2f}/{row['p90_error_degrees']:7.2f} "
                         f"{1000*row['median_complete_pair_seconds']:9.2f}/{1000*row['median_warm_query_seconds']:8.2f}")
        lines.append("")
    lines.extend(["Paired comparisons and percentile bootstrap intervals are in paired_comparisons.csv.",
                  "summary.csv also contains bootstrap intervals for median/p90 error and computation time."])
    (output / "report.txt").write_text("\n".join(lines) + "\n")
    return summaries


def plot(output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = read_csv(output / "summary.csv")
    methods = ("hsa", "moment", "soft", "polar")

    def row(condition, bandlimit, method, stage="refined"):
        return next(r for r in rows if (r["condition"], int(r["bandlimit"]), r["method"], r["stage"])
                    == (condition, bandlimit, method, stage))

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2))
    for method in methods:
        points = [row(name, 24, method) for name in ("degenerate", "near_degenerate", "separated")]
        y = np.array([float(r["success_fraction"]) for r in points])
        lower = y - np.array([float(r["success_ci_low"]) for r in points])
        upper = np.array([float(r["success_ci_high"]) for r in points]) - y
        axes[0, 0].errorbar([0, .05, .15], y, yerr=[lower, upper], marker="o", capsize=2,
                            color=COLORS[method], label=LABELS[method])
        for stage, style in (("raw", "--"), ("refined", "-")):
            points = [row("degenerate", degree, method, stage) for degree in (12, 24, 48)]
            axes[0, 1].plot([12, 24, 48], [1000 * float(r["median_complete_pair_seconds"]) for r in points],
                            style, marker="o", color=COLORS[method])
        points = [row(name, 24, method) for name in ("degenerate", "fewer_samples", "more_normal_noise", "weak_leading_axis")]
        axes[1, 0].plot(range(4), [max(.1, float(r["p90_error_degrees"])) for r in points],
                        marker="o", color=COLORS[method])
    names = ("lobed", "skewed", "waisted")
    for index, method in enumerate(LABELS):
        y = [float(row(name, 24, method)["success_fraction"]) for name in names]
        axes[1, 1].bar(np.arange(3) + (index - 3) * .11, y, width=.105,
                       color=COLORS[method], label=LABELS[method])
    axes[0, 0].set(title="(a) Transverse gap: refined recovery", xlabel="Transverse strength b", ylabel="Success probability (<5 degrees)", ylim=(-.04, 1.06))
    axes[0, 1].set(title="(b) Degenerate case: total pair time", xlabel="Retained degree L", ylabel="Median pair time (ms)", yscale="log")
    axes[0, 1].text(.02, .96, "Dashed: raw; solid: common refinement", transform=axes[0, 1].transAxes, va="top", fontsize=8)
    axes[1, 0].set(title="(c) Noise, sample count and weak-axis limit", ylabel="90th-percentile error (degrees)", yscale="log", ylim=(.1, 200))
    axes[1, 0].set_xticks(range(4), ["64k, 2 deg", "16k, 2 deg", "64k, 5 deg", "Weak axis"])
    axes[1, 1].set(title="(d) Noisy-point PCA normals: refined recovery", ylabel="Success probability (<5 degrees)", ylim=(0, 1.06))
    axes[1, 1].set_xticks(range(3), names)
    handles, labels = axes[1, 1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=8, bbox_to_anchor=(.5, .005))
    fig.suptitle("Prespecified benchmark: base SOFT grid", fontsize=11)
    fig.text(.5, .083, "Panels (a), (c), (d): L=24; 24 independent pairs per condition; intervals in (a): 95% Wilson.\nThe denser SOFT grid is evaluated separately in joint_resolution.", ha="center", fontsize=8)
    for axis in axes.flat:
        axis.grid(axis="y", alpha=.18)
    fig.tight_layout(rect=(0, .11, 1, .95))
    fig.savefig(output / "joint_benchmark.pdf", bbox_inches="tight")
    fig.savefig(output / "joint_benchmark.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    summarize(args.output)
    if args.plot:
        plot(args.output)


if __name__ == "__main__":
    main()
