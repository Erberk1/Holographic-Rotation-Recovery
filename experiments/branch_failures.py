import os

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"

import argparse
import csv
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation
from scipy.special import expit
from scipy.stats import rankdata

from experiments.joint_sampling import sample_noisy_density
from experiments.paired_headline import read_csv, utc_now, write_csv, write_json
from hsa import normals_to_coefficients, refine_rotation, rotate_coefficients, rotation_error, second_moment, spectral_cost
from hsa.alignment import _cross_spectrum, hsa_align, matched_azimuth
from hsa.geometry import axis_frame, moment_frame, rotation_y, rotation_z

TRAIN_SEED, TEST_SEED = 2026120371, 2026120393
TEST_COUNTS = {2: 400, 5: 200}
COLUMNS = ("margin", "min_axis_gap")


def get_pair(seed, noise, index, input_dir):
    seeds = np.random.SeedSequence([seed, noise, index]).generate_state(6)
    if input_dir is not None:
        with np.load(input_dir / f"n{noise}_{index:03d}.npz") as data:
            return data["reference"], data["observed"], data["truth"]
    rotation = Rotation.random(random_state=np.random.default_rng(seeds[0])).as_matrix()
    ref = sample_noisy_density(64000, 0, noise, seeds[1], seeds[2], 0.6)
    obs = sample_noisy_density(64000, 0, noise, seeds[3], seeds[4], 0.6) @ rotation.T
    return ref, obs, rotation


def two_fits(a, b, ur, uo):
    gr, go = axis_frame(ur), axis_frame(uo)
    ar, bo = rotate_coefficients(a, gr), rotate_coefficients(b, go)
    fits = []
    for branch in (np.eye(3), rotation_y(np.pi)):
        turned = rotate_coefficients(ar, branch)
        angle = matched_azimuth(_cross_spectrum(turned, bo))
        matrix = go.T @ rotation_z(angle) @ branch @ gr
        fits.append((matrix, spectral_cost(a, b, matrix)))
    return fits


def examine(item, input_dir):
    seed, noise, index = item
    ref, obs, truth = get_pair(seed, noise, index, input_dir)
    digest = hashlib.sha256()
    for array in (ref, obs, truth):
        digest.update(array.tobytes())
    a, b = normals_to_coefficients(ref, 24), normals_to_coefficients(obs, 24)
    mr, mo = second_moment(ref), second_moment(obs)
    er, fr = moment_frame(mr)
    eo, fo = moment_frame(mo)
    ur, uo = fr[:, -1], fo[:, -1]
    fits = two_fits(a, b, ur, uo)
    energies = np.array([fit[1] for fit in fits])
    winner = int(np.argmin(energies))
    # The sign of this dot product is known only in a simulated trial.
    signed_dot = float(uo @ truth @ ur)
    if abs(signed_dot) < 1e-10:
        raise ArithmeticError("The true sign is ambiguous for these measured axes.")
    gap_ref, gap_obs = er[-1] - er[-2], eo[-1] - eo[-2]
    margin = abs(energies[1] - energies[0]) / energies.sum() if energies.sum() else 0.0
    row = dict(seed=seed, noise=noise, pair=index, input_sha256=digest.hexdigest(),
               winner=winner, true_branch=int(signed_dot < 0), signed_dot=signed_dot,
               gap_ref=gap_ref, gap_obs=gap_obs, min_axis_gap=min(gap_ref, gap_obs), margin=margin)
    native = hsa_align(a, b, mr, mo)
    row["native_disagreement_deg"] = rotation_error(native.rotation, fits[winner][0])
    assert row["native_disagreement_deg"] < 1e-5 and abs(native.cost - energies[winner]) < 1e-10
    for side, (matrix, cost) in enumerate(fits):
        refined = refine_rotation(a, b, matrix)
        row[f"raw_cost{side}"] = cost
        row[f"refined_cost{side}"] = refined.cost
        row[f"raw_deg{side}"] = rotation_error(matrix, truth)
        row[f"refined_deg{side}"] = rotation_error(refined.rotation, truth)
        assert refined.cost <= cost + 1e-12
        if side == winner:
            row["failed"] = int(row[f"refined_deg{side}"] >= 5.0)
            for name, result in (("raw", matrix), ("refined", refined.rotation)):
                for i, j in np.ndindex(3, 3):
                    row[f"{name}_r{i}{j}"] = result[i,j]
    return row


def measure(tasks, workers, input_dir=None):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(examine, tasks, repeat(input_dir), chunksize=4))


def branch_counts(rows):
    fails = [r for r in rows if r["failed"]]
    return dict(pairs=len(rows), failures=len(fails),
                wrong_sign_all=sum(r["winner"] != r["true_branch"] for r in rows),
                wrong_sign_failed=sum(r["winner"] != r["true_branch"] for r in fails),
                wrong_sign_but_raw_under5=sum(r["winner"] != r["true_branch"] and r[f"raw_deg{r['winner']}"] < 5 for r in rows),
                failed_other_raw_under5=sum(r[f"raw_deg{1-r['winner']}"] < 5 for r in fails),
                failed_other_refined_under5=sum(r[f"refined_deg{1-r['winner']}"] < 5 for r in fails),
                failed_neither_refined_under5=sum(r[f"refined_deg{1-r['winner']}"] >= 5 for r in fails),
                min_abs_true_dot=min(abs(r["signed_dot"]) for r in rows))


def train(rows):
    x = np.array([[r[k] for k in COLUMNS] for r in rows])
    y = np.array([r["failed"] for r in rows])
    center, scale = x.mean(axis=0), x.std(axis=0)
    z = np.column_stack((np.ones(len(rows)), (x - center) / scale))

    def likelihood(w):
        logits = z @ w
        penalty = np.r_[0.0, w[1:]]
        loss = np.sum(np.logaddexp(0, logits) - y * logits) + 0.5 * (w @ penalty)
        return loss, z.T @ (expit(logits) - y) + penalty

    fit = minimize(likelihood, np.zeros(3), method="BFGS", jac=True)
    assert np.linalg.norm(fit.jac) < 1e-4
    model = dict(center=center.tolist(), scale=scale.tolist(), weights=fit.x.tolist(), features=COLUMNS)
    scores = predict(x, model)
    model["thresholds"] = {name: float(np.quantile(score, 0.8)) for name, score in scores.items()}
    return model


def predict(x, model):
    w = np.asarray(model["weights"])
    standardized = (x - model["center"]) / model["scale"]
    return dict(combined=expit(w[0] + standardized @ w[1:]), margin=-x[:,0], axis=-x[:,1])


def wilson(failures, count):
    if not count:
        return None
    z = 1.959963984540054
    p = failures / count
    middle = (p + z*z/(2*count)) / (1 + z*z/count)
    half = z*np.sqrt(p*(1-p)/count + z*z/(4*count*count)) / (1 + z*z/count)
    return [float(middle - half), float(middle + half)]


def rate(positives, denominator):
    return dict(count=int(positives), total=int(denominator), fraction=float(positives/denominator) if denominator else None,
                wilson95=wilson(positives, denominator))


def auc(score, outcome):
    ranks = rankdata(score, axis=-1)
    n = outcome.sum(axis=-1)
    return ((ranks*outcome).sum(axis=-1) - n*(n+1)/2) / (n*(outcome.shape[-1]-n))


def assess(rows, model):
    x = np.array([[r[k] for k in COLUMNS] for r in rows])
    y = np.array([r["failed"] for r in rows])
    scores = predict(x, model)
    rng = np.random.default_rng(35846)
    # Resample independent pairs together for comparison of the three scores.
    draws = rng.integers(len(rows), size=(2000, len(rows)))
    output, bootstrap = {}, {}
    for method, s in scores.items():
        flagged = s >= model["thresholds"][method]
        bootstrap[method] = auc(s[draws], y[draws])
        output[method] = dict(flagged_risk=rate(y[flagged].sum(), flagged.sum()),
                              retained_risk=rate(y[~flagged].sum(), (~flagged).sum()),
                              failures_flagged=rate(y[flagged].sum(), y.sum()),
                              false_positive=rate(flagged[y==0].sum(), (y==0).sum()),
                              auc=float(auc(s,y)), auc95=np.quantile(bootstrap[method],[.025,.975]).tolist())
        for r, score, flag in zip(rows, s, flagged):
            r[method+"_score"], r[method+"_flag"] = float(score), int(flag)
    for baseline in ("margin","axis"):
        difference = bootstrap["combined"] - bootstrap[baseline]
        output["combined_minus_"+baseline] = dict(auc=output["combined"]["auc"]-output[baseline]["auc"],
                                                  bootstrap95=np.quantile(difference,[.025,.975]).tolist())
    output["unselected_failure_risk"] = rate(y.sum(), len(rows))
    return output


def archive_agreement(rows, archive):
    old = {(int(r["pair"]), r["stage"]):r for r in read_csv(archive / "trials.csv")
           if r["noise"]=="2" and r["method"]=="hsa" and r["version"]=="optimized"}
    manifests = {int(r["pair"]):r["data_sha256"] for r in read_csv(archive / "inputs.csv") if r["noise"]=="2"}
    differences = []
    for r in rows:
        assert r["input_sha256"] == manifests[r["pair"]]
        for stage in ("raw","refined"):
            other = old[r["pair"],stage]
            matrix = np.array([r[f"{stage}_r{i}{j}"] for i,j in np.ndindex(3,3)]).reshape(3,3)
            target = np.array([float(other[f"r{i}{j}"]) for i,j in np.ndindex(3,3)]).reshape(3,3)
            differences.append(rotation_error(matrix, target))
            assert int(other["success"]) == (r[f"{stage}_deg{r['winner']}"] < 5)
    assert len(differences) == 400 and max(differences) < 1e-5
    return dict(checked_estimates=len(differences), max_rotation_difference_deg=max(differences))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fit_action(output, workers, inputs=None, archive=None):
    output.mkdir(parents=True, exist_ok=False)
    write_json(output/"protocol.json", dict(training_seed=TRAIN_SEED, training_pairs=200,
               test_seed=TEST_SEED, test_counts=TEST_COUNTS, fixed_condition="L=24, a=0.6, b=0, N=64000 per scan",
               failure="Refined HSA winner at or above 5 degrees", threshold="80th percentile of training risk",
               predictors="Absolute difference of raw sign costs divided by their sum; smaller of the observed leading moment gaps.",
               model="Standardize both training features. Logistic regression with unit L2 penalty on slopes. Univariate controls rank by negative margin or negative gap.",
               script_hash=digest(Path(__file__)), frozen_utc=utc_now()))
    rows = measure([(TRAIN_SEED,2,i) for i in range(200)], workers, inputs)
    model = train(rows)
    stats = assess(rows, model)
    counts = branch_counts(rows)
    assert counts["failures"] == 27
    if archive:
        counts["archive_agreement"] = archive_agreement(rows, archive)
    write_csv(output/"training.csv", rows)
    write_json(output/"training_summary.json", dict(branches=counts, rules=stats))
    write_json(output/"frozen_rule.json", dict(fit_utc=utc_now(), training_sha256=digest(output/"training.csv"), **model))
    print("Frozen rule written.", flush=True)


def test_action(output, workers):
    model = json.loads((output/"frozen_rule.json").read_text())
    assert digest(output/"training.csv") == model["training_sha256"]
    if (output/"test.csv").exists():
        raise FileExistsError("Use a new directory to repeat this study.")
    training_hashes = {r["input_sha256"] for r in read_csv(output/"training.csv")}
    tasks = [(TEST_SEED, noise, i) for noise,n in TEST_COUNTS.items() for i in range(n)]
    test = measure(tasks, workers)
    hashes = {r["input_sha256"] for r in test}
    assert len(hashes) == len(tasks) and hashes.isdisjoint(training_hashes)
    report = {}
    for noise in TEST_COUNTS:
        rows = [r for r in test if r["noise"]==noise]
        report[noise] = dict(branches=branch_counts(rows), rules=assess(rows,model))
    write_csv(output/"test.csv", test)
    write_json(output/"test_summary.json", dict(rule_sha256=digest(output/"frozen_rule.json"),
               test_sha256=digest(output/"test.csv"), completed_utc=utc_now(), results=report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Diagnose the two sign fits and test a fixed failure warning.")
    parser.add_argument("action", choices=("all","fit","test"))
    parser.add_argument("--output", type=Path, default=Path("branch-failures"))
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--training-inputs", type=Path)
    parser.add_argument("--training-archive", type=Path)
    args = parser.parse_args()
    if args.action in ("all","fit"):
        fit_action(args.output, args.workers, args.training_inputs, args.training_archive)
    if args.action in ("all","test"):
        test_action(args.output, args.workers)
