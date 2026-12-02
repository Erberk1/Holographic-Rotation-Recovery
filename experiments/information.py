import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/hsa-tsp-matplotlib")

import argparse
import csv
import hashlib
import json
import platform
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np
import scipy
from scipy.integrate import quad
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.paper_figures import plot_information


def mean_information(bandlimit):
    full = bandlimit * (bandlimit + 1) ** 2 * (bandlimit + 2) / 6
    fixed = bandlimit * (bandlimit + 1) * (2 * bandlimit + 1) / 3
    return full, fixed


def logarithmic_loss(bandlimit):
    if bandlimit < 1:
        raise ValueError("The band limit must be positive.")
    m = np.arange(1, bandlimit + 1, dtype=float)
    mu_full, mu_fixed = mean_information(bandlimit)
    multiplicity = bandlimit - m + 1
    log_min, log_max = -42.0, 32.0

    def integrand(log_scale):
        terms = np.log1p(m * m * np.exp(log_scale) / mu_fixed)
        log_fixed = -2 * np.sum(terms)
        log_full = -2 * np.dot(multiplicity, terms)
        return 0.5 * np.exp(log_fixed) * (-np.expm1(log_full - log_fixed))

    value, error = quad(integrand, log_min, log_max, epsabs=1e-11, epsrel=1e-11)
    low_tail = 0.5 * (mu_full / mu_fixed - 1) * np.exp(log_min)
    high_tail = 0.25 * (mu_fixed * np.exp(-log_max)) ** 2
    return value, error, low_tail + high_tail


def information_row(bandlimit):
    mu_full, mu_fixed = mean_information(bandlimit)
    value, error, tail = logarithmic_loss(bandlimit)
    log_ratio = 0.5 * np.log(mu_full / mu_fixed)
    delta_full = bandlimit ** 2 / mu_full
    delta_fixed = bandlimit ** 2 / mu_fixed
    lower = log_ratio - delta_full / (2 * (1 - delta_full))
    upper = log_ratio + delta_fixed / (2 * (1 - delta_fixed))
    return {
        "L": bandlimit,
        "expected_full_J": mu_full,
        "expected_fixed_J": mu_fixed,
        "D_nats": value,
        "quadrature_error_estimate": error,
        "integral_tail_bound": tail,
        "half_log_mean_ratio": log_ratio,
        "half_log_L_over_4": 0.5 * np.log(bandlimit / 4),
        "rigorous_lower_bound": lower,
        "rigorous_upper_bound": upper,
    }


def check_likelihood(rng):
    bandlimit = 12
    reference = {}
    observed = {}
    spectrum = np.zeros(2 * bandlimit + 1, dtype=complex)
    for ell in range(1, bandlimit + 1):
        reference[ell] = (rng.normal(size=2 * ell + 1)
                          + 1j * rng.normal(size=2 * ell + 1)) / np.sqrt(2)
        observed[ell] = (rng.normal(size=2 * ell + 1)
                         + 1j * rng.normal(size=2 * ell + 1)) / np.sqrt(2)
        spectrum[bandlimit - ell:bandlimit + ell + 1] += observed[ell] * reference[ell].conj()
    norm = sum(np.vdot(v, v).real for v in reference.values())
    norm += sum(np.vdot(v, v).real for v in observed.values())
    errors = []
    for angle in rng.uniform(-np.pi, np.pi, 50):
        direct = 0.0
        for ell, coefficients in reference.items():
            rotated = np.exp(-1j * np.arange(-ell, ell + 1) * angle) * coefficients
            residual = observed[ell] - rotated
            direct += np.vdot(residual, residual).real
        projected = norm - 2 * np.real(np.dot(
            spectrum, np.exp(1j * np.arange(-bandlimit, bandlimit + 1) * angle)))
        errors.append(abs(direct - projected))
    if max(errors) >= 1e-10:
        raise AssertionError("The matched and full objectives disagree.")
    return {"random_angles": 50, "maximum_objective_error": max(errors)}


def check_axis_bound(rng):
    ratios = []
    for _ in range(100):
        frame = Rotation.random(random_state=rng).as_matrix()
        eigenvalues = np.array([0.12, 0.12, 0.76])
        moment = frame @ np.diag(eigenvalues) @ frame.T
        gap = eigenvalues[2] - eigenvalues[1]
        raw = rng.normal(size=(3, 3))
        perturbation = 0.5 * (raw + raw.T)
        perturbation *= 0.1 * gap / np.linalg.norm(perturbation, 2)
        epsilon = np.linalg.norm(perturbation, 2)
        _, vectors = np.linalg.eigh(moment + perturbation)
        sine = np.linalg.norm(np.cross(vectors[:, -1], frame[:, -1]))
        bound = epsilon / (gap - epsilon)
        if sine > bound + 1e-12:
            raise AssertionError("The principal-axis bound was violated.")
        ratios.append(sine / bound)
    return {"random_trials": 100, "maximum_error_to_bound_ratio": max(ratios)}


def check_rows(rows):
    for row in rows:
        bandlimit = row["L"]
        m = np.arange(1, bandlimit + 1, dtype=float)
        full_sum = 2 * np.sum(m * m * (bandlimit - m + 1))
        fixed_sum = 2 * np.sum(m * m)
        if not np.isclose(full_sum, row["expected_full_J"]):
            raise AssertionError("The full information sum disagrees.")
        if not np.isclose(fixed_sum, row["expected_fixed_J"]):
            raise AssertionError("The fixed information sum disagrees.")
        if not row["rigorous_lower_bound"] - 1e-9 <= row["D_nats"] <= row["rigorous_upper_bound"] + 1e-9:
            raise AssertionError("The logarithmic bounds were violated.")
        if row["D_nats"] < -1e-12:
            raise AssertionError("The information loss cannot be negative.")
    if abs(rows[0]["D_nats"]) > 1e-12:
        raise AssertionError("There is no discarded block at L = 1.")
    return {
        "tested_bandlimits": len(rows),
        "maximum_bandlimit": rows[-1]["L"],
        "maximum_quadrature_error_estimate": max(row["quadrature_error_estimate"] for row in rows),
        "maximum_integral_tail_bound": max(row["integral_tail_bound"] for row in rows),
        "all_finite_band_bounds_satisfied": True,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-bandlimit", type=int, default=256)
    parser.add_argument("--output-root", type=Path, default=ROOT)
    args = parser.parse_args()
    if args.max_bandlimit < 2:
        raise ValueError("Use a maximum band limit of at least two.")
    bandlimits = np.unique(np.rint(np.geomspace(1, args.max_bandlimit, 49)).astype(int))
    rows = [information_row(int(bandlimit)) for bandlimit in bandlimits]
    rng = np.random.default_rng(361109)
    checks = {
        "seed": 361109,
        "status": "passed",
        "matched_likelihood": check_likelihood(rng),
        "axis_perturbation": check_axis_bound(rng),
        "logarithmic_loss": check_rows(rows),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "matplotlib": matplotlib.__version__,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "scope": "Known-template complex Gaussian model with a fixed projection independent of the template.",
        "limit_order": "For each template and fixed L, take noise variance to zero; then average the limit over templates; then let L grow.",
        "caution": "The matched HSA circle statistic has no such conditional likelihood loss. No gravitational coefficient is predicted.",
    }
    results = args.output_root / "results"
    figures = args.output_root / "figures"
    results.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    with (results / "information.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (results / "information_checks.json").write_text(json.dumps(checks, indent=2) + "\n")
    plot_information(rows, figures)
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()
