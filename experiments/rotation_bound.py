import os

for library in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[library] = "1"

import argparse
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.transform import Rotation


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.sampling import angular_density
from hsa.alignment import hsa_align
from hsa.harmonics import direct_coefficients, rotate_coefficients
from hsa.refinement import refine_rotation, rotation_jacobian


NOISE_LEVELS = np.array([0.1, 0.2, 0.4, 0.8, 1.6, 3.2, 6.4]) * 1e-3
SEED = 27413


def reference_field():
    # Integrate the degree-four test density at zero transverse strength.
    z, weights = np.polynomial.legendre.leggauss(12)
    phi, z = np.meshgrid(np.arange(32) * 2 * np.pi / 32, z)
    radius = np.sqrt(1 - z * z)
    normals = np.column_stack(((radius * np.cos(phi)).ravel(), (radius * np.sin(phi)).ravel(), z.ravel()))
    mass = np.repeat(weights, 32) * angular_density(normals, 0.0) / 64
    return direct_coefficients(normals, 4, weights=mass)


def moment_from_degree_two(band):
    # The five degree-two values specify the traceless part of the moment.
    a20, a21, a22 = band[2:]
    scale = np.sqrt(8 * np.pi / 15)
    zz = (4 / 3) * np.sqrt(np.pi / 5) * a20.real
    xy, xz, yz = -scale * a22.imag, -scale * a21.real, scale * a21.imag
    return np.eye(3) / 3 + np.array([
        [-zz / 2 + scale * a22.real, xy, xz],
        [xy, -zz / 2 - scale * a22.real, yz],
        [xz, yz, zz],
    ])


def add_real_noise(signal, sigma, rng):
    noisy = [signal[0].copy()]
    for ell, band in enumerate(signal[1:], 1):
        error = np.empty(2 * ell + 1, dtype=complex)
        error[ell] = rng.normal()
        orders = np.arange(1, ell + 1)
        error[ell + orders] = (rng.normal(size=ell) + 1j * rng.normal(size=ell)) / np.sqrt(2)
        error[ell - orders] = (-1.0)**orders * error[ell + orders].conj()
        noisy.append(band + sigma * error)
    return noisy


def gram_matrix(signal):
    derivatives = np.vstack([rotation_jacobian(band, ell) for ell, band in enumerate(signal) if ell])
    return (derivatives.conj().T @ derivatives).real


def check_model(reference, signal, truth):
    moment = moment_from_degree_two(reference[2])
    expected = np.diag([1 / 3 - 0.04, 1 / 3 - 0.04, 1 / 3 + 0.08])
    np.testing.assert_allclose(moment, expected, atol=1e-13)
    np.testing.assert_allclose(moment_from_degree_two(signal[2]), truth @ moment @ truth.T, atol=1e-13)
    gram = gram_matrix(signal)
    np.testing.assert_allclose(gram, truth @ gram_matrix(reference) @ truth.T, atol=1e-13)
    for k, axis in enumerate(np.eye(3)):
        step = 1e-5
        plus = rotate_coefficients(reference, Rotation.from_rotvec(step * axis).as_matrix() @ truth)
        minus = rotate_coefficients(reference, Rotation.from_rotvec(-step * axis).as_matrix() @ truth)
        for ell in range(1, len(reference)):
            derivative = (plus[ell] - minus[ell]) / (2 * step)
            np.testing.assert_allclose(derivative, rotation_jacobian(signal[ell], ell)[:, k], atol=1e-9)
    return gram


def run_level(reference, signal, truth, sigma, trials, rng):
    moment = moment_from_degree_two(reference[2])
    measurements = []
    for trial in range(trials):
        observed = add_real_noise(signal, sigma, rng)
        initial = hsa_align(reference, observed, moment, moment_from_degree_two(observed[2]))
        fitted = refine_rotation(reference, observed, initial.rotation)
        initial_error = Rotation.from_matrix(initial.rotation @ truth.T).magnitude()
        error = Rotation.from_matrix(fitted.rotation @ truth.T).as_rotvec()
        measurements.append((sigma, trial, initial_error, *error))
    return np.asarray(measurements)


def summarize(rows, gram, rng):
    error_vectors = rows[:, 3:6]
    squared_errors = np.sum(error_vectors**2, axis=1)
    rmse = np.sqrt(squared_errors.mean())
    # Resample whole rotation estimates, including distant fits.
    indices = rng.integers(len(rows), size=(2000, len(rows)))
    interval = np.percentile(np.sqrt(squared_errors[indices].mean(axis=1)), [2.5, 97.5])
    sigma = rows[0, 0]
    trial_count = len(rows)
    bound = sigma * np.sqrt(np.trace(np.linalg.inv(gram)))
    bias = np.linalg.norm(np.mean(error_vectors, axis=0))
    return (sigma, trial_count, bound, rmse, *interval, rmse / bound, bias,
            np.count_nonzero(squared_errors > (np.pi / 2)**2))


def draw_curve(summary, path):
    plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"],
                         "mathtext.fontset": "stix", "font.size": 8, "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(3.15, 2.13))
    fig.subplots_adjust(left=0.18, right=0.972, bottom=0.24, top=0.95)
    x, _, bound, observed, lower, upper = np.asarray(summary).T[:6]
    ax.plot(x * 1e3, bound, color="#343434", lw=1.05, label="Local bound")
    ax.errorbar(x * 1e3, observed, yerr=[observed - lower, upper - observed],
                fmt="o", ms=4, mfc="white", mew=0.8, capsize=2, elinewidth=0.8,
                color="#006B9D", label="Refined estimate")
    ax.set(xscale="log", yscale="log", xlabel=r"Coefficient noise $\sigma_R$  ($10^{-3}$)",
           ylabel="RMS rotation error (rad)")
    ax.set_xticks(x * 1e3, [f"{value:g}" for value in x * 1e3])
    ax.xaxis.set_minor_locator(plt.NullLocator())
    ax.tick_params(direction="out", length=3)
    ax.spines[["right", "top"]].set_visible(False)
    ax.legend(loc="upper left", frameon=False, handlelength=1.7)
    fig.savefig(path, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def write_csv(path, columns, rows):
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns.split())
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description="Compare rotation error with the local Gaussian bound.")
    parser.add_argument("--trials", type=int, default=800)
    parser.add_argument("--output-root", type=Path, default=ROOT)
    args = parser.parse_args()
    if args.trials < 2:
        parser.error("Use at least two trials per noise level.")
    reference = reference_field()
    truth = Rotation.from_rotvec([0.60, -0.75, 0.45]).as_matrix()
    signal = rotate_coefficients(reference, truth)
    gram = check_model(reference, signal, truth)
    print("Information eigenvalues at unit noise:", np.linalg.eigvalsh(gram), flush=True)
    output = args.output_root / "results"
    figures = args.output_root / "figures"
    output.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    trials, summary = [], []
    for sigma, seed in zip(NOISE_LEVELS, np.random.SeedSequence(SEED).spawn(len(NOISE_LEVELS))):
        data_seed, bootstrap_seed = seed.spawn(2)
        rows = run_level(reference, signal, truth, sigma, args.trials, np.random.default_rng(data_seed))
        trials.extend(rows)
        result = summarize(rows, gram, np.random.default_rng(bootstrap_seed))
        summary.append(result)
        print(f"sigma={sigma:g}  RMS={result[3]:.5g}  bound={result[2]:.5g}", flush=True)
    write_csv(output / "rotation_bound_trials.csv", "sigma trial initial_rad error_x error_y error_z", trials)
    write_csv(output / "rotation_bound.csv", "sigma trials bound_rad rmse_rad lower95 upper95 ratio bias_rad over90", summary)
    draw_curve(summary, figures / "rotation_bound.pdf")


if __name__ == "__main__":
    main()
