from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.optimize import minimize_scalar

from .geometry import axis_frame, moment_frame, rotation_y, rotation_z
from .harmonics import coefficient_cost, rotate_coefficients, spectral_cost, wigner_d


@dataclass
class AlignmentResult:
    rotation: np.ndarray
    cost: float


@dataclass
class RotationGrid:
    betas: np.ndarray
    tables: tuple
    n_azimuth: int


def matched_azimuth(cross_spectrum, oversample=8, n_peaks=3):
    cross_spectrum = np.asarray(cross_spectrum, dtype=complex).copy()
    bandlimit = (len(cross_spectrum) - 1) // 2
    if len(cross_spectrum) != 2 * bandlimit + 1:
        raise ValueError("The cross spectrum must have an odd number of entries.")
    # The m=0 term is independent of azimuth.
    cross_spectrum[bandlimit] = 0
    scale = np.linalg.norm(cross_spectrum)
    if scale == 0:
        return 0.0
    cross_spectrum /= scale
    m = np.arange(-bandlimit, bandlimit + 1)
    count = max(8, int(oversample * (2 * bandlimit + 1)))
    padded = np.zeros(count, dtype=complex)
    padded[m % count] = cross_spectrum
    scores = (count * np.fft.ifft(padded)).real
    local = np.flatnonzero((scores >= np.roll(scores, 1)) & (scores >= np.roll(scores, -1)))
    # Refine several sampled peaks; this is not a global certificate.
    candidates = local[np.argsort(scores[local])[-n_peaks:]]
    step = 2 * np.pi / count

    def score(angle):
        return float(np.sum(cross_spectrum * np.exp(1j * m * angle)).real)

    best_angle, best_score = 0.0, -np.inf
    for index in candidates:
        center = index * step
        result = minimize_scalar(
            lambda angle: -score(angle),
            bounds=(center - step, center + step),
            method="bounded",
            options={"xatol": 1e-12},
        )
        for angle in (center, result.x):
            value = score(angle)
            if value > best_score:
                best_angle, best_score = angle, value
    return float(best_angle % (2 * np.pi))


def _cross_spectrum(reference, observation):
    bandlimit = len(reference) - 1
    cross = np.zeros(2 * bandlimit + 1, dtype=complex)
    # Sum matching m orders across degrees, keeping their amplitudes.
    for ell, (a, b) in enumerate(zip(reference[1:], observation[1:]), start=1):
        cross[bandlimit - ell:bandlimit + ell + 1] += b * a.conj()
    return cross


def hsa_align(reference, observation, moment_ref, moment_obs):
    _, frame_ref = moment_frame(moment_ref)
    _, frame_obs = moment_frame(moment_obs)
    # Use only the leading moment axis; its transverse basis is arbitrary.
    gauge_ref = axis_frame(frame_ref[:, -1])
    gauge_obs = axis_frame(frame_obs[:, -1])
    a = rotate_coefficients(reference, gauge_ref)
    b = rotate_coefficients(observation, gauge_obs)
    degree = len(a) - 1
    orders = np.arange(-degree, degree + 1)
    best = AlignmentResult(np.eye(3), np.inf)
    for sign, branch in enumerate((np.eye(3), rotation_y(np.pi))):
        tilted = a
        if sign:
            # At a half-turn, order m takes order -m with sign (-1)^(ell+m).
            tilted = [band[::-1].copy() for band in a]
            for band in tilted:
                band[1::2] *= -1
        alpha = matched_azimuth(_cross_spectrum(tilted, b))
        # An axial turn only multiplies order m by its phase.
        phase = np.exp(-1j * alpha * orders)
        fitted = [band * phase[degree-ell:degree+ell+1] for ell, band in enumerate(tilted)]
        cost = coefficient_cost(fitted, b)
        if cost < best.cost:
            relative = rotation_z(alpha) @ branch
            best = AlignmentResult(gauge_obs.T @ relative @ gauge_ref, cost)
    return best


def moment_align(reference, observation, moment_ref, moment_obs):
    _, frame_ref = moment_frame(moment_ref)
    _, frame_obs = moment_frame(moment_obs)
    best = AlignmentResult(np.eye(3), np.inf)
    # Keep the four sign choices with determinant +1.
    for signs in product((-1.0, 1.0), repeat=3):
        if np.prod(signs) < 0:
            continue
        rotation = frame_obs @ np.diag(signs) @ frame_ref.T
        cost = spectral_cost(reference, observation, rotation)
        if cost < best.cost:
            best = AlignmentResult(rotation, cost)
    return best


def prepare_grid(bandlimit, n_beta=None, n_azimuth=None):
    n_beta = 2 * bandlimit + 1 if n_beta is None else n_beta
    n_azimuth = 2 * bandlimit + 1 if n_azimuth is None else n_azimuth
    if n_beta < 2 or n_azimuth <= 2 * bandlimit:
        raise ValueError("The grid must resolve all azimuth frequencies and both poles.")
    betas = np.linspace(0.0, np.pi, n_beta)
    tables = tuple(tuple(wigner_d(ell, beta) for ell in range(bandlimit + 1)) for beta in betas)
    return RotationGrid(betas, tables, n_azimuth)


def grid_align(reference, observation, grid):
    count = grid.n_azimuth
    best_score = -np.inf
    best_rotation = np.eye(3)
    for beta, tables in zip(grid.betas, grid.tables):
        frequencies = np.zeros((count, count), dtype=complex)
        for ell in range(1, len(reference)):
            indices = np.arange(-ell, ell + 1) % count
            terms = observation[ell].conj()[:, None] * tables[ell] * reference[ell][None, :]
            frequencies[np.ix_(indices, indices)] += terms
        scores = np.fft.fft2(frequencies).real
        i, j = np.unravel_index(np.argmax(scores), scores.shape)
        if scores[i, j] > best_score:
            best_score = scores[i, j]
            best_rotation = rotation_z(2 * np.pi * i / count) @ rotation_y(beta) @ rotation_z(2 * np.pi * j / count)
    return AlignmentResult(best_rotation, spectral_cost(reference, observation, best_rotation))
