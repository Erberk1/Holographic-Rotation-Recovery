from functools import lru_cache
import warnings

import numpy as np
from scipy.special import sph_harm_y
from scipy.spatial.transform import Rotation

from .geometry import normalized_weights, unit_directions


def _bandlimit(value):
    if not isinstance(value, (int, np.integer)) or value < 0:
        raise ValueError("The band limit must be a nonnegative integer.")
    return int(value)


@lru_cache(maxsize=None)
def generators(ell):
    ell = _bandlimit(ell)
    m = np.arange(-ell, ell + 1, dtype=float)
    raising = np.zeros((2 * ell + 1, 2 * ell + 1), dtype=complex)
    raising[np.arange(1, 2 * ell + 1), np.arange(2 * ell)] = np.sqrt(
        ell * (ell + 1) - m[:-1] * (m[:-1] + 1)
    )
    jx = (raising + raising.T) / 2
    jy = (raising - raising.T) / (2j)
    jz = np.diag(m).astype(complex)
    for matrix in (jx, jy, jz):
        matrix.setflags(write=False)
    return jx, jy, jz


@lru_cache(maxsize=None)
def _y_basis(ell):
    _, vectors = np.linalg.eigh(generators(ell)[1])
    inverse = np.ascontiguousarray(vectors.conj().T)
    vectors.setflags(write=False)
    inverse.setflags(write=False)
    return vectors, inverse


def wigner_d(ell, beta):
    vectors, inverse = _y_basis(ell)
    orders = np.arange(-ell, ell + 1)
    return (vectors * np.exp(-1j * beta * orders)) @ inverse


def rotate_coefficients(coefficients, rotation):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        angles = Rotation.from_matrix(rotation).as_euler("ZYZ")
    bandlimit = len(coefficients) - 1
    orders = np.arange(-bandlimit, bandlimit + 1)
    # The y generator has the same integer eigenvalues as the z generator.
    phase_alpha, phase_beta, phase_gamma = np.exp(-1j * angles[:, None] * orders)
    rotated = []
    for ell, band in enumerate(coefficients):
        section = slice(bandlimit - ell, bandlimit + ell + 1)
        vectors, inverse = _y_basis(ell)
        in_y_basis = inverse @ (phase_gamma[section] * band)
        tilted = vectors @ (phase_beta[section] * in_y_basis)
        rotated.append(phase_alpha[section] * tilted)
    return rotated


def normals_to_histogram(normals, n_theta, n_phi, weights=None):
    normals = unit_directions(normals)
    weights = normalized_weights(len(normals), weights)
    if n_theta < 2 or n_phi < 2:
        raise ValueError("The angular grid needs at least two nodes in each direction.")
    theta = np.arccos(np.clip(normals[:, 2], -1.0, 1.0))
    phi = np.mod(np.arctan2(normals[:, 1], normals[:, 0]), 2 * np.pi)
    # Polar nodes lie at cell centers; azimuth nodes start at zero.
    t = np.clip(theta * n_theta / np.pi - 0.5, 0, n_theta - 1)
    p = phi * n_phi / (2 * np.pi)
    ti, pi = np.floor(t).astype(int), np.floor(p).astype(int)
    tf, pf = t - ti, p - pi
    cells = n_theta * n_phi
    histogram = np.zeros(cells)
    left = pi % n_phi
    right = (pi + 1) % n_phi
    for row, row_weight in ((ti, 1 - tf), (np.minimum(ti + 1, n_theta - 1), tf)):
        base = row * n_phi
        mass = weights * row_weight
        histogram += np.bincount(base + left, mass * (1 - pf), minlength=cells)
        histogram += np.bincount(base + right, mass * pf, minlength=cells)
    return histogram.reshape(n_theta, n_phi)


@lru_cache(maxsize=64)
def _theta_basis(bandlimit, n_theta):
    theta = (np.arange(n_theta) + 0.5) * np.pi / n_theta
    values = []
    for ell in range(bandlimit + 1):
        m = np.arange(ell + 1)
        band = np.ascontiguousarray(sph_harm_y(ell, m[:, None], theta[None, :], 0.0).real)
        band.setflags(write=False)
        values.append(band)
    return tuple(values)


def normals_to_coefficients(normals, bandlimit, n_theta=None, n_phi=None, weights=None):
    bandlimit = _bandlimit(bandlimit)
    n_theta = 4 * bandlimit + 2 if n_theta is None else n_theta
    n_phi = 8 * bandlimit + 4 if n_phi is None else n_phi
    if n_phi <= 2 * bandlimit:
        raise ValueError("The azimuth grid must contain more than twice the band limit.")
    histogram = normals_to_histogram(normals, n_theta, n_phi, weights)
    # Histogram entries are probability masses; no area factor is needed here.
    fourier = np.ascontiguousarray(np.fft.rfft(histogram, axis=1)[:, :bandlimit + 1].T)
    coefficients = []
    signs = (-1.0)**np.arange(1, bandlimit + 1)
    for ell, basis in enumerate(_theta_basis(bandlimit, n_theta)):
        positive = np.einsum("mt,mt->m", basis, fourier[:ell + 1])
        # These coefficients come from real directions with real weights.
        negative = (signs[:ell] * positive[1:].conj())[::-1]
        coefficients.append(np.concatenate((negative, positive)))
    return coefficients


def direct_coefficients(normals, bandlimit, weights=None):
    bandlimit = _bandlimit(bandlimit)
    normals = unit_directions(normals)
    weights = normalized_weights(len(normals), weights)
    theta = np.arccos(np.clip(normals[:, 2], -1.0, 1.0))
    phi = np.arctan2(normals[:, 1], normals[:, 0])
    coefficients = []
    for ell in range(bandlimit + 1):
        m = np.arange(-ell, ell + 1)
        values = sph_harm_y(ell, m[:, None], theta[None, :], phi[None, :])
        coefficients.append(values.conj() @ weights)
    return coefficients


def coefficient_cost(reference, observation):
    # The constant degree carries mass and does not constrain rotation.
    return float(sum(np.vdot(b - a, b - a).real for a, b in zip(reference[1:], observation[1:])))


def spectral_cost(reference, observation, rotation):
    return coefficient_cost(rotate_coefficients(reference, rotation), observation)
