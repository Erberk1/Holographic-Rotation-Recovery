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
    values, vectors = np.linalg.eigh(generators(ell)[1])
    values.setflags(write=False)
    vectors.setflags(write=False)
    return values, vectors


def wigner_d(ell, beta):
    values, vectors = _y_basis(ell)
    return (vectors * np.exp(-1j * beta * values)) @ vectors.conj().T


def _rotate_y(band, beta):
    ell = (len(band) - 1) // 2
    values, vectors = _y_basis(ell)
    # Apply the rotation without forming a dense rotation matrix.
    return vectors @ (np.exp(-1j * beta * values) * (vectors.conj().T @ band))


def rotate_coefficients(coefficients, rotation):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        alpha, beta, gamma = Rotation.from_matrix(rotation).as_euler("ZYZ")
    rotated = []
    # Band ell stores orders m=-ell,...,ell.
    for ell, band in enumerate(coefficients):
        m = np.arange(-ell, ell + 1)
        tilted = _rotate_y(np.exp(-1j * m * gamma) * band, beta)
        rotated.append(np.exp(-1j * m * alpha) * tilted)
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
    histogram = np.zeros((n_theta, n_phi))
    for dt, wt in ((0, 1 - tf), (1, tf)):
        for dp, wp in ((0, 1 - pf), (1, pf)):
            np.add.at(
                histogram,
                (np.minimum(ti + dt, n_theta - 1), (pi + dp) % n_phi),
                weights * wt * wp,
            )
    return histogram


@lru_cache(maxsize=64)
def _theta_basis(bandlimit, n_theta):
    theta = (np.arange(n_theta) + 0.5) * np.pi / n_theta
    values = []
    for ell in range(bandlimit + 1):
        m = np.arange(-ell, ell + 1)
        band = sph_harm_y(ell, m[:, None], theta[None, :], 0.0).conj()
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
    fourier = np.fft.fft(histogram, axis=1)
    coefficients = []
    for ell, basis in enumerate(_theta_basis(bandlimit, n_theta)):
        m = np.arange(-ell, ell + 1)
        coefficients.append(np.sum(basis * fourier[:, m % n_phi].T, axis=1))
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
