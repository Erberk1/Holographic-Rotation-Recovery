from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.spatial.transform import Rotation

from .harmonics import rotate_coefficients


@dataclass
class RefinementResult:
    rotation: np.ndarray
    cost: float
    iterations: int
    converged: bool


@lru_cache(maxsize=None)
def _ladder(ell):
    orders = np.arange(-ell, ell + 1)
    steps = np.sqrt((ell - orders[:-1]) * (ell + orders[:-1] + 1))
    return orders, steps


def rotation_jacobian(band, ell):
    # Raising or lowering the order visits only adjacent coefficients.
    orders, steps = _ladder(ell)
    band = np.asarray(band, dtype=complex)
    up = np.zeros_like(band)
    down = np.zeros_like(band)
    up[1:] = steps * band[:-1]
    down[:-1] = steps * band[1:]
    return np.column_stack((-0.5j * (up + down), 0.5 * (down - up), -1j * orders * band))


def refine_rotation(reference, observation, initial_rotation, max_iter=30, tolerance=1e-9):
    rotation = np.asarray(initial_rotation, dtype=float).copy()
    if len(reference) <= 1:
        return RefinementResult(rotation, 0.0, 0, max_iter > 0)

    target = np.concatenate(reference[1:])

    def residual_at(candidate):
        measured = rotate_coefficients(observation, candidate.T)
        return target - np.concatenate(measured[1:])

    residual = residual_at(rotation)
    cost = float(np.vdot(residual, residual).real)
    # In the reference frame the Jacobian and its normal matrix are fixed.
    jacobian = np.vstack([rotation_jacobian(band, ell) for ell, band in enumerate(reference) if ell])
    adjoint = jacobian.conj().T
    normal = (adjoint @ jacobian).real
    gain = np.linalg.pinv(normal, rcond=1e-12) @ adjoint
    for iteration in range(max_iter):
        step = -(gain @ residual).real
        length = np.linalg.norm(step)
        if length < tolerance:
            return RefinementResult(rotation, cost, iteration, True)
        if length > 0.25:
            step *= 0.25 / length
        accepted = False
        for fraction in (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125):
            candidate = rotation @ Rotation.from_rotvec(fraction * step).as_matrix()
            candidate_residual = residual_at(candidate)
            candidate_cost = float(np.vdot(candidate_residual, candidate_residual).real)
            if candidate_cost < cost:
                rotation, residual, cost = candidate, candidate_residual, candidate_cost
                accepted = True
                break
        if not accepted:
            return RefinementResult(rotation, cost, iteration + 1, False)
    return RefinementResult(rotation, cost, max_iter, False)
