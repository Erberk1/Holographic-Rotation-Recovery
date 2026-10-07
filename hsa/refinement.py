from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from .harmonics import coefficient_cost, generators, rotate_coefficients


@dataclass
class RefinementResult:
    rotation: np.ndarray
    cost: float
    iterations: int
    converged: bool


def rotation_jacobian(band, ell):
    # Columns correspond to small rotations about x, y, and z.
    return np.column_stack([-1j * matrix @ band for matrix in generators(ell)])


def refine_rotation(reference, observation, initial_rotation, max_iter=30, tolerance=1e-9):
    rotation = np.asarray(initial_rotation, dtype=float).copy()
    fitted = rotate_coefficients(reference, rotation)
    cost = coefficient_cost(fitted, observation)
    for iteration in range(max_iter):
        normal = np.zeros((3, 3))
        gradient = np.zeros(3)
        for ell in range(1, len(reference)):
            residual = fitted[ell] - observation[ell]
            jacobian = rotation_jacobian(fitted[ell], ell)
            normal += (jacobian.conj().T @ jacobian).real
            gradient += (jacobian.conj().T @ residual).real
        step = -np.linalg.pinv(normal, rcond=1e-12) @ gradient
        length = np.linalg.norm(step)
        if length < tolerance:
            return RefinementResult(rotation, cost, iteration, True)
        # Limit each trial step to 0.25 radians before backtracking.
        if length > 0.25:
            step *= 0.25 / length
        accepted = False
        for fraction in (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125):
            # Accept only steps that lower the same spectral objective.
            candidate = Rotation.from_rotvec(fraction * step).as_matrix() @ rotation
            candidate_fitted = rotate_coefficients(reference, candidate)
            candidate_cost = coefficient_cost(candidate_fitted, observation)
            if candidate_cost < cost:
                rotation, fitted, cost = candidate, candidate_fitted, candidate_cost
                accepted = True
                break
        if not accepted:
            return RefinementResult(rotation, cost, iteration + 1, False)
    return RefinementResult(rotation, cost, max_iter, False)
