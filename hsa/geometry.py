import numpy as np
from scipy.spatial.transform import Rotation


def unit_directions(normals):
    normals = np.asarray(normals, dtype=float)
    if normals.ndim != 2 or normals.shape[1] != 3 or len(normals) == 0:
        raise ValueError("Directions must be a nonempty N by 3 array.")
    lengths = np.sqrt(np.einsum("ij,ij->i", normals, normals))
    if not np.all(np.isfinite(normals)) or np.any(lengths <= 0):
        raise ValueError("Directions must be finite and nonzero.")
    return normals / lengths[:, None]


def normalized_weights(count, weights=None):
    if weights is None:
        return np.full(count, 1.0 / count)
    weights = np.asarray(weights, dtype=float)
    if weights.shape != (count,) or not np.all(np.isfinite(weights)):
        raise ValueError("Weights must be a finite vector with one value per direction.")
    if np.any(weights < 0) or weights.sum() <= 0:
        raise ValueError("Weights must be nonnegative with positive sum.")
    return weights / weights.sum()


def second_moment(normals, weights=None):
    normals = unit_directions(normals)
    if weights is None:
        return (normals.T @ normals) / len(normals)
    weights = normalized_weights(len(normals), weights)
    # Keep the origin fixed; these are directions on a sphere.
    return normals.T @ (weights[:, None] * normals)


def moment_frame(moment):
    # eigh orders eigenvalues from smallest to largest.
    values, frame = np.linalg.eigh(np.asarray(moment, dtype=float))
    if np.linalg.det(frame) < 0:
        frame[:, 0] *= -1
    return values, frame


def axis_frame(axis):
    axis = np.asarray(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    # Choose the Cartesian direction least parallel to the measured axis.
    seed = np.eye(3)[np.argmin(np.abs(axis))]
    first = seed - np.dot(seed, axis) * axis
    first /= np.linalg.norm(first)
    second = np.cross(axis, first)
    # These rows map the chosen axis to positive z.
    return np.stack((first, second, axis))


def random_rotation(rng):
    return Rotation.random(random_state=rng).as_matrix()


def rotation_error(rotation, truth, degrees=True):
    angle = Rotation.from_matrix(np.asarray(rotation) @ np.asarray(truth).T).magnitude()
    return float(np.degrees(angle) if degrees else angle)


def rotation_z(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def rotation_y(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
