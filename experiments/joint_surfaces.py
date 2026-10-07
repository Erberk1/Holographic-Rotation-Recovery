import argparse
import json
from dataclasses import dataclass
from functools import lru_cache
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


SURFACE_NAMES = ("lobed", "skewed", "waisted")
SURFACE_SCALES = {
    "lobed": (0.72, 0.94, 1.23),
    "skewed": (0.80, 0.97, 1.18),
    "waisted": (0.75, 1.00, 1.30),
}
SURFACE_FORMULAS = {
    "lobed": "1 + .14 Re[(x+iy)^3] + .09 Im[(y+iz)^4] + .04 xyz + .045 z",
    "skewed": "1 + .12 Re[exp(.4i)(x+iz)^5] + .08 y(x^2-z^2) + .05 x + .03 yz",
    "waisted": "1 - .13 (3z^2-1)/2 + .11 Re[exp(.3i)(x+iy)^4] + .07 Im[(x+iz)^3] + .04 y + .03 xyz",
}
LATITUDE_RINGS = 48
AZIMUTH_COUNT = 96


@dataclass
class SurfaceMeasurement:
    points: np.ndarray
    normals: np.ndarray
    normal_preprocessing_seconds: float
    point_noise_std: float
    bounding_radius: float


def surface_definition(shape):
    if shape not in SURFACE_NAMES:
        raise ValueError(f"Unknown surface: {shape}")
    return {
        "name": shape,
        "radial_function_on_unit_sphere": SURFACE_FORMULAS[shape],
        "coordinate_scales": list(SURFACE_SCALES[shape]),
        "latitude_rings": LATITUDE_RINGS,
        "azimuth_count": AZIMUTH_COUNT,
        "sampling": "Triangle-area probabilities and uniform barycentric samples.",
        "point_noise": "Independent isotropic Gaussian noise; standard deviation is a fraction of the mesh bounding radius about the origin.",
        "normal_estimation": "PCA of the 32 nearest measured points, including the query point; sign chosen using the measured centroid.",
    }


def radial_function(shape, directions):
    x, y, z = np.asarray(directions, dtype=float).T
    if shape == "lobed":
        return (1.0 + 0.14 * np.real((x + 1j * y) ** 3)
                + 0.09 * np.imag((y + 1j * z) ** 4)
                + 0.04 * x * y * z + 0.045 * z)
    if shape == "skewed":
        return (1.0 + 0.12 * np.real(np.exp(0.4j) * (x + 1j * z) ** 5)
                + 0.08 * y * (x * x - z * z) + 0.05 * x + 0.03 * y * z)
    if shape == "waisted":
        return (1.0 - 0.13 * (3.0 * z * z - 1.0) / 2.0
                + 0.11 * np.real(np.exp(0.3j) * (x + 1j * y) ** 4)
                + 0.07 * np.imag((x + 1j * z) ** 3)
                + 0.04 * y + 0.03 * x * y * z)
    raise ValueError(f"Unknown surface: {shape}")


@lru_cache(maxsize=len(SURFACE_NAMES))
def surface_mesh(shape):
    surface_definition(shape)
    theta = np.pi * np.arange(1, LATITUDE_RINGS + 1) / (LATITUDE_RINGS + 1)
    phi = 2.0 * np.pi * np.arange(AZIMUTH_COUNT) / AZIMUTH_COUNT
    theta, phi = np.meshgrid(theta, phi, indexing="ij")
    rings = np.column_stack((np.sin(theta).ravel() * np.cos(phi).ravel(),
                             np.sin(theta).ravel() * np.sin(phi).ravel(),
                             np.cos(theta).ravel()))
    directions = np.vstack(([0.0, 0.0, 1.0], rings, [0.0, 0.0, -1.0]))
    radii = radial_function(shape, directions)
    vertices = directions * radii[:, None] * np.asarray(SURFACE_SCALES[shape])
    faces = []
    for azimuth in range(AZIMUTH_COUNT):
        following = (azimuth + 1) % AZIMUTH_COUNT
        faces.append((0, 1 + azimuth, 1 + following))
        for latitude in range(LATITUDE_RINGS - 1):
            first = 1 + latitude * AZIMUTH_COUNT
            second = first + AZIMUTH_COUNT
            faces.extend(((first + azimuth, second + azimuth, second + following),
                          (first + azimuth, second + following, first + following)))
        last = 1 + (LATITUDE_RINGS - 1) * AZIMUTH_COUNT
        faces.append((last + azimuth, len(vertices) - 1, last + following))
    triangles = np.asarray(faces, dtype=int)
    corners = vertices[triangles]
    areas = np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0],
                                    corners[:, 2] - corners[:, 0]), axis=1) / 2.0
    if np.any(radii <= 0.0) or np.any(areas <= 0.0):
        raise ArithmeticError("The surface mesh contains a nonpositive radius or triangle area.")
    probabilities = areas / np.sum(areas)
    bounding_radius = float(np.max(np.linalg.norm(vertices, axis=1)))
    for array in (vertices, triangles, probabilities):
        array.setflags(write=False)
    return vertices, triangles, probabilities, bounding_radius


def checked_rotation(rotation):
    matrix = np.asarray(rotation, dtype=float)
    if (matrix.shape != (3, 3) or not np.all(np.isfinite(matrix))
            or not np.allclose(matrix.T @ matrix, np.eye(3), atol=1e-10, rtol=0.0)
            or not np.isclose(np.linalg.det(matrix), 1.0, atol=1e-10, rtol=0.0)):
        raise ValueError("rotation must be a proper orthogonal 3 by 3 matrix.")
    return matrix


def sample_points(shape, seed, sample_count=8000, noise_fraction=0.002, rotation=None):
    if sample_count < 4 or int(sample_count) != sample_count:
        raise ValueError("sample_count must be an integer of at least four.")
    if not np.isfinite(noise_fraction) or noise_fraction < 0.0:
        raise ValueError("noise_fraction must be finite and nonnegative.")
    vertices, triangles, probabilities, radius = surface_mesh(shape)
    rng = np.random.default_rng(seed)
    corners = vertices[triangles[rng.choice(len(triangles), int(sample_count), p=probabilities)]]
    # Square-root barycentric weights sample each triangle uniformly.
    first = np.sqrt(rng.random(int(sample_count)))
    second = rng.random(int(sample_count))
    weights = np.column_stack((1.0 - first, first * (1.0 - second), first * second))
    points = np.einsum("ni,nij->nj", weights, corners)
    points += rng.normal(scale=noise_fraction * radius, size=points.shape)
    if rotation is not None:
        points = points @ checked_rotation(rotation).T
    return points


def estimate_normals(points, neighbours=32):
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or not np.all(np.isfinite(points)):
        raise ValueError("points must be a finite N by 3 array.")
    if int(neighbours) != neighbours or not 3 <= neighbours <= len(points):
        raise ValueError("neighbours must be an integer between three and the sample count.")
    _, indices = cKDTree(points).query(points, k=int(neighbours), workers=1)
    neighbourhoods = points[indices]
    centred = neighbourhoods - neighbourhoods.mean(axis=1, keepdims=True)
    covariance = np.einsum("nki,nkj->nij", centred, centred) / neighbours
    # The smallest covariance eigenvector is the local surface normal.
    _, eigenvectors = np.linalg.eigh(covariance)
    normals = eigenvectors[:, :, 0].copy()
    # Orient each normal away from the measured centroid.
    outward = points - points.mean(axis=0)
    normals[np.sum(normals * outward, axis=1) < 0.0] *= -1.0
    return normals


def sample_surface(shape, seed, sample_count=8000, noise_fraction=0.002,
                   rotation=None, neighbours=32):
    points = sample_points(shape, seed, sample_count, noise_fraction, rotation)
    started = perf_counter()
    normals = estimate_normals(points, neighbours)
    normal_preprocessing_seconds = perf_counter() - started
    radius = surface_mesh(shape)[3]
    return SurfaceMeasurement(points, normals, normal_preprocessing_seconds,
                              noise_fraction * radius, radius)


def check_surfaces():
    report = {}
    rotation = Rotation.from_rotvec([0.37, -0.91, 0.62]).as_matrix()
    translation = np.array([0.43, -0.26, 0.51])
    for index, shape in enumerate(SURFACE_NAMES):
        seed = 71001 + index
        points = sample_points(shape, seed, sample_count=2048)
        normals = estimate_normals(points)
        rotated_points = sample_points(shape, seed, sample_count=2048, rotation=rotation)
        rotated_normals = estimate_normals(rotated_points + translation)
        expected = normals @ rotation.T
        covariance_error = float(np.max(np.abs(rotated_normals - expected)))
        point_error = float(np.max(np.abs(rotated_points - points @ rotation.T)))
        norm_error = float(np.max(np.abs(np.linalg.norm(normals, axis=1) - 1.0)))
        outward_minimum = float(np.min(np.sum(normals * (points - points.mean(axis=0)), axis=1)))
        independent = not np.array_equal(points, sample_points(shape, seed + 100, sample_count=2048))
        if covariance_error > 1e-10 or point_error > 1e-13 or norm_error > 1e-12:
            raise AssertionError(f"Rotation covariance or unit-normal check failed for {shape}.")
        if outward_minimum < 0.0 or not independent:
            raise AssertionError(f"Normal orientation or independent-seed check failed for {shape}.")
        report[shape] = {
            "normal_rotation_and_translation_covariance_max_abs": covariance_error,
            "point_rotation_max_abs": point_error,
            "unit_normal_max_abs": norm_error,
            "minimum_centroid_orientation_dot": outward_minimum,
            "independent_seed_changes_measurement": independent,
        }
    try:
        checked_rotation(np.diag([-1.0, 1.0, 1.0]))
    except ValueError:
        report["reflection_rejected"] = True
    else:
        raise AssertionError("An improper rotation was accepted.")
    return report


def main():
    parser = argparse.ArgumentParser(description="Check independently sampled noisy-point surface measurements.")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        print(json.dumps(check_surfaces(), indent=2))
    else:
        print(json.dumps([surface_definition(shape) for shape in SURFACE_NAMES], indent=2))


if __name__ == "__main__":
    main()
