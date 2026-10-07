from dataclasses import dataclass

import numpy as np

from hsa.alignment import matched_azimuth
from hsa.geometry import axis_frame, moment_frame, rotation_y, rotation_z, unit_directions


@dataclass
class PolarBinResult:
    rotation: np.ndarray
    cost: float
    n_polar: int
    n_azimuth: int
    cutoff: int
    sign_branch: int


def polar_histogram(normals, n_polar, n_azimuth):
    normals = unit_directions(normals)
    if n_polar < 2 or n_azimuth < 2:
        raise ValueError("At least two cells are required along both coordinates.")
    # Uniform z cells have equal spherical area.
    polar = np.clip((normals[:, 2] + 1.0) * n_polar / 2.0 - 0.5, 0, n_polar - 1)
    azimuth = np.mod(np.arctan2(normals[:, 1], normals[:, 0]), 2.0 * np.pi)
    azimuth *= n_azimuth / (2.0 * np.pi)
    zi, pi = np.floor(polar).astype(int), np.floor(azimuth).astype(int)
    zf, pf = polar - zi, azimuth - pi
    histogram = np.zeros((n_polar, n_azimuth))
    for dz, zw in ((0, 1.0 - zf), (1, zf)):
        for dp, pw in ((0, 1.0 - pf), (1, pf)):
            np.add.at(histogram,
                      (np.minimum(zi + dz, n_polar - 1), (pi + dp) % n_azimuth),
                      zw * pw / len(normals))
    return histogram


def polar_bin_align(reference_normals, observation_normals, moment_ref, moment_obs,
                    bandlimit):
    if not isinstance(bandlimit, (int, np.integer)) or bandlimit < 1:
        raise ValueError("The azimuth cutoff must be a positive integer.")
    n_polar, n_azimuth = 2 * bandlimit + 2, 8 * bandlimit + 4
    # Use measured moment axes, just as in HSA.
    _, frame_ref = moment_frame(moment_ref)
    _, frame_obs = moment_frame(moment_obs)
    gauge_ref = axis_frame(frame_ref[:, -1])
    gauge_obs = axis_frame(frame_obs[:, -1])
    reference = np.asarray(reference_normals) @ gauge_ref.T
    observation = np.asarray(observation_normals) @ gauge_obs.T
    orders = np.arange(-bandlimit, bandlimit + 1)
    indices = orders % n_azimuth
    observed_histogram = polar_histogram(observation, n_polar, n_azimuth)
    observed_fourier = np.fft.fft(observed_histogram, axis=1)[:, indices]
    best = PolarBinResult(np.eye(3), np.inf, n_polar, n_azimuth, bandlimit, 0)
    for branch_index, branch in enumerate((np.eye(3), rotation_y(np.pi))):
        reference_histogram = polar_histogram(reference @ branch.T, n_polar, n_azimuth)
        reference_fourier = np.fft.fft(reference_histogram, axis=1)[:, indices]
        # Keep the polar bands separate when forming the azimuthal correlation.
        cross = np.sum(observed_fourier * reference_fourier.conj(), axis=0)
        alpha = matched_azimuth(cross)
        score = np.sum(cross * np.exp(1j * orders * alpha)).real
        # Compare the two signs using this control's own bin objective.
        cost = float(np.sum(abs(reference_fourier)**2)
                     + np.sum(abs(observed_fourier)**2) - 2.0 * score)
        if cost < best.cost:
            relative = rotation_z(alpha) @ branch
            best = PolarBinResult(gauge_obs.T @ relative @ gauge_ref,
                                  max(0.0, cost), n_polar, n_azimuth,
                                  bandlimit, branch_index)
    return best


def control_checks():
    from scipy.spatial.transform import Rotation

    from experiments.joint_sampling import sample_density
    from hsa.geometry import rotation_error, second_moment

    normals = sample_density(4096, 0.05, 7611)
    moment = second_moment(normals)
    truths = Rotation.random(6, random_state=np.random.default_rng(4920)).as_matrix()
    errors, branches = [], []
    for truth in truths:
        observed = normals @ truth.T
        result = polar_bin_align(normals, observed, moment, second_moment(observed), 24)
        errors.append(rotation_error(result.rotation, truth))
        branches.append(result.sign_branch)
        assert np.linalg.norm(result.rotation.T @ result.rotation - np.eye(3)) < 1e-12
        assert np.linalg.det(result.rotation) > 1.0 - 1e-12
    mass_error = abs(float(polar_histogram(normals, 50, 196).sum()) - 1.0)
    assert mass_error < 1e-13
    assert max(errors) < 0.05
    assert set(branches) == {0, 1}
    return {"passed": True, "histogram_mass_error": mass_error,
            "paired_sample_errors_degrees": errors, "chosen_sign_branches": branches,
            "n_polar": 50, "n_azimuth": 196, "cutoff": 24}
