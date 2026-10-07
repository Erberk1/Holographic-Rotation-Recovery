from dataclasses import dataclass
from functools import lru_cache
import hashlib
import importlib.util
from pathlib import Path
import sys

import numpy as np

from hsa.alignment import AlignmentResult
from hsa.geometry import rotation_y, rotation_z
from hsa.harmonics import spectral_cost


PACKAGE = Path(__file__).resolve().parents[1]
VENDOR = PACKAGE / "vendor"
SPMC_SHA256 = "6d851abc8c0adce3df2135eca8a4d219a87359fdfe967b669fd03847ca85c1b4"
SPMC_COMMIT = "4044de8e34ad0c9c2b69abd67ef63d44cd7c5352"


@dataclass
class SoftPlan:
    transform: object
    degree: int
    indices: np.ndarray
    reference_indices: np.ndarray
    observation_indices: np.ndarray
    factors: np.ndarray


def prepare_soft(bandlimit, oversample=1, minimum_bandwidth=0):
    from pysofft.soft import Soft

    bandwidth = max(int(np.ceil(oversample * (bandlimit + 1))), minimum_bandwidth)
    if bandwidth <= bandlimit:
        raise ValueError("The transform bandwidth must exceed the retained degree.")
    transform = Soft(bandwidth)
    degrees, orders_m, orders_n = transform.coeff_grid.astype(int).T
    valid = (degrees >= 1) & (degrees <= bandlimit)
    degrees = degrees[valid]
    orders_m = orders_m[valid]
    orders_n = orders_n[valid]
    # The flattened harmonic index is ell**2 + ell + m.
    return SoftPlan(
        transform,
        bandlimit,
        np.flatnonzero(valid),
        degrees * degrees + degrees + orders_n,
        degrees * degrees + degrees + orders_m,
        2 * np.pi * np.sqrt(2 / (2 * degrees + 1)),
    )


def soft_correlation(reference, observation, plan):
    if len(reference) != plan.degree + 1 or len(observation) != plan.degree + 1:
        raise ValueError("The coefficients do not match this transform plan.")
    a = np.concatenate(reference)
    b = np.concatenate(observation)
    coefficients = plan.transform.get_empty_coeff()
    # Convert the harmonic products to PySOFFT's normalization.
    coefficients[plan.indices] = (
        plan.factors * b[plan.observation_indices].conj() * a[plan.reference_indices]
    )
    return plan.transform.inverse_cmplx(coefficients).real


def soft_align(reference, observation, plan):
    scores = soft_correlation(reference, observation, plan)
    beta_index, alpha_index, gamma_index = np.unravel_index(np.argmax(scores), scores.shape)
    bandwidth = plan.transform.bw
    alpha = np.pi * alpha_index / bandwidth
    beta = np.pi * (2 * beta_index + 1) / (4 * bandwidth)
    gamma = np.pi * gamma_index / bandwidth
    # The SOFT output axes are beta, alpha, gamma.
    rotation = rotation_z(alpha) @ rotation_y(beta) @ rotation_z(gamma)
    return AlignmentResult(rotation, spectral_cost(reference, observation, rotation))


@lru_cache(maxsize=1)
def native_module():
    source = VENDOR / "vector_alignment_utils.py"
    if not source.exists():
        raise FileNotFoundError("Download the pinned SPMC source described in comparator_sources.json.")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if digest != SPMC_SHA256:
        raise ValueError("The published SPMC source differs from the pinned source hash.")
    spec = importlib.util.spec_from_file_location("hsa_joint_native_spmc", source)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def native_align(normals_ref, normals_obs, method="SPMC+FRS"):
    module = native_module()
    reference = np.asarray(normals_ref, dtype=float)
    observation = np.asarray(normals_obs, dtype=float)
    if method == "SPMC":
        rotation, _ = module.SPMC(reference, observation, lat_bin=180, long_bin=360, use_fft=True)
    elif method == "FRS":
        rotation, _ = module.FRS(
            reference, observation, k=360, max_iterations=50, convergence_angle=0, use_fft=True
        )
    elif method == "SPMC+FRS":
        rotation, _ = module.SPMC_FRS_fft(reference, observation)
    else:
        raise ValueError("Choose SPMC, FRS, or SPMC+FRS.")
    # With these arguments, the matrix maps reference directions to observations.
    return AlignmentResult(rotation, np.nan)
