import numpy as np


ORDERS = (3, 4, 11, 23, 47)
AMPLITUDES = (0.16, 0.10, 0.08, 0.08, 0.08)
PHASES = (0.0, np.pi / 7.0, np.pi / 5.0, np.pi / 11.0, np.pi / 13.0)


def density_bounds(transverse_strength, leading_strength=0.6):
    a = float(leading_strength)
    b = float(transverse_strength)
    if not np.isfinite(a + b) or a < 0 or b < 0:
        raise ValueError("The two moment strengths must be finite and nonnegative.")
    # Each angular term is bounded by its amplitude on the unit sphere.
    lower = 1.0 - a / 2.0 - b - sum(AMPLITUDES)
    upper = 1.0 + a + b + sum(AMPLITUDES)
    if lower <= 0:
        raise ValueError("The prescribed uniform density lower bound must be positive.")
    return lower, upper


def angular_density(normals, transverse_strength, leading_strength=0.6):
    density_bounds(transverse_strength, leading_strength)
    # Return 4*pi*f; each complex power has the stated harmonic degree.
    x, y, z = np.asarray(normals, dtype=float).T
    w = x + 1j * y
    density = 1.0 + leading_strength * (3.0 * z * z - 1.0) / 2.0
    density = density + transverse_strength * (x * x - y * y)
    for order, amplitude, phase in zip(ORDERS, AMPLITUDES, PHASES):
        density = density + amplitude * np.real(np.exp(1j * phase) * w**order)
    return density


def population_moment(transverse_strength, leading_strength=0.6):
    density_bounds(transverse_strength, leading_strength)
    # Degrees three and above do not contribute to the second moment.
    a, b = float(leading_strength), float(transverse_strength)
    return np.diag([1.0 / 3.0 - a / 15.0 + 2.0 * b / 15.0,
                    1.0 / 3.0 - a / 15.0 - 2.0 * b / 15.0,
                    1.0 / 3.0 + 2.0 * a / 15.0])


def population_gaps(transverse_strength, leading_strength=0.6):
    values = np.linalg.eigvalsh(population_moment(transverse_strength, leading_strength))
    return {"leading_gap": float(values[2] - values[1]),
            "transverse_gap": float(values[1] - values[0])}


def sample_density(count, transverse_strength, seed, leading_strength=0.6):
    if not isinstance(count, (int, np.integer)) or count <= 0:
        raise ValueError("The sample count must be a positive integer.")
    _, upper = density_bounds(transverse_strength, leading_strength)
    rng = np.random.default_rng(seed)
    samples = []
    remaining = int(count)
    while remaining:
        candidates = rng.normal(size=(max(64, int(remaining * upper * 1.1)), 3))
        candidates /= np.linalg.norm(candidates, axis=1, keepdims=True)
        accepted = candidates[
            rng.random(len(candidates)) * upper
            < angular_density(candidates, transverse_strength, leading_strength)
        ][:remaining]
        samples.append(accepted)
        remaining -= len(accepted)
    return np.concatenate(samples)


def perturb_normals(normals, noise_degrees, seed):
    normals = np.asarray(normals, dtype=float)
    if normals.ndim != 2 or normals.shape[1] != 3 or len(normals) == 0:
        raise ValueError("Normals must be a nonempty N by 3 array.")
    lengths = np.linalg.norm(normals, axis=1)
    if not np.all(np.isfinite(normals)) or np.any(lengths <= 0):
        raise ValueError("Normals must be finite and nonzero.")
    noise_degrees = float(noise_degrees)
    if not np.isfinite(noise_degrees) or noise_degrees < 0:
        raise ValueError("The angular noise must be finite and nonnegative.")
    directions = normals / lengths[:, None]
    if noise_degrees == 0:
        return directions.copy()
    rng = np.random.default_rng(seed)
    perturbation = rng.normal(size=normals.shape)
    # Remove the radial component before moving along the sphere.
    perturbation -= np.sum(perturbation * directions, axis=1)[:, None] * directions
    # The expected squared tangent angle equals the stated noise squared.
    perturbation *= np.radians(noise_degrees) / np.sqrt(2.0)
    angle = np.linalg.norm(perturbation, axis=1)
    result = (np.cos(angle)[:, None] * directions
              + np.sinc(angle / np.pi)[:, None] * perturbation)
    return result / np.linalg.norm(result, axis=1, keepdims=True)


def sample_noisy_density(count, transverse_strength, noise_degrees, sample_seed,
                         noise_seed, leading_strength=0.6):
    directions = sample_density(count, transverse_strength, sample_seed, leading_strength)
    return perturb_normals(directions, noise_degrees, noise_seed)


def quadrature_checks():
    from scipy.special import sph_harm_y

    z, weights = np.polynomial.legendre.leggauss(64)
    phi = np.arange(128) * 2.0 * np.pi / 128
    z_grid, phi_grid = np.meshgrid(z, phi, indexing="ij")
    radius = np.sqrt(1.0 - z_grid * z_grid)
    normals = np.column_stack((radius.ravel() * np.cos(phi_grid).ravel(),
                               radius.ravel() * np.sin(phi_grid).ravel(),
                               z_grid.ravel()))
    area = np.repeat(weights, len(phi)) * 2.0 * np.pi / len(phi)
    results = []
    for a, b in ((0.6, 0.0), (0.6, 0.05), (0.6, 0.15), (0.06, 0.0), (0.0, 0.0)):
        scaled_density = angular_density(normals, b, a)
        mass = area * scaled_density / (4.0 * np.pi)
        moment = normals.T @ (mass[:, None] * normals)
        normalization_error = abs(float(mass.sum()) - 1.0)
        moment_error = float(np.max(abs(moment - population_moment(b, a))))
        lower, upper = density_bounds(b, a)
        assert normalization_error < 2e-13
        assert moment_error < 2e-13
        assert scaled_density.min() >= lower - 2e-14
        assert scaled_density.max() <= upper + 2e-14
        high_coefficients = {}
        for order in ORDERS:
            values = sph_harm_y(order, order, np.arccos(normals[:, 2]),
                                np.arctan2(normals[:, 1], normals[:, 0]))
            coefficient = np.vdot(values, mass)
            assert abs(coefficient) > 1e-3
            high_coefficients[str(order)] = float(abs(coefficient))
        results.append({"leading_strength": a, "transverse_strength": b,
                        "mass_error": normalization_error, "moment_error": moment_error,
                        "analytic_scaled_density_lower_bound": lower,
                        "sampled_scaled_density_minimum": float(scaled_density.min()),
                        "sectoral_coefficient_magnitudes": high_coefficients,
                        **population_gaps(b, a)})
    return {"passed": True, "family_maximum_degree": max(ORDERS), "cases": results}
