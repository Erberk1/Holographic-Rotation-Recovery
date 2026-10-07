import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/hsa-tsp-matplotlib")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.plotting import style
from experiments.sampling import angular_density, mesh_distribution, read_triangle_mesh, sample_mesh
from experiments.vector_export import save_pgf
from hsa import direct_coefficients, hsa_align, matched_azimuth, normals_to_coefficients
from hsa import refine_rotation, rotate_coefficients, rotation_error, second_moment
from hsa.alignment import _cross_spectrum
from hsa.geometry import axis_frame, moment_frame, rotation_y, rotation_z
from hsa.harmonics import coefficient_cost

BLUE = "#17678d"
RED = "#b64531"
GREY = "#6d7379"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_figure(figure, directory, name):
    directory.mkdir(parents=True, exist_ok=True)
    figure.savefig(directory / f"{name}.pdf")
    figure.savefig(directory / f"{name}.png", dpi=220)
    save_pgf(figure, directory / f"{name}.pgf")
    plt.close(figure)


def exact_density_coefficients(bandlimit=4, transverse_strength=0.0):
    z, polar_weights = np.polynomial.legendre.leggauss(24)
    azimuth = np.arange(64) * 2 * np.pi / 64
    zz, phi = np.meshgrid(z, azimuth, indexing="ij")
    normals = np.column_stack([
        (np.sqrt(1 - zz * zz) * np.cos(phi)).ravel(),
        (np.sqrt(1 - zz * zz) * np.sin(phi)).ravel(),
        zz.ravel(),
    ])
    weights = np.repeat(polar_weights, len(azimuth)) / (2 * len(azimuth))
    weights *= angular_density(normals, transverse_strength)
    return direct_coefficients(normals, bandlimit, weights), second_moment(normals, weights)


def circle_values(band, angles):
    ell = (len(band) - 1) // 2
    return np.exp(1j * angles[:, None] * np.arange(-ell, ell + 1)) @ band


def matched_branches(reference, observation, moment_ref, moment_obs, angles):
    _, frame_ref = moment_frame(moment_ref)
    _, frame_obs = moment_frame(moment_obs)
    gauge_ref = axis_frame(frame_ref[:, -1])
    gauge_obs = axis_frame(frame_obs[:, -1])
    a = rotate_coefficients(reference, gauge_ref)
    b = rotate_coefficients(observation, gauge_obs)
    ell_max = len(a) - 1
    frequencies = np.arange(-ell_max, ell_max + 1)
    branches = []
    for branch in (np.eye(3), rotation_y(np.pi)):
        tilted = rotate_coefficients(a, branch)
        cross = _cross_spectrum(tilted, b)
        alpha = matched_azimuth(cross)
        fitted = rotate_coefficients(tilted, rotation_z(alpha))
        energy_a = sum(np.vdot(x, x).real - abs(x[ell]) ** 2 for ell, x in enumerate(tilted[1:], 1))
        energy_b = sum(np.vdot(x, x).real - abs(x[ell]) ** 2 for ell, x in enumerate(b[1:], 1))
        variable_cross = cross.copy()
        variable_cross[ell_max] = 0
        scale = np.sqrt(energy_a * energy_b)
        scores = (np.exp(1j * angles[:, None] * frequencies) @ variable_cross).real / scale
        peak = float(np.sum(variable_cross * np.exp(1j * frequencies * alpha)).real / scale)
        branches.append({"tilted": tilted, "cross": cross, "alpha": alpha, "scores": scores,
                         "peak": peak, "cost": coefficient_cost(fitted, b), "scale": scale})
    return branches, a, b, gauge_ref, gauge_obs


def sphere_panel(ax, coordinates, values, axis, title, normalization):
    colors = plt.cm.cividis(normalization(values))
    ax.plot_surface(*coordinates, facecolors=colors, linewidth=0, antialiased=False,
                    shade=False, rcount=coordinates[0].shape[0], ccount=coordinates[0].shape[1])
    ax.plot(*np.array([-1.25 * axis, 1.25 * axis]).T, color=RED, linewidth=1.3)
    ax.set(xlim=(-1.25, 1.25), ylim=(-1.25, 1.25), zlim=(-1.25, 1.25))
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=18, azim=-55)
    ax.dist = 6.7
    ax.set_axis_off()
    ax.set_title(title, pad=-6, fontsize=8)


def pipeline(directory, results):
    reference, moment_ref = exact_density_coefficients()
    truth = Rotation.from_euler("ZYZ", [55.0, 65.0, 25.0], degrees=True).as_matrix()
    observation = rotate_coefficients(reference, truth)
    moment_obs = truth @ moment_ref @ truth.T
    estimate = hsa_align(reference, observation, moment_ref, moment_obs)
    angles = np.linspace(0, 2 * np.pi, 721)
    branches, a, b, gauge_ref, gauge_obs = matched_branches(reference, observation, moment_ref, moment_obs, angles)
    winning = int(np.argmin([entry["cost"] for entry in branches]))
    selected = branches[winning]
    h_ref = circle_values(selected["tilted"][4], angles)
    h_obs = circle_values(b[4], angles)
    shifted = circle_values(selected["tilted"][4], angles - selected["alpha"])
    theta, phi = np.meshgrid(np.linspace(0, np.pi, 19), np.linspace(0, 2 * np.pi, 37), indexing="ij")
    coordinates = np.array([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)])
    directions = coordinates.reshape(3, -1).T
    density_ref = angular_density(directions, 0.0).reshape(theta.shape)
    density_obs = angular_density(directions @ truth, 0.0).reshape(theta.shape)
    np.savez_compressed(results / "pipeline_data.npz", angles=angles, sphere_coordinates=coordinates,
                        density_reference=density_ref, density_observation=density_obs,
                        reference_coefficients=np.concatenate(reference), observation_coefficients=np.concatenate(observation),
                        moment_reference=moment_ref, moment_observation=moment_obs,
                        true_rotation=truth, estimated_rotation=estimate.rotation,
                        reference_gauge=gauge_ref, observation_gauge=gauge_obs,
                        h4_reference=h_ref, h4_observation=h_obs, h4_shifted=shifted,
                        cross_spectra=np.array([x["cross"] for x in branches]),
                        matched_scores=np.array([x["scores"] for x in branches]),
                        matched_normalizations=np.array([x["scale"] for x in branches]),
                        branch_angles=np.array([x["alpha"] for x in branches]))
    figure = plt.figure(figsize=(7.15, 2.42))
    grid = figure.add_gridspec(1, 4, width_ratios=[0.78, 0.78, 1.3, 1.3],
                             left=0.005, right=0.985, top=0.85, bottom=0.26, wspace=0.41)
    normalization = Normalize(0.4, 1.6)
    sphere_panel(figure.add_subplot(grid[0], projection="3d"), coordinates, density_ref,
                 np.array([0, 0, 1]), "(a) Reference", normalization)
    sphere_panel(figure.add_subplot(grid[1], projection="3d"), coordinates, density_obs,
                 truth[:, 2], "(b) Rotated field", normalization)
    color_axis = figure.add_axes([0.06, 0.16, 0.22, 0.035])
    scalar = plt.cm.ScalarMappable(norm=normalization, cmap="cividis")
    colorbar = figure.colorbar(scalar, cax=color_axis, orientation="horizontal", ticks=[0.4, 1.0, 1.6])
    colorbar.set_label(r"Directional density $4\pi f$", labelpad=1, fontsize=7)
    colorbar.ax.tick_params(labelsize=7, pad=1)
    axis = figure.add_subplot(grid[2])
    axis.plot(np.degrees(angles), h_ref.real, color=BLUE, label="Reference branch")
    axis.plot(np.degrees(angles), h_obs.real, color=RED, linestyle="--", label="Observation")
    axis.set(xlim=(0, 360), xticks=[0, 180, 360], xlabel=r"Circle angle $\phi$ (deg)", ylabel=r"$\mathrm{Re}\,H_4(\phi)$")
    axis.set_title("(c) Circular shift", fontsize=8, pad=22)
    axis.legend(frameon=False, fontsize=6.6, loc="lower center", bbox_to_anchor=(0.5, 1.00), ncol=2, columnspacing=0.6, borderpad=0.1, handlelength=1.3)
    axis.grid(alpha=0.16)
    axis = figure.add_subplot(grid[3])
    for index, entry in enumerate(branches):
        axis.plot(np.degrees(angles), entry["scores"], color=BLUE if index == winning else GREY,
                  linestyle="-" if index == winning else "--", label=f"Axis branch {index + 1}")
    axis.plot(np.degrees(selected["alpha"]), selected["peak"], "o", color=RED, markersize=3)
    axis.set(xlim=(0, 360), xticks=[0, 180, 360], ylim=(-1.13, 1.15),
             xlabel=r"Trial shift $\alpha$ (deg)", ylabel="Matched correlation")
    axis.set_title("(d) Matched shift", fontsize=8, pad=22)
    axis.legend(frameon=False, fontsize=6.6, loc="lower center", bbox_to_anchor=(0.5, 1.00), ncol=2, columnspacing=0.6, borderpad=0.1, handlelength=1.3)
    axis.grid(alpha=0.16)
    save_figure(figure, directory, "pipeline")
    return {"case": "Exact controlled density, b = 0, L = 4", "quadrature": [24, 64],
            "rotation_euler_ZYZ_degrees": [55.0, 65.0, 25.0],
            "chosen_before_computation": True, "winning_branch": winning + 1,
            "residual_shift_degrees": float(np.degrees(selected["alpha"])),
            "branch_peak_correlations": [x["peak"] for x in branches],
            "rotation_error_degrees": rotation_error(estimate.rotation, truth),
            "maximum_boundary_shift_error": float(np.max(np.abs(h_obs - shifted))),
            "density_color_scale": [0.4, 1.6], "density_plotted_range": [float(density_ref.min()), float(density_ref.max())],
            "normalization": "Each matched curve excludes m=0 and is divided by the geometric mean of the reference and observation nonzero-m energies.",
            "axis_line": "Unoriented principal axis; both signs are considered.",
            "scope": "Exact analytic illustration, separate from sampled benchmark outcomes."}


def first_bunny_trial(csv_path):
    with csv_path.open() as handle:
        rows = [row for row in csv.DictReader(handle) if row["dataset"] == "bunny" and row["method"] == "hsa"]
    selected = min(rows, key=lambda row: (int(row["reference_group"]), int(row["pose_index"])))
    same_case = [row for row in rows if row["reference_group"] == selected["reference_group"] and row["pose_index"] == selected["pose_index"]]
    return {row["stage"]: row for row in same_case}


def row_rotation(row, prefix):
    return np.array([[float(row[f"{prefix}_r{i}{j}"]) for j in range(3)] for i in range(3)])


def surface_samples(vertices, triangles, count, seed):
    cross = np.cross(vertices[triangles[:, 1]] - vertices[triangles[:, 0]], vertices[triangles[:, 2]] - vertices[triangles[:, 0]])
    doubled_area = np.linalg.norm(cross, axis=1)
    kept = np.flatnonzero(doubled_area > 0)
    rng = np.random.default_rng(seed)
    choices = rng.choice(len(kept), count, p=doubled_area[kept] / doubled_area[kept].sum())
    faces = kept[choices]
    u, v = rng.random((2, count))
    root = np.sqrt(u)
    weights = np.column_stack([1 - root, root * (1 - v), root * v])
    points = np.einsum("ni,nij->nj", weights, vertices[triangles[faces]])
    normals = cross[faces] / doubled_area[faces, None]
    return points, normals, faces, weights


def bunny_panel(axis, reference, observation, title, limit):
    if reference is not None:
        axis.scatter(*reference.T, s=1.7, c=BLUE, alpha=0.70, linewidths=0, depthshade=False)
    if observation is not None:
        axis.scatter(*observation.T, s=1.7, c=RED, alpha=0.70, linewidths=0, depthshade=False)
    axis.set(xlim=(-limit, limit), ylim=(-limit, limit), zlim=(-limit, limit))
    axis.set_box_aspect((1, 1, 1))
    axis.view_init(elev=12, azim=-68, vertical_axis="y")
    axis.dist = 6.9
    axis.set_axis_off()
    axis.set_title(title, fontsize=9, pad=-12)


def bunny(directory, results, results_root, data_directory):
    csv_path = results_root / "main" / "trials.csv"
    rows = first_bunny_trial(csv_path)
    selected = rows["refined"]
    count, bandlimit = int(selected["sample_count"]), int(selected["bandlimit"])
    ref_seed, obs_seed = int(selected["reference_seed"]), int(selected["observation_seed"])
    truth, archived = row_rotation(selected, "true"), row_rotation(selected, "estimate")
    mesh_path = data_directory / "bunny.ply"
    vertices, triangles = read_triangle_mesh(mesh_path)
    center = (vertices.min(axis=0) + vertices.max(axis=0)) / 2
    vertices = vertices - center
    ref_points, ref_normals, ref_faces, ref_weights = surface_samples(vertices, triangles, count, ref_seed)
    obs_points, obs_normals, obs_faces, obs_weights = surface_samples(vertices, triangles, count, obs_seed)
    distribution = mesh_distribution(mesh_path)
    normals_match = np.allclose(ref_normals, sample_mesh(count, distribution, ref_seed), atol=1e-12) and np.allclose(obs_normals, sample_mesh(count, distribution, obs_seed), atol=1e-12)
    # The estimator uses normals; positions are displayed only after estimation.
    observed_normals = sample_mesh(count, distribution, obs_seed) @ truth.T
    reference_normals = sample_mesh(count, distribution, ref_seed)
    ref_coeff = normals_to_coefficients(reference_normals, bandlimit)
    obs_coeff = normals_to_coefficients(observed_normals, bandlimit)
    raw = hsa_align(ref_coeff, obs_coeff, second_moment(reference_normals), second_moment(observed_normals))
    refined = refine_rotation(ref_coeff, obs_coeff, raw.rotation)
    matrix_error = float(np.max(np.abs(refined.rotation - archived)))
    if not normals_match or matrix_error > 1e-9:
        raise ValueError("The plotted sample does not reproduce its archived estimate.")
    display = np.linspace(0, count - 1, 1000, dtype=int)
    observed_points = obs_points @ truth.T
    aligned_points = observed_points @ refined.rotation
    before = rotation_error(np.eye(3), truth)
    after = rotation_error(refined.rotation, truth)
    np.savez_compressed(results / "alignment_demo_data.npz", mesh_center=center,
                        reference_points=ref_points, observation_points_unrotated=obs_points,
                        observation_points=observed_points, aligned_points=aligned_points,
                        reference_normals=reference_normals, observation_normals=observed_normals,
                        reference_faces=ref_faces, observation_faces=obs_faces,
                        reference_barycentric_weights=ref_weights, observation_barycentric_weights=obs_weights,
                        display_indices=display, true_rotation=truth, raw_rotation=raw.rotation,
                        estimated_rotation=refined.rotation, archived_rotation=archived)
    figure = plt.figure(figsize=(7.15, 2.7))
    grid = figure.add_gridspec(1, 3, left=0.01, right=0.99, top=0.96, bottom=0.16, wspace=0.025)
    limit = np.linalg.norm(vertices, axis=1).max() * 1.03
    bunny_panel(figure.add_subplot(grid[0], projection="3d"), ref_points[display], None,
                "(a) Reference sample", limit)
    bunny_panel(figure.add_subplot(grid[1], projection="3d"), ref_points[display], observed_points[display],
                "(b) Independent rotated sample", limit)
    bunny_panel(figure.add_subplot(grid[2], projection="3d"), ref_points[display], aligned_points[display],
                "(c) After HSA and refinement", limit)
    figure.text(0.175, 0.12, r"$N=8000$ normals per observation", ha="center", fontsize=8)
    figure.text(0.505, 0.12, f"Initial rotation: {before:.1f}" + r"$^{\circ}$", ha="center", fontsize=8)
    figure.text(0.835, 0.12, f"Orientation error: {after:.2f}" + r"$^{\circ}$", ha="center", fontsize=8)
    figure.text(0.5, 0.015, "Reference (blue) and observation (red); 1,000 displayed points per sample", ha="center", fontsize=8)
    save_figure(figure, directory, "alignment_demo")
    return {"selection_rule": "First archived bunny case, ordered by reference group and pose index; selected before inspecting its error.",
            "reference_group": int(selected["reference_group"]), "pose_index": int(selected["pose_index"]),
            "reference_seed": ref_seed, "observation_seed": obs_seed, "pose_seed": int(selected["pose_seed"]),
            "sample_count": count, "bandlimit": bandlimit, "initial_rotation_degrees": before,
            "raw_error_degrees": rotation_error(raw.rotation, truth), "refined_error_degrees": after,
            "archived_refined_error_degrees": float(selected["error_degrees"]),
            "archive_matrix_maximum_absolute_error": matrix_error, "sampled_normals_match_archive": bool(normals_match),
            "display_sampling": "1000 uniformly spaced indices from each independently sampled set of 8000; same rule for all panels.",
            "spatial_sample_generation": "The archived seeds select faces in proportion to area. Independent uniform barycentric coordinates are then drawn on each selected face. The face choices reproduce the solver normals exactly.",
            "centering": "Common mesh bounding-box center is removed for display, before either rotation; no translation is estimated.",
            "scope": "Single preselected illustration; aggregate reliability is reported in the benchmark.",
            "mesh_sha256": digest(mesh_path), "trial_csv_sha256": digest(csv_path),
            "source": json.loads((data_directory / "bunny_source.json").read_text())}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--figures", type=Path, default=ROOT / "figures")
    parser.add_argument("--results-root", type=Path, default=ROOT / "results")
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    args = parser.parse_args()
    results = args.results_root / "demonstration"
    results.mkdir(parents=True, exist_ok=True)
    style()
    report = {"pipeline": pipeline(args.figures, results),
              "alignment_demo": bunny(args.figures, results, args.results_root, args.data)}
    report["source_hashes"] = {str(path.relative_to(ROOT)): digest(path) for path in [Path(__file__), ROOT / "experiments/sampling.py", ROOT / "experiments/vector_export.py", *sorted((ROOT / "hsa").glob("*.py"))]}
    report["vector_outputs"] = {name: {"pgf_bytes": (args.figures / f"{name}.pgf").stat().st_size,
                                      "no_external_images": "\\pgfimage" not in (args.figures / f"{name}.pgf").read_text()}
                                for name in ["pipeline", "alignment_demo"]}
    (results / "checks.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: value for key, value in report.items() if key not in ["source_hashes"]}, indent=2))


if __name__ == "__main__":
    main()
