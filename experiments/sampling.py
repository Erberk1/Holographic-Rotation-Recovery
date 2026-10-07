import numpy as np
from pathlib import Path


def angular_density(normals, transverse_strength):
    x, y, z = np.asarray(normals).T
    w = x + 1j * y
    return (
        1.0
        + 0.6 * (3.0 * z * z - 1.0) / 2.0
        + transverse_strength * (x * x - y * y)
        + 0.2 * np.real(w**3)
        + 0.1 * np.real(np.exp(1j * np.pi / 7.0) * w**4)
    )


def sample_density(count, transverse_strength, seed):
    rng = np.random.default_rng(seed)
    upper_bound = 1.0 + 0.6 + transverse_strength + 0.2 + 0.1
    samples = []
    remaining = count
    while remaining:
        candidates = rng.normal(size=(max(64, int(remaining * upper_bound * 1.1)), 3))
        candidates /= np.linalg.norm(candidates, axis=1, keepdims=True)
        accepted = candidates[
            rng.random(len(candidates)) * upper_bound
            < angular_density(candidates, transverse_strength)
        ][:remaining]
        samples.append(accepted)
        remaining -= len(accepted)
    return np.concatenate(samples)


def read_triangle_mesh(path):
    if Path(path).suffix == ".npz":
        mesh = np.load(path)
        return mesh["vertices"], mesh["triangles"]
    with Path(path).open() as handle:
        if handle.readline().strip() != "ply" or handle.readline().strip() != "format ascii 1.0":
            raise ValueError("This reader expects an ASCII PLY triangle mesh.")
        vertex_count = face_count = 0
        for line in handle:
            words = line.split()
            if words[:2] == ["element", "vertex"]:
                vertex_count = int(words[2])
            elif words[:2] == ["element", "face"]:
                face_count = int(words[2])
            elif words == ["end_header"]:
                break
        vertices = np.array([[float(value) for value in handle.readline().split()[:3]] for _ in range(vertex_count)])
        faces = [[int(value) for value in handle.readline().split()] for _ in range(face_count)]
        if any(face[0] != 3 or len(face) != 4 for face in faces):
            raise ValueError("The mesh must contain only triangles.")
        return vertices, np.array([face[1:] for face in faces], dtype=int)


def mesh_distribution(mesh_path):
    vertices, triangles = read_triangle_mesh(mesh_path)
    cross = np.cross(
        vertices[triangles[:, 1]] - vertices[triangles[:, 0]],
        vertices[triangles[:, 2]] - vertices[triangles[:, 0]],
    )
    doubled_area = np.linalg.norm(cross, axis=1)
    keep = doubled_area > 0.0
    normals = cross[keep] / doubled_area[keep, None]
    probability = doubled_area[keep] / np.sum(doubled_area[keep])
    return normals, probability


def sample_mesh(count, distribution, seed):
    normals, probability = distribution
    rng = np.random.default_rng(seed)
    return normals[rng.choice(len(normals), count, p=probability)].copy()


def rotation_error_degrees(estimate, truth):
    delta = estimate @ truth.T
    cosine = np.clip((np.trace(delta) - 1.0) / 2.0, -1.0, 1.0)
    return float(np.degrees(np.arccos(cosine)))
