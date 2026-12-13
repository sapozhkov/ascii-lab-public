"""Fit the CC0 MakeHuman head and the scene's glasses to the tailored figures."""

from functools import lru_cache
from pathlib import Path

import numpy as np


@lru_cache(maxsize=1)
def source_head():
    vertices, faces = [], []
    source = Path(__file__).with_name("makehuman-head.obj")
    for line in source.read_text().splitlines():
        if line.startswith("v "):
            vertices.append(tuple(map(float, line.split()[1:])))
        elif line.startswith("f "):
            faces.append(tuple(int(index) - 1 for index in line.split()[1:]))
    return np.asarray(vertices), np.asarray(faces, dtype=np.int32)


def unit(vectors):
    lengths = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.maximum(lengths, 1e-12)


def vertex_normals(points, faces):
    a, b, c = np.moveaxis(points[faces], 1, 0)
    face_normals = np.cross(b - a, c - a)
    normals = np.zeros_like(points)
    for vertex_indices in faces.T:
        np.add.at(normals, vertex_indices, face_normals)
    return unit(normals)


def lens(side, width):
    outline = [
        (-0.041, 0.007),
        (-0.034, 0.016),
        (0.024, 0.017),
        (0.042, 0.011),
        (0.041, -0.006),
        (0.031, -0.012),
        (-0.028, -0.012),
        (-0.040, -0.004),
    ]
    front = np.array(
        [
            (side * (0.045 + x) * width, 1.716 + y, -0.117 + 3 * (0.045 + x) ** 2)
            for x, y in outline
        ]
    )
    if side < 0:
        front = front[::-1]
    points = np.vstack((front, front + (0, 0, 0.008)))
    count = len(front)
    faces = [(0, i, i + 1) for i in range(1, count - 1)]
    faces += [(count, i + count + 1, i + count) for i in range(1, count - 1)]
    for i in range(count):
        right = (i + 1) % count
        faces.extend(((i, right + count, right), (i, i + count, right + count)))
    return points, np.asarray(faces, dtype=np.int32)


def fitted_head(number, suit, skin, glasses):
    source, faces = source_head()
    # The source looks toward +Z. The corridor figures look toward -Z locally.
    faces = faces[:, ::-1]
    x, y, z = source.T
    width = (1.0, 0.946, 1.031)[number - 1]
    jaw = np.maximum(0, 1 - abs(y - 6.60) / 0.54)
    points = np.column_stack(
        (
            x * (0.104 * width + 0.012 * jaw),
            1.854 + (y - 8.4913) * 0.116,
            (0.56 - z) * 0.114 - 0.006,
        )
    )
    hairline = 7.04 + 0.76 * np.clip((z - 0.17) / 1.20, 0, 1)
    hairline += 0.07 * x + (0, -0.055, 0.09)[number - 1]
    hair = np.clip((y - hairline) / 0.4, 0, 1)
    points += 0.008 * hair[:, None] * unit(np.column_stack((x, y - 7.3, 0.56 - z)))
    scalp = (y - hairline)[faces].mean(axis=1) > 0
    positions, triangles = [points], [faces]
    normals = [vertex_normals(points, faces)]
    materials = [np.where(scalp, suit, skin)]
    vertex_count = len(points)
    for side in (-1, 1):
        frame, frame_faces = lens(side, width)
        positions.append(frame)
        triangles.append(frame_faces + vertex_count)
        normals.append(vertex_normals(frame, frame_faces))
        materials.append(np.full(len(frame_faces), glasses))
        vertex_count += len(frame)
    return tuple(
        np.concatenate(group) for group in (positions, normals, triangles, materials)
    )
