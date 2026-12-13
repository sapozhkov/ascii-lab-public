"""Geometry and visibility for the hotel corridor."""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from scenes.matrix.agent_mesh import rasterize, tailored_mesh

FLOOR, CEILING, WALL, PANEL, TRIM, LAMP, SUIT, SKIN, SHIRT, GLASSES = range(10)


@dataclass(frozen=True)
class Solid:
    name: str
    center: tuple
    radii: tuple
    material: int
    figure: int = 0
    sphere: bool = False
    pitch: float = 0
    yaw: float = 0

    @property
    def axes(self):
        a, b = self.pitch, self.yaw
        c, s = np.cos(a), np.sin(a)
        u, v = np.cos(b), np.sin(b)
        return np.array(((u * c, -u * s, v), (s, c, 0), (-v * c, v * s, u)))


def corridor():
    solids = [
        Solid("floor", (0, -0.105, 4.9), (1.77, 0.105, 7.1), FLOOR),
        Solid("ceiling", (0, 2.99, 4.9), (1.77, 0.1, 7.1), CEILING),
        Solid("left-wall", (-1.79, 1.45, 4.9), (0.1, 1.45, 7.1), WALL),
        Solid("right-wall", (1.79, 1.45, 4.9), (0.1, 1.45, 7.1), WALL),
        Solid("end-wall", (0, 1.45, 11.9), (1.77, 1.45, 0.12), WALL),
        Solid("back-wall", (0, 1.45, -2.1), (1.77, 1.45, 0.12), WALL),
        Solid("elevator", (0, 1.10, 11.74), (0.70, 1.1, 0.052), PANEL),
        Solid("elevator-left", (-0.71, 1.13, 11.67), (0.045, 1.13, 0.115), TRIM),
        Solid("elevator-right", (0.71, 1.13, 11.67), (0.045, 1.13, 0.115), TRIM),
        Solid("elevator-header", (0, 2.22, 11.67), (0.755, 0.05, 0.115), TRIM),
        Solid("elevator-seam", (0, 1.09, 11.679), (0.013, 1.09, 0.015), TRIM),
        Solid("far-portal-left", (-1.337, 1.22, 6.45), (0.087, 1.22, 0.18), TRIM),
        Solid("far-portal-right", (1.337, 1.22, 6.45), (0.087, 1.22, 0.18), TRIM),
        Solid("far-portal-header", (0, 2.42, 6.45), (1.41, 0.082, 0.18), TRIM),
        Solid("far-threshold", (0, 0.016, 6.30), (1.43, 0.016, 0.15), TRIM),
    ]
    for side in (-1, 1):
        for y, width, height in (
            (0.09, 0.046, 0.09),
            (0.83, 0.021, 0.024),
            (2.73, 0.055, 0.052),
        ):
            solids.append(
                Solid(
                    f"moulding-{side}-{y}",
                    (side * 1.65, y, 4.84),
                    (width, height, 6.58),
                    TRIM,
                )
            )
        for bay, z in enumerate((1.5, 4.45, 7.4, 10.35)):
            name = f"door-{side}-{bay}"
            solids.append(
                Solid(name, (side * 1.645, 1.06, z), (0.056, 1.06, 0.5), PANEL)
            )
            for edge in (-1, 1):
                solids.append(
                    Solid(
                        f"{name}-jamb-{edge}",
                        (side * 1.59, 1.1, z + edge * 0.55),
                        (0.096, 1.1, 0.038),
                        TRIM,
                    )
                )
            solids.append(
                Solid(
                    f"{name}-header",
                    (side * 1.592, 2.20, z),
                    (0.095, 0.045, 0.58),
                    TRIM,
                )
            )
            solids.append(
                Solid(
                    f"{name}-knob",
                    (side * 1.568, 0.98, z - 0.35),
                    (0.05, 0.035, 0.034),
                    TRIM,
                )
            )
            solids.append(
                Solid(
                    f"sconce-{side}-{bay}",
                    (side * 1.54, 2.10, z - 1.07),
                    (0.074, 0.142, 0.064),
                    LAMP,
                    sphere=True,
                )
            )
    for z in (1.0, 4.0, 7.0, 10.0):
        solids.append(Solid(f"overhead-{z}", (0, 2.864, z), (0.104, 0.032, 0.21), LAMP))
    return solids


POSES = (
    (1, 0.02, 5.32, 1.015, -0.53),
    (2, -0.84, 5.48, 0.956, -0.98),
    (3, 0.84, 5.51, 1.001, -0.87),
)
FIGURE_MATERIALS = (SUIT, SKIN, SHIRT, GLASSES)
CORRIDOR = tuple(corridor())
SOLIDS = CORRIDOR + tuple(
    Solid(f"agent-{number}-material-{material}", (), (), material, number)
    for number, *_ in POSES
    for material in FIGURE_MATERIALS
)
CABLE_SURFACE = len(SOLIDS)
SOLIDS += (Solid("cable", (), (), TRIM),)
FIGURE_IDS = np.full((len(POSES) + 1, GLASSES + 1), -1, dtype=np.int16)
for index, solid in enumerate(SOLIDS[len(CORRIDOR) :], start=len(CORRIDOR)):
    FIGURE_IDS[solid.figure, solid.material] = index


@lru_cache(maxsize=1)
def figure_meshes():
    return tuple(tailored_mesh(*pose, FIGURE_MATERIALS) for pose in POSES)


def camera(t):
    # Critically damped return to eye height after the upward impulse.
    settling = (1 + 5.2 * t) * np.exp(-5.2 * t) if t < 1.85 else 0
    eye = np.array((-0.022, 1.59 - 0.115 * settling, 0.12 - 0.14 * settling))
    target = np.array((0, 0.97 - 0.28 * settling, 6.3))
    return eye, target, 0.47


def camera_basis(eye, target):
    forward = target - eye
    forward /= np.linalg.norm(forward)
    right = np.cross((0.0, 1.0, 0.0), forward)
    right /= np.linalg.norm(right)
    return np.column_stack((right, np.cross(forward, right), forward))


def prepare_solids():
    for solid in CORRIDOR:
        center, radii, axes = np.array(solid.center), np.array(solid.radii), solid.axes
        corners = np.array(
            [(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
        )
        world_corners = corners * radii @ axes.T + center
        yield solid, center, radii, axes, world_corners


PREPARED_SOLIDS = tuple(prepare_solids())


@lru_cache(maxsize=3)
def room_visibility(eye, target, fov_scale, width, height):
    eye, target = np.array(eye), np.array(target)
    basis = camera_basis(eye, target)
    focal = width / (2 * fov_scale)
    sx = (np.arange(width, dtype=np.float32) + 0.5 - width / 2) / focal
    sy = (height / 2 - np.arange(height, dtype=np.float32) - 0.5) / focal
    rays = (
        basis[:, 2] + sx[None, :, None] * basis[:, 0] + sy[:, None, None] * basis[:, 1]
    ).astype(np.float32)
    depth = np.full((height, width), np.inf, dtype=np.float32)
    normal = np.zeros((height, width, 3), dtype=np.float32)
    surface = np.full((height, width), -1, dtype=np.int16)

    for index, (solid, center, radii, axes, corners) in enumerate(PREPARED_SOLIDS):
        camera_corners = (corners - eye) @ basis
        if camera_corners[:, 2].max() <= 0:
            continue
        if camera_corners[:, 2].min() > 0.01:
            projected = camera_corners[:, :2] / camera_corners[:, 2, None] * focal
            left = max(0, int(np.floor(width / 2 + projected[:, 0].min())))
            right = min(width, int(np.ceil(width / 2 + projected[:, 0].max())))
            top = max(0, int(np.floor(height / 2 - projected[:, 1].max())))
            bottom = min(height, int(np.ceil(height / 2 - projected[:, 1].min())))
            if left >= right or top >= bottom:
                continue
            region = np.s_[top:bottom, left:right]
        else:
            region = np.s_[:, :]

        origin = ((eye - center) @ axes / radii).astype(np.float32)
        direction = rays[region] @ (axes / radii).astype(np.float32)
        if solid.sphere:
            a = np.einsum("...i,...i->...", direction, direction)
            b = direction @ origin
            c = origin @ origin - 1
            discriminant = b * b - a * c
            distance = (-b - np.sqrt(np.maximum(0, discriminant))) / a
            hits = discriminant >= 0
        else:
            direction = np.where(abs(direction) < 1e-7, 1e-7, direction)
            first, last = (-1 - origin) / direction, (1 - origin) / direction
            entry = np.minimum(first, last).max(axis=2)
            exit_ = np.maximum(first, last).min(axis=2)
            distance = np.where(entry > 0.01, entry, exit_)
            hits = entry <= exit_
        nearest = depth[region]
        hit = hits & (distance > 0.01) & (distance < nearest)
        if not hit.any():
            continue
        local = origin + distance[hit, None] * direction[hit]
        if solid.sphere:
            outward = local / radii
        else:
            axis = np.argmax(abs(local), axis=1)
            outward = np.zeros_like(local)
            rows = np.arange(len(axis))
            outward[rows, axis] = np.sign(local[rows, axis])
        outward /= np.linalg.norm(outward, axis=1, keepdims=True)
        normal[region][hit] = np.einsum("ij,kj->ik", outward, axes)
        surface[region][hit] = index
        nearest[hit] = distance[hit]

    return basis, focal, rays, depth, normal, surface


def visibility(
    eye, target, fov_scale, width, height, meshes=None, rest_attributes=None
):
    """Nearest surface, its outward normal, and material for every camera ray."""
    basis, focal, rays, room_depth, room_normal, room_surface = room_visibility(
        tuple(eye), tuple(target), fov_scale, width, height
    )
    depth, normal, surface = room_depth.copy(), room_normal.copy(), room_surface.copy()
    for mesh in figure_meshes() if meshes is None else meshes:
        rasterize(
            mesh,
            eye,
            basis,
            focal,
            depth,
            normal,
            surface,
            FIGURE_IDS[mesh.number],
            rest_attributes.get(mesh.number) if rest_attributes else None,
        )

    if np.any(surface < 0):
        raise RuntimeError("Camera rays escaped the closed corridor")
    return depth, normal, surface, (eye + rays * depth[:, :, None]).astype(np.float32)


BOX_VERTS = np.array(
    [
        (-1, -1, -1),
        (1, -1, -1),
        (1, 1, -1),
        (-1, 1, -1),
        (-1, -1, 1),
        (1, -1, 1),
        (1, 1, 1),
        (-1, 1, 1),
    ]
)
BOX_FACES = [
    (0, 3, 2, 1),
    (4, 5, 6, 7),
    (0, 4, 7, 3),
    (1, 2, 6, 5),
    (0, 1, 5, 4),
    (3, 7, 6, 2),
]


@lru_cache(maxsize=1)
def sphere_mesh():
    segments, bands = 24, 12
    points = [(0.0, 1.0, 0.0)]
    for theta in np.arange(1, bands) * np.pi / bands:
        for phi in np.arange(segments) * 2 * np.pi / segments:
            points.append(
                (
                    np.sin(theta) * np.cos(phi),
                    np.cos(theta),
                    -np.sin(theta) * np.sin(phi),
                )
            )
    points.append((0.0, -1.0, 0.0))
    faces = []
    for column in range(segments):
        right = (column + 1) % segments
        faces.append((0, 1 + column, 1 + right))
        for row in range(bands - 2):
            offset = row * segments + 1
            faces.append(
                (
                    offset + column,
                    offset + column + segments,
                    offset + right + segments,
                    offset + right,
                )
            )
        bottom = (bands - 2) * segments + 1
        faces.append((bottom + right, bottom + column, len(points) - 1))
    return np.array(points), faces


def export_geometry(path: Path):
    colors = [
        (0.16, 0.19, 0.17),
        (0.30, 0.33, 0.27),
        (0.39, 0.40, 0.31),
        (0.14, 0.17, 0.16),
        (0.18, 0.24, 0.19),
        (0.78, 0.85, 0.58),
        (0.16, 0.22, 0.19),
        (0.55, 0.60, 0.48),
        (0.63, 0.68, 0.58),
        (0.05, 0.07, 0.06),
    ]
    material_path = path.with_suffix(".mtl")
    with material_path.open("w") as output:
        for index, (red, green, blue) in enumerate(colors):
            print(
                f"newmtl surface_{index}\nKd {red} {green} {blue}\nillum 1", file=output
            )
    with path.open("w") as output:
        print(f"# Corridor, metres, Y up\nmtllib {material_path.name}", file=output)
        offset = 1
        for solid, center, radii, axes, _ in PREPARED_SOLIDS:
            vertices, faces = sphere_mesh() if solid.sphere else (BOX_VERTS, BOX_FACES)
            print(f"o {solid.name}\nusemtl surface_{solid.material}", file=output)
            for x, y, z in vertices * radii @ axes.T + center:
                print(f"v {x:.6f} {y:.6f} {z:.6f}", file=output)
            for face in faces:
                print("f", *(index + offset for index in face), file=output)
            offset += len(vertices)

        normal_offset = 1
        for mesh in figure_meshes():
            print(f"o {mesh.name}", file=output)
            for x, y, z in mesh.vertices:
                print(f"v {x:.6f} {y:.6f} {z:.6f}", file=output)
            for x, y, z in mesh.normals:
                print(f"vn {x:.6f} {y:.6f} {z:.6f}", file=output)
            for material in FIGURE_MATERIALS:
                print(f"usemtl surface_{material}", file=output)
                for face in mesh.faces[mesh.material == material]:
                    print(
                        "f",
                        *(
                            f"{index + offset}//{index + normal_offset}"
                            for index in face
                        ),
                        file=output,
                    )
            offset += len(mesh.vertices)
            normal_offset += len(mesh.normals)
