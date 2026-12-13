"""Small reactions and fixed cable geometry for the staged corridor reveal."""

import argparse
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import numpy as np

from scenes.matrix import model, render, staged_reveal
from scenes.matrix.agent_mesh import Mesh

NECK_BASE = 1.54
NECK_BLEND = 0.085
WAIST = 0.91
STILL = ((0.0, 0.0, 0.0),) * 3


@lru_cache(maxsize=2)
def cables(diagonal_accent=False):
    """Two foreground strands and two fine strands under the far lintel."""
    first = np.array(
        [
            (-1.43, 2.90, 3.72),
            (-1.39, 2.71, 3.79),
            (-1.36, 2.49, 3.88),
            (-1.45, 2.26, 4.01),
            (-1.45, 2.07, 4.12),
            (-1.29, 1.93, 4.13),
            (-1.25, 2.07, 4.08),
            (-1.33, 2.18, 4.03),
            (-1.44, 2.10, 4.11),
            (-1.45, 1.90, 4.16),
            (-1.41, 1.66, 4.19),
            (-1.46, 1.43, 4.19),
            (-1.40, 1.20, 4.25),
            (-1.44, 0.96, 4.27),
        ]
    )
    second = np.array(
        [
            (-1.39, 2.90, 3.68),
            (-1.44, 2.67, 3.75),
            (-1.44, 2.42, 3.82),
            (-1.36, 2.20, 3.95),
            (-1.32, 2.03, 4.03),
            (-1.41, 1.88, 4.09),
            (-1.45, 1.72, 4.15),
            (-1.37, 1.48, 4.20),
            (-1.40, 1.27, 4.27),
            (-1.41, 1.05, 4.32),
        ]
    )
    t = np.linspace(0.0, 1.0, 33)
    sag = np.column_stack(
        (-1.31 + 1.13 * t, 2.23 + 0.27 * t - 0.49 * t * (1 - t), 6.28 + 0.08 * t)
    )
    companion = sag + (0.0, -0.036, -0.012)
    if diagonal_accent:
        # The low fixing is on the jamb. The high fixing sits on the near
        # face of the lintel so the beam doesn't hide the diagonal.
        sag = np.column_stack(
            (-1.34 + 1.40 * t, 2.005 + 0.403 * t - 0.39 * t * (1 - t), 6.22 + 0.05 * t)
        )
        companion = sag.copy()
        companion[:, 1] -= 0.012 + 0.037 * np.sin(np.pi * t)
        companion[:, 2] += 0.012
    return (
        tube("left-loop", smooth_path(first), 0.016, True),
        tube("left-strand", smooth_path(second), 0.012, True),
        tube("far-sag", sag, 0.019 if diagonal_accent else 0.016),
        tube("far-strand", companion, 0.009),
    )


def smooth_path(points):
    padded = np.vstack((points[0], points, points[-1]))
    a, b, c, d = (padded[i : i + len(points) - 1, None] for i in range(4))
    t = np.linspace(0, 1, 6, endpoint=False)[None, :, None]
    path = (
        2 * b
        + (-a + c) * t
        + (2 * a - 5 * b + 4 * c - d) * t**2
        + (-a + 3 * b - 3 * c + d) * t**3
    ) * 0.5
    return np.vstack((path.reshape(-1, 3), points[-1]))


def tube(name, path, radius, taper=False):
    sides = 8
    tangent = np.gradient(path, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    first = np.cross(tangent, (0, 0, 1))
    first /= np.linalg.norm(first, axis=1, keepdims=True)
    second = np.cross(tangent, first)
    angle = np.arange(sides) * (2 * np.pi / sides)
    normals = first[:, None] * np.cos(angle)[None, :, None]
    normals += second[:, None] * np.sin(angle)[None, :, None]
    profile = np.ones(len(path))
    if taper:
        profile[-12:] = np.linspace(1, 0.16, 12)
    vertices = path[:, None] + radius * profile[:, None, None] * normals
    rings = np.arange((len(path) - 1) * sides).reshape(-1, sides)
    next_side = np.roll(rings, -1, axis=1)
    first_face = np.stack((rings, next_side, rings + sides), axis=-1)
    second_face = np.stack((next_side, next_side + sides, rings + sides), axis=-1)
    faces = np.concatenate((first_face.reshape(-1, 3), second_face.reshape(-1, 3)))
    material = np.full(len(faces), model.TRIM)
    return Mesh(
        name, vertices.reshape(-1, 3), faces, normals.reshape(-1, 3), material, 0
    )


def settled_turn(t, start, degrees, rate):
    """Response of a critically damped neck to a change in gaze target."""
    time = max(0.0, (t - start) * rate)
    if time >= 9:
        return np.radians(degrees)
    return np.radians(degrees) * (1 - (1 + time) * np.exp(-time))


def yaw_rotate(points, angle):
    x, y, z = points.T
    sine, cosine = np.sin(angle), np.cos(angle)
    return np.column_stack((cosine * x + sine * z, y, -sine * x + cosine * z))


def pitch_rotate(points, angle):
    x, y, z = points.T
    sine, cosine = np.sin(angle), np.cos(angle)
    return np.column_stack((x, cosine * y - sine * z, sine * y + cosine * z))


def neck_space(points, normals, pose, angles, inverse=False):
    _, x, z, scale, yaw = pose
    turn, nod = angles
    pivot = np.array((x, 1.60 * scale, z))
    pivot += yaw_rotate(np.array([[0, 0, 0.026 * scale]]), yaw)[0]
    local = yaw_rotate(points - pivot, -yaw)
    directions = yaw_rotate(normals, -yaw)

    def fraction_at(height):
        return np.clip((height / scale + 1.60 - NECK_BASE) / NECK_BLEND, 0, 1)

    rest = local
    if inverse:
        # Only the gentle nod changes height. Recover the height used by the neck blend.
        for _ in range(5):
            weight = staged_reveal.smooth(fraction_at(rest[:, 1]))
            rest = pitch_rotate(yaw_rotate(local, -turn * weight), -nod * weight)
    fraction = fraction_at(rest[:, 1])
    weight = staged_reveal.smooth(fraction)
    pitched = pitch_rotate(rest, nod * weight)
    moved = yaw_rotate(pitched, turn * weight)
    slope = 6 * fraction * (1 - fraction) / (NECK_BLEND * scale)
    rotation_slope = turn * np.cross((0, 1, 0), moved)
    rotation_slope += nod * yaw_rotate(np.cross((1, 0, 0), pitched), turn * weight)
    rotation_slope *= slope[:, None]

    # The normal follows the inverse transpose of the blended joint's Jacobian.
    if inverse:
        height_component = (directions * rotation_slope).sum(axis=1)
        directions = pitch_rotate(yaw_rotate(directions, -turn * weight), -nod * weight)
        directions[:, 1] += height_component
    else:
        directions = yaw_rotate(pitch_rotate(directions, nod * weight), turn * weight)
        up = np.broadcast_to((0.0, 1.0, 0.0), local.shape)
        rotated_up = yaw_rotate(pitch_rotate(up, nod * weight), turn * weight)
        stretch = 1 + (rotation_slope * rotated_up).sum(axis=1)
        height_component = (directions * rotation_slope).sum(axis=1) / stretch
        directions -= rotated_up * height_component[:, None]
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    return yaw_rotate(rest if inverse else moved, yaw) + pivot, yaw_rotate(
        directions, yaw
    )


def upper_body(points, normals, pose, angles, inverse=False):
    turn, nod, lean = angles
    scale = pose[3]
    result, facing = points.copy(), normals.copy()

    def bend(direction):
        # Distribute lateral flexion over the waist; the head travels with the spine.
        height = result[:, 1] / scale - WAIST
        blend = np.clip(height / 0.20, 0, 1)
        lever = np.maximum(height - 0.20, 0) + 0.10 * blend**2
        result[:, 0] += direction * np.tan(lean) * scale * lever
        facing[:, 1] -= direction * np.tan(lean) * blend * facing[:, 0]
        facing[:] /= np.linalg.norm(facing, axis=1, keepdims=True)

    if inverse:
        bend(-1)
    neck = result[:, 1] > NECK_BASE * scale
    result[neck], facing[neck] = neck_space(
        result[neck], facing[neck], pose, (turn, nod), inverse=inverse
    )
    if not inverse:
        bend(1)
    return result, facing


@lru_cache(maxsize=4)
def posed_meshes(turns):
    meshes = []
    for mesh, pose, angles in zip(model.figure_meshes(), model.POSES, turns):
        if any(angles):
            points, normals = mesh.vertices.copy(), mesh.normals.copy()
            moving = points[:, 1] > WAIST * pose[3]
            points[moving], normals[moving] = upper_body(
                points[moving], normals[moving], pose, angles
            )
            mesh = replace(mesh, vertices=points, normals=normals)
        meshes.append(mesh)
    return tuple(meshes) + cables()


def make_view(t, width, height, angle, turns):
    def material_coordinates(points, normals, figure):
        if turns == STILL:
            return points, normals
        rest, facing = points.copy(), normals.copy()
        for pose, angles in zip(model.POSES, turns):
            if any(angles):
                moving = (figure == pose[0]) & (points[..., 1] > WAIST * pose[3])
                rest[moving], facing[moving] = upper_body(
                    points[moving], normals[moving], pose, angles, inverse=True
                )
        return rest, facing

    return render.make_view(
        t, width, height, angle, posed_meshes(turns), material_coordinates
    )


@lru_cache(maxsize=4)
def settled_view(width, height, angle, turns):
    return make_view(2.0, width, height, angle, turns)


class AliveReel(staged_reveal.StagedReel):
    def view(self, t, angle=0):
        turns = reaction_at(t)
        if t >= 1.85 and turns in (STILL, reaction_at(9)):
            return settled_view(self.width, self.scene_height, angle, turns)
        return make_view(t, self.width, self.scene_height, angle, turns)

    def plan(self, view):
        stages, exposure, ink = super().plan(view)
        wire = view.surface == model.CABLE_SURFACE
        x, y, z = np.moveaxis(view.point, -1, 0)
        left = wire & (z < 5)
        far = wire & ~left
        stages.fill[left] = 2.65 + 0.59 * np.clip((2.9 - y[left]) / 1.9, 0, 1)
        stages.fill[far] = 4.40 + 0.46 * np.clip(x[far] + 1.31, 0, 1)
        stages.trace[wire] = stages.fill[wire] - 0.28
        stages.strength[wire] = np.where(left[wire], 0.74, 0.48)
        stages.optical_exposure[wire] = 0.35
        exposure[wire] = np.where(left[wire], 1.15, 0.64)
        ink[wire] = np.where(left[wire], 69, 40)
        return stages, exposure, ink

    def code(self, view, t, glyph, exposure, ink_gain, stream_sample=None):
        code = super().code(view, t, glyph, exposure, ink_gain, stream_sample)
        wire = view.surface == model.CABLE_SURFACE
        x, y, z = view.point[wire].T
        left = z < 5
        distance = np.where(left, 2.9 - y + 0.12 * z, x + 1.31)
        age = np.mod(t - 1.6 * distance, 2.21)
        fleck = 34 * np.exp(-(((age - 0.13) / 0.09) ** 2))
        tint = np.where(left, 22 + fleck, 8 + 0.31 * fleck)
        code[wire] += tint[:, None] * (0.17, 1, 0.43)
        return code


def reaction_at(t):
    turn = settled_turn(t, 5.86, 24, 10)
    nod = settled_turn(t, 5.94, -8, 11) + settled_turn(t, 6.66, 5, 11)
    lean = settled_turn(t, 5.95, -9.8, 11) + settled_turn(t, 6.67, 3.5, 12)
    right = turn, nod, lean
    return STILL[:2] + (right,)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=int, default=540, choices=(360, 540, 720))
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument(
        "--output",
        type=Path,
        default=render.ROOT / "artifacts/matrix/alive-arena/phone-reveal.mp4",
    )
    args = parser.parse_args()
    if args.fps <= 0:
        parser.error("--fps must be positive")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    reel = AliveReel(args.width)
    render.encode(
        args.output,
        reel.width,
        reel.height,
        args.fps,
        (reel.frame(i / args.fps) for i in range(args.fps * staged_reveal.DURATION)),
    )


if __name__ == "__main__":
    main()
