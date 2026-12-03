"""Multi-frame inverse kinematics for a single underwater camera.

World distances are total body lengths. The swimmer's mass centre and the
diver's translation come from the encounter. Camera pan, tilt, lens, skull
attitude and axial flexion are estimated jointly across the shot.
"""

from dataclasses import dataclass, replace
import json
from pathlib import Path

import cv2
import numpy as np

from .body import (
    CAUDAL_LOWER,
    CAUDAL_UPPER,
    DORSAL,
    LANDMARKS,
    PECTORAL,
    PECTORAL_ATTACHMENTS,
    SECTIONS,
    PELVIC,
    ANAL,
    SECOND_DORSAL,
    SECOND_ANAL,
    dorsal_hinges,
    fold_dorsal,
)
from .fin_attitude import load_fins
from .model import unit, SURFACE_Z
from .tail_reaction import tail_reaction
from .observations import load_track
from .tracking.silhouette import extremity_anchors, seeds, SIZE
from .spine import Backbone, LENGTHS, REST_X, N_TRUNK

# Coordinates of the source aperture and the centred crop above the code.
WIDTH, HEIGHT, SCENE_HEIGHT = 1080, 1920, 1296
CROP = (HEIGHT - SCENE_HEIGHT) / 2
PRINCIPAL = np.array([WIDTH / 2, 620.0])
SENSOR = np.array([WIDTH, HEIGHT])
# The pectoral A contour can be followed on the left shoulder from 4.25 s.
A_LEFT_FROM_FRAME = 102


@dataclass(frozen=True)
class CameraView:
    location: np.ndarray
    right: np.ndarray
    up: np.ndarray
    look: np.ndarray
    focal: float
    principal_y: float = PRINCIPAL[1]

    def project(self, points):
        rel = np.asarray(points) - self.location
        depth = np.maximum(np.einsum("...i,i->...", rel, self.look), 0.20)
        horizontal = np.einsum("...i,i->...", rel, self.right)
        vertical = -np.einsum("...i,i->...", rel, self.up)
        return PRINCIPAL + self.focal * np.stack((horizontal, vertical), axis=-1) / depth[..., None]

    def body_projection(self, pose):
        return lambda local: self.project(pose.center + np.einsum("...i,ij->...j", local, pose.axes))


def smooth_solve(hessian, gradient, state, speed, inertia):
    """Solve the banded normal equations including velocity and acceleration."""
    n, k = state.shape
    eye = np.eye(k)
    diag = hessian.copy()
    rhs = gradient.copy()
    off = np.zeros((n - 1, k, k))
    far = np.zeros((n - 2, k, k))
    for order, stiffness, blocks in ((1, speed, [-1.0, 1.0]), (2, inertia, [1.0, -2.0, 1.0])):
        residual = np.diff(state, n=order, axis=0)
        for j, left in enumerate(blocks):
            sl = slice(j, n - order + j)
            diag[sl] += eye * (left**2 * stiffness**2)
            rhs[sl] -= left * residual * stiffness**2
            for neighbor in range(j + 1, len(blocks)):
                band = off if neighbor - j == 1 else far
                band[sl] += eye * (left * blocks[neighbor] * stiffness**2)
    for i in range(n):
        lower = np.linalg.cholesky(diag[i])
        diag[i] = lower
        rhs[i] = np.linalg.solve(lower, rhs[i])
        if i + 1 < n:
            off[i] = np.linalg.solve(lower, off[i])
            diag[i + 1] -= np.einsum("ki,kj->ij", off[i], off[i])
            rhs[i + 1] -= off[i].T @ rhs[i]
        if i + 2 < n:
            far[i] = np.linalg.solve(lower, far[i])
            diag[i + 2] -= np.einsum("ki,kj->ij", far[i], far[i])
            off[i + 1] -= np.einsum("ki,kj->ij", off[i], far[i])
            rhs[i + 2] -= far[i].T @ rhs[i]
    for i in range(n - 1, -1, -1):
        if i + 1 < n:
            rhs[i] -= off[i] @ rhs[i + 1]
        if i + 2 < n:
            rhs[i] -= far[i] @ rhs[i + 2]
        rhs[i] = np.linalg.solve(diag[i].T, rhs[i])
    return rhs


def skin(nodes, angles, roll, points, caudal):
    """Evaluate material points on all articulated poses at once."""
    x, y, z = points.T
    j = np.clip(np.searchsorted(-REST_X, -x, side="right") - 1, 0, N_TRUNK)
    along = (REST_X[j] - x) / LENGTHS[j]
    base = nodes[:, j] + along[None, :, None] * (nodes[:, j + 1] - nodes[:, j])
    rings = np.concatenate(
        (np.zeros_like(angles[:, :1]), (angles[:, 1:] + angles[:, :-1]) / 2, angles[:, -1:]), axis=1
    )
    a = rings[:, j] + np.clip(along, 0, 1)[None, :, None] * (rings[:, j + 1] - rings[:, j])
    front = x >= REST_X[0]
    base[:, front] = np.stack((x[front], 0 * x[front], 0 * x[front]), axis=1)
    a[:, front] = 0.0
    a[:, x <= REST_X[-2]] = angles[:, -1:]
    twist = roll[:, None] * np.clip((0.26 - x) / 0.10, 0, 1) * np.clip((x + 0.31) / 0.17, 0, 1)
    ramp = np.clip((-0.29 - x) / 0.045, 0, 1)
    twist += caudal[:, None] * ramp**2 * (3.0 - 2.0 * ramp)
    side, height = np.cos(twist) * y - np.sin(twist) * z, np.sin(twist) * y + np.cos(twist) * z
    yaw, pitch = a.transpose(2, 0, 1)
    c, s = np.cos(yaw), np.sin(yaw)
    v = np.sin(pitch) * height
    return base + np.stack((s * side + c * v, c * side - s * v, np.cos(pitch) * height), axis=-1)


def rotate(v, axis, angle):
    c, s = np.cos(angle)[..., None], np.sin(angle)[..., None]
    return v * c + np.cross(axis, v) * s + axis * np.sum(axis * v, axis=-1, keepdims=True) * (1 - c)


def rotated_basis(axes, rotation):
    angle = np.linalg.norm(rotation, axis=1)
    axis = rotation / np.maximum(angle[:, None], 1e-9)
    return rotate(axes, axis[:, None, :], angle[:, None])


def observed():
    tracks, fins = load_track(), load_fins()
    points, weights = [], []
    for row, rays in zip(tracks, fins):
        marks = [row.head, row.mid, row.peduncle, row.tail_tip, row.fore, row.rear]
        w = [
            *row.point_confidence,
            0.6 if row.fore is not None else 0.0,
            0.6 if row.rear is not None else 0.0,
        ]
        marks = [p if p is not None else [0.0, 0.0] for p in marks]
        points.append(np.vstack((marks, np.nan_to_num(rays.ends).reshape(-1, 2))) * SENSOR - [0.0, CROP])
        weights.append(np.r_[w, np.repeat(rays.weights, 2)])
    return np.array(points), np.array(weights)


def surface_samples():
    # Exterior stations constrain the silhouette as well as its inner axis.
    theta = np.arange(12) * np.pi / 6
    parts = []
    sections = np.sort(np.r_[SECTIONS[:, 0], (SECTIONS[:-1, 0] + SECTIONS[1:, 0]) / 2])
    for x in sections:
        w, top, bottom = [np.interp(x, SECTIONS[:, 0], v) for v in SECTIONS[:, 1:].T]
        parts.extend(
            np.stack(
                (
                    np.full(len(theta), x),
                    w * np.cos(theta),
                    (top - bottom) / 2 + (top + bottom) / 2 * np.sin(theta),
                ),
                axis=1,
            )
        )
    dorsal_start = len(parts)
    for blade in (
        DORSAL,
        CAUDAL_UPPER,
        CAUDAL_LOWER,
        PELVIC,
        np.array(PELVIC) * [1, -1, 1],
        ANAL,
        SECOND_DORSAL,
        SECOND_ANAL,
    ):
        stations = np.array(blade)
        parts.extend(stations.reshape(-1, 3))
        for blend in (0.25, 0.5, 0.75):
            parts.extend(((1 - blend) * stations[:-1] + blend * stations[1:]).reshape(-1, 3))
        if blade is DORSAL:
            dorsal_end = len(parts)
    return np.array(parts), np.arange(dorsal_start, dorsal_end)


class Shot:
    def __init__(self, poses):
        self.poses = poses
        self.base_axes = np.stack([p.axes for p in poses])
        self.center = np.stack([p.center for p in poses])
        t = np.array([p.t for p in poses])
        self.eye = np.stack((1.0 - 0.90 * np.exp(-0.40 * t), 0 * t - 1.92, 0 * t - 0.91), axis=1)
        forward = unit(self.center - self.eye)
        self.yaw = np.arctan2(forward[:, 1], forward[:, 0])
        self.pitch = np.arcsin(forward[:, 2])
        self.angles = np.stack([p.spine.angles for p in poses])
        self.twist = np.array([p.spine.thoracic_roll for p in poses])
        u = np.linspace(0.0, 1.0, len(LENGTHS))
        self.modes = np.stack((np.sin(np.pi * u), u, np.maximum(0.0, (u - 0.66) / 0.34)), axis=1)
        self.pec_shape = np.array(PECTORAL).reshape(-1, 3)
        self.trim = np.array([p.pectoral for p in poses])
        self.orders = np.array([p.fin_order for p in poses])
        self.ids = np.arange(len(poses))[:, None]
        # Material locations correspond to the annotation protocol.
        surface, dorsal_ids = surface_samples()
        self.dorsal_ids = np.r_[6, 7, 16 + 2 * len(self.pec_shape) + dorsal_ids]
        self.rest = np.vstack(
            (
                [
                    [0.285, 0, 0],
                    [-0.025, 0, 0],
                    LANDMARKS["peduncle"],
                    LANDMARKS["tail_upper"],
                    [0.13, 0, 0],
                    [-0.18, 0, 0],
                ],
                DORSAL[0][0],
                DORSAL[-1][0],
                PECTORAL_ATTACHMENTS * [1, -1, 1],
                PECTORAL_ATTACHMENTS,
                self.pec_shape * [1, -1, 1],
                self.pec_shape,
                surface,
                LANDMARKS["bill_tip"],
                LANDMARKS["tail_upper"],
                LANDMARKS["tail_lower"],
            )
        )
        hinges = dorsal_hinges(self.rest[self.dorsal_ids])
        self.nsurface = len(self.rest)
        self.rest = np.vstack((self.rest, hinges, hinges + [0, 1, 0]))
        self.target, self.weight = observed()
        anchors, details = extremity_anchors()
        self.ends = np.zeros((len(poses), 3, 2))
        self.end_weights = np.zeros((len(poses), 3))
        for i in range(len(poses)):
            extra = seeds(i, anchors, details)
            for j, name in enumerate(("bill", "upper_tip", "lower_tip")):
                point = extra.get(name)
                if point is None:
                    continue
                if name == "upper_tip" and self.weight[i, 3] > 0 and "explicit_upper" not in extra:
                    continue
                # At cropped edges the terminal point may still be off camera.
                if point[0] < 0.015 * SIZE[0] or point[0] > 0.985 * SIZE[0]:
                    continue
                self.ends[i, j] = point / SIZE * SENSOR - [0.0, CROP]
                self.end_weights[i, j] = 0.8 if i % 4 == 0 or name in details.get(i, {}) else 0.55
        self.mask_samples = None
        self.correspondence = None

    def geometry(self, state):
        yaw, pitch = self.yaw + state[:, 0], self.pitch + state[:, 1]
        cy, sy, cp, sp = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
        right = np.stack((sy, -cy, 0 * sy), axis=1)
        look = np.stack((cy * cp, sy * cp, sp), axis=1)
        up = np.cross(right, look)
        axes = rotated_basis(self.base_axes, state[:, 3:6])
        angles = self.angles + np.einsum("jm,nmk->njk", self.modes, state[:, 6:12].reshape(-1, 3, 2))
        yaw, pitch = angles.transpose(2, 0, 1)
        forward = np.stack(
            (np.cos(yaw) * np.cos(pitch), -np.sin(yaw) * np.cos(pitch), -np.sin(pitch)), axis=-1
        )
        shoulder = np.broadcast_to([REST_X[0], 0, 0], (len(state), 1, 3))
        nodes = np.concatenate(
            (shoulder, shoulder - np.cumsum(LENGTHS[None, :, None] * forward, axis=1)), axis=1
        )
        return right, up, look, WIDTH * np.exp(state[:, 2]), axes, angles, nodes

    def image(self, state):
        right, up, look, f, axes, angles, nodes = self.geometry(state)
        pts = skin(nodes, angles, self.twist + state[:, 17], self.rest, state[:, 16])
        hinge_count = len(self.dorsal_ids)
        hinges = pts[:, self.nsurface : self.nsurface + hinge_count]
        right_axis = pts[:, self.nsurface + hinge_count :] - hinges
        pts = pts[:, : self.nsurface]
        pts[:, self.dorsal_ids] = fold_dorsal(
            pts[:, self.dorsal_ids], hinges, right_axis, state[:, 18, None, None]
        )
        fin_pairs = [pts[:, 6:8]]
        pectoral_points = []
        for start, sign, joint in ((8, -1, 1), (12, 1, 0)):
            base, rear, tip, sky = pts[:, start : start + 4].transpose(1, 0, 2)
            direction = unit(base - rear)
            # Side 1 is the first stored set of material rays.
            offset = 16 + (1 - joint) * len(self.pec_shape)
            blade = np.concatenate(
                (
                    (tip - base)[:, None, :],
                    pts[:, offset : offset + len(self.pec_shape)] - base[:, None, :],
                ),
                axis=1,
            )
            blend = np.clip(np.linalg.norm(np.cross(direction[:, None, :], blade), axis=2) / 0.056, 0, 1)
            trim = self.trim + state[:, 12:16]
            blade = rotate(
                blade,
                unit(sky - base)[:, None, :],
                -sign * trim[:, None, joint + 2] * blend**2 * (3.0 - 2 * blend),
            )
            blade = rotate(blade, direction[:, None, :], sign * trim[:, joint, None])
            fin_pairs.append(np.stack((base, base + blade[:, 0]), axis=1))
            pectoral_points.append(base[:, None, :] + blade[:, 1:])
        pairs = np.stack(fin_pairs, axis=1)[self.ids, self.orders].reshape(len(pts), 6, 3)
        points = np.concatenate(
            (pts[:, :6], pairs, *pectoral_points, pts[:, 16 + 2 * len(self.pec_shape) :]), axis=1
        )
        rel = self.center[:, None, :] - self.eye[:, None, :] + points @ axes
        depth = np.maximum(np.einsum("nij,nj->ni", rel, look), 0.20)
        xy = np.stack((np.einsum("nij,nj->ni", rel, right), -np.einsum("nij,nj->ni", rel, up)), axis=-1)
        return PRINCIPAL + f[:, None, None] * xy / depth[..., None]

    def residual(self, state):
        xy = self.image(state)
        data = (xy[:, :12] - self.target) * np.sqrt(self.weight)[:, :, None]
        extremes = (xy[:, -3:] - self.ends) * self.end_weights[:, :, None]
        data = np.concatenate((data, 4.2 * extremes), axis=1).reshape(len(state), -1)
        if self.mask_samples is None:
            return data
        field, certainty, contour, normals, visibility = self.mask_samples
        # Only visible source boundaries participate in the reverse term.
        # For the forward containment term, an occluder is unknown water.
        h, w = field.shape[1:]
        points = np.concatenate((xy[:, 12:], xy[:, 6:12]), axis=1)
        pixels = (points + [0.0, CROP]) * [w / WIDTH, h / HEIGHT]
        x, y = pixels.transpose(2, 0, 1)
        onscreen = (x >= 0) & (x < w - 1) & (y >= 0) & (y < h - 1)
        x, y = np.clip(x, 0, w - 1.01), np.clip(y, 0, h - 1.01)
        i, j = x.astype(int), y.astype(int)
        a, b = x - i, y - j
        dist = (1 - b) * ((1 - a) * field[self.ids, j, i] + a * field[self.ids, j, i + 1]) + b * (
            (1 - a) * field[self.ids, j + 1, i] + a * field[self.ids, j + 1, i + 1]
        )
        outside = np.maximum(dist - 0.22, 0.0) * (WIDTH / w) * certainty[:, None] * onscreen
        match = points[self.ids, self.correspondence] - contour
        normal_error = np.sum(match * normals, axis=2)
        length_error = np.linalg.norm(match, axis=2)
        return np.column_stack(
            (
                data.reshape(len(state), -1),
                outside * 1.75,
                visibility * normal_error * 1.40,
                visibility * length_error * 0.60,
            )
        )

    def match_contour(self, state):
        if self.mask_samples is None:
            return
        xy = self.image(state)
        points = np.concatenate((xy[:, 12:], xy[:, 6:12]), axis=1)
        contour = self.mask_samples[2]
        self.correspondence = np.stack(
            [
                np.argmin(np.sum((rim[:, None, :] - vertices[None, :, :]) ** 2, axis=2), axis=1)
                for rim, vertices in zip(contour, points)
            ]
        )

    def fit(self, state, iterations):
        # Per-frame data are pixels. Columns below penalise changes of physical
        # angles (radians) and log focal length across adjacent times.
        prior = np.array([2, 2, 14, 42, 42, 60, 22, 24, 20, 24, 20, 24, 16, 16, 16, 16, 18, 18, 15])
        speed = np.array(
            [180, 180, 260, 570, 570, 660, 90, 95, 90, 95, 80, 90, 70, 70, 70, 70, 85, 100, 105]
        )
        inertia = np.array(
            [
                1000,
                1000,
                2500,
                2900,
                2900,
                3100,
                750,
                750,
                750,
                750,
                680,
                690,
                620,
                620,
                620,
                620,
                670,
                750,
                670,
            ]
        )
        rest = np.zeros_like(state)
        rest[:, 2] = np.log(1.42)
        for _ in range(iterations):
            self.match_contour(state)
            residual = self.residual(state)
            # Robust measurement loss also tolerates disputed low-confidence
            # fin insertions, a vanishing tail, and repeated source exposures.
            weights = (1.0 + (residual / 20.0) ** 2) ** -0.5
            jac = np.stack(
                [(self.residual(state + 0.001 * d) - residual) * 1000 for d in np.eye(state.shape[1])],
                axis=-1,
            )
            jt = jac.transpose(0, 2, 1) * weights[:, None, :]
            hessian = np.einsum("nim,nmj->nij", jt, jac) + np.diag(prior**2 + 110.0)
            gradient = -np.einsum("nim,nm->ni", jt, residual) - (state - rest) * prior**2
            delta = smooth_solve(hessian, gradient, state, speed, inertia)

            def loss(x):
                errors = self.residual(x) / 20
                return (
                    400 * np.sum(np.sqrt(1.0 + errors**2) - 1.0)
                    + 0.5 * np.sum(((x - rest) * prior) ** 2)
                    + 0.5 * np.sum((np.diff(x, axis=0) * speed) ** 2)
                    + 0.5 * np.sum((np.diff(x, n=2, axis=0) * inertia) ** 2)
                )

            initial = loss(state)
            for step in (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125):
                trial = state + step * delta
                trial[:, 2] = np.clip(trial[:, 2], np.log(0.42), np.log(4.6))
                trial[:, 3:6] = np.clip(trial[:, 3:6], -1.35, 1.35)
                trial[:, 6:12] = np.clip(trial[:, 6:12], -1.15, 1.15)
                trial[:, 16:18] = np.clip(trial[:, 16:18], -1.3, 1.3)
                trial[:, 18] = np.clip(trial[:, 18], -0.40, 0.75)
                trial[:, 12:16] = (
                    np.clip(
                        self.trim + trial[:, 12:16], [-1.0, -1.0, -0.35, -0.35], [1.0, 1.0, 1.5, 1.5]
                    )
                    - self.trim
                )
                if loss(trial) < initial:
                    state[:] = trial
                    break
            else:
                break
        return state

    def masks(self, path):
        rows = json.loads(path.read_text())["frames"]
        from .shoal_fit import _measurements

        shoal_boxes, _ = _measurements()
        h, w = 650, 366
        count = 96
        rims = np.zeros((len(rows), count, 2))
        normals = np.zeros_like(rims)
        visibility = np.zeros(rims.shape[:2])
        fields = np.zeros((len(rows), h, w), np.float32)
        certainty = np.zeros(len(rows))
        for i, row in enumerate(rows):
            mask = np.zeros((h, w), np.uint8)
            polys = [np.rint(np.array(p) * [w, h] - 0.5).astype("int32") for p in row["polygons"]]
            if polys:
                cv2.fillPoly(mask, polys, 1)
            if row["visibility"] in ("hidden", "occluded"):
                box = shoal_boxes[i]
                if np.isfinite(box).all():
                    left, top, right, bottom = np.rint(box * [w, h, w, h]).astype(int)
                    cv2.rectangle(mask, (left, top), (right, bottom), 1, -1)
                    certainty[i] = 0.90
            if not mask.any():
                continue
            fields[i] = cv2.distanceTransform(1 - mask, cv2.DIST_L2, 5)
            quality = float(row["confidence"])
            if row["visibility"] in ("clear", "cropped"):
                certainty[i] = quality
            segments = []
            for poly in row["polygons"]:
                pts = np.array(poly) * SENSOR - [0.0, CROP]
                for a, b in zip(pts, np.roll(pts, -1, axis=0)):
                    if max(a[0], b[0]) < 4 or min(a[0], b[0]) > WIDTH - 4:
                        continue
                    v = b - a
                    length = np.linalg.norm(v)
                    if length > 1:
                        segments.append((a, v, length))
            if not segments:
                continue
            total = np.cumsum([seg[2] for seg in segments])
            stations = (np.arange(count) + 0.5) * total[-1] / count
            for k, (pos, j) in enumerate(zip(stations, np.searchsorted(total, stations))):
                a, v, length = segments[j]
                rims[i, k] = a + v * (1.0 - (total[j] - pos) / length)
                normals[i, k] = np.array([-v[1], v[0]]) / length
            visibility[i] = quality if certainty[i] else 0.24 * quality
        self.mask_samples = fields, certainty, rims, normals, visibility

    def apply(self, state):
        right, up, look, f, axes, angles, nodes = self.geometry(state)
        cameras = [CameraView(*params) for params in zip(self.eye, right, up, look, f)]
        poses = []
        tail_speed = np.gradient(nodes[:, -1], 1 / 24, axis=0)
        for i, pose in enumerate(self.poses):
            yaw, pitch = angles[i, -1]
            spine = Backbone(
                nodes[i],
                angles[i],
                nodes[i, -1],
                tail_speed[i],
                np.array([np.sin(yaw), np.cos(yaw), 0.0]),
                self.twist[i] + state[i, 17],
                state[i, 16],
                state[i, 18],
            )
            # A rigid skull carries its contacted prey in the same frame. Blend
            # the approaching free swimmer into this frame before first contact.
            school = pose.school.copy()
            prey_id = self.prey_id
            rotation = pose.axes.T @ axes[i]
            strength = np.clip((pose.t - self.contact + 0.48) / 0.48, 0, 1)
            strength = strength**2 * (3.0 - 2.0 * strength)
            old = school[prey_id] - pose.center
            school[prey_id] += strength * (old @ rotation - old)
            poses.append(
                replace(
                    pose,
                    axes=axes[i],
                    spine=spine,
                    school=school,
                    pectoral=tuple(self.trim[i] + state[i, 12:16]),
                    prey_axis=pose.prey_axis @ rotation,
                )
            )
        return poses, cameras


def integrate_swimmer(poses, cameras):
    """Propel the calibrated skeleton and keep its measured relative camera pose.

    A single view observes relative motion. Resolve the common translation by
    integrating thrust, forward drag, lateral drag and the surface avoidance
    force. The observer path follows from the calibrated relative extrinsics.
    """
    centers = np.stack([p.center for p in poses])
    dt = poses[1].t - poses[0].t
    velocity = (centers[1] - centers[0]) / dt
    center = centers[0].copy()
    thrust = poses[0].thrust
    result, views = [], []
    for p, cam in zip(poses, cameras):
        delta = center - p.center
        forward = p.axes[0]
        sweep = p.spine.tail_velocity[1]
        slope = -p.spine.tail_normal[0] / max(0.45, p.spine.tail_normal[1])
        speed = np.linalg.norm(velocity)
        advance = velocity @ forward
        load = np.clip(5.5 * tail_reaction(sweep, slope, advance), -0.5, 4.0)
        thrust += (load - thrust) * (-np.expm1(-7 * dt))
        # Hunting effort rises on the approach and loads the caudal blade
        # through the measured contact. Propulsive acceleration is bounded.
        burst = {"approach": 0.10, "lunge": 0.45, "cross": 0.42}.get(p.mode, 0.0)
        propulsion = np.clip(thrust + 4.2 * (p.speed + burst - speed), 0.0, 4.6)
        force = propulsion * forward - 1.18 * speed * velocity - 3.9 * (velocity - advance * forward)
        force[2] -= 2.8 * max(0.0, center[2] - SURFACE_Z + 0.52) + 1.8 * max(0.0, velocity[2]) * np.clip(
            (center[2] - 0.05) / 0.4, 0, 1
        )
        result.append(
            replace(
                p,
                center=center.copy(),
                speed=float(speed),
                sweep=float(sweep),
                thrust=float(propulsion),
                school=p.school + delta,
            )
        )
        views.append(replace(cam, location=cam.location + delta))
        center += dt * velocity + 0.5 * dt**2 * force
        velocity += dt * force
    return result, views


def fit_shot(poses, events, *, masks=True):
    # Keep the material identity of the tracked pectorals during the lateral
    # pass. The initial online estimate can swap them when only one is visible.
    poses = [
        replace(pose, fin_order=(0, 1, 2)) if round(pose.t * 24) >= A_LEFT_FROM_FRAME else pose
        for pose in poses
    ]
    shot = Shot(poses)
    shot.prey_id = next(p.prey for p in poses if p.prey >= 0)
    shot.contact = events["contact"]
    state = np.zeros((len(poses), 19))
    state[:, 2] = np.log(1.42)
    shot.fit(state, 20)
    if masks:
        shot.masks(Path(__file__).with_name("tracking") / "silhouettes.json")
        shot.fit(state, 17)
    return shot.apply(state)
