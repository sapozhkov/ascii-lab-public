"""Finite elastic correction to the material body and flexible fin rays.

Distances use total body lengths. The attachment of each material mode stays
fixed on the fish. The rest mesh is displaced before vertebral articulation.
Ray bases carry the distal fin during bending (Alben, Madden & Lauder, 2007,
doi:10.1098/rsif.2006.0181). The amplitudes below are modeling estimates.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cached_property
import json

import cv2
import numpy as np

from .body import _mesh, _lower_jaw, _rotate_pectoral, pose_dorsal, PECTORAL_ATTACHMENTS
from .overlay import MASKS, reference_mask
from .registration import CROP, SENSOR, smooth_solve
from .spine import REST_X, LENGTHS

# A unit coefficient is the maximum displacement in a bending mode (BL),
# change of radius in a girth mode (fraction), or angle of a fin ray (rad).
N_DYNAMIC = 18
N_MODES = 20
BEND = 0.025
GIRTH = 0.19
RAY_ANGLE = 0.33


def smoothstep(x):
    v = np.clip(x, 0.0, 1.0)
    return v * v * (3.0 - 2.0 * v)


def cage_modes(points):
    """C1 displacement modes in material forward/right/dorsal coordinates."""
    p = np.asarray(points)
    x, y, z = p.reshape(-1, 3).T
    basis = np.zeros((len(x), 3, N_MODES))
    free = smoothstep((0.180 - x) / 0.13)
    for j, station in enumerate((0.075, -0.100, -0.295)):
        # Compact, overlapping stations translate the vertebral centre and
        # all attached tissues together, across the full local cross section.
        bell = np.maximum(0.0, 1.0 - ((x - station) / 0.245) ** 2) ** 2 * free
        basis[:, 1, 2 * j] = BEND * bell
        basis[:, 2, 2 * j + 1] = BEND * bell
    for j, station in enumerate((0.045, -0.170)):
        bell = np.maximum(0.0, 1.0 - ((x - station) / 0.25) ** 2) ** 2 * free
        # Transfer the skin's change of girth to the fin attachment. A long
        # distal ray is translated with its attachment, never radially scaled.
        basis[:, 1, 6 + 2 * j] = GIRTH * 0.058 * np.tanh(y / 0.058) * bell
        basis[:, 2, 7 + 2 * j] = GIRTH * 0.068 * np.tanh(z / 0.068) * bell
    # First-order infinitesimal rotations about the attachment, smoothly
    # acquired along the ray. The common strain bound below also covers rays.
    for k, (root_x, root_z, span, region, sign) in enumerate(
        (
            (0.080, 0.049, 0.115, smoothstep((x + 0.20) / 0.12), 1.0),
            (-0.346, 0.01, 0.125, smoothstep((-0.28 - x) / 0.07), 1.0),
            (-0.346, -0.01, 0.105, smoothstep((-0.28 - x) / 0.07), -1.0),
        )
    ):
        reach = np.maximum(0.0, sign * (z - root_z))
        bend = region * free * smoothstep(reach / span) * RAY_ANGLE
        basis[:, 0, 10 + k * 2] = (z - root_z) * bend
        basis[:, 2, 10 + k * 2] = -(x - root_x) * bend
        basis[:, 1, 11 + k * 2] = (z - root_z) * bend
        basis[:, 2, 11 + k * 2] = -y * bend
    # A bending moment behind the belly rotates successive sections; distal
    # points travel farther while distances around each ring change little.
    hinge_x = 0.015
    ramp = smoothstep((hinge_x - x) / 0.16) * 0.23
    basis[:, 0, 16] = -y * ramp
    basis[:, 1, 16] = (x - hinge_x) * ramp
    basis[:, 0, 17] = -z * ramp
    basis[:, 2, 17] = (x - hinge_x) * ramp
    # The individual's dorsal and caudal ray proportions are fixed in time.
    dorsal_span = np.maximum(0.0, z - 0.049)
    caudal_span = np.maximum(0.0, np.abs(z) - 0.01)
    basis[:, 2, 18] = (
        0.14
        * dorsal_span
        * smoothstep(dorsal_span / 0.025)
        * smoothstep((x + 0.20) / 0.12)
        * free
    )
    basis[:, 2, 19] = (
        0.14
        * np.sign(z)
        * caudal_span
        * smoothstep(caudal_span / 0.025)
        * smoothstep((-0.28 - x) / 0.07)
    )
    return basis.reshape(p.shape + (N_MODES,))


@dataclass(frozen=True)
class MaterialSkin:
    skeleton: object
    state: np.ndarray
    fork_velocity: np.ndarray | None = None

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "skeleton"), name)

    def warp(self, points):
        """Return rest-space material coordinates before skeletal skinning."""
        p = np.asarray(points)
        return p + cage_modes(p) @ self.state

    def deform(self, points):
        points = np.asarray(points)
        raw = self.skeleton.deform(self.warp(points))
        # Move each complete section (including ray attachments) from its
        # elastic trial axis onto the straight, inextensible bone beneath it.
        stations, inv = np.unique(points[..., 0], return_inverse=True)
        rear = stations < REST_X[0]
        correction = np.zeros((len(stations), 3))
        if rear.any():
            x = stations[rear]
            joint = np.clip(
                np.searchsorted(-REST_X, -x, side="right") - 1, 0, len(LENGTHS) - 1
            )
            along = (REST_X[joint] - x) / LENGTHS[joint]
            axis = self.nodes[joint] + along[:, None] * (
                self.nodes[joint + 1] - self.nodes[joint]
            )
            centers = np.column_stack((x, np.zeros((len(x), 2))))
            correction[rear] = axis - self.skeleton.deform(self.warp(centers))
        return raw + correction[inv.ravel()].reshape(points.shape)

    @cached_property
    def nodes(self):
        centers = np.column_stack((REST_X, np.zeros((len(REST_X), 2))))
        trial = self.skeleton.deform(self.warp(centers))
        bones = np.diff(trial, axis=0)
        directions = bones / np.linalg.norm(bones, axis=1, keepdims=True)
        return np.vstack(
            (trial[0], trial[0] + np.cumsum(directions * LENGTHS[:, None], axis=0))
        )

    @property
    def tail_position(self):
        return self.nodes[-1]

    @property
    def tail_velocity(self):
        return (
            self.skeleton.tail_velocity
            if self.fork_velocity is None
            else self.fork_velocity
        )

    @cached_property
    def tail_normal(self):
        left, right = self.deform([[REST_X[-1], -0.001, 0], [REST_X[-1], 0.001, 0]])
        return (right - left) / np.linalg.norm(right - left)


def edges(rest):
    xyz, inv = np.unique(rest.reshape(-1, 3), axis=0, return_inverse=True)
    idx = inv.reshape(-1, 4)
    edge = np.sort(
        np.stack((idx, np.roll(idx, 1, axis=1)), axis=-1).reshape(-1, 2), axis=1
    )
    a, b = np.unique(edge, axis=0).T
    length = np.linalg.norm(xyz[a] - xyz[b], axis=1)
    keep = length > 1e-5
    return xyz, idx, a[keep], b[keep], length[keep]


def placed(rest, pose):
    faces = pose.spine.deform(rest)
    _, _, _, jaw, _, blades, dorsal = _mesh()
    if pose.spine.dorsal_rake:
        faces[dorsal] = pose_dorsal(pose.spine, rest[dorsal])
    for section, sign in zip(blades, (1, -1)):
        root = pose.spine.deform(PECTORAL_ATTACHMENTS[[0, 1, 3]] * [1, sign, 1])
        faces[section] = _rotate_pectoral(
            faces[section], root[:2], root[2] - root[0], sign, pose.pectoral
        )
    if pose.jaw_open:
        faces[jaw] = _lower_jaw(faces[jaw], pose.jaw_open)
    return faces


def silhouette(points, nodes, shape):
    mask = np.zeros(shape, np.uint8)
    contours = np.rint(points[nodes] * 16).astype(np.int32)
    for face in contours:
        cv2.fillConvexPoly(mask, face, 1, shift=4)
    return mask


def perimeter(mask, spacing=2):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return np.empty((0, 2), np.float32)
    p = np.vstack([c[::spacing, 0] for c in contours]).astype(np.float32)
    x, y = p.T
    return p[(x > 2) & (x < mask.shape[1] - 3) & (y > 2) & (y < mask.shape[0] - 3)]


def nearest(points, sample):
    _, index = cv2.batchDistance(
        np.ascontiguousarray(points, np.float32),
        np.ascontiguousarray(sample, np.float32),
        cv2.CV_32F,
        normType=cv2.NORM_L2SQR,
        K=1,
    )
    return index[:, 0]


def projected_modes(pose, cam, scale, part_quality):
    rest, *_ = _mesh()
    # Include ray deployment and the open jaw in the finite-difference
    # derivative of this same material deformation. No camera is adjusted.
    flat = placed(rest, pose).reshape(-1, 3)
    # Coincident vertices after articulation share the same stencil here.
    _, indices, inverse = np.unique(
        np.round(flat, 8), axis=0, return_index=True, return_inverse=True
    )
    nodes = inverse.reshape(-1, 4)
    camera_project = cam.body_projection(pose)

    def project(points):
        # Accelerate on macOS can leave a floating-point exception flag after
        # a finite matrix product. Check the actual projected coordinates.
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            result = camera_project(points)
        if not np.isfinite(result).all():
            raise ValueError(f"Nonfinite projected material vertex at {pose.t:.3f} s")
        return result

    base = (project(flat[indices]) + [0.0, CROP]) * scale
    gradients = np.empty((len(indices), 2, N_MODES), np.float32)
    _, _, _, _, _, blades, dorsal = _mesh()
    for j in range(N_MODES):
        h = 0.02
        q = np.zeros(N_MODES)
        q[j] = h
        faces = placed(rest, replace(pose, spine=MaterialSkin(pose.spine, q)))
        xy = (project(faces.reshape(-1, 3)[indices]) + [0.0, CROP]) * scale
        gradients[..., j] = (xy - base) / h
    a, b = np.unique(
        np.sort(
            np.stack((nodes, np.roll(nodes, 1, axis=1)), axis=-1).reshape(-1, 2), axis=1
        ),
        axis=0,
    ).T
    # Bind perimeter samples to material edges with linear barycentric weights.
    # This permits correspondence at the middle of a long membrane edge.
    steps = np.maximum(
        1, np.ceil(np.linalg.norm(base[a] - base[b], axis=1) / 2.5).astype(int)
    )
    alpha = np.concatenate([np.arange(k) / k for k in steps])[:, None]
    ai, bi = np.repeat(a, steps), np.repeat(b, steps)
    face_ids = np.full(len(rest), "body", dtype="U12")
    face_ids[dorsal] = "dorsal"
    caudal = np.arange(dorsal.stop, blades[0].start)
    face_ids[caudal] = np.where(
        rest[caudal, :, 2].mean(axis=1) > 0, "caudal_upper", "caudal_lower"
    )
    for side, section in enumerate(blades):
        # fin_order maps observed dorsal/A/B to anatomical dorsal/left/right.
        anatomical = 2 - side
        observed = list(pose.fin_order).index(anatomical)
        face_ids[section] = "pec_a" if observed == 1 else "pec_b"
    face_ids[rest[:, :, 0].mean(axis=1) > 0.348] = "bill"
    quality = np.array([part_quality.get(key, 0.0) for key in face_ids])
    quality = quality[indices // 4]
    edge_quality = np.minimum(quality[ai], quality[bi])
    return (
        base.astype(np.float32),
        gradients,
        nodes,
        ai,
        bi,
        alpha.astype(np.float32),
        edge_quality,
    )


def normal_equations(geometry, mask, ref_rim, state, quality):
    base, gradient, faces, a, b, u, edge_quality = geometry
    xy = base + gradient @ state
    model = silhouette(xy, faces, mask.shape)
    rim = perimeter(model)
    if not len(rim) or not len(ref_rim):
        return np.zeros((N_MODES, N_MODES)), np.zeros(N_MODES)
    samples = xy[a] * (1 - u) + xy[b] * u
    # Match only the actual exterior, ignoring self-occluded edges.
    pick = nearest(rim, samples)
    j = (
        gradient[a[pick]] * (1 - u[pick, :, None])
        + gradient[b[pick]] * u[pick, :, None]
    )
    want = nearest(rim, ref_rim)
    back = nearest(ref_rim, rim)
    # Reverse correspondences penalise a body that fits merely by shrinking.
    # Normal components drive the boundary; tangential ones are downweighted
    # implicitly by closest-point matching along the densely sampled contours.
    j = np.vstack((j, j[back]))
    error = np.vstack((rim - ref_rim[want], rim[back] - ref_rim))
    visible = edge_quality[pick]
    w = (
        quality
        * np.r_[visible, visible[back]]
        / (1.0 + (np.linalg.norm(error, axis=1) / 9.0) ** 2) ** 0.5
    )
    # Water outside the annotated fish is decisive only on clear shots.
    # Emphasize a protruding body segment while keeping the reverse coverage
    # term, so narrowing the whole fish cannot solve the inverse problem.
    ix, iy = rim.astype(int).T
    rx, ry = ref_rim.astype(int).T
    protruding = np.r_[mask[iy, ix] == 0, model[ry, rx] != 0]
    w *= np.where(protruding, 1.8, 1.0)
    J = j.reshape(-1, N_MODES)
    JT = J.T * np.repeat(w, 2)
    return np.einsum("ik,kj->ij", JT, J), -np.einsum("ik,k->i", JT, error.ravel())


def limit_material(state):
    xyz, _, a, b, length = edges(_mesh()[0])
    modes = cage_modes(xyz)
    base = xyz[a] - xyz[b]
    edge_modes = modes[a] - modes[b]
    base = base + edge_modes[..., N_DYNAMIC:] @ state[0, N_DYNAMIC:]
    dynamic = state[:, :N_DYNAMIC].copy()
    delta = np.einsum("eik,tk->tei", edge_modes[..., :N_DYNAMIC], dynamic)
    lo, hi = np.zeros(len(state)), np.ones(len(state))
    for _ in range(10):
        factor = (lo + hi) * 0.5
        strain = (
            np.linalg.norm(base + factor[:, None, None] * delta, axis=2) / length - 1.0
        )
        acceptable = np.max(np.abs(strain), axis=1) <= 0.185
        lo = np.where(acceptable, factor, lo)
        hi = np.where(acceptable, hi, factor)
    # Smooth a lower envelope of the admissible amplitude. Thus a single
    # highly flexed tail cannot suppress the rest of the shot.
    lower = np.lib.stride_tricks.sliding_window_view(np.pad(lo, 3, mode="edge"), 7).min(
        axis=1
    )
    factor = np.convolve(np.pad(lower, 3, mode="edge"), np.ones(7) / 7, mode="valid")
    dynamic *= factor[:, None]
    for _ in range(12):
        motion = np.einsum("vik,tk->tvi", modes[..., :N_DYNAMIC], dynamic)
        velocity = np.diff(motion, axis=0) * 24
        acceleration = np.diff(velocity, axis=0) * 24
        correction = min(
            1.0,
            0.55 / max(1e-9, np.linalg.norm(velocity, axis=2).max()),
            5.0 / max(1e-9, np.linalg.norm(acceleration, axis=2).max()),
        )
        if correction >= 1.0:
            break
        padded = np.pad(dynamic, ((1, 1), (0, 0)), mode="edge")
        dynamic = 0.25 * (padded[:-2] + 2 * padded[1:-1] + padded[2:])
    else:
        dynamic *= correction
    return np.column_stack((dynamic, state[:, N_DYNAMIC:]))


def surface_geometry(faces):
    edges = np.linalg.norm(faces - np.roll(faces, 1, axis=1), axis=2).ravel()
    triangles = faces[:, [[0, 1, 2], [0, 2, 3]]]
    normals = np.cross(
        triangles[:, :, 1] - triangles[:, :, 0], triangles[:, :, 2] - triangles[:, :, 0]
    ).reshape(-1, 3)
    return edges, normals, np.linalg.norm(normals, axis=1)


def limit_posed_surface(poses, state):
    """Limit additional strain after fin deployment on the actual 3-D faces.

    A very short pectoral ray can sit almost edge-on to its neighbour at a
    hinge. A safe strain in the rest cage alone does not bound that posed
    membrane. Compare with the articulated base mesh at the very same time.
    All attachments receive the same continuous amplitude envelope.
    """
    rest = _mesh()[0]
    reference = [surface_geometry(placed(rest, p)) for p in poses]
    state = state.copy()

    def admissible(i, gain):
        q = state[i].copy()
        q[:N_DYNAMIC] *= gain
        pose = poses[i]
        skin = MaterialSkin(pose.spine, q)
        edge, normal, area = surface_geometry(placed(rest, replace(pose, spine=skin)))
        edge0, normal0, area0 = reference[i]
        # Exclude duplicate tip vertices and collapsed zero-area triangles.
        line = edge0 > 1e-5  # body lengths
        membrane = area0 > 1e-7  # double area, squared body lengths
        if np.max(np.abs(edge[line] / edge0[line] - 1.0)) > 0.184:
            return False
        if np.max(np.abs(area[membrane] / area0[membrane] - 1.0)) > 0.28:
            return False
        # A positive dot product preserves the winding of the posed sheet.
        dot = np.einsum("ij,ij->i", normal[membrane], normal0[membrane])
        return bool(np.all(dot > 0.05 * area0[membrane] ** 2))

    # Calibrated ray dimensions belong to one fish for the whole shot.
    while not all(admissible(i, 0.0) for i in range(len(poses))):
        state[:, N_DYNAMIC:] *= 0.5
        if np.max(np.abs(state[:, N_DYNAMIC:])) < 1e-8:
            state[:, N_DYNAMIC:] = 0.0
            break
    gains = np.ones(len(poses))
    for i in range(len(poses)):
        if admissible(i, 1.0):
            continue
        lo, hi = 0.0, 1.0
        for _ in range(8):
            mid = 0.5 * (hi + lo)
            if admissible(i, mid):
                lo = mid
            else:
                hi = mid
        gains[i] = lo
    for _ in range(6):
        lower = np.lib.stride_tricks.sliding_window_view(
            np.pad(gains, 2, mode="edge"), 5
        ).min(axis=1)
        gains = np.convolve(np.pad(lower, 2, mode="edge"), np.ones(5) / 5, mode="valid")
        failing = [i for i, gain in enumerate(gains) if not admissible(i, gain)]
        if not failing:
            break
        gains[failing] *= 0.5
    else:
        raise ValueError(
            "Additional material deformation would invert or overstretch a fin"
        )
    state[:, :N_DYNAMIC] *= gains[:, None]
    return state


def fit_skin(poses, cameras, iterations=8):
    """Estimate coupled elastic modes from measurable contours; return posed skins."""
    data = json.loads(MASKS.read_text())
    if len(poses) != len(cameras) or len(data["frames"]) != len(poses):
        raise ValueError("Expected the full, synchronous reference and model sequence")
    size = (data["width"], data["height"])
    samples = []
    for pose, cam, row in zip(poses, cameras, data["frames"]):
        if abs(pose.t - row["t"]) > 1 / 240:
            raise ValueError("Skin observations and poses must share the 24 fps clock")
        if row["visibility"] not in ("clear", "cropped") or not row["polygons"]:
            samples.append(None)
            continue
        mask = reference_mask(row, size)
        geometry = projected_modes(
            pose, cam, np.array(size) / SENSOR, row["part_confidence"]
        )
        samples.append((geometry, mask, perimeter(mask), row["confidence"]))
    state = np.zeros((len(poses), N_MODES))
    prior = np.full(N_MODES, 7.5)
    speed = np.full(N_DYNAMIC, 24.0)
    inertia = np.full(N_DYNAMIC, 85.0)
    for _ in range(iterations):
        hess = np.broadcast_to(
            np.diag(prior**2 + 2.0), (len(poses), N_MODES, N_MODES)
        ).copy()
        rhs = -state * prior**2
        for i, item in enumerate(samples):
            if item is None:
                continue
            geometry, mask, rim, confidence = item
            h, g = normal_equations(geometry, mask, rim, state[i], confidence)
            hess[i] += h
            rhs[i] += g
        dynamic = slice(0, N_DYNAMIC)
        static = slice(N_DYNAMIC, N_MODES)
        step = np.zeros_like(state)
        step[:, dynamic] = smooth_solve(
            hess[:, dynamic, dynamic],
            rhs[:, dynamic],
            state[:, dynamic],
            speed,
            inertia,
        )
        coupled = rhs[:, static] - np.einsum(
            "tij,tj->ti", hess[:, static, dynamic], step[:, dynamic]
        )
        step[:, static] = np.linalg.solve(
            hess[:, static, static].sum(axis=0), coupled.sum(axis=0)
        )
        state = np.clip(state + 0.72 * step, -1.0, 1.0)
    state = limit_posed_surface(poses, limit_material(state))
    skins = [MaterialSkin(p.spine, q) for p, q in zip(poses, state)]
    fork_speed = np.gradient(
        np.stack([skin.tail_position for skin in skins]), [p.t for p in poses], axis=0
    )
    return [
        replace(p, spine=replace(skin, fork_velocity=v))
        for p, skin, v in zip(poses, skins, fork_speed)
    ]
