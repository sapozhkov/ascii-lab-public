"""Refine pan, tilt, bank and focal length against both boundaries of the visible skin."""

import json

import cv2
import numpy as np

from .body import paint_body
from .registration import CameraView, CROP, HEIGHT, SCENE_HEIGHT, SENSOR, WIDTH, smooth_solve
from .model import unit
from .overlay import MASKS, reference_mask, mask_in_source


def body_silhouette(pose, cam):
    plate = np.zeros((SCENE_HEIGHT, WIDTH, 4), np.uint8)
    paint_body(plate, phase=pose.phase, amplitude=pose.amplitude, turn_bend=pose.bend,
               jaw_open=pose.jaw_open, spine=pose.spine, pectoral=pose.pectoral,
               depth_axes=pose.axes @ unit(cam.location - pose.center),
               project=cam.body_projection(pose))
    return plate[:, :, 3] > 127


def refine_camera(poses, cameras):
    data = json.loads(MASKS.read_text())
    size = (data["width"], data["height"])
    masks = data["frames"]
    segments = []

    def field(mask):
        return cv2.distanceTransform(1 - mask, cv2.DIST_L2, 5) - cv2.distanceTransform(
            mask, cv2.DIST_L2, 5
        )

    def edge(mask):
        pts = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0]
        pts = np.vstack(pts)[:, 0]
        pts = pts[(pts[:, 0] > 3) & (pts[:, 0] < size[0] - 4)]
        return pts[np.linspace(0, len(pts) - 1, 140).astype(int)].astype(float)

    for pose, cam, src in zip(poses, cameras, masks):
        if src["visibility"] not in ("clear", "cropped"):
            segments.append(None)
            continue
        before = mask_in_source(body_silhouette(pose, cam), size, HEIGHT)
        after = reference_mask(src, size)
        pivot = (cam.project(pose.center) + [0, CROP]) / SENSOR * size
        segments.append((edge(before), field(after), edge(after), field(before), pivot))

    def interp(image, points):
        x = np.clip(points[:, 0], 0, size[0] - 1.001)
        y = np.clip(points[:, 1], 0, size[1] - 1.001)
        i, j = x.astype(int), y.astype(int)
        a = x - i
        b = y - j
        return (1 - b) * ((1 - a) * image[j, i] + a * image[j, i + 1]) + b * (
            (1 - a) * image[j + 1, i] + a * image[j + 1, i + 1]
        )

    def residual(i, state):
        if segments[i] is None:
            return np.zeros(280)
        points, target, rim, source, origin = segments[i]
        delta = state[:2] * 35
        mag = np.exp(state[2])
        cs, sn = np.cos(state[3]), np.sin(state[3])
        spin = np.array([[cs, sn], [-sn, cs]])
        fwd = np.einsum("ni,ij->nj", points - origin, spin) * mag + origin + delta
        rev = np.einsum("ni,ij->nj", rim - origin - delta, spin.T) / mag + origin
        a = interp(target, fwd)
        b = interp(source, rev) * mag
        return np.r_[np.maximum(a, -2) * 1.4, np.maximum(b, -2) * 0.85]

    x = np.zeros((len(poses), 4))
    ids = np.eye(4)
    for j in range(11):
        v = np.stack([residual(i, state) for i, state in enumerate(x)])
        jac = (
            np.stack(
                [
                    np.stack([residual(i, state + 0.003 * d) for i, state in enumerate(x)]) - v
                    for d in ids
                ],
                axis=-1,
            )
            / 0.003
        )
        w = (1.0 + (v / 3.5) ** 2) ** -0.5
        H = np.einsum("nij,nil,ni->njl", jac, jac, w) + np.diag([180.0, 180.0, 600.0, 1300.0])
        G = -np.einsum("nij,ni,ni->nj", jac, v, w) - x * [160.0, 160.0, 580.0, 1280.0]
        dx = smooth_solve(
            H, G, x, np.array([65.0, 65.0, 140.0, 230.0]), np.array([370.0, 370.0, 700.0, 1400.0])
        )
        x += np.clip(dx, -0.08, 0.08) * 0.7
        x[:, 3] = np.clip(x[:, 3], -0.22, 0.22)
    result = []
    for pose, cam, state in zip(poses, cameras, x):
        center = cam.project(pose.center)
        target = center + state[:2] * 35 * SENSOR / size
        f = cam.focal * np.exp(state[2])
        look = cam.look
        for _ in range(4):
            right = unit(np.cross(look, [0.0, 0.0, 1.0]))
            up = np.cross(right, look)
            cs, sn = np.cos(state[3]), np.sin(state[3])
            right, up = cs * right + sn * up, cs * up - sn * right
            trial = CameraView(cam.location, right, up, look, f)
            error = trial.project(pose.center) - target
            look = unit(look + (error[0] * right - error[1] * up) / f)
        right = unit(np.cross(look, [0.0, 0.0, 1.0]))
        up = np.cross(right, look)
        result.append(CameraView(cam.location, cs * right + sn * up, cs * up - sn * right, look, f))
    return result


def track_crossing(poses, cameras):
    """Track the bait ball while it hides the skull that normally guides the camera.

    Fit actual pan/tilt to the relative positions of two simulated objects.
    The diver can track a moving subject without displacing either swimmer.
    The visible edge of the school also constrains magnification in the gap.
    """
    from .observations import load_track
    from .shoal_fit import _measurements

    rows = json.loads(MASKS.read_text())["frames"]
    boxes, right_clipped = _measurements()
    marks = load_track()
    n = len(poses)
    state = np.zeros((n, 3))
    hessian = np.broadcast_to(np.diag([0.3, 0.3, 2.0]), (n, 3, 3)).copy()
    gradient = np.zeros_like(state)
    native = np.array([436.0, 779.0]) / SENSOR
    anchors = []
    prey = next((p.prey for p in poses if p.prey >= 0), -1)
    for i, (pose, cam, mask, box, mark) in enumerate(zip(poses, cameras, rows, boxes, marks)):
        anchors.append(pose.center)
        if mask["visibility"] not in ("hidden", "occluded") or right_clipped[i]:
            hessian[i] += np.diag([40.0, 40.0, 48.0])
            continue
        school = cam.project(pose.school[np.arange(len(pose.school)) != prey])
        low, high = np.quantile(school, [0.01, 0.99], axis=0)
        edges = box.reshape(2, 2) * SENSOR - [0.0, CROP]
        # Pan about the observable school centre. A zoom centred on the hidden
        # skull otherwise shifts the school when the permitted lens change saturates.
        center = (low + high) / 2
        depth = np.median((pose.school - cam.location) @ cam.look)
        ray = (
            cam.look
            + (center[0] - SENSOR[0] / 2) * cam.right / cam.focal
            - (center[1] - cam.principal_y) * cam.up / cam.focal
        )
        anchors[-1] = cam.location + depth * ray
        pairs = [
            (low, edges[0], 1.0),
            (high, edges[1], 1.0),
            (center, edges.mean(axis=0), 6.0 if mark.head is None else 2.0),
        ]
        for k, (key, local) in enumerate(
            ((mark.head, [0.285, 0, 0]), (mark.mid, [-0.025, 0, 0]), (mark.peduncle, [-0.335, 0, 0]))
        ):
            if key is not None:
                uv = cam.body_projection(pose)(pose.spine.deform(np.asarray(local)))
                pairs.append((uv, key * SENSOR - [0.0, CROP], 1.45 * mark.point_confidence[k]))
        for current, target, weight in pairs:
            jac = np.column_stack((np.eye(2), (current - center) * native / 100.0))
            hessian[i] += weight * (jac.T @ jac)
            gradient[i] += weight * jac.T @ ((target - current) * native)
    state = smooth_solve(hessian, gradient, state, np.array([1.0, 1.0, 3.0]), np.array([3.5, 3.5, 15.0]))
    result = []
    for cam, anchor, fit in zip(cameras, anchors, state):
        target = cam.project(anchor) + fit[:2] / native
        focal = cam.focal * np.exp(np.clip(fit[2] / 100.0, -0.10, 0.10))
        right, up, look = cam.right, cam.up, cam.look
        for _ in range(4):
            trial = CameraView(cam.location, right, up, look, focal)
            dx, dy = trial.project(anchor) - target
            look = unit(look + (dx * right - dy * up) / focal)
            right = unit(cam.right - look * (cam.right @ look))
            up = np.cross(right, look)
        result.append(CameraView(cam.location, right, up, look, focal))
    return result
