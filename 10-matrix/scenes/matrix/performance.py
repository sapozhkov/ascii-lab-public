"""Retarget optical motion capture to the three suits and their attached glyphs."""

from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from scenes.matrix import alive, model, render, staged_reveal
from scenes.matrix.agent_mesh import hand_prop

# Each group defines a measured rigid segment, its marker pivot and the matching
# pivot (metres) on the tailored figure. Source right maps to model-local -X.
GROUPS = [
    ("hips", "LFWT RFWT LBWT RBWT", "LFWT RFWT LBWT RBWT", (0, 0.92, 0.01)),
    ("chest", "CLAV STRN C7 T10 RBAC", "CLAV C7", (0, 1.49, 0.01)),
    ("head", "LFHD RFHD LBHD RBHD", "LFHD RFHD LBHD RBHD", (0, 1.77, 0.0)),
]
for side, sign in (("L", 1), ("R", -1)):
    for bone, cluster, anchor, pivot in (
        ("thigh", "THI KNE", "KNE", (0.103, 0.49, -0.02)),
        ("shin", "KNE SHN ANK", "ANK", (0.108, 0.10, 0.01)),
        ("upper", "SHO UPA ELB", "SHO", (0.197, 1.45, 0.01)),
        ("fore", "ELB FRM WRA WRB", "ELB", (0.27, 1.18, 0.045)),
        ("hand", "WRA WRB FIN", "WRA WRB", (0.255, 0.89, -0.052)),
    ):
        markers = [side + k for k in cluster.split()]
        if bone == "thigh":
            markers.insert(0, side + "FWT")
        GROUPS.append(
            (
                side + bone,
                " ".join(markers),
                " ".join(side + k for k in anchor.split()),
                (sign * pivot[0], *pivot[1:]),
            )
        )


def ramp(value, low, high):
    return staged_reveal.smooth((value - low) / (high - low))


def skin_weights(points):
    x, y, _ = points.T
    arm_edge = np.interp(
        y, [0.70, 1.04, 1.22, 1.45, 1.53], [0.205, 0.204, 0.192, 0.158, 0.147]
    )
    arm = ramp(abs(x), arm_edge - 0.010, arm_edge + 0.027)
    arm *= ramp(y, 0.68, 0.73) * (1 - ramp(y, 1.44, 1.534))
    head = ramp(y, 1.53, 1.616)
    chest = ramp(y, 0.97, 1.34)
    torso = ramp(y, 0.79, 0.99)
    knee = ramp(y, 0.38, 0.59)
    leg = (1 - torso) * (1 - arm) * ramp(y, 0.11, 0.30)
    arm_upper = ramp(y, 1.11, 1.23)
    wrist = ramp(y, 0.846, 0.935)
    weights = {
        "hips": (1 - arm) * torso * (1 - chest) * (1 - head),
        "chest": (1 - arm) * torso * chest * (1 - head),
        "head": head,
    }
    for side, mask in (("L", x >= 0), ("R", x < 0)):
        weights[side + "thigh"] = leg * mask * knee
        weights[side + "shin"] = leg * mask * (1 - knee)
        weights[side + "upper"] = arm * mask * arm_upper
        weights[side + "fore"] = arm * mask * (1 - arm_upper) * wrist
        weights[side + "hand"] = arm * mask * (1 - arm_upper) * (1 - wrist)
    return weights


@lru_cache(maxsize=6)
def bind(number, prop_side=0):
    _, x, z, scale, yaw = model.POSES[number - 1]
    mesh = model.figure_meshes()[number - 1]
    local = alive.yaw_rotate(mesh.vertices - (x, 0, z), -yaw) / scale
    normals = alive.yaw_rotate(mesh.normals, -yaw)
    weights = skin_weights(local)
    if prop_side:
        palm_region = (
            (prop_side * local[:, 0] > 0.225)
            & (local[:, 1] > 0.78)
            & (local[:, 1] < 0.82)
        )
        palm = np.median(local[palm_region], axis=0)
        body_count = len(local)
        mesh = hand_prop(
            mesh,
            palm,
            prop_side,
            lambda points: alive.yaw_rotate(points, yaw) * scale + (x, 0, z),
            model.GLASSES,
            model.SUIT,
        )
        extra = alive.yaw_rotate(mesh.vertices[body_count:] - (x, 0, z), -yaw) / scale
        local = np.vstack((local, extra))
        normals = np.vstack(
            (normals, alive.yaw_rotate(mesh.normals[body_count:], -yaw))
        )
        holding_hand = "Rhand" if prop_side < 0 else "Lhand"
        # Every point on the prop follows the full palm rotation, including its tip.
        for name, original in weights.items():
            weights[name] = np.concatenate(
                (original, np.full(len(extra), float(name == holding_hand)))
            )
    groups = []
    for name, _, _, pivot in GROUPS:
        w = weights[name]
        indices = np.flatnonzero(w > 0)
        groups.append((indices, w[indices, None], local[indices] - pivot))
    return mesh, local, normals, groups


@lru_cache(maxsize=3)
def motion(name):
    with np.load(Path(__file__).with_name(name + ".npz")) as file:
        times = file["t"]
        markers = file["xyz"].astype(float) * (-1, 1, -1)
        labels = [str(k).split(":")[-1] for k in file["marker_names"]]
    # Symmetric three-sample filter removes optical noise without delaying a joint.
    padded = np.pad(markers, ((1, 1), (0, 0), (0, 0)), mode="edge")
    markers = (padded[:-2] + 2 * padded[1:-1] + padded[2:]) * 0.25
    if name == "look":
        # Mirror the performance so the right agent turns toward the viewpoint.
        sides = {"L": "R", "R": "L"}
        opposite = [sides.get(k[0], k[0]) + k[1:] for k in labels]
        markers = markers[
            :, [labels.index(k) if k in labels else i for i, k in enumerate(opposite)]
        ]
        markers[..., 0] *= -1

    def indices(names):
        return [labels.index(k) for k in names.split()]

    groups = [(indices(cluster), indices(anchor)) for _, cluster, anchor, _ in GROUPS]
    feet = markers[:, indices("LHEE RHEE LTOE RTOE")].mean(axis=1)
    markers -= (feet - feet[:1])[:, None, :]
    # A shorter stance permits a smaller lateral weight transfer before the
    # centre of mass passes the planted shoe. Keep shoulder and head excursions.
    ankles = markers[0, indices("LANK RANK"), 0]
    span_ratio = 0.216 / abs(ankles[1] - ankles[0])
    pelvis_x = markers[:, groups[0][1], 0].mean(axis=1)
    markers[..., 0] -= ((1 - span_ratio) * (pelvis_x - pelvis_x[0]))[:, None]
    return times, markers, groups


def sample(track, time):
    times, markers, _ = track
    frame = np.interp(time, times, np.arange(len(times)))
    lo = int(frame)
    return markers[lo] + (frame - lo) * (
        markers[min(lo + 1, len(times) - 1)] - markers[lo]
    )


def segment_turn(rest, current, amplitude):
    # Least-squares rotation of the measured marker cluster, without scale or reflection.
    u, _, vt = np.linalg.svd((rest - rest.mean(0)).T @ (current - current.mean(0)))
    if np.linalg.det(u @ vt) < 0:
        u[:, -1] *= -1
    rotation = u @ vt
    if amplitude == 1:
        return rotation
    angle = np.arccos(np.clip((np.trace(rotation) - 1) * 0.5, -1, 1))
    if angle < 1e-7:
        return np.eye(3)
    axis = (rotation - rotation.T) / (2 * np.sin(angle))
    return (
        np.eye(3)
        + np.sin(amplitude * angle) * axis
        + (1 - np.cos(amplitude * angle)) * (axis @ axis)
    )


@lru_cache(maxsize=7)
def perform(
    number, name, elapsed, start=0.0, body_gain=None, head_gain=None, prop_side=0
):
    mesh, local, normals, groups = bind(number, prop_side)
    track = motion(name)
    if elapsed <= start:
        return mesh
    ref, now = sample(track, start), sample(track, elapsed)
    moved = local.copy()
    facing = normals.copy()
    # The actor scans across a wide space. Preserve the coordination and timing
    # of that scan while fitting its excursion to an agent in a narrow corridor.
    if body_gain is None:
        body_gain = 0.43 if name == "look" else 1.0
    parents = {}
    for spec, (indices, weight, offset), (cluster, anchor) in zip(
        GROUPS, groups, track[2]
    ):
        bone, _, _, pivot = spec
        amplitude = head_gain if bone == "head" and head_gain is not None else body_gain
        pivot = np.asarray(pivot)
        rotation = segment_turn(ref[cluster], now[cluster], amplitude)
        shift = amplitude * (now[anchor] - ref[anchor]).mean(0)
        # Join adjacent segments at the target actor's joints. Raw world-space
        # marker translations would stretch the neck and sleeve on a shorter rig.
        joint = pivot
        if bone == "chest":
            parent, joint = "hips", np.array((0, 1.06, 0.01))
        elif bone == "head":
            parent, joint = "chest", np.array((0, 1.58, 0.015))
        elif bone.endswith("upper"):
            parent = "chest"
        elif bone.endswith("fore"):
            parent = bone[0] + "upper"
        elif bone.endswith("hand"):
            parent = bone[0] + "fore"
        else:
            parent = None
        if parent:
            base, parent_rotation, parent_shift = parents[parent]
            attached = parent_shift + (joint - base) @ (parent_rotation - np.eye(3))
            attached += (pivot - joint) @ (rotation - np.eye(3))
            # The shoulder girdle can glide over the ribs independently of the arm.
            shift = (
                0.75 * attached + 0.25 * shift if bone.endswith("upper") else attached
            )
        parents[bone] = pivot, rotation, shift
        moved[indices] += weight * (
            np.einsum("ij,jk->ik", offset, rotation) - offset + shift
        )
        n = normals[indices]
        facing[indices] += weight * (np.einsum("ij,jk->ik", n, rotation) - n)
    _, x, z, scale, yaw = model.POSES[number - 1]
    facing /= np.maximum(1e-10, np.linalg.norm(facing, axis=1, keepdims=True))
    world = alive.yaw_rotate(moved, yaw) * scale + (x, 0, z)
    world[local[:, 1] < 0.11] = mesh.vertices[local[:, 1] < 0.11]
    return replace(mesh, vertices=world, normals=alive.yaw_rotate(facing, yaw))


class HumanReel(alive.AliveReel):
    def __init__(self, width, closer=True):
        super().__init__(width)
        self.closer = closer

    def view(self, t, angle=0):
        return self.pose_view(min(t, 4.85 + float(motion("look")[0][-1])), angle)

    @lru_cache(maxsize=2)
    def pose_view(self, t, angle):
        poses = performance(t)
        return render.make_view(
            t,
            self.width,
            self.scene_height,
            angle,
            poses + alive.cables(),
            rest_meshes=model.figure_meshes(),
            focal_ratio=2.05 if self.closer and t >= 4.75 else 1.0,
        )

    def plan(self, view):
        stages, exposure, ink = super().plan(view)
        actor = view.figure > 0
        nx, ny, nz = view.normal[actor].T
        light = np.maximum(0, -0.56 * nx + 0.47 * ny - 0.68 * nz)
        material = view.material[actor]
        # One soft side light models the sleeve and jaw as the actor turns.
        gain = 0.73 + 0.64 * light
        gain *= np.where(material == model.GLASSES, 0.45, 1.0)
        gain *= np.where(material == model.SHIRT, 1.26, 1.0)
        exposure[actor] *= gain
        stages.optical_exposure[actor] *= 1.3 + 0.55 * light
        # Carry the last patch down the cut of the jacket. The closer camera
        # otherwise exposes the rectangular mask used on the distant figure.
        centre = view.figure == 1
        _, x, z, scale, yaw = model.POSES[0]
        local = alive.yaw_rotate(view.material_point[centre] - (x, 0, z), -yaw) / scale
        across, height, depth = local.T
        width = 0.043 + 0.044 * ramp(height, 1.12, 1.47)
        seam = 0.024 + 0.33 * (height - 1.25)
        lapel = np.exp(
            -(((across - seam) / width) ** 2) - ((height - 1.29) / 0.23) ** 4
        )
        limit = 3.04 + 5.25 * lapel * ramp(-depth, 0.035, 0.095)
        stages.fill[centre] = np.minimum(stages.fill[centre], limit)
        return stages, exposure, ink

    def code(self, view, t, glyph, exposure, ink_gain, stream_sample=None):
        code = super().code(view, t, glyph, exposure, ink_gain, stream_sample)
        skin = view.material == model.SKIN
        nx, ny, nz = view.normal[skin].T
        light = np.maximum(0, -0.56 * nx + 0.47 * ny - 0.68 * nz)
        code[skin] += (11 + 33 * light)[:, None] * (0.22, 1, 0.46)
        # The line of the lenses gives the gaze a stable direction between glyphs.
        lenses = (view.material == model.GLASSES) & (view.point[..., 1] > 1.57)
        code[lenses] *= 0.27
        return code


def performance(t):
    return tuple(
        perform(i, name, float(np.clip(t - start, 0, motion(name)[0][-1])))
        for i, name, start in (
            (1, "quiet", 2.1),
            (2, "standing", 2.85),
            (3, "look", 4.85),
        )
    )


class QuietReel(HumanReel):
    """The same corridor seen from one fixed viewpoint throughout the shot."""

    def light_figures(self, code, view, glyph, lead, t):
        for number, x, z, scale, yaw in model.POSES:
            actor = view.figure == number
            across, height, _ = (
                alive.yaw_rotate(view.material_point[actor] - (x, 0, z), -yaw) / scale
            ).T
            nx, ny, nz = view.normal[actor].T
            # One side of the coat catches light from the corridor. Along the
            # lapel it runs diagonally into the shoulder, leaving the waist dark.
            key = np.clip(-0.78 * nx + 0.33 * ny - 0.53 * nz, 0, 1)
            edge = np.clip(0.86 * nx + 0.24 * ny + 0.32 * nz, 0, 1)
            lapel = np.exp(-(((across + 0.07 + 0.55 * (height - 1.34)) / 0.085) ** 2))
            lapel *= np.exp(-(((height - 1.35) / 0.21) ** 4))
            upper = np.exp(-(((height - 1.46) / 0.145) ** 2))
            crease = np.exp(-(((np.abs(across) - 0.114) / 0.047) ** 2))
            crease *= 1 - ramp(height, 0.48, 0.88)
            material = view.material[actor]
            skin = material == model.SKIN
            light = key**1.5 * (0.38 + 0.62 * upper + 0.48 * skin + 0.59 * crease)
            light += 0.92 * lapel + edge**2 * (0.80 + 0.21 * skin)
            light *= np.where(material == model.GLASSES, 0.08, 1)
            # Group neighbouring marks into bright strands. A lower continuous
            # component lights the form between glyphs and feeds optical bloom.
            strand = 0.5 + 0.5 * np.cos(57 * across + 1.1 * np.sin(4 * height))
            field = light * (0.60 + 0.40 * strand)
            chest = np.exp(-(((height - 1.32) / 0.22) ** 4))
            if number == 2:
                # On the left breast the bright mark largely holds its position.
                field *= 1 + 0.14 * chest * np.sin(2.45 * t)
            else:
                # In the sampled shot a patch on each of these two coats travels
                # upwards briefly. The central patch crosses its window first.
                speed = 0.36 if number == 1 else 0.23
                width = 0.09 if number == 1 else 0.16
                cloth = chest * np.exp(-(((across + 0.04) / width) ** 4))
                crest = 0.5 + 0.5 * np.cos(27 * (height - speed * t) + 12 * across)
                field *= 1 + cloth * (0.65 * crest**3 - 0.16)
            code[actor] *= (0.53 + 1.00 * field)[:, None]
            emission = field * (125 + glyph[actor] * (95 + 133 * lead[actor]))
            code[actor] += emission[:, None] * (0.10, 1, 0.50)

    def light_corridor(self, code, view, glyph, t):
        x, y, z = np.moveaxis(view.point, -1, 0)
        wall = (view.figure == 0) & (np.abs(x) > 1.21) & (y > 0.04)
        wall &= (view.material != model.CEILING) & (view.surface != model.CABLE_SURFACE)
        height, depth = y[wall], z[wall]
        side = x[wall] > 0
        # Light is attached to clusters of vertical rows on successive bays.
        # Jamb faces that share a depth still have width across the corridor.
        run = depth + 0.75 * np.abs(x[wall])
        bundle = 0.5 + 0.5 * np.cos(6.21 * run + 1.18 * np.sin(2.7 * run) + 2.4 * side)
        split = 0.5 + 0.5 * np.cos(89 * run + 0.6 * np.sin(2.8 * height))
        patch = 0.5 + 0.5 * np.cos(3.9 * height + 1.8 * np.sin(3 * run) + 4.8 * run)
        # The last lit bay stands in front of the deep recess. Its bright rows
        # end there, leaving separation around the distant agent's shoulder.
        reach = 1 - ramp(depth, 7.25, 10.35)
        shaft = reach * bundle**3 * (0.09 + 0.91 * split**3) * (0.21 + 0.79 * patch)
        code[wall] *= (0.56 + 1.7 * shaft)[:, None]
        # Compact pockets throw a softer spill over a handful of bright cells.
        # Their centres stay still while the light varies slowly inside them.
        pools = np.zeros_like(height)
        lit_marks = np.zeros_like(height)
        for right, centre_z, centre_y, width, radius, phase, symbol in (
            (False, 3.99, 1.38, 0.090, 0.091, 0.0, "5"),
            (False, 5.13, 2.16, 0.080, 0.095, 1.3, "8"),
            (True, 4.41, 0.71, 0.125, 0.079, 2.6, "4"),
            (True, 5.62, 1.82, 0.095, 0.121, 3.9, "7"),
            (True, 7.31, 1.16, 0.140, 0.181, 5.2, "2"),
        ):
            spot = np.exp(
                -(((depth - centre_z) / (0.74 * width)) ** 2)
                - ((height - centre_y) / (0.83 * radius)) ** 2
            )
            pools += (side == right) * spot * (0.84 + 0.16 * np.sin(2.3 * t + phase))
            u = (depth - centre_z) / (3.2 * width) * (1 if right else -1) + 0.5
            v = (centre_y - height) / (1.45 * radius) + 0.5
            cell = (side == right) & (u >= 0) & (u < 1) & (v >= 0) & (v < 1)
            stamp = self.atlas[(render.GLYPHS + render.MARKS).index(symbol)]
            lit_marks[cell] += stamp[
                (v[cell] * render.CELL).astype(int), (u[cell] * render.CELL).astype(int)
            ]
        wall_ink = glyph[wall]
        light = (
            shaft * (54 + 230 * wall_ink)
            + pools * (66 + 165 * wall_ink)
            + 147 * lit_marks
        )
        code[wall] += light[:, None] * (0.10, 1, 0.52)

        floor = view.material == model.FLOOR
        across, depth = x[floor], z[floor]
        row = np.cos(20.4 * across + 0.32 * np.sin(5.7 * depth + 4 * across))
        lane = (0.5 + 0.5 * row) ** 3
        breaks = (
            0.5 + 0.5 * np.cos(5.8 * depth + 8.3 * across + 1.4 * np.sin(13 * across))
        ) ** 2
        path = (
            lane
            * breaks
            * ramp(1.0 - abs(across), 0, 0.34)
            * ramp(5.5 - depth, 0, 0.35)
        )
        threshold = np.exp(-(((depth - 5.32) / 0.080) ** 2)) * ramp(
            1.14 - abs(across), 0, 0.21
        )
        floor_ink = glyph[floor]
        code[floor] *= (0.64 + 1.0 * path)[:, None]
        lit_rows = (0.5 + 0.5 * np.cos(84 * across + np.sin(5.2 * depth))) ** 2
        light = path * (24 + 28 * lit_rows + 160 * floor_ink * lit_rows) + threshold * (
            57 + 173 * floor_ink
        )
        code[floor] += light[:, None] * (0.12, 1, 0.46)

    def plan(self, view):
        stages, exposure, ink = super().plan(view)
        stages.strength[view.figure > 0] *= 0.48
        wire = (view.surface == model.CABLE_SURFACE) & (view.point[..., 2] > 5)
        along = np.clip((view.point[wire, 0] + 1.34) / 1.40, 0, 1)
        stages.fill[wire] = 4.12 + 0.85 * along
        stages.trace[wire] = stages.fill[wire] - 0.14
        stages.strength[wire] = 0.64
        stages.optical_exposure[wire] = 0.70
        prop = (
            (view.figure > 0)
            & (view.material == model.GLASSES)
            & (view.material_point[..., 1] < 1.0)
        )
        stages.optical_exposure[prop] = 1.15
        exposure[wire] = 0.91
        ink[wire] = 56
        return stages, exposure, ink

    def code(self, view, t, glyph, exposure, ink_gain):
        actor = view.figure > 0
        stream_ink, lead = render.stream(view, t, self.atlas)
        # The glyphs occupy cells on the material. A short packet of light
        # moves through neighbouring rows; individual cells hold between passes.
        row = view.row[actor]
        column = view.column[actor] + 149 * view.column_key[actor]
        phase = view.phase[actor] + t * (0.82 * view.speed[actor])
        period = view.period[actor]
        age = np.mod(phase - row, period)
        packet = np.maximum(1.0 - age / (0.55 * view.tail[actor]), 0.0) ** 1.35
        cycle = np.floor((phase - row) / period).astype(np.int32)
        mark = render.hash_cells(column, row + 43 * cycle, 5914)
        mark = np.where(view.sticky[actor], render.hash_cells(column, row, 5914), mark)
        held = self.atlas[
            mark % len(self.atlas), view.atlas_y[actor], view.atlas_x[actor]
        ]
        stream_ink[actor] = held
        lead[actor] = packet
        glyph = glyph.copy()
        glyph[actor] = held
        code = super().code(view, t, glyph, exposure, ink_gain, (stream_ink, lead))
        self.light_figures(code, view, glyph, lead, t)
        self.light_corridor(code, view, glyph, t)
        # The dark prop catches a narrow reflection through the green texture.
        prop = (
            (view.figure > 0)
            & (view.material == model.GLASSES)
            & (view.material_point[..., 1] < 1.0)
        )
        nx, ny, nz = view.normal[prop].T
        bevel = np.clip(-0.85 * nx + 0.27 * ny - 0.45 * nz, 0, 1)
        code[prop] += (14 + bevel**3 * (46 + 30 * glyph[prop]))[:, None] * (
            0.2,
            1,
            0.51,
        )
        # Keep the first lettered surfaces in shadow. Faces reach their key light
        # just before the lower coat and trousers, with a hold at the end.
        height = view.material_point[actor, 1]
        onset = 0.45 * (1 - ramp(height, 0.6, 1.7))
        elapsed = t - onset
        level = 0.24 + 0.23 * ramp(elapsed, 0.6, 4.9) + 0.53 * ramp(elapsed, 4.8, 7.75)
        code[actor] *= level[:, None]
        wire = (view.surface == model.CABLE_SURFACE) & (view.point[..., 2] > 5)
        along = np.clip((view.point[wire, 0] + 1.34) / 1.40, 0, 1)
        # Unevenly lit marks sit on the cable jacket. Its lower edge and
        # the gaps between marks remain visible against the vertical rain.
        facet = np.clip(0.55 * view.normal[wire, 1] - 0.65 * view.normal[wire, 2], 0, 1)
        grain = 0.5 + 0.5 * np.cos(62 * along + 2.6 * np.sin(17 * along))
        glint = (30 + 62 * grain**2 + 22 * glyph[wire]) * (0.32 + 0.68 * facet)
        code[wire] += glint[:, None] * (0.24, 1, 0.48)
        # The brightest strokes bleed into their neighbours before the narrower
        # bloom in finish_image. Keep the portal recess and unlit facets black.
        highlights = np.clip((code[..., 1] - 68) * 1.10, 0, 255).astype(np.uint8)
        halo = Image.fromarray(highlights).filter(
            ImageFilter.GaussianBlur(self.width / 90)
        )
        code += np.asarray(halo)[..., None] * (0.11, 1.02, 0.49)
        return code

    @lru_cache(maxsize=2)
    def view(self, t, angle=0):
        camera_time = 1.85  # Settled wide composition of the original corridor.
        eye, _, _ = model.camera(camera_time)
        eye[0] += angle
        figures, rest_meshes = [], []
        # Start each performance at a different point in the optical recording.
        for pose, start, body_gain, head_gain in zip(
            model.POSES, (0.40, 6.30, 3.15), (0.23, 0.45, 0.34), (0.052, 0.082, 0.069)
        ):
            number, x, z, scale, yaw = pose
            prop_side = -1  # Each agent lowers the prop in his anatomical right hand.
            mesh = perform(
                number,
                "corridor-standing",
                start + t,
                start,
                body_gain,
                head_gain,
                prop_side,
            )
            rest_meshes.append(bind(number, prop_side)[0])
            origin = np.array((x, 0.0, z))
            sight = eye - (x, 1.716 * scale, z)
            target_yaw = np.arctan2(-sight[0], -sight[2])
            pitch = np.arctan2(sight[1], np.hypot(sight[0], sight[2]))
            # Share the resting direction between stance and neck. Only the small
            # captured variations remain over this pose once the shot begins.
            body_profile = np.radians((35, 55, 50)[number - 1])
            head_profile = np.radians((4, 11, 9)[number - 1])
            stance = target_yaw - body_profile - yaw
            vertices = alive.yaw_rotate(mesh.vertices - origin, stance) + origin
            normals = alive.yaw_rotate(mesh.normals, stance)
            neck = vertices[:, 1] > alive.NECK_BASE * scale
            vertices[neck], normals[neck] = alive.neck_space(
                vertices[neck],
                normals[neck],
                (number, x, z, scale, yaw + stance),
                (body_profile - head_profile, pitch),
            )
            figures.append(replace(mesh, vertices=vertices, normals=normals))
        return render.make_view(
            camera_time,
            self.width,
            self.scene_height,
            angle,
            tuple(figures) + alive.cables(diagonal_accent=True),
            rest_meshes=rest_meshes,
        )


if __name__ == "__main__":
    reel = QuietReel(540)
    path = render.ROOT / "artifacts/matrix/profile-flow/scene.mp4"
    path.parent.mkdir(parents=True, exist_ok=True)
    render.encode(
        path, reel.width, reel.height, 24, (reel.frame(i / 24) for i in range(216))
    )
