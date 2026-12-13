"""Original implicit solids for the suited figures, in metres with Y up."""

from dataclasses import dataclass
from itertools import product

import numpy as np

from .makehuman_head import fitted_head, vertex_normals


@dataclass(frozen=True)
class Mesh:
    name: str
    vertices: np.ndarray
    faces: np.ndarray
    normals: np.ndarray
    material: np.ndarray
    number: int


# Profile control points: height, cross-axis centre, depth centre, half-width,
# half-depth. The front of the figure points down -Z.
JACKET = (
    (0.810, 0, 0.013, 0.162, 0.116),
    (0.822, 0, 0.013, 0.175, 0.128),
    (0.885, 0, 0.015, 0.181, 0.132),
    (0.960, 0, 0.016, 0.178, 0.126),
    (1.055, 0, 0.015, 0.157, 0.115),
    (1.135, 0, 0.012, 0.148, 0.108),
    (1.225, 0, 0.006, 0.161, 0.120),
    (1.325, 0, 0.000, 0.185, 0.138),
    (1.403, 0, 0.002, 0.197, 0.132),
    (1.449, 0, 0.006, 0.198, 0.115),
    (1.478, 0, 0.007, 0.183, 0.102),
    (1.510, 0, 0.010, 0.137, 0.087),
    (1.549, 0, 0.009, 0.078, 0.070),
    (1.563, 0, 0.008, 0.058, 0.060),
)
SLEEVE = (
    (0.884, 0.254, -0.053, 0.033, 0.040),
    (0.900, 0.255, -0.050, 0.038, 0.046),
    (1.005, 0.268, -0.006, 0.042, 0.051),
    (1.088, 0.273, 0.027, 0.048, 0.058),
    (1.153, 0.272, 0.046, 0.046, 0.052),
    (1.197, 0.265, 0.048, 0.045, 0.054),
    (1.249, 0.256, 0.036, 0.052, 0.059),
    (1.337, 0.237, 0.015, 0.061, 0.067),
    (1.405, 0.219, 0.008, 0.067, 0.069),
    (1.450, 0.201, 0.006, 0.063, 0.070),
    (1.479, 0.188, 0.008, 0.051, 0.061),
    (1.502, 0.170, 0.010, 0.036, 0.045),
    (1.512, 0.154, 0.010, 0.020, 0.032),
)
TROUSER = (
    (0.067, 0.108, 0.001, 0.060, 0.070),
    (0.088, 0.109, 0.004, 0.063, 0.079),
    (0.121, 0.109, 0.009, 0.055, 0.070),
    (0.196, 0.109, 0.020, 0.052, 0.060),
    (0.325, 0.108, 0.026, 0.061, 0.075),
    (0.405, 0.106, 0.011, 0.059, 0.069),
    (0.484, 0.103, -0.012, 0.058, 0.068),
    (0.526, 0.103, -0.015, 0.063, 0.072),
    (0.620, 0.097, -0.004, 0.070, 0.081),
    (0.724, 0.093, 0.009, 0.081, 0.096),
    (0.811, 0.088, 0.013, 0.085, 0.109),
    (0.944, 0.078, 0.011, 0.082, 0.110),
)
HAND = (
    (0.736, 0.256, -0.073, 0.009, 0.014),
    (0.752, 0.258, -0.083, 0.015, 0.026),
    (0.788, 0.260, -0.085, 0.021, 0.034),
    (0.819, 0.260, -0.082, 0.024, 0.038),
    (0.851, 0.257, -0.071, 0.021, 0.030),
    (0.897, 0.253, -0.051, 0.019, 0.024),
)
# Sections run from the toe to the heel. Their height follows the vamp and instep.
SHOE = (
    (-0.198, 0, 0.031, 0.016, 0.016),
    (-0.188, 0, 0.032, 0.037, 0.020),
    (-0.156, 0, 0.039, 0.054, 0.027),
    (-0.105, 0, 0.047, 0.061, 0.036),
    (-0.065, 0, 0.057, 0.060, 0.048),
    (-0.016, 0, 0.069, 0.053, 0.061),
    (0.040, 0, 0.061, 0.047, 0.055),
    (0.070, 0, 0.054, 0.042, 0.048),
    (0.082, 0, 0.051, 0.033, 0.032),
)


def smooth_minimum(a, b, blend):
    overlap = np.maximum(blend - np.abs(a - b), 0) / blend
    return np.minimum(a, b) - overlap * overlap * blend * 0.25


def profile(x, y, z, rows, order=2, round_cap=0.003):
    height, cx, cz, rx, rz = np.asarray(rows).T
    px = abs(x - np.interp(y, height, cx))
    pz = abs(z - np.interp(y, height, cz))
    width = np.interp(y, height, rx)
    depth = np.interp(y, height, rz)
    cross = ((px / width) ** order + (pz / depth) ** order) ** (1 / order) - 1
    cross *= np.minimum(width, depth)
    cap = np.maximum(height[0] - y, y - height[-1])
    return -smooth_minimum(-cross, -cap, round_cap)


def body_axis(y):
    # The pelvis sits over the weight-bearing leg. The rib cage balances it.
    return np.interp(y, (0.58, 0.85, 1.03, 1.37, 1.565), (0, 0.021, 0.023, -0.009, 0))


def jacket_drape(x, y):
    # The front panels part below the fastening. The skirt curls over the hips.
    skirt = np.clip((1.12 - y) / 0.27, 0, 1)
    panel_edge = 0.011 + 0.095 * skirt
    channel = np.exp(-(((abs(x) - panel_edge) / 0.015) ** 2))
    return skirt * (0.011 * channel - 0.015 * np.exp(-((x / panel_edge) ** 2)))


def jacket_height(x, y):
    shoulder = np.clip((y - 1.25) / 0.21, 0, 1)
    return y - 0.066 * x * shoulder


def solids(x, y, z, variation):
    shoulders, ease, stride, swing = variation
    local_x = x - body_axis(y)
    # Cut away the two front quarters at the hem. The sides hang lower.
    front = np.clip((-z - 0.025) / 0.080, 0, 1)
    hem = 0.082 * front * np.exp(-((local_x / 0.089) ** 2))
    hem += 0.011 * (local_x / 0.17) ** 2
    tailored_y = jacket_height(local_x, y) - np.clip((0.99 - y) / 0.13, 0, 1) * hem
    jacket = profile(
        local_x / shoulders,
        tailored_y,
        z / ease + (z < 0) * jacket_drape(local_x, y),
        JACKET,
        2.18,
        0.007,
    )
    cloth = jacket
    skin = np.full_like(cloth, np.inf)
    for side in (-1, 1):
        # The elbows hang back. A small opposite arm swing separates both wrists.
        arm_y = y - side * 0.013
        wrist = np.clip((1.37 - arm_y) / 0.47, 0, 1)
        arm_z = z - side * swing * wrist
        arm_x = side * (x - body_axis(y) * (1 - wrist))
        sleeve = profile(arm_x, arm_y, arm_z, SLEEVE, 2.05, 0.004)
        cloth = smooth_minimum(cloth, sleeve, 0.020)
        hand = profile(arm_x, arm_y, arm_z, HAND, 2.05, 0.003)
        thumb = ((arm_x - 0.246) / 0.013) ** 2 + ((arm_y - 0.810) / 0.031) ** 2
        thumb = (np.sqrt(thumb + ((arm_z + 0.111) / 0.017) ** 2) - 1) * 0.014
        skin = np.minimum(skin, smooth_minimum(hand, thumb, 0.004))

        extension = np.clip((0.87 - y) / 0.70, 0, 1)
        leg_x = side * (x - body_axis(y) * (1 - extension))
        leg_z = z + side * stride * extension
        # Below the knee a pressed crease catches light on the front of the cloth.
        crease = 0.009 * np.exp(-(((leg_x - 0.105) / 0.020) ** 2))
        trouser = profile(leg_x, y, leg_z + (leg_z < 0) * crease, TROUSER, 2.08, 0.004)
        cloth = np.minimum(cloth, trouser)
        # Turn the toes slightly out. A thin leather sole contacts the floor.
        fx = side * x - 0.109 + 0.115 * leg_z
        upper = profile(fx, leg_z, y, SHOE, 2.15, 0.004)
        shoe_z, _, _, shoe_width, _ = np.asarray(SHOE).T
        sole_width = np.interp(leg_z, shoe_z, shoe_width)
        sole = np.maximum(abs(fx) - sole_width - 0.002, abs(y - 0.010) - 0.010)
        sole = np.maximum(sole, np.maximum(shoe_z[0] - leg_z, leg_z - shoe_z[-1]))
        cloth = np.minimum(cloth, smooth_minimum(upper, sole, 0.005))
    return cloth, skin


def field(x, y, z, variation):
    cloth, skin = solids(x, y, z, variation)
    return smooth_minimum(cloth, skin, 0.003)


def surface_material(point, variation, suit, skin, shirt, glasses):
    x, y, z = point.T
    cloth, body = solids(x, y, z, variation)
    material = np.where(body < cloth, skin, suit)
    arm_y = y - np.sign(x) * 0.013
    cuff = (arm_y > 0.883) & (arm_y < 0.898) & (abs(x) > 0.208) & (material == suit)
    return np.where(cuff, shirt, material).astype(np.int8)


# Each surface vertex averages the zero crossings of one intersected cell.
# Adjacent cells share the vertices used for the two triangles at a grid edge.
CUBE = np.array(list(product((0, 1), repeat=3)))
GRID_EDGES = np.array(
    [(i, i ^ axis) for axis in (1, 2, 4) for i in range(8) if not (i & axis)]
)


def surface(variation, step=0.010):
    axes = [
        np.arange(-0.3527, 0.36, step),
        np.arange(-0.0331, 1.89, step),
        np.arange(-0.3333, 0.32, step),
    ]
    shape = tuple(map(len, axes))
    coordinates = np.meshgrid(*axes, indexing="ij", sparse=True)
    values = field(*coordinates, variation).astype(np.float32)
    gradient = np.stack(np.gradient(values, step), axis=-1)
    signs = values < 0
    corner_signs = np.stack(
        [
            signs[a : shape[0] - 1 + a, b : shape[1] - 1 + b, c : shape[2] - 1 + c]
            for a, b, c in CUBE
        ],
        axis=-1,
    )
    crossing = corner_signs.any(axis=-1) & ~corner_signs.all(axis=-1)
    cells = np.stack(np.where(crossing), axis=-1)
    corners = cells[:, None, :] + CUBE[None, :, :]
    corner_values = values[tuple(corners.transpose(2, 0, 1))]
    corner_gradients = gradient[tuple(corners.transpose(2, 0, 1))]
    a, b = GRID_EDGES.T
    left, right = corner_values[:, a], corner_values[:, b]
    intersects = (left < 0) != (right < 0)
    fraction = np.divide(left, left - right, out=np.zeros_like(left), where=intersects)
    locations = CUBE[a] + (CUBE[b] - CUBE[a]) * fraction[:, :, None]
    count = intersects.sum(axis=1, keepdims=True)
    centers = (locations * intersects[:, :, None]).sum(axis=1) / count
    points = np.array([axis[0] for axis in axes]) + step * (cells + centers)
    normals = (
        corner_gradients[:, a]
        + (corner_gradients[:, b] - corner_gradients[:, a]) * fraction[:, :, None]
    )
    normals = (normals * intersects[:, :, None]).sum(axis=1)
    normals /= np.maximum(1e-8, np.linalg.norm(normals, axis=1, keepdims=True))

    cell_ids = np.full(crossing.shape, -1, dtype=np.int32)
    cell_ids[crossing] = np.arange(len(cells), dtype=np.int32)
    triangles = []
    axes_steps = np.eye(3, dtype=np.int32)
    for i in range(3):
        j, k = (i + 1) % 3, (i + 2) % 3
        edge = np.stack(np.where(np.diff(signs, axis=i)), axis=-1)
        assert np.all(edge[:, j] > 0) and np.all(edge[:, j] < shape[j] - 1)
        assert np.all(edge[:, k] > 0) and np.all(edge[:, k] < shape[k] - 1)
        quad = [
            cell_ids[tuple((edge - shift).T)]
            for shift in (
                axes_steps[j] + axes_steps[k],
                axes_steps[k],
                0,
                axes_steps[j],
            )
        ]
        assert all(np.min(corner) >= 0 for corner in quad)
        first, second, third, fourth = quad
        triangles.extend(
            (
                np.column_stack((first, second, third)),
                np.column_stack((first, third, fourth)),
            )
        )
    faces = np.concatenate(triangles)
    corner = points[faces]
    cross = np.cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0])
    reverse = (cross * normals[faces].mean(axis=1)).sum(axis=1) < 0
    faces[reverse] = faces[reverse, ::-1]
    return points, normals, faces


def jacket_front(x, y, variation):
    shoulders, ease, _, _ = variation
    heights, _, centers, widths, depths = np.asarray(JACKET).T
    section = jacket_height(x, y)
    width = np.interp(section, heights, widths) * shoulders
    depth = np.interp(section, heights, depths)
    arc = np.maximum(0, 1 - (abs(x) / width) ** 2.18) ** (1 / 2.18)
    return (
        np.interp(section, heights, centers) - depth * arc - jacket_drape(x, y)
    ) * ease


def tailoring(variation, suit, shirt, tie):
    # Each strip follows the convex breast. Its cross-section controls the roll
    # of folded cloth; the tie and shirt have continuous edges at any mesh pitch.
    vertices, triangles, materials = [], [], []

    def strip(rows, fractions, relief, material):
        start = len(vertices)
        heights, left_edge, right_edge = np.asarray(rows).T
        samples = np.unique(
            np.round(np.r_[heights, np.arange(heights[0], heights[-1], 0.008)], 6)
        )
        for y in samples:
            left = np.interp(y, heights, left_edge)
            right = np.interp(y, heights, right_edge)
            x = left + (right - left) * np.asarray(fractions)
            front = jacket_front(x, y, variation) - relief
            vertices.extend(zip(x + body_axis(y), np.full_like(x, y), front))
        columns = len(fractions)
        for row in range(len(samples) - 1):
            for column in range(columns - 1):
                a = start + row * columns + column
                b = a + columns
                triangles.extend(((a, b, b + 1), (a, b + 1, a + 1)))
                materials.extend((material, material))

    front = (
        (1.142, 0.003),
        (1.205, 0.017),
        (1.295, 0.035),
        (1.390, 0.053),
        (1.460, 0.068),
        (1.495, 0.063),
        (1.530, 0.048),
        (1.550, 0.043),
    )
    strip([(y, -w, w) for y, w in front], (0, 0.25, 0.5, 0.75, 1), 0.003, shirt)
    blade = (
        (1.149, 0.002),
        (1.205, 0.014),
        (1.290, 0.016),
        (1.390, 0.014),
        (1.470, 0.012),
        (1.491, 0.009),
        (1.514, 0.018),
        (1.528, 0.017),
    )
    strip(
        [(y, -w, w) for y, w in blade],
        (0, 0.52, 1),
        np.array((0.005, 0.009, 0.006)),
        tie,
    )
    for side in (-1, 1):
        # The abrupt inset near the top cuts the notch between lapel and collar.
        lapel = (
            (1.134, 0.003, 0.005),
            (1.208, 0.013, 0.038),
            (1.300, 0.032, 0.073),
            (1.392, 0.050, 0.105),
            (1.436, 0.061, 0.122),
            (1.442, 0.062, 0.100),
            (1.465, 0.064, 0.116),
            (1.492, 0.057, 0.106),
            (1.525, 0.046, 0.083),
            (1.542, 0.043, 0.062),
        )
        strip(
            [(y, side * a, side * b) for y, a, b in lapel],
            (0, 0.23, 0.75, 1),
            np.array((0.009, 0.018, 0.010, 0.005)),
            suit,
        )
        collar = (
            (1.475, 0.035, 0.037),
            (1.505, 0.012, 0.048),
            (1.535, 0.016, 0.046),
            (1.549, 0.023, 0.039),
        )
        strip(
            [(y, side * a, side * b) for y, a, b in collar],
            (0, 0.52, 1),
            np.array((0.012, 0.013, 0.009)),
            shirt,
        )
    points = np.asarray(vertices)
    faces = np.asarray(triangles, dtype=np.int32)
    corners = points[faces]
    normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    reverse = normal[:, 2] > 0
    faces[reverse] = faces[reverse, ::-1]
    return (
        points,
        vertex_normals(points, faces),
        faces,
        np.asarray(materials, dtype=np.int8),
    )


def tailored_mesh(number, x, z, scale, yaw, materials):
    variation = (
        (1.01, 1.05, 0.096, 0.056),
        (0.96, 0.94, 0.084, 0.035),
        (1.03, 0.99, 0.100, 0.067),
    )[number - 1]
    points, normals, faces = surface(variation)
    material = surface_material(points[faces].mean(axis=1), variation, *materials)
    suit, skin, shirt, glasses = materials
    for extra_points, extra_normals, extra_faces, extra_material in (
        tailoring(variation, suit, shirt, glasses),
        fitted_head(number, suit, skin, glasses),
    ):
        faces = np.concatenate((faces, extra_faces + len(points)))
        points = np.concatenate((points, extra_points))
        normals = np.concatenate((normals, extra_normals))
        material = np.concatenate((material, extra_material))
    cosine, sine = np.cos(yaw), np.sin(yaw)
    turn = np.array(((cosine, 0, sine), (0, 1, 0), (-sine, 0, cosine)))
    vertices = np.einsum("ij,kj->ik", points, turn) * scale + (x, 0, z)
    normals = np.einsum("ij,kj->ik", normals, turn)
    return Mesh(f"agent-{number}-tailored", vertices, faces, normals, material, number)


def hand_prop(mesh, palm, side, local_to_world, dark, edge):
    """A solid stage silhouette with a narrow bevel that catches corridor light."""
    outline = np.array(
        [
            (-0.43, -0.32),
            (1.43, -0.32),
            (1.62, -0.20),
            (1.62, 0.10),
            (0.32, 0.13),
            (0.10, 0.84),
            (-0.32, 0.84),
            (-0.17, 0.12),
            (-0.43, 0.08),
        ]
    )
    down = np.array((side * 0.56, -0.82, -0.27))
    down /= np.linalg.norm(down)
    across = np.cross(down, (1, 0, 0))
    across /= np.linalg.norm(across)
    normal = np.cross(down, across)
    rings = []
    for width, inset in ((-0.18, 0.92), (-0.12, 1.0), (0.12, 1.0), (0.18, 0.92)):
        uv = (outline - (0.1, 0.10)) * inset + (0.20, -0.34)
        rings.append(
            palm + 0.112 * (uv[:, :1] * down + uv[:, 1:] * across + width * normal)
        )
    n = len(outline)
    faces, materials = [], []
    for band in range(3):
        for i in range(n):
            j = (i + 1) % n
            a, b = band * n + i, band * n + j
            faces.extend(((a, b, b + n), (a, b + n, a + n)))
            materials.extend([edge if band != 1 else dark] * 2)
    # Vertex four sees both lobes of this concave outline.
    for i in (5, 6, 7, 8, 0, 1, 2):
        tri = (4, i, (i + 1) % n)
        faces.extend((tri[::-1], tuple(k + 3 * n for k in tri)))
        materials.extend((dark, dark))
    vertices = local_to_world(np.vstack(rings))
    faces = np.asarray(faces, dtype=np.int32)
    return Mesh(
        mesh.name,
        np.vstack((mesh.vertices, vertices)),
        np.vstack((mesh.faces, faces + len(mesh.vertices))),
        np.vstack((mesh.normals, vertex_normals(vertices, faces))),
        np.concatenate((mesh.material, materials)),
        mesh.number,
    )


def rasterize(
    mesh,
    eye,
    basis,
    focal,
    depth,
    normal,
    surface_id,
    material_ids,
    rest_attributes=None,
):
    """Project solid triangles with a shared perspective-correct Z buffer."""
    height, width = depth.shape
    camera = np.einsum("ij,jk->ik", mesh.vertices - eye, basis)
    camera_z = camera[:, 2]
    pixels = camera[:, :2] / camera_z[:, None] * (focal, -focal) + (
        width / 2,
        height / 2,
    )
    screen = pixels[mesh.faces]
    origin = screen[:, 0]
    edge_a, edge_b = (screen[:, 1:] - origin[:, None]).transpose(1, 2, 0)
    ax, ay = edge_a
    bx, by = edge_b
    determinant = ax * by - ay * bx

    left, top = np.floor(screen.min(axis=1)).astype(np.int32).T
    right, bottom = np.ceil(screen.max(axis=1)).astype(np.int32).T
    min_x, min_y = np.maximum(left, 0), np.maximum(top, 0)
    max_x, max_y = np.minimum(right, width), np.minimum(bottom, height)
    spans_x, spans_y = max_x - min_x, max_y - min_y
    offset_x, offset_y = np.meshgrid(np.arange(max(spans_x)), np.arange(max(spans_y)))
    to_x = min_x[:, None] + offset_x.ravel()
    to_y = min_y[:, None] + offset_y.ravel()
    valid = (to_x < max_x[:, None]) & (to_y < max_y[:, None])
    valid &= (abs(determinant) > 1e-10)[:, None]
    faces, sample = np.where(valid)
    px, py = to_x[faces, sample], to_y[faces, sample]
    cx, cy = (np.column_stack((px, py)) + 0.5 - origin[faces]).T
    b = (ax[faces] * cy - ay[faces] * cx) / determinant[faces]
    a = (cx * by[faces] - cy * bx[faces]) / determinant[faces]
    weights = np.column_stack((1 - a - b, a, b))
    inside = (weights >= -1e-7).all(axis=1)
    faces, px, py, weights = faces[inside], px[inside], py[inside], weights[inside]
    vertex = mesh.faces[faces]
    perspective_weights = weights / camera_z[vertex]
    distance = 1 / perspective_weights.sum(axis=1)
    nearer = distance < depth[py, px]
    px, py, faces = px[nearer], py[nearer], faces[nearer]
    distance, vertex = distance[nearer], vertex[nearer]
    perspective_weights = perspective_weights[nearer] * distance[:, None]
    pixel = px + py * width
    by_depth = np.argsort(distance, kind="stable")
    _, nearest = np.unique(pixel[by_depth], return_index=True)
    take = by_depth[nearest]
    px, py = px[take], py[take]
    direction = np.einsum(
        "ij,ijk->ik", perspective_weights[take], mesh.normals[vertex[take]]
    )
    normal[py, px] = direction / np.linalg.norm(direction, axis=1, keepdims=True)
    depth[py, px] = distance[take]
    surface_id[py, px] = material_ids[mesh.material[faces[take]]]
    if rest_attributes is not None:
        rest_mesh, rest_point, rest_normal = rest_attributes
        for target, source in (
            (rest_point, rest_mesh.vertices),
            (rest_normal, rest_mesh.normals),
        ):
            target[py, px] = np.einsum(
                "ij,ijk->ik", perspective_weights[take], source[vertex[take]]
            )
