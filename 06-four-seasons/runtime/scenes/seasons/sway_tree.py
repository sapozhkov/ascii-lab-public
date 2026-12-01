"""A forked deciduous tree with continuous wood and jointed foliage.

The crown guides set the composition. Below them, stems, shoots and leaves
are grown from connected nodes in three dimensions. The movement uses the
scene's wind and trunk sway. Branch buffeting and leaf torsion are separate
responses, following Tadrist et al. (2018), doi:10.1098/rsif.2018.0010.
Stiffness, damping, and leaf size are set for this shot.
"""

from __future__ import annotations

from math import cos, pi, sin, sqrt

import numpy as np

from .model import LEAVES, STEP, Scene, Simulation


# Waypoints in the composition at the crown guide's dimensions. The third
# coordinate gives depth from the trunk in metres. Positive depth is away.
LIMBS = (
    ("left_leader", "trunk", 0, .255, .019,
     ((328, 846, -.13), (323, 826, -.14), (322, 798, -.12), (317, 772, -.15),
      (307, 733, -.23), (301, 669, -.40), (286, 586, -.30), (268, 510, -.1),
      (234, 423, .3), (222, 331, .56), (207, 256, .68), (224, 198, .78))),
    ("west", "left_leader", 7, .108, .013,
     ((237, 589, -.18), (179, 549, -.21), (118, 540, -.13), (68, 526, -.52))),
    ("upper_west", "left_leader", 9, .070, .011,
     ((189, 440, .07), (155, 378, .15), (106, 342, .56))),
    ("lower_west", "left_leader", 6, .098, .011,
     ((248, 639, .3), (202, 642, .42), (145, 652, .72), (110, 623, .91))),
    ("inside_west", "left_leader", 8, .079, .012,
     ((277, 444, -1.24), (250, 383, -1.81), (261, 326, -2.18))),
    ("inner_fork", "trunk", 4, .158, .010,
     ((353, 727, -.22), (345, 680, -.35), (340, 631, -.63), (327, 575, -.83),
      (338, 526, -.97), (331, 461, -1.1))),
    ("lower_front", "inner_fork", 3, .097, .010,
     ((359, 651, -1.6), (315, 617, -2.55), (279, 636, -3.04), (264, 656, -3.18))),
    ("east", "trunk", 5, .156, .017,
     ((424, 623, -.01), (471, 570, .03), (519, 554, .14), (569, 513, .21),
      (629, 497, .41))),
    ("lower_east", "east", 2, .083, .011,
     ((524, 611, -.04), (570, 610, .13), (608, 581, .40))),
    ("mid_east", "east", 3, .071, .009,
     ((532, 504, -1.03), (558, 456, -1.16), (592, 414, -1.35))),
    ("upper_east", "trunk", 7, .118, .012,
     ((425, 445, .60), (477, 400, .90), (522, 342, 1.20), (571, 301, 1.46))),
    ("high_east", "trunk", 8, .077, .009,
     ((433, 337, -.47), (457, 278, -.60), (502, 235, -.38), (510, 199, -.33))),
    ("high_west", "trunk", 8, .074, .009,
     ((340, 320, 1.20), (307, 270, 1.75), (295, 215, 2.06), (312, 161, 2.20))),
    ("inside_front", "trunk", 6, .090, .011,
     ((383, 577, -1.09), (365, 512, -2.28), (350, 453, -2.61), (377, 395, -2.87))),
    ("inside_back", "trunk", 6, .100, .010,
     ((405, 577, 1.17), (462, 514, 2.35), (446, 454, 2.96), (494, 411, 3.15))),
    ("upper_front", "trunk", 9, .072, .009,
     ((360, 276, -.92), (366, 220, -1.45), (355, 176, -1.68))),
)

# Crown lobes share limbs. Their different depths keep the crown porous
# and give the central trunk glimpses of sky and light between branches.
# Each guide gives branch, centre (x, row, depth), width, height and gold mix.
FOLIAGE = (
    ("high_west", (305, 180, 2.55), 69, 61, .28),
    ("trunk", (381, 167, 1.28), 67, 57, .39),
    ("upper_front", (365, 192, -1.58), 66, 67, .41),
    ("trunk", (436, 191, 1.22), 70, 62, .57),
    ("left_leader", (237, 205, .62), 70, 66, .32),
    ("high_east", (496, 224, -.20), 71, 65, .66),
    ("high_west", (298, 254, 2.51), 82, 82, .33),
    ("upper_front", (383, 248, -1.12), 85, 77, .43),
    ("left_leader", (184, 281, .60), 63, 77, .21),
    ("high_east", (466, 308, -.71), 80, 79, .56),
    ("upper_east", (550, 302, 1.54), 73, 67, .73),
    ("upper_west", (117, 351, .53), 64, 71, .21),
    ("inside_west", (264, 348, -1.37), 92, 77, .44),
    ("trunk", (337, 329, .85), 76, 74, .46),
    ("inside_front", (365, 413, -2.69), 81, 83, .40),
    ("inner_fork", (300, 471, -.56), 76, 84, .34),
    ("upper_east", (514, 393, 1.52), 79, 81, .75),
    ("upper_east", (589, 377, 1.16), 64, 63, .76),
    ("upper_west", (140, 417, 1.17), 84, 73, .28),
    ("inside_west", (212, 431, -2.08), 86, 81, .37),
    ("inside_back", (464, 451, 2.82), 83, 79, .62),
    ("west", (99, 483, .28), 70, 75, .14),
    ("west", (125, 531, -.76), 90, 70, .29),
    ("left_leader", (220, 515, .57), 89, 76, .34),
    ("mid_east", (575, 466, -1.26), 80, 73, .75),
    ("mid_east", (629, 483, -.15), 58, 66, .80),
    ("inside_front", (367, 515, -2.53), 85, 66, .49),
    ("inside_back", (444, 538, 2.73), 77, 71, .69),
    ("lower_west", (119, 605, .93), 71, 64, .24),
    ("lower_west", (190, 647, .77), 79, 71, .38),
    ("lower_front", (247, 631, -2.89), 75, 68, .46),
    ("east", (565, 540, .74), 75, 61, .73),
    ("lower_east", (630, 553, .28), 63, 64, .88),
    ("lower_east", (551, 620, -.10), 76, 66, .91),
    ("lower_east", (481, 660, .52), 80, 53, .77),
    ("lower_front", (386, 634, -1.66), 61, 47, .62),
    ("inside_west", (203, 336, 1.03), 73, 76, .29),
    ("inside_front", (426, 322, -1.79), 74, 85, .43),
    ("trunk", (420, 434, -.10), 75, 85, .40),
    ("inside_back", (412, 556, 1.45), 74, 66, .56),
    ("lower_west", (105, 651, .65), 74, 60, .30),
    ("lower_west", (197, 667, .11), 62, 59, .37),
    ("left_leader", (270, 538, 1.07), 76, 70, .34),
    ("east", (479, 549, -.71), 77, 74, .75),
    ("lower_east", (604, 610, .85), 81, 65, .85),
)

LEAF_FACES = np.array(((0, 1, 2), (0, 2, 3)))
GOLDEN_ANGLE = pi * (3 - sqrt(5))
LIGHT_DIRECTION = np.array((-.53, -.45, .712))


def unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def frame(axis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    up = np.where((np.abs(axis[..., 2]) < .88)[..., None], (0., 0., 1.), (0., 1., 0.))
    right = unit(np.cross(axis, up))
    return right, np.cross(axis, right)


class Tree:
    foliage = FOLIAGE

    def __init__(self, scene: Scene, *, leaves=LEAVES):
        self.scene = scene
        self.leaves = leaves
        self.root = np.array(scene.trunk[0])
        crown_px = np.array([scene.camera.project(point) for point in scene.crown])
        self.crown_min = crown_px.min(axis=0)
        self.crown_scale = np.ptp(crown_px, axis=0) / (666, 644)
        self.rng = np.random.default_rng(171123)
        self.points = [self.root]
        self.parents = [0]
        self.node_orders = [0]
        self.flex = [0.]
        self.node_depths = [0]
        self.wood_points = []
        self.wood_nodes = []
        self.wood_colors = []
        self.leafy_twigs = []
        self.detaching_tips = []
        self._build_wood()
        limbs = self.limbs
        for name, guide, rx, rz, gold in self.foliage:
            self._build_lobe(limbs[name], self._world(*guide), rx, rz, gold)
        self._prepare_arrays()

    def _world(self, x: float, row: float, depth: float) -> np.ndarray:
        x = 352 + (x - 352) * self._crown_width(row)
        pixel = self.crown_min + (np.array((x, row)) - (26, 96)) * self.crown_scale
        return np.array(self.scene.camera.at_depth(pixel, self.root[1] + depth))

    @staticmethod
    def _crown_width(row: float) -> float:
        return float(np.interp(row, (110., 310., 415., 520., 665., 745.),
                               (.76, .82, .87, .98, 1.02, 1.)))

    def _extend(self, start: int, positions: list[np.ndarray],
                radii: list[float], order: int, flex: float, sides: int,
                *, curved: bool = False) -> list[int]:
        nodes = [start]
        targets = np.array([self.points[start], *positions])
        sections = 1
        if curved:
            sections = 10 if sides >= 20 else 4 if radii[0] > .15 else 2
            tangents = np.r_[targets[1:2] - targets[:1], .5 * (targets[2:] - targets[:-2]),
                            targets[-1:] - targets[-2:-1]]
            u = np.linspace(1 / sections, 1., sections)[None, :, None]
            arc = ((1 - 3*u**2 + 2*u**3) * targets[:-1, None] +
                   (3*u**2 - 2*u**3) * targets[1:, None] +
                   (u - 2*u**2 + u**3) * tangents[:-1, None] +
                   (u**3 - u**2) * tangents[1:, None])
            targets = np.r_[[self.points[start]], arc.reshape(-1, 3)]
            radii = np.interp(np.arange(len(targets)) / sections, np.arange(len(radii)), radii)
        distances = np.r_[0., np.cumsum(np.linalg.norm(np.diff(targets, axis=0), axis=1))]
        travel = distances / distances[-1]
        for point, weight in zip(targets[1:], np.diff(travel ** 2)):
            parent = nodes[-1]
            nodes.append(len(self.points))
            self.points.append(point)
            self.parents.append(parent)
            self.node_depths.append(self.node_depths[parent] + 1)
            self.node_orders.append(order)
            self.flex.append(flex * weight)
        self._tube(nodes, np.asarray(radii), sides)
        return nodes[::sections]

    def _tube(self, nodes: list[int], radii: np.ndarray, sides: int) -> None:
        positions = np.array([self.points[node] for node in nodes])
        tangents = unit(np.r_[positions[1:2] - positions[:1], positions[2:] - positions[:-2],
                               positions[-1:] - positions[-2:-1]])
        if sides == 2:
            # A tapered strip suffices for a twig that projects below one pixel.
            normal = unit(np.cross(tangents, (0., -1., 0.)))
            offsets = normal * radii[:, None]
            for i, (a, b) in enumerate(zip(nodes, nodes[1:])):
                first, second = offsets[i:i+2]
                self.wood_points.extend(((first, -first, second), (-first, -second, second)))
                self.wood_nodes.extend(((a, a, b), (a, b, b)))
                self.wood_colors.extend(((58., 37., 21.), (64., 42., 25.)))
            return
        angles = np.arange(sides) * (2 * pi / sides)
        angles += self.rng.uniform(0., 2 * pi)
        groove = self.rng.uniform(.88, 1.14, sides)
        base = np.array((69., 52., 38.))
        strips = self.rng.uniform(.74, 1.21, sides)[:, None]
        bark = radii[0] >= .15 and sides >= 8
        patches = self.rng.uniform(0, 2*pi, sides)
        distance = np.r_[0., np.cumsum(np.linalg.norm(np.diff(positions, axis=0), axis=1))]
        offsets = []
        for index, (position, tangent, radius) in enumerate(zip(positions, tangents, radii)):
            right, up = frame(tangent)
            if index:
                # Parallel-transport the ring to prevent sudden changes in bark seams.
                axis = np.cross(tangents[index - 1], tangent)
                alignment = np.dot(tangents[index - 1], tangent)
                rotated = right_before + np.cross(axis, right_before)
                rotated += np.cross(axis, np.cross(axis, right_before)) / max(1. + alignment, .01)
                right = unit(rotated)
                up = np.cross(tangent, right)
            right_before = right
            radial = np.cos(angles)[:, None] * right + np.sin(angles)[:, None] * up
            ridge = 1 + .10 * np.sin(3 * angles + distance[index] * .6)
            if bark:
                relief = np.sin(7 * angles + 3.2 * distance[index] + patches)
                relief += .4 * np.sin(11 * angles - 5.7 * distance[index] - patches)
                ridge += .075 * relief
            ring = radial * (radius * groove * ridge)[:, None]
            if position[2] < self.root[2] + .12:
                ring[:, 2] = np.minimum(ring[:, 2], 0.)
            offsets.append(ring)
        for index, (a, b) in enumerate(zip(nodes, nodes[1:])):
            strip_tint = self.rng.uniform(.87, 1.13, (sides, 1)) * strips * base
            if bark:
                height = .5 * (positions[index, 2] + positions[index+1, 2]) - self.root[2]
                grain = distance[index]*7.2 + angles*4.2 + patches
                scratches = .55*np.sin(grain) + .29*np.sin(grain*1.94 - patches) + .16*np.sin(36*height + 9*angles)
                strip_tint *= (.81 + .29 * (1 + scratches))[:, None]
                fleck = .43 * np.maximum(0., scratches)**1.4
                strip_tint = strip_tint * (1 - fleck[:, None]) + np.array((106., 101., 87.)) * fleck[:, None]
                moss = np.clip(.69 - 1.28*height + .40*np.sin(angles*3.2 + 8*height + patches), 0., .61)
                strip_tint = strip_tint * (1 - moss[:, None]) + np.array((68., 78., 31.)) * moss[:, None]
            for side in range(sides):
                adjacent = (side + 1) % sides
                a0, a1 = offsets[index][[side, adjacent]]
                b0, b1 = offsets[index + 1][[side, adjacent]]
                self.wood_points.extend(((a0, a1, b0), (a1, b1, b0)))
                self.wood_nodes.extend(((a, a, b), (a, b, b)))
                self.wood_colors.extend((strip_tint[side], strip_tint[side] * 1.015))

    def _build_wood(self) -> None:
        trunk_positions = [self._world(*guide) for guide in (
            (358, 850, 0.), (362, 832, .015), (361, 810, .045), (365, 780, .09),
            (374, 731, .10), (388, 666, .19), (377, 569, 0.), (390, 479, .09),
            (384, 393, .12), (381, 304, .29), (392, 232, .40), (386, 164, .66),
        )]
        # The original placement remains the anchor for trunk sway and detached leaves.
        trunk_positions[6] = np.array(self.scene.trunk[-1])
        trunk = self._extend(0, trunk_positions, [.44, .34, .30, .28, .27, .25,
                                                  .212, .151, .119, .087, .055, .032, .012],
                             0, 0., 26, curved=True)
        self.limbs = {"trunk": trunk}
        for name, parent, joint, start, end, waypoints in LIMBS:
            radii = [end + (start - end) * (1 - f) ** 1.15
                     for f in np.linspace(0., 1., len(waypoints) + 1)]
            flex = .050 if start > .17 else .035
            sides = 23 if name == "left_leader" else 14 if start > .10 else 7
            self.limbs[name] = self._extend(self.limbs[parent][joint],
                                            [self._world(*guide) for guide in waypoints],
                                            radii, 1, flex, sides, curved=True)
        for i in range(8):
            a = i * (2 * pi / 8) + self.rng.uniform(-.21, .21)
            direction = np.array((cos(a), sin(a), 0.))
            source = trunk[1] if direction[0] >= 0 else self.limbs["left_leader"][1]
            foot = self.points[source].copy()
            foot[2] = self.root[2]
            length = self.rng.uniform(.46, .89)
            middle = foot + direction * (length * .56) + (0., 0., .025)
            end = foot + direction * length + (0., 0., -.035)
            self._extend(source, [middle, end], [self.rng.uniform(.11, .17), .073, .013], 0, 0., 7)
        for i, leaf in enumerate(self.leaves):
            anchor = np.array(leaf.anchor)
            limb = self.limbs["lower_east" if i >= 2 else "east"]
            nearest = min(limb, key=lambda node: np.linalg.norm(self.points[node] - anchor))
            parent = self.points[nearest]
            elbow = (parent + anchor) / 2 + np.array((.02, -.05, .10))
            tip = self._extend(nearest, [elbow, anchor], [.025, .016, .006], 2, .014, 5)[-1]
            self.detaching_tips.append(tip)

    def _build_lobe(self, limb: list[int], center: np.ndarray, rx: float, rz: float, gold: float) -> None:
        start = min(limb[:-1], key=lambda node: np.linalg.norm(self.points[node] - center))
        stem = self.points[start]
        bend = .55 * center + .45 * stem
        bend += self.rng.uniform((-.24, -.32, -.10), (.24, .32, .21))
        lobe = self._extend(start, [bend, center], [.052, .032, .015], 2, .029, 5)
        _, row = self.scene.camera.project(tuple(center))
        rx *= self._crown_width(row)
        tip_scale = float(np.clip((row - 105.) / 110., .65, 1.))
        if row < 205. and center[1] < self.root[1] - 1.:
            # Perspective enlarges these high, forward shoots against the sky.
            tip_scale *= .79
        pixel = (self.root[1] / self.scene.camera.focal) * self.crown_scale
        spread = np.array((rx * pixel[0], self.rng.uniform(.95, 1.65), rz * pixel[1] * tip_scale))
        azimuth = self.rng.uniform(0., 2 * pi)
        for i in range(12):
            azimuth += GOLDEN_ANGLE + self.rng.uniform(-.15, .15)
            rise = (i - 5.5) / 6 + self.rng.uniform(-.085, .085)
            radial = sqrt(max(.02, 1 - rise * rise))
            direction = np.array((radial * cos(azimuth), radial * sin(azimuth), rise))
            # Stagger near and far terminals so the spray fills the crown volume.
            radius = self.rng.uniform(.28, .51) if i % 3 == 2 else self.rng.uniform(.58, 1.02)
            extent = direction * spread * radius
            source = lobe[1] if i % 3 == 1 else lobe[2]
            end = center + extent
            knee = .49 * self.points[source] + .51 * end + np.array((0., 0., .10))
            shoot = self._extend(source, [knee, end], [.021, .014, .006], 3, .016, 3)
            tangent = unit(end - knee)
            right, up = frame(tangent)
            shoot_tint = float(np.clip(gold + self.rng.normal(0., .085), 0., 1.))
            for twig in range(4):
                angle = azimuth + twig * GOLDEN_ANGLE + self.rng.uniform(-.25, .25)
                out = cos(angle) * right + sin(angle) * up
                twig_base = shoot[1] if twig % 2 == 0 else shoot[2]
                twig_dir = unit(tangent * self.rng.uniform(.27, .66) + out*.83 + (0., 0., .11))
                origin = self.points[twig_base]
                reach = twig_dir * self.rng.uniform(.31, .67) * tip_scale
                nodes = self._extend(twig_base, [origin + .51 * reach, origin + reach],
                                     [.011, .007, .003], 4, .009, 2)
                side, rise = frame(twig_dir)
                for j, node in enumerate(nodes):
                    bearing = angle + j * GOLDEN_ANGLE
                    branch_dir = unit(.57*twig_dir + cos(bearing)*side + sin(bearing)*rise)
                    tip = self.points[node] + branch_dir * self.rng.uniform(.18, .39) * tip_scale
                    branch = self._extend(node, [tip], [.0055, .0017], 4, .005, 2)
                    self.leafy_twigs.append((*branch, shoot_tint, radius))

    def _build_leaves(self) -> np.ndarray:
        leaves_per_twig = 9
        starts, ends, gold, exposure = np.array(self.leafy_twigs).T
        self.leaf_starts = np.repeat(starts.astype(np.intp), leaves_per_twig)
        self.leaf_ends = np.repeat(ends.astype(np.intp), leaves_per_twig)
        n = len(self.leaf_starts)
        order = np.tile(np.arange(leaves_per_twig), len(starts))[:, None]
        self.leaf_sites = ((order + self.rng.uniform(.13, .91, (n, 1))) / leaves_per_twig).astype(np.float32)
        self.leaf_rest_stems = self.bend_axes[self.leaf_ends]
        right, up = frame(self.leaf_rest_stems)
        rotation = np.repeat(self.rng.uniform(0., 2*pi, len(starts)), leaves_per_twig)[:, None]
        azimuth = rotation + order * GOLDEN_ANGLE + self.rng.uniform(-.36, .36, (n, 1))
        side = right * np.cos(azimuth) + up * np.sin(azimuth)
        droop = self.rng.uniform(-.54, .25, (n, 1)) * (0., 0., 1.)
        long_axis = unit(.45 * self.leaf_rest_stems + .88 * side + droop)
        width_axis, normal = frame(long_axis)
        twist = self.rng.uniform(-1.25, 1.25, (n, 1))
        width_axis = np.cos(twist) * width_axis + np.sin(twist) * normal
        normal = np.cross(long_axis, width_axis)
        length = self.rng.uniform(.073, .175, (n, 1)) * (1.12 - .29 * self.leaf_sites)
        width = length * self.rng.uniform(.66, .99, (n, 1))
        # A folded lamina with its sharp base attached directly to the twig.
        self.leaf_offsets = np.stack((np.zeros((n, 3)),
                                     .43 * length * long_axis - .49 * width * width_axis,
                                     length * long_axis + .13 * width * normal,
                                     .55 * length * long_axis + .51 * width * width_axis), axis=1).astype(np.float32)
        self.leaf_axes = long_axis.astype(np.float32)
        self.leaf_phases = self.rng.uniform(0., 2*pi, n).astype(np.float32)
        self.leaf_rates = self.rng.uniform(3.0, 5.9, n).astype(np.float32) * (2*pi)
        self.leaf_sensitivity = self.rng.uniform(.12, .39, n).astype(np.float32)

        tint = np.clip(np.repeat(gold, leaves_per_twig) + self.rng.normal(0., .16, n), 0., 1.)[:, None]
        rust = np.array((151., 55., 28.))
        amber = np.array((255., 161., 39.))
        base = self.points[self.leaf_starts]
        sites = base + self.leaf_sites * (self.points[self.leaf_ends] - base)
        light = self._transmittance(sites, (.50 * length * width)[:, 0])
        exposure = np.repeat(exposure, leaves_per_twig)
        depth = (sites[:, 1] - self.root[1]) / 4
        shade = .48 + .46*light + .10*exposure - .06*depth + self.rng.normal(0., .084, n)
        # Cooler copper on the west side and a brighter amber rim to the east.
        shade *= 1.02 + .24*np.tanh((sites[:, 0] - self.root[0] - .43)*.74)
        color = ((1 - tint)*rust + tint*amber) * np.clip(shade[:, None], .31, 1.21)
        return (color[:, None, :] * np.array((.93, 1.05))[None, :, None]).reshape(-1, 3)

    @staticmethod
    def _transmittance(sites: np.ndarray, leaf_areas: np.ndarray, direction=LIGHT_DIRECTION) -> np.ndarray:
        # Accumulate leaf area along a pitch/yaw-aligned bundle of light rays.
        # Two shifted grids soften the discretization on overlapping sprays.
        light = unit(direction)
        across, vertical = frame(light)
        rays = np.einsum("ij,kj->ik", sites, (across, vertical))
        along = np.einsum("ij,j->i", sites, light)
        values = []
        for size, shift in ((.32, .13), (.54, .30)):
            cells = np.floor((rays + shift) / size).astype(np.int32)
            cells -= cells.min(axis=0)
            channels = cells[:, 0] + (cells[:, 0].max() + 1) * cells[:, 1]
            order = np.lexsort((-along, channels))
            rays_sorted = channels[order]
            first = np.flatnonzero(np.r_[True, np.diff(rays_sorted) != 0])
            total = np.r_[0., np.cumsum(leaf_areas[order])]
            baseline = np.repeat(total[first], np.diff(np.r_[first, len(total)-1]))
            attenuation = np.empty(len(order))
            attenuation[order] = (total[:-1] - baseline) / (size * size)
            values.append(attenuation)
        return np.exp(-.86 * np.mean(values, axis=0))

    def _prepare_arrays(self) -> None:
        self.points = np.asarray(self.points, dtype=np.float32)
        self.parents = np.asarray(self.parents)
        self.flex = np.array(self.flex, dtype=np.float32)[:, None]
        self.node_orders = np.asarray(self.node_orders)
        self.node_depths = np.asarray(self.node_depths)
        self.segments = np.column_stack((self.parents[1:], np.arange(1, len(self.points))))
        self.layers = tuple(np.flatnonzero(self.node_depths == level)
                            for level in range(1, self.node_depths.max() + 1))
        self.bend_axes = unit(self.points - self.points[self.parents]).astype(np.float32)
        height = (self.points[:, 2] - self.root[2]) / (self.scene.trunk[-1][2] - self.root[2])
        self.sway_weight = (np.clip(height, 0., 1.42)[:, None] ** 1.4).astype(np.float32)
        self.wood_points = np.asarray(self.wood_points, dtype=np.float32)
        self.wood_nodes = np.asarray(self.wood_nodes)
        leaf_color = self._build_leaves()
        gust_x = self.scene.trunk[-1][0]
        self.leaf_delay = .06 * (self.points[self.leaf_starts, 0] - gust_x)
        self.node_delay_steps = .06 * (self.points[:, 0] - gust_x) / STEP
        self.node_exposure = np.exp(-.016 * (self.points[:, 1] - self.scene.gust_depth) ** 2)[:, None]
        color = np.concatenate((self.wood_colors, leaf_color))
        self.albedo = np.clip(color, 0, 255).astype(np.float32)
        self.emission = np.zeros(len(color), dtype=np.float32)
        self.rest_mesh = self._assemble(self.points, self.leaf_offsets)
        self._wind_cache = None

    def _wind(self, sim: Simulation) -> tuple[np.ndarray, np.ndarray]:
        cache = self._wind_cache
        if cache is not None and cache[0] is sim:
            return cache[1], cache[2]
        # Each mode is a damped oscillator with quadratic loading from the same gust.
        # Fine shoots have shorter response times than the large limbs.
        wind = np.array([frame.wind for frame in sim.frames], dtype=np.float32)
        pressure = wind * np.linalg.norm(wind, axis=1, keepdims=True) / 22.
        frequencies = np.array((0., 7.4, 11.5, 15., 23.), dtype=np.float32)[:, None]
        damping = frequencies * np.array((0., .62, .54, .52, .50), dtype=np.float32)[:, None]
        stiffness = frequencies ** 2
        response = np.zeros((len(wind), len(frequencies), 3), dtype=np.float32)
        velocity = np.zeros((len(frequencies), 3), dtype=np.float32)
        for i, load in enumerate(pressure[:-1]):
            response[i + 1] = response[i]
            velocity += STEP * (stiffness * (load - response[i]) - 2 * damping * velocity)
            response[i + 1] += STEP * velocity
        wind_speed = np.linalg.norm(wind, axis=1)
        self._wind_cache = (sim, response, wind_speed)
        return response, wind_speed

    def _assemble(self, points: np.ndarray, node_leaves: np.ndarray) -> np.ndarray:
        stems_a = points[self.leaf_starts]
        stems_b = points[self.leaf_ends]
        bases = stems_a + self.leaf_sites * (stems_b - stems_a)
        leaves = node_leaves + bases[:, None, :]
        return np.concatenate((self.wood_points + points[self.wood_nodes],
                               leaves[:, LEAF_FACES].reshape(-1, 3, 3)))

    def _pose(self, time: float, sim: Simulation, response: np.ndarray) -> np.ndarray:
        sway = np.array(sim.at(time).sway, dtype=np.float32)
        onset = np.clip(time / .18, 0., 1.)
        cursor = np.clip(time / STEP - self.node_delay_steps * onset, 0., len(sim.frames) - 1.)
        left = cursor.astype(np.int32)
        right = np.minimum(left + 1, len(sim.frames) - 1)
        weight = (cursor - left).astype(np.float32)[:, None]
        load = response[left, self.node_orders] * (1. - weight)
        load += response[right, self.node_orders] * weight
        axial_load = np.sum(load * self.bend_axes, axis=1, keepdims=True) * self.bend_axes
        displacement = self.flex * self.node_exposure * (load - axial_load)
        for nodes in self.layers:
            displacement[nodes] += displacement[self.parents[nodes]]
        points = self.points + self.sway_weight * sway + displacement
        # The detaching leaf poses in Simulation use exactly anchor + sway.
        # Keep the terminal joints of their petiole supports on those same positions.
        points[self.detaching_tips] = self.points[self.detaching_tips] + sway
        return points

    def skeleton(self, time: float, sim: Simulation | None = None) -> np.ndarray:
        """Return the woody segments in the same pose as the triangle mesh."""
        if sim is None:
            return self.points[self.segments]
        response, _ = self._wind(sim)
        return self._pose(time, sim, response)[self.segments]

    def mesh(self, time: float, sim: Simulation | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return triangles in world metres, sRGB albedo, and scalar emission."""
        if sim is None:
            return self.rest_mesh, self.albedo, self.emission
        response, wind_speed = self._wind(sim)
        points = self._pose(time, sim, response)
        twig = unit(points[self.leaf_ends] - points[self.leaf_starts])
        axis = np.cross(self.leaf_rest_stems, twig)[:, None, :]
        alignment = np.sum(self.leaf_rest_stems * twig, axis=1)[:, None, None]
        leaf_offsets = self.leaf_offsets + np.cross(axis, self.leaf_offsets)
        leaf_offsets += np.cross(axis, np.cross(axis, self.leaf_offsets)) / np.maximum(1 + alignment, .01)

        local_time = time - self.leaf_delay
        pressure = np.interp(local_time, np.arange(len(wind_speed)) * STEP, wind_speed)
        # Torsion follows local flow and starts at different orientation-dependent thresholds.
        pressure = np.maximum(0., pressure - .36)
        envelope = np.minimum(pressure * .39, 1.) * self.leaf_sensitivity
        onset = np.clip(time / .14, 0., 1.)
        oscillation = np.sin(local_time * self.leaf_rates + self.leaf_phases)
        angles = envelope * sin(pi * onset / 2) * oscillation
        cos_angle = np.cos(angles).astype(np.float32)[:, None, None]
        sin_angle = np.sin(angles).astype(np.float32)[:, None, None]
        leaf_axis = self.leaf_axes[:, None, :]
        rotated_axis = leaf_axis + np.cross(axis, leaf_axis)
        leaf_axis = rotated_axis + np.cross(axis, np.cross(axis, leaf_axis)) / np.maximum(1 + alignment, .01)
        along_blade = np.sum(leaf_offsets * leaf_axis, axis=-1, keepdims=True) * leaf_axis
        leaf_offsets = leaf_offsets * cos_angle + np.cross(leaf_axis, leaf_offsets) * sin_angle
        leaf_offsets += along_blade * (1. - cos_angle)
        return self._assemble(points, leaf_offsets), self.albedo, self.emission
