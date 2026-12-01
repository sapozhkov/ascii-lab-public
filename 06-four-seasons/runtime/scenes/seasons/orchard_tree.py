"""The low apple tree in the Old Orchard composition.

The trunk divides near the ground. A crooked scaffold carries the crown
outward over the lake. Apples share the same animated branch joints as leaves.
"""

from __future__ import annotations

from math import tau

import numpy as np

from .model import Leaf, Scene
from .sway_tree import Tree


# The screen coordinates are at composition size (1080 by 1296). The third
# coordinate is depth in metres relative to the trunk base.
MAIN_STEMS = (
    ("west",
     ((146, 844, -.03), (158, 821, -.15), (173, 794, -.14), (186, 766, -.17),
      (191, 744, -.21), (183, 720, -.19), (160, 692, -.08), (126, 677, .06),
      (97, 652, .21), (79, 625, .35), (66, 592, .50), (60, 549, .68),
      (54, 503, .95), (40, 460, 1.15), (11, 430, 1.30), (-32, 419, 1.42)),
     (.43, .35, .30, .29, .27, .26, .24, .21, .18, .155, .133, .112,
      .083, .061, .045, .022, .010)),
    ("east",
     ((182, 842, -.02), (195, 821, .03), (208, 798, .08), (230, 775, .12),
      (252, 750, .16), (272, 729, .20), (296, 710, .23), (324, 698, .29),
      (358, 686, .42), (398, 680, .53), (444, 678, .66), (491, 673, .73),
      (533, 666, .77), (574, 668, .68), (616, 674, .56), (656, 681, .49),
      (695, 674, .44), (723, 663, .37), (747, 653, .33)),
     (.46, .35, .34, .33, .30, .29, .265, .23, .198, .165, .135, .108, .083,
      .068, .054, .038, .027, .018, .011, .006)),
)

# Branch, parent, attachment waypoint, base and tip radii, then waypoints.
LIMBS = (
    ("west_top", "west", 11, .107, .007,
     ((93, 552, .55), (111, 509, .51), (127, 464, .61), (132, 424, .78),
      (135, 388, .94), (134, 356, 1.02))),
    ("west_out", "west", 9, .111, .007,
     ((64, 642, -.11), (24, 658, -.31), (-20, 659, -.30), (-63, 641, -.32))),
    ("west_front", "west", 10, .099, .009,
     ((105, 618, -.41), (136, 595, -.68), (157, 566, -.83), (183, 533, -.77))),
    ("west_rear", "west", 12, .086, .007,
     ((101, 534, 1.18), (140, 503, 1.39), (176, 465, 1.46), (214, 433, 1.52))),
    ("inner", "east", 8, .162, .010,
     ((286, 679, .12), (263, 655, -.06), (248, 625, -.24), (243, 590, -.33),
      (255, 559, -.16), (258, 523, .08), (245, 490, .33), (241, 456, .53),
      (268, 433, .72), (294, 418, .83))),
    ("inner_left", "inner", 4, .096, .008,
     ((215, 576, -.49), (185, 561, -.59), (167, 530, -.71), (151, 486, -.63))),
    ("inner_right", "inner", 5, .085, .008,
     ((295, 553, .12), (339, 547, .30), (376, 527, .43), (411, 507, .63),
      (452, 493, .88), (485, 486, 1.03))),
    ("inner_top", "inner", 7, .071, .007,
     ((282, 484, .48), (314, 461, .52), (361, 442, .70), (408, 437, .83))),
    ("east_middle", "east", 9, .112, .009,
     ((359, 651, .41), (393, 633, .46), (433, 629, .53), (471, 633, .53),
      (514, 627, .60), (555, 609, .72), (592, 594, .86))),
    ("east_top", "east", 11, .086, .008,
     ((459, 642, .84), (477, 612, 1.01), (509, 585, 1.18), (544, 567, 1.41),
      (592, 561, 1.56), (646, 569, 1.69), (668, 583, 1.72))),
    ("east_rear", "east_middle", 4, .064, .007,
     ((475, 600, 1.42), (506, 574, 1.62), (538, 541, 1.64))),
    ("east_tip", "east", 15, .042, .006,
     ((636, 649, .72), (672, 639, .63), (706, 633, .56), (741, 629, .51))),
    ("east_low", "east", 13, .051, .006,
     ((559, 688, -.11), (589, 706, -.28), (625, 714, -.35), (657, 718, -.26))),
    ("under", "east", 10, .064, .007,
     ((421, 700, -.36), (443, 710, -.60), (474, 711, -.61), (511, 724, -.54))),
)

# Each foliage lobe has a parent branch, a center, horizontal and vertical
# spreads in pixels, and a mix of amber within its autumn color.
FOLIAGE = (
    ("west_top", (132, 424, .85), 59, 35, .38),
    ("west_rear", (198, 416, 1.24), 71, 35, .40),
    ("west", (-22, 447, .17), 66, 59, .24),
    ("west", (53, 465, .81), 70, 52, .20),
    ("west_top", (132, 472, .66), 62, 65, .30),
    ("west_rear", (194, 485, 1.30), 66, 65, .38),
    ("inner", (281, 436, .67), 49, 45, .21),
    ("inner_top", (339, 477, .44), 62, 54, .35),
    ("inner_top", (393, 468, .78), 52, 25, .43),
    ("inner_right", (460, 503, 1.24), 54, 31, .56),
    ("west", (-27, 535, .32), 81, 62, .26),
    ("west_front", (66, 552, -.53), 68, 63, .35),
    ("west_front", (146, 535, -.73), 62, 59, .43),
    ("inner_left", (223, 525, -.56), 69, 57, .51),
    ("inner", (293, 531, .31), 62, 63, .45),
    ("inner_right", (357, 534, .55), 67, 55, .48),
    ("inner_right", (429, 551, .91), 64, 61, .54),
    ("east_rear", (501, 553, 1.48), 52, 51, .59),
    ("east_top", (565, 566, 1.42), 57, 42, .70),
    ("east_top", (637, 586, 1.57), 53, 25, .64),
    ("west_out", (-22, 641, -.46), 69, 58, .27),
    ("west_out", (52, 643, -.21), 54, 62, .24),
    ("west_front", (108, 596, -.86), 60, 54, .42),
    ("inner_left", (177, 608, -.48), 57, 62, .41),
    ("inner", (242, 597, -.32), 69, 54, .44),
    ("inner", (317, 578, .29), 65, 55, .52),
    ("east_middle", (392, 613, .32), 74, 57, .55),
    ("east_middle", (462, 605, .70), 72, 56, .62),
    ("east_middle", (520, 618, .32), 64, 44, .66),
    ("east_middle", (571, 634, .65), 63, 45, .65),
    ("east", (618, 649, .33), 49, 39, .64),
    ("east_tip", (670, 667, .50), 48, 35, .70),
    ("east_tip", (705, 659, .42), 30, 15, .78),
    ("east_low", (584, 680, 1.22), 43, 16, .46),
    ("east_low", (630, 683, 1.03), 39, 15, .55),
    ("under", (475, 670, 1.55), 46, 19, .47),
    ("under", (410, 675, 1.38), 40, 17, .48),
    ("west_out", (13, 690, -.19), 35, 26, .36),
)

# Branch, center of a cluster in composition coordinates, and count.
FRUIT_CLUSTERS = (
    ("west_front", (76, 606, -1.54), 4),
    ("west_front", (150, 588, -1.68), 2),
    ("inner_left", (192, 574, -1.68), 3),
    ("inner", (260, 532, -1.47), 3),
    ("inner", (294, 548, -1.50), 3),
    ("inner_right", (334, 564, -1.58), 5),
    ("inner_right", (381, 573, -1.48), 2),
    ("east_middle", (436, 601, -1.24), 2),
    ("east_middle", (477, 633, -1.21), 4),
    ("east_middle", (521, 608, -1.16), 3),
    ("east_middle", (572, 657, -1.20), 4),
    ("east_low", (594, 630, -1.40), 2),
    ("east_low", (621, 692, -1.10), 4),
    ("east_tip", (668, 679, -.90), 3),
    ("under", (478, 707, -1.05), 3),
    ("under", (537, 691, -1.11), 2),
)

APPLE_PROFILE = ((-.76, .47), (-.54, .79), (-.14, .97), (.30, 1.), (.70, .82), (.82, .45))
APPLE_PALETTE = np.array(((194., 35., 24.), (217., 56., 25.), (166., 27., 22.),
                          (205., 51., 29.), (185., 45., 22.)))


def apple_mesh(radius: float, angle: float) -> np.ndarray:
    """Make a slightly ribbed apple with recessed crown and blossom ends."""
    sides = 10
    azimuth = np.arange(sides) * tau / sides + angle
    face_x, face_y = np.cos(azimuth), np.sin(azimuth)
    relief = 1. + .048 * np.cos(5. * (azimuth - .7 * angle))
    rings = [radius * np.column_stack((scale * relief * face_x, scale * relief * face_y,
                                       np.full(sides, height)))
             for height, scale in APPLE_PROFILE]
    lower = np.array((0., 0., -.69 * radius))
    upper = np.array((0., 0., .67 * radius))
    faces = []
    for i in range(sides):
        j = (i + 1) % sides
        faces.append((lower, rings[0][j], rings[0][i]))
        for a, b in zip(rings, rings[1:]):
            faces.extend(((a[i], a[j], b[i]), (a[j], b[j], b[i])))
        faces.append((rings[-1][i], rings[-1][j], upper))
    return np.asarray(faces, dtype=np.float32)


class OrchardTree(Tree):
    """Low fork, exposed bark and fruit carried by the shared tree solver."""

    foliage = FOLIAGE

    def __init__(self, scene: Scene, leaves: tuple[Leaf, ...]):
        super().__init__(scene, leaves=leaves)

    def _world(self, x: float, row: float, depth: float) -> np.ndarray:
        return np.array(self.scene.camera.at_depth((x, row), self.root[1] + depth))

    @staticmethod
    def _crown_width(row: float) -> float:
        return 1.

    def _build_wood(self) -> None:
        self.crown_scale = np.ones(2)
        self.limbs = {}
        for branch, guides, radii in MAIN_STEMS:
            long_limb = branch == "east"
            self.limbs[branch] = self._extend(0, [self._world(*guide) for guide in guides],
                                              list(radii), int(long_limb), .018 if long_limb else 0.,
                                              25, curved=True)
        for branch, parent, joint, base, tip, guides in LIMBS:
            radii = [tip + (base - tip) * (1 - f)**1.12
                     for f in np.linspace(0., 1., len(guides) + 1)]
            points = [self._world(*guide) for guide in guides]
            self.limbs[branch] = self._extend(self.limbs[parent][joint], points,
                                              radii, 1, .034, 13 if base > .09 else 8, curved=True)
        for index in range(9):
            angle = index * tau / 9 + self.rng.uniform(-.20, .20)
            direction = np.array((np.cos(angle), np.sin(angle), 0.))
            parent = "west" if direction[0] < 0 else "east"
            start = self.limbs[parent][1]
            foot = self.points[start].copy()
            foot[2] = self.root[2]
            reach = self.rng.uniform(.57, 1.17) * direction
            self._extend(start, [foot + .55*reach + (0., 0., .024), foot + reach - (0., 0., .034)],
                         [self.rng.uniform(.13, .22), .083, .010], 0, 0., 7)
        leaf_branches = (*self.limbs["east"][13:], *self.limbs["east_tip"], *self.limbs["east_low"])
        for leaf in self.leaves:
            anchor = np.array(leaf.anchor)
            joint = min(leaf_branches, key=lambda i: np.linalg.norm(self.points[i] - anchor))
            elbow = .58*anchor + .42*self.points[joint] + (0., -.035, .090)
            tip = self._extend(joint, [elbow, anchor], [.020, .011, .004], 2, .016, 5)[-1]
            self.detaching_tips.append(tip)
        self._grow_apples()

    def _grow_apples(self) -> None:
        nodes, faces, colors = [], [], []
        rng = np.random.default_rng(48215)
        for branch, (x, row, depth), count in FRUIT_CLUSTERS:
            bearings = rng.uniform(0, tau) + np.arange(count) * tau / count
            for a in bearings:
                radius = rng.uniform(.078, .120)
                center = self._world(x + rng.uniform(9, 22)*np.cos(a),
                                     row + rng.uniform(7, 16)*np.sin(a),
                                     depth + rng.uniform(-.19, .24))
                stem_top = center + (0., 0., 1.8*radius)
                candidates = self.limbs[branch]
                joint = min(candidates, key=lambda i: np.linalg.norm(self.points[i] - stem_top))
                elbow = self.points[joint]*.49 + stem_top*.51 + (0., .04, .07)
                mount = self._extend(joint, [elbow, stem_top, center], [.012, .009, .005, .004],
                                     2, .012, 5)[-1]
                surface = apple_mesh(radius, rng.uniform(0, tau))
                # The underside trends darker red. Uneven blush is part of the
                # albedo and stays fixed on the skin as the fruit moves.
                face = surface.mean(axis=1) / radius
                blush = np.clip(.84 + .15*face[:, 2] + .12*face[:, 0] + .04*rng.normal(size=len(face)), .66, 1.08)
                tint = APPLE_PALETTE[rng.integers(len(APPLE_PALETTE))]
                nodes.append(mount)
                faces.append(surface)
                colors.append(blush[:, None] * tint)
        self.fruit_nodes = np.asarray(nodes)
        self.fruit_faces = np.asarray(faces, dtype=np.float32)
        self.fruit_colors = np.concatenate(colors)

    def _build_leaves(self) -> np.ndarray:
        return np.concatenate((super()._build_leaves(), self.fruit_colors))

    def _assemble(self, points: np.ndarray, node_leaves: np.ndarray) -> np.ndarray:
        canopy = super()._assemble(points, node_leaves)
        apples = self.fruit_faces + points[self.fruit_nodes, None, None, :]
        return np.concatenate((canopy, apples.reshape(-1, 3, 3)))
