"""Apple bloom on the existing orchard's short terminal shoots.

Each cluster has one leading flower and four lateral flowers, based on the
terminal and lateral structure described by Foster et al. (2003),
doi:10.1093/aob/mcg120, and the opening order in USDA's Insect Pollination
of Cultivated Crop Plants (1976). Buds have rose-colored petals that open to
five pale petals and yellow anthers. The diameter is enlarged for the ASCII
sampling grid; the progression is compressed for the seasonal transition.
"""

from __future__ import annotations

from math import tau

import numpy as np

from .model import Simulation
from .orchard_tree import OrchardTree
from .sway_tree import frame, unit


# One rounded petal, measured in units of the open flower's radius.
PETAL_RIM = np.array(((.10, 0.), (.38, -.19), (.66, -.32), (.85, -.30),
                      (1., -.13), (1.035, 0.), (1., .13), (.85, .30),
                      (.66, .32), (.38, .19)), dtype=np.float32)


def _smooth(value: np.ndarray) -> np.ndarray:
    value = np.clip(value, 0., 1.)
    return value * value * (3. - 2. * value)


def _petal_mesh(open_bloom: bool) -> tuple[np.ndarray, np.ndarray]:
    x, y = np.vstack((PETAL_RIM, (.68, 0.))).T
    if open_bloom:
        z = .02 + .245*x**2 + .21*y**2
    else:
        z = .05 + .99*x - .09*np.abs(y)
        wrap = 2.14*y
        radius = .094 + .40*np.sin(np.pi * np.minimum(x, 1.) * .98)
        x, y = radius*np.cos(wrap), radius*np.sin(wrap)
    petal = np.column_stack((x, y, z))
    n = len(PETAL_RIM)
    rim = np.arange(n)
    faces = petal[np.column_stack((rim, (rim+1) % n, np.full(n, n)))]
    tip_mix = PETAL_RIM[:, 0]*.58 + .34
    petal_faces, color_mix = [], []
    for direction in np.arange(5)*tau/5:
        cos_a, sin_a = np.cos(direction), np.sin(direction)
        turn = np.array(((cos_a, -sin_a, 0.), (sin_a, cos_a, 0.), (0., 0., 1.)))
        petal_faces.append(np.einsum('...j,ij->...i', faces, turn))
        color_mix.append(tip_mix)
    return np.concatenate(petal_faces).astype(np.float32), np.concatenate(color_mix).astype(np.float32)


def _anthers(open_bloom: bool) -> np.ndarray:
    # Small raised facets sit on the tips of the stamens around the pistil.
    direction = np.arange(10)*tau/10
    radial = np.column_stack((np.cos(direction), np.sin(direction), np.zeros_like(direction)))
    side = np.column_stack((-np.sin(direction), np.cos(direction), np.zeros_like(direction)))
    radius, size, height = (.17, .037, .27) if open_bloom else (.022, .012, .21)
    center = radial * radius + (0., 0., height)
    return np.stack((center - radial*size - side*size, center + radial*size,
                     center - radial*size + side*size), axis=1).astype(np.float32)


class SpringBlossoms:
    """Deterministic, staggered clusters. `flowering` is a progress value from 0 to 1."""

    def __init__(self, tree: OrchardTree, motion: Simulation):
        self.tree = tree
        self.motion = motion
        self._plant(np.random.default_rng(682931))

    def _plant(self, rng: np.random.Generator) -> None:
        tree = self.tree
        twigs = np.unique(np.column_stack((tree.leaf_starts, tree.leaf_ends)), axis=0)
        twig_tips = tree.points[twigs[:, 1]]
        camera = tree.scene.camera
        screen = np.array([camera.project(tuple(point)) for point in twig_tips])
        visible = ((screen[:, 0] > -22.) & (screen[:, 0] < camera.width + 9.) &
                   (screen[:, 1] > 0.) & (screen[:, 1] < camera.height))
        twigs, twig_tips = twigs[visible], twig_tips[visible]
        x, y, z = twig_tips.T
        density = np.clip(.71 + .22*np.sin(1.36*x+.95*z) + .24*np.cos(1.69*y+.42*z), .27, 1.2)
        density *= np.exp(np.clip(.20*(tree.root[1]-y), -.58, .57))
        count = min(len(twigs), 690)
        sites = rng.choice(len(twigs), count, replace=False, p=density / density.sum())
        attached = twigs[sites]
        self.twig_start, self.twig_end = attached.T
        self.rest_axis = unit(tree.points[self.twig_end] - tree.points[self.twig_start])
        # The outer flowers spread around a slightly higher terminal flower.
        crown_axis = unit(.55*self.rest_axis + (0., -.38, .79))
        across, front = frame(crown_axis)
        bearing = rng.uniform(0., tau, (count, 1)) + np.arange(5)*tau/4
        sideways = across[:, None]*np.cos(bearing)[..., None] + front[:, None]*np.sin(bearing)[..., None]
        lateral = np.array((0., 1., 1., 1., 1.))
        reach = rng.uniform(.071, .145, (count, 5)) * lateral
        height = rng.uniform(.061, .133, (count, 5)) + .052*(1.-lateral)
        self.pedicel_tip = (crown_axis[:, None]*height[..., None] + sideways*reach[..., None]).astype(np.float32)
        flower_axis = unit(crown_axis[:, None]*(.86 + .28*(1.-lateral))[None, :, None] +
                           .69*sideways*lateral[None, :, None] + rng.normal(0., .14, (count, 5, 3)))
        right, up = frame(flower_axis)
        yaw = rng.uniform(0., tau, (count, 5, 1))
        right = right*np.cos(yaw) + up*np.sin(yaw)
        up = np.cross(flower_axis, right)
        axes = np.stack((right, up, flower_axis), axis=-1).astype(np.float32)
        self.radius = (rng.uniform(.043, .073, (count, 5)) * (1.0 + .17*(1.0-lateral))).astype(np.float32)

        climate = .07*np.sin(1.21*x[sites] + .34*y[sites]) - .036*(z[sites]-3.4)
        central = np.clip(rng.uniform(.16, .48, count) + climate, .12, .57)
        delay = np.array((0., .080, .133, .166, .220))
        self.opens = (central[:, None] + delay+rng.uniform(0., .030, (count, 5))).astype(np.float32)
        self.buds = np.maximum(.012, self.opens-rng.uniform(.132, .192, (count, 5))).astype(np.float32)
        self.open_duration = rng.uniform(.14, .23, (count, 5)).astype(np.float32)

        closed, mix = _petal_mesh(False)
        open_bloom, _ = _petal_mesh(True)
        closed = np.concatenate((closed, _anthers(False)))
        open_bloom = np.concatenate((open_bloom, _anthers(True)))
        radius = self.radius[..., None, None, None]
        self.closed = radius*np.einsum('...ij,ftj->...fti', axes, closed)
        self.unfurl = radius*np.einsum('...ij,ftj->...fti', axes, open_bloom-closed)

        pink_base, pink_tip = np.array((176., 66., 101.)), np.array((251., 152., 171.))
        pale_base, pale_tip = np.array((235., 150., 172.)), np.array((255., 240., 226.))
        tip_weight = mix[:, None]
        bud_color = (1.-tip_weight)*pink_base + tip_weight*pink_tip
        bloom_color = (1.-tip_weight)*pale_base + tip_weight*pale_tip
        bud_color = np.vstack((bud_color, np.tile((187., 129., 66.), (10, 1))))
        bloom_color = np.vstack((bloom_color, np.tile((245., 192., 83.), (10, 1))))
        tone = rng.uniform(.90, 1.04, (count, 5, 1, 1))
        self.bud_color = (bud_color*tone).astype(np.float32)
        self.blush = ((bloom_color-bud_color)*tone).astype(np.float32)
        self.stalk_width = rng.uniform(.003, .006, (count, 5)).astype(np.float32)

    @staticmethod
    def _stalks(tips: np.ndarray, widths: np.ndarray) -> np.ndarray:
        right, up = frame(unit(tips))
        theta = np.arange(3, dtype=np.float32) * (tau/3)
        ring = (right[:, None]*np.cos(theta)[None, :, None] +
                up[:, None]*np.sin(theta)[None, :, None]) * widths[:, None, None]
        top = tips[:, None, :] + .39*ring
        adjacent = np.roll(ring, -1, axis=1)
        next_top = np.roll(top, -1, axis=1)
        return np.stack((np.stack((ring, adjacent, top), axis=2),
                         np.stack((adjacent, next_top, top), axis=2)), axis=2).reshape(-1, 6, 3, 3)

    def mesh(self, time: float, flowering: float, *, retention: float = 1.) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        """Return World.draw triangles, sRGB albedo and emission in that order."""
        progress = float(np.clip(flowering, 0., 1.))
        growth = _smooth((progress-self.buds)/.096)
        remaining = (self.opens >= .12+.75*(1.-retention)) if retention<1. else True
        cluster, flower = np.nonzero((growth > .012) & remaining)
        if not len(cluster):
            return None
        active = (cluster, flower)
        age = growth[active]
        opens = _smooth((progress-self.opens[active])/self.open_duration[active])
        pedicel = self.pedicel_tip[active]*(.45+.55*age)[:, None]
        faces = self.closed[active] + opens[:, None, None, None]*self.unfurl[active]
        faces = faces*age[:, None, None, None] + pedicel[:, None, None, :]
        stems = self._stalks(pedicel, self.stalk_width[active]*np.sqrt(age))
        local = np.concatenate((faces, stems), axis=1)

        tree = self.tree
        response, _ = tree._wind(self.motion)
        points = tree._pose(time, self.motion, response)
        changed_axis = unit(points[self.twig_end] - points[self.twig_start])
        change = np.cross(self.rest_axis, changed_axis)[cluster, None, None, :]
        alignment = np.sum(self.rest_axis*changed_axis, axis=1)[cluster, None, None, None]
        cross = np.cross(change, local)
        local = local + cross + np.cross(change, cross)/np.maximum(.05, 1.+alignment)
        world = local + points[self.twig_end[cluster], None, None, :]

        petals = self.bud_color[active] + opens[:, None, None]*self.blush[active]
        stalks = np.broadcast_to(np.array((83., 94., 47.), np.float32), (len(cluster), 6, 3))
        color = np.concatenate((petals, stalks), axis=1).reshape(-1, 3)
        triangles = world.reshape(-1, 3, 3).astype(np.float32, copy=False)
        return triangles, np.clip(color, 0., 255.), np.zeros(len(triangles), np.float32)
