"""Leaf-out, fruit growth and the return to the orchard's autumn canopy.

Leaves grow from the old leaf sites as petals fall. Fruit skin varies from
chlorophyll green to red with an exposed-side blush, as observed by Giap
et al. (2021), doi:10.1080/15538362.2021.1896981. Spring development reuses
existing shoot attachments, following Foster et al. (2003),
doi:10.1093/aob/mcg120. Distances and forces are in metres and seconds;
phenological stages are compressed for the shot.
"""

from __future__ import annotations

import numpy as np

from .model import GRAVITY, Scene, Simulation
from .orchard_tree import OrchardTree
from .spring_bloom import PETAL_RIM, SpringBlossoms
from .sway_tree import LEAF_FACES, unit


PETAL_START = 23.18
PETAL_RELEASE_END = 25.62
PETAL_END = 33.9


def _smooth(value):
    value = np.clip(value, 0., 1.)
    return value * value * (3. - 2. * value)


def _blend(a: np.ndarray, b: np.ndarray, amount: np.ndarray) -> np.ndarray:
    return a*(1.-amount) + b*amount


class YearCanopy:
    """The established tree, with stage-specific geometry and albedo for its canopy."""

    def __init__(self, tree: OrchardTree, motion: Simulation, scene: Scene):
        self.tree = tree
        self.motion = motion
        self.scene = scene
        self.wood_count = len(tree.wood_points)
        self.leaf_face_count = len(LEAF_FACES)
        self.leaf_count = len(tree.leaf_offsets)
        self.fruit_start = self.wood_count + self.leaf_face_count*self.leaf_count
        self.fruit_count, self.fruit_face_count = tree.fruit_faces.shape[:2]
        self._color_stages(np.random.default_rng(13791))
        self._petals = None

    def _color_stages(self, rng: np.random.Generator) -> None:
        tree = self.tree
        x, y, z = tree.points[tree.leaf_ends].T
        shade = .073*np.sin(.94*x+1.20*z) + .046*np.cos(.68*y-.55*z)
        self.leaf_burst = np.clip(.05 + .27*rng.beta(1.80, 2.40, self.leaf_count) + shade - .055*tree.leaf_sites[:, 0],
                                  .016, .36).astype(np.float32)
        self.leaf_turn = np.clip(.17 + .24*rng.beta(1.70, 1.8, self.leaf_count) - shade, .075, .49).astype(np.float32)
        original = tree.albedo[self.wood_count:self.fruit_start].reshape(self.leaf_count, self.leaf_face_count, 3)
        reflected = np.clip(original[..., 0]/157., .47, 1.42)
        pigment = np.clip(.54 + shade + .16*rng.standard_normal(self.leaf_count), .10, .96)[:, None]
        tone = reflected * rng.uniform(.88, 1.09, (self.leaf_count, 1))
        bright = _blend(np.array((138., 181., 57.)), np.array((106., 174., 65.)), pigment)
        deep = _blend(np.array((87., 145., 51.)), np.array((54., 132., 63.)), pigment)
        self.young_leaf = np.clip(bright[:, None]*tone[..., None], 0., 255.).astype(np.float32)
        self.green_leaf = np.clip(deep[:, None]*tone[..., None], 0., 255.).astype(np.float32)
        self.gold_leaf = np.clip(np.array((193., 154., 55.))*tone[..., None], 0., 255.).astype(np.float32)
        self.leaf_roll_seed = rng.uniform(0., 2*np.pi, self.leaf_count).astype(np.float32)

        self.fruit_set = rng.uniform(.033, .26, self.fruit_count).astype(np.float32)
        skin = tree.fruit_faces.mean(axis=2)
        relative = skin / np.maximum(np.linalg.norm(skin, axis=-1, keepdims=True), .001)
        sun = np.sum(relative*(.65, -.54, .53), axis=-1)
        pale = np.clip(.92+.20*sun, .71, 1.16) * rng.uniform(.88, 1.10, (self.fruit_count, 1))
        self.young_fruit = (np.array((95., 145., 58.))*pale[..., None]).astype(np.float32)
        self.green_fruit = (np.array((119., 164., 64.))*pale[..., None]).astype(np.float32)
        self.fruit_blush = np.clip(.34-.23*sun+rng.uniform(-.07, .09, (self.fruit_count, 1)), .08, .68).astype(np.float32)
        crown = tree.fruit_faces[..., 2].max(axis=(1, 2))
        self.fruit_crown = np.column_stack((np.zeros_like(crown), np.zeros_like(crown), .82*crown))

    def _leaves(self, triangles, albedo, time, wind_time, leaf_out, autumn_colour):
        # Changing the size around this vertex preserves the same petiole joint.
        blades = triangles[self.wood_count:self.fruit_start].reshape(self.leaf_count, self.leaf_face_count, 3, 3)
        old_color = albedo[self.wood_count:self.fruit_start].reshape(self.leaf_count, self.leaf_face_count, 3)
        size = _smooth((leaf_out-self.leaf_burst)/(1.-self.leaf_burst))
        visible = size > 1.e-4
        blades = blades[visible]
        size = size[visible, None, None, None]
        if leaf_out < 1. or autumn_colour < 1.:
            base = blades[:, :1, :1]
            local = blades-base
            midrib = unit(blades[:, 0, 2]-blades[:, 0, 0])[:, None, None, :]
            lengthwise = np.sum(local*midrib, axis=-1, keepdims=True)*midrib
            across = local-lengthwise
            pressure = np.linalg.norm(self.motion.at(wind_time).wind)
            amplitude = (.057+.067*np.clip(pressure/3.3, 0., 1.))*(1.-autumn_colour)
            phase = 5.8*time-.61*base[:, 0, 0, 0]+.32*base[:, 0, 0, 1]+self.leaf_roll_seed[visible]
            twist = (amplitude*np.sin(phase))[:, None, None, None] + .67*(1.-size)
            across = across*np.cos(twist) + np.cross(midrib, across)*np.sin(twist)
            blades = base + lengthwise*size**.72 + across*size**1.15
        if autumn_colour >= 1.:
            color = old_color[visible]
        else:
            age = _smooth((size[:, 0]-.20)/.71)
            summer = _blend(self.young_leaf[visible], self.green_leaf[visible], age)
            threshold = self.leaf_turn[visible]
            turn = _smooth((autumn_colour-threshold)/(1.-threshold))[:, None, None]
            gold = _smooth(turn/.54)
            russet = _smooth((turn-.32)/.68)
            color = _blend(_blend(summer, self.gold_leaf[visible], gold), old_color[visible], russet)
        return blades.reshape(-1, 3, 3), color.reshape(-1, 3), np.repeat(visible, self.leaf_face_count)

    def _fruit(self, triangles, albedo, wind_time, fruit_growth, autumn_colour):
        apples = triangles[self.fruit_start:].reshape(self.fruit_count, self.fruit_face_count, 3, 3)
        old_color = albedo[self.fruit_start:].reshape(self.fruit_count, self.fruit_face_count, 3)
        size = _smooth((fruit_growth-self.fruit_set)/(1.-self.fruit_set))
        visible = size > 1.e-4
        apples = apples[visible]
        if fruit_growth < 1.:
            response, _ = self.tree._wind(self.motion)
            pose = self.tree._pose(wind_time, self.motion, response)
            joint = (pose[self.tree.fruit_nodes[visible]] + self.fruit_crown[visible])[:, None, None, :]
            apples = joint + (apples-joint)*size[visible, None, None, None]**.63
        if autumn_colour >= 1.:
            color = old_color[visible]
        else:
            growth = _smooth((size[visible]-.18)/.67)[:, None, None]
            green = _blend(self.young_fruit[visible], self.green_fruit[visible], growth)
            threshold = self.fruit_blush[visible]
            red = _smooth((autumn_colour-threshold)/(1.-threshold))[..., None]
            color = _blend(green, old_color[visible], red)
        return apples.reshape(-1, 3, 3), color.reshape(-1, 3), np.repeat(visible, self.fruit_face_count)

    def mesh(self, time: float, *, leaf_out: float, autumn_colour: float,
             fruit_growth: float, wind_time: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return a World.draw triple, with the established bark faces first."""
        leaf_out, autumn_colour, fruit_growth = map(float, np.clip((leaf_out, autumn_colour, fruit_growth), 0., 1.))
        mesh = self.tree.mesh(wind_time, self.motion)
        if leaf_out == autumn_colour == fruit_growth == 1.:
            return mesh
        geometry, albedo, emission = mesh
        leaves, leaf_color, shown_leaves = self._leaves(geometry, albedo, time, wind_time, leaf_out, autumn_colour)
        fruit, fruit_color, shown_fruit = self._fruit(geometry, albedo, wind_time, fruit_growth, autumn_colour)
        wood = slice(0, self.wood_count)
        return (np.concatenate((geometry[wood], leaves, fruit)).astype(np.float32, copy=False),
                np.concatenate((albedo[wood], leaf_color, fruit_color)).astype(np.float32, copy=False),
                np.concatenate((emission[wood], emission[self.wood_count:self.fruit_start][shown_leaves],
                                emission[self.fruit_start:][shown_fruit])))

    def indexed_mesh(self, time, *, leaf_out, autumn_colour, fruit_growth, wind_time):
        """Keep each growing face aligned with the established canopy light map."""
        geometry, albedo, emission = self.tree.mesh(wind_time, self.motion)
        leaves, leaf_color, shown_leaves = self._leaves(
            geometry, albedo, time, wind_time, leaf_out, autumn_colour)
        fruit, fruit_color, shown_fruit = self._fruit(
            geometry, albedo, wind_time, fruit_growth, autumn_colour)
        visible = np.r_[np.ones(self.wood_count, dtype=bool), shown_leaves, shown_fruit]
        geometry = geometry.copy()
        albedo = albedo.copy()
        geometry[self.wood_count:][visible[self.wood_count:]] = np.concatenate((leaves, fruit))
        albedo[self.wood_count:][visible[self.wood_count:]] = np.concatenate((leaf_color, fruit_color))
        return (geometry, albedo, emission), visible

    def petal_mesh(self, time: float) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        """Individual petals from the approved bloom, including brief ground contact."""
        if time < PETAL_START or time > PETAL_END:
            return None
        petals = self._petals
        if petals is None:
            petals = _PetalDrop(self.tree, self.motion, self.scene)
            self._petals = petals
        return petals.mesh(time)


class _PetalDrop:
    """Closed-form gravity, linear drag and brief settling on the terrain."""

    def __init__(self, tree: OrchardTree, motion: Simulation, scene: Scene, *,
                 release_window=(PETAL_START,PETAL_RELEASE_END), breeze=None, focus=None,
                 capture_time=PETAL_START):
        rng = np.random.default_rng(332714)
        spring = SpringBlossoms(tree, motion)
        mesh, hue, _ = spring.mesh(capture_time, 1.)
        flowers = spring.opens.size
        facets = len(PETAL_RIM)
        petals = mesh.reshape(flowers, -1, 3, 3)[:, :5*facets].reshape(-1, facets, 3, 3)
        colors = hue.reshape(flowers, -1, 3)[:, :5*facets].reshape(-1, facets, 3)
        center = petals.mean(axis=(1, 2))
        weight = np.exp(np.clip(.28*(tree.root[1]-center[:, 1]), -.62, .57))
        count = min(215, len(petals))
        if focus is not None:
            screen = np.array([scene.camera.project(tuple(point)) for point in center])
            x,y = (screen-np.asarray(focus)).T
            weight *= np.exp(-.5*((x/51.)**2+(y/51.)**2))
            count = min(420,len(petals))
        chosen = rng.choice(len(petals), count, replace=False, p=weight/weight.sum())
        self.start = center[chosen]
        self.petals = petals[chosen]-self.start[:, None, None, :]
        self.colors = colors[chosen]
        start,end = release_window
        self.release = start + (end-start)*rng.beta(1.89, 2.43, count)
        self.velocity = rng.uniform(1.21, 2.17, count)
        self.delay = self.velocity/GRAVITY
        self.heading = rng.uniform(0., 2*np.pi, count)
        self.lateral = np.column_stack((np.cos(self.heading), np.sin(self.heading)))
        self.phase = rng.uniform(0., 2*np.pi, count)
        self.frequency = rng.uniform(9.3, 15.8, count)
        self.spin = rng.uniform(5.4, 11.2, count)
        self.breeze = np.asarray(motion.at(motion.duration).wind[:2])*1.12 if breeze is None else np.asarray(breeze)
        self._settle(scene)

    def _position(self, age: np.ndarray) -> np.ndarray:
        travel = age + self.delay*np.expm1(-age/self.delay)
        flutter = .12 * (1.-np.exp(-4.1*age)) * (np.sin(self.phase + self.frequency*age)-np.sin(self.phase))
        xy = self.start[:, :2] + travel[..., None]*self.breeze + flutter[..., None]*self.lateral
        z = self.start[:, 2]-self.velocity*travel
        return np.concatenate((xy, z[..., None]), axis=-1)

    def _settle(self, scene: Scene) -> None:
        step = 1/60
        ticks = np.arange(421)[:, None]*step
        sample = self._position(ticks)
        ground = scene.ground_height(sample[..., 0], sample[..., 1])
        height = np.maximum(0., ground)+.013
        crossing = sample[..., 2] <= height
        index = np.argmax(crossing, axis=0)
        columns = np.arange(len(self.start))
        previous = np.maximum(index-1, 0)
        gap = sample[previous, columns, 2]-height[previous, columns]
        enter = sample[index, columns, 2]-height[index, columns]
        fraction = np.clip(gap/np.maximum(gap-enter, 1.e-6), 0., 1.)
        self.contact = np.where(crossing.any(axis=0), (previous+fraction)*step, np.inf)
        self.floor = _blend(sample[previous, columns], sample[index, columns], fraction[:, None])
        self.floor[:, 2] = _blend(height[previous, columns], height[index, columns], fraction)
        self.water = ground[index, columns] < 0.

    def mesh(self, time: float) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        age = time-self.release
        settled = age-self.contact
        lifetime = np.where(self.water, .38, 1.02)
        scale = 1.-_smooth((settled-.16)/lifetime)
        mask = (age >= 0.) & (scale > .023)
        if not mask.any():
            return None
        local_time = np.maximum(0., np.minimum(age, self.contact))
        flying = self._position(local_time)
        position = np.where((settled < 0.)[:, None], flying, self.floor)[mask]
        angle = local_time[mask, None, None, None]*self.spin[mask, None, None, None]
        axis = np.column_stack((self.lateral[mask], np.zeros(mask.sum())))[:, None, None, :]
        local = self.petals[mask]
        along = np.sum(local*axis, axis=-1, keepdims=True)*axis
        rotated = local*np.cos(angle) + np.cross(axis, local)*np.sin(angle) + along*(1.-np.cos(angle))
        rotated[..., 2] *= (1.-.94*_smooth(settled[mask]/.11))[:, None, None]
        world = position[:, None, None, :] + scale[mask, None, None, None]*rotated
        geometry = world.reshape(-1, 3, 3).astype(np.float32)
        return geometry, self.colors[mask].reshape(-1, 3), np.zeros(len(geometry), np.float32)
