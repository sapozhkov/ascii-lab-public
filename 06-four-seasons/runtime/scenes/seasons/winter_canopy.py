"""Shed the orchard canopy as the autumn shot dissolves into winter.

The detachment schedule compresses seasonal leaf loss for the shot. Visible
detached leaves use the same drag, turning and lift relationships as model.fly.
The turning term follows Andersen, Pesavento and Wang (2005),
doi:10.1017/S002211200500594X. Load, drag and timing are staging parameters.
"""

from __future__ import annotations

import numpy as np

from .model import GRASS, GRAVITY, Simulation
from .orchard_tree import OrchardTree
from .sway_tree import LEAF_FACES, unit


START = 6.15
END = 11.5
TRACK_HZ = 120
RELEASE_HZ = 30
BARE_BY = 8.86
BURIAL_START = 8.88
BURIAL_END = 9.40


def smooth(value):
    value = np.clip(value, 0., 1.)
    return value * value * (3. - 2. * value)


def release_frames(time: np.ndarray) -> np.ndarray:
    return START + np.ceil((time - START) * RELEASE_HZ) / RELEASE_HZ


class WinterCanopy:
    """A monotone tree face mask and independent trajectories in global seconds."""

    def __init__(self, tree: OrchardTree, autumn_motion: Simulation):
        self.tree = tree
        self.motion = autumn_motion
        self.wood_count = len(tree.wood_points)
        self.fruit_face_count = tree.fruit_faces.shape[1]
        self.rng = np.random.default_rng(423915)
        self._schedule()
        self._capture()
        self._simulate()
        self._prepare_snow()

    def _schedule(self) -> None:
        tree = self.tree
        twig_points = tree.points[tree.leaf_ends]
        x, y, z = twig_points.T
        # Adjacent twigs lose leaves on similar beats, with scatter on each stem.
        exposure = .08 * np.sin(1.16*x + .53*z) + .046 * np.cos(.81*y - .44*x)
        progress = np.clip(self.rng.beta(2.05, 2.21, len(x)) - exposure, 0., .994)
        leaf_release = START + (BARE_BY - START) * progress
        _, twig = np.unique(tree.leaf_ends, return_inverse=True)
        late_twigs = self.rng.random(twig.max() + 1) < .009
        late = late_twigs[twig]
        leaf_release[late] = 8.92 + self.rng.beta(1.30, 1.95, late.sum()) * 1.80
        fruit_release = 6.31 + 2.24 * self.rng.beta(2.0, 1.58, len(tree.fruit_nodes))
        self.leaf_release = release_frames(leaf_release)
        self.fruit_release = release_frames(fruit_release)

        # Prefer front-facing parts of the canopy. The mask accounts for every
        # leaf; only a sparse subset needs individual geometry after release.
        weight = np.exp(np.clip((tree.root[1] - y) * .22, -.42, .65))
        indices = self.rng.choice(len(x), min(len(x), 420), replace=False, p=weight / weight.sum())
        self.particle_leaves = np.sort(indices)
        self.particle_release = np.r_[self.leaf_release[self.particle_leaves], self.fruit_release]
        self.leaf_particle_count = len(self.particle_leaves)

    def active_faces(self, time: float) -> np.ndarray:
        """Keep all wood and the foliage and fruit currently attached to it."""
        return np.concatenate((np.ones(self.wood_count, dtype=bool),
                               np.repeat(time < self.leaf_release, len(LEAF_FACES)),
                               np.repeat(time < self.fruit_release, self.fruit_face_count)))

    def _capture(self) -> None:
        tree = self.tree
        leaves = self.particle_leaves
        n_leaf = self.leaf_particle_count
        indices = self.wood_count + leaves[:, None] * len(LEAF_FACES) + np.arange(len(LEAF_FACES))
        self.leaf_faces = np.empty((n_leaf, len(LEAF_FACES), 3, 3), dtype=np.float32)
        self.leaf_colors = tree.albedo[indices]
        self.fruit_colors = tree.albedo[-len(tree.fruit_nodes)*self.fruit_face_count:].reshape(-1, self.fruit_face_count, 3)
        self.fruit_faces = tree.fruit_faces
        self.origin = np.empty((len(self.particle_release), 3), dtype=np.float32)
        self.inherited_speed = np.empty_like(self.origin)
        response, _ = tree._wind(self.motion)
        pairs = np.column_stack((tree.leaf_starts[leaves], tree.leaf_ends[leaves]))
        sites = tree.leaf_sites[leaves]
        for time in np.unique(self.particle_release):
            before = tree._pose(time - 1/TRACK_HZ, self.motion, response)
            current = tree._pose(time, self.motion, response)
            leaf = np.flatnonzero(self.particle_release[:n_leaf] == time)
            if len(leaf):
                faces = tree.mesh(time, self.motion)[0][indices[leaf]]
                self.origin[leaf] = faces.mean(axis=(1, 2))
                self.leaf_faces[leaf] = faces - self.origin[leaf, None, None, :]
                joint_speed = TRACK_HZ * (current - before)[pairs[leaf]]
                self.inherited_speed[leaf] = joint_speed[:, 0] + sites[leaf] * (joint_speed[:, 1] - joint_speed[:, 0])
            fruit = np.flatnonzero(self.fruit_release == time)
            nodes = tree.fruit_nodes[fruit]
            self.origin[n_leaf + fruit] = current[nodes]
            self.inherited_speed[n_leaf + fruit] = TRACK_HZ * (current[nodes] - before[nodes])

    def _simulate(self) -> None:
        count = len(self.particle_release)
        n_leaf = self.leaf_particle_count
        n_fruit = count - n_leaf
        is_leaf = np.arange(count) < n_leaf
        ticks = round((END - START) * TRACK_HZ) + 1
        launch = np.rint((self.particle_release - START) * TRACK_HZ).astype(int)
        position, velocity = self.origin.copy(), self.inherited_speed.copy()
        angle = np.zeros(count, np.float32)
        spin = np.r_[self.rng.uniform(-1.1, 1.1, n_leaf), self.rng.uniform(-1.9, 1.9, n_fruit)].astype(np.float32)
        attitude = self.rng.uniform(-np.pi, np.pi, count)
        camber = self.rng.uniform(-1., 1., count)
        terminal = np.r_[self.rng.uniform(2.25, 3.65, n_leaf), self.rng.uniform(15., 21., n_fruit)]
        drag_gain = GRAVITY / terminal**2
        clearance = np.r_[np.full(n_leaf, .016), -self.fruit_faces[..., 2].min(axis=(1, 2))]
        air_spin_axis = self.rng.uniform(0., 2*np.pi, count)
        self.axes = unit(np.column_stack((np.cos(air_spin_axis), np.sin(air_spin_axis),
                                          self.rng.uniform(-.24, .24, count)))).astype(np.float32)
        self.contact = np.full(count, np.inf)
        self.water = np.zeros(count, dtype=bool)
        self.track_positions = np.empty((ticks, count, 3), np.float32)
        self.track_angles = np.empty((ticks, count), np.float32)
        dt = 1 / TRACK_HZ
        scene = self.tree.scene
        for step in range(ticks):
            time = START + step * dt
            self.track_positions[step] = position
            self.track_angles[step] = angle
            available = np.flatnonzero((launch <= step) & np.isinf(self.contact))
            if not len(available) or step + 1 == ticks:
                continue
            relative = np.asarray(self.motion.at(time).wind) - velocity[available]
            speed = np.linalg.norm(relative, axis=1)
            rx, ry, rz = relative.T
            plate = is_leaf[available]
            tilt = angle[available] + attitude[available]
            frontage = np.where(plate, .35 + .65 * np.cos(tilt)**2, 1.)
            drag = (drag_gain[available] * frontage * speed)[:, None] * relative
            torque = 3.1 * speed * (np.sin(2.*(np.arctan2(rz, rx) - tilt)) + .31 * camber[available])
            spin[available] += dt * (torque*plate - 1.4*spin[available])
            angle[available] += dt * spin[available]
            crosswind = np.column_stack((-rz, .16*ry, rx))
            lift = .16 * (plate * spin[available])[:, None] * crosswind
            velocity[available] += dt * (drag + lift + (0., 0., -GRAVITY))
            finish = position[available] + dt * velocity[available]

            near = np.flatnonzero(finish[:, 2] - clearance[available] <= GRASS)
            if len(near):
                ground = scene.ground_height(finish[near, 0], finish[near, 1])
                level = np.maximum(0., ground) + clearance[available[near]]
                hits = np.flatnonzero(finish[near, 2] <= level)
                local = near[hits]
                impact = available[local]
                first = position[impact]
                last = finish[local]
                along = np.clip((first[:, 2] - level[hits]) / np.maximum(1.e-6, first[:, 2] - last[:, 2]), 0., 1.)
                finish[local] = first + along[:, None] * (last - first)
                finish[local, 2] = level[hits]
                self.contact[impact] = time + dt * along
                self.water[impact] = ground[hits] < 0.
                velocity[impact] = 0.
            position[available] = finish

    def fallen_mesh(self, time: float, *, fruit_on_camera=None) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        """Mesh of the falling sample and recently landed objects during burial."""
        if time < START or time > END:
            return None
        age = time - self.contact
        burial = 1.-smooth((time - BURIAL_START) / (BURIAL_END - BURIAL_START))
        scale = np.where(age < 0., 1., np.where(self.water, 1.-smooth(age/.48), burial))
        visible = (self.particle_release <= time) & (scale > .015)
        if fruit_on_camera is not None:
            visible[self.leaf_particle_count:] &= fruit_on_camera
        if not visible.any():
            return None
        cursor = min((time - START)*TRACK_HZ, len(self.track_positions)-1)
        left = int(cursor)
        right = min(left+1, len(self.track_positions)-1)
        weight = np.float32(cursor - left)
        position = (1.-weight)*self.track_positions[left] + weight*self.track_positions[right]
        angle = (1.-weight)*self.track_angles[left] + weight*self.track_angles[right]
        cutoff = self.leaf_particle_count
        triangles, colors = [], []
        for faces, albedo, span in ((self.leaf_faces, self.leaf_colors, slice(0, cutoff)),
                                     (self.fruit_faces, self.fruit_colors, slice(cutoff, None))):
            keep = visible[span]
            if not keep.any():
                continue
            axes = self.axes[span][keep, None, None, :]
            phase = angle[span][keep, None, None, None]
            local = faces[keep]
            along = np.sum(local * axes, axis=-1, keepdims=True) * axes
            turned = local*np.cos(phase) + np.cross(axes, local)*np.sin(phase) + along*(1.-np.cos(phase))
            if span.start == 0:
                flatten = (1.-.91*smooth(age[span][keep]/.12))[:, None, None]
                turned[..., 2] *= flatten
            world = turned * scale[span][keep, None, None, None] + position[span][keep, None, None, :]
            triangles.append(world.reshape(-1, 3, 3))
            colors.append(albedo[keep].reshape(-1, 3))
        mesh = np.concatenate(triangles).astype(np.float32, copy=False)
        return mesh, np.concatenate(colors), np.zeros(len(mesh), np.float32)

    def _prepare_snow(self) -> None:
        tree = self.tree
        wood = tree.rest_mesh[:self.wood_count]
        normal = unit(np.cross(wood[:, 1] - wood[:, 0], wood[:, 2] - wood[:, 0]))
        radius = np.linalg.norm(tree.wood_points, axis=-1).mean(axis=1)
        height = wood[..., 2].mean(axis=1) - tree.root[2]
        self.snow_faces = np.flatnonzero((normal[:, 2] > .48) & (radius > .075) & (height > .83))
        self.snow_lift = .028 + .058 * normal[self.snow_faces, 2]
        self.snow_colors = np.array((199., 219., 231.), np.float32) * self.rng.uniform(.89, 1.06, (len(self.snow_faces), 1))

    def branch_snow(self, time: float, load: float) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        """Coat upper surfaces of the thick limbs as the snow load rises to one."""
        if load <= .02 or not len(self.snow_faces):
            return None
        tree = self.tree
        response, _ = tree._wind(self.motion)
        points = tree._pose(time, self.motion, response)
        coated = tree.wood_points[self.snow_faces] + points[tree.wood_nodes[self.snow_faces]]
        growth = float(smooth((load-.02)/.75))
        center = coated.mean(axis=1, keepdims=True)
        coated = center + np.float32(.08 + .92*growth) * (coated - center)
        coated[..., 2] += (.006 + growth*self.snow_lift)[:, None]
        return (coated, self.snow_colors.astype(np.float32), np.zeros(len(coated), np.float32))
