"""Meltwater runs downhill across the orchard's near bank into the pond."""

from __future__ import annotations

from math import tau

import numpy as np

from .model import Ripple, Scene


RELEASE_TIME = 17.
FEED_DURATION = 1.39
STEP = .018


def _trace_downhill(scene: Scene, source):
    """Follow the terrain gradient until the first crossing of the shore."""
    differential = np.array(((.014, 0.), (0., .014)))
    point = source
    points = [source]
    for _ in range(128):
        probes = np.concatenate((point+differential, point-differential))
        elevations = scene.ground_height(*probes.T)
        gradient = (elevations[:2]-elevations[2:])/.028
        grade = np.linalg.norm(gradient)
        if grade < .003:
            break
        following = point - STEP*gradient/grade
        if scene.is_water(following):
            dry, wet = point, following
            for _ in range(15):
                middle = (dry+wet)/2.
                if scene.is_water(middle):
                    wet = middle
                else:
                    dry = middle
            # Put the outgoing wave just inside the pond, on the same course.
            points.append(wet-.009*gradient/grade)
            xy = np.asarray(points)
            height = np.maximum(scene.ground_height(*xy.T), 0.)
            return np.column_stack((xy, height))
        if scene.ground_height(*following) >= scene.ground_height(*point):
            break
        points.append(following)
        point = following
    return None


def _route(scene: Scene):
    target = np.asarray(scene.camera.on_plane((378., 1147.), 0.)[:2])
    edges = np.array([(x,y,dx,dy,length,*normal,width)
                      for x,y,dx,dy,length,normal,width in scene.bank_edges])
    begin, direction = edges[:, :2], edges[:, 2:4]
    position = np.sum((target-begin)*direction, axis=1)/edges[:, 4]**2
    closest = begin + np.clip(position, .12, .88)[:, None]*direction
    proximity = np.linalg.norm(closest-target, axis=1)
    for index in np.argsort(proximity)[:6]:
        for portion in (.41, .36, .31):
            source = closest[index] + portion*edges[index, 7]*edges[index, 5:7]
            path = _trace_downhill(scene, source)
            if path is not None:
                return path
    raise ValueError("No downhill route from the near bank into the pond")


def _surface(scene: Scene, xy, lift):
    height = np.maximum(scene.ground_height(xy[..., 0], xy[..., 1]), 0.) + lift
    return np.concatenate((xy, height[..., None]), axis=-1)


def _ribbon_faces(surface):
    left, right = surface[:-1, :-1], surface[:-1, 1:]
    next_left, next_right = surface[1:, :-1], surface[1:, 1:]
    front = np.stack((left, next_left, right), axis=-2)
    back = np.stack((right, next_left, next_right), axis=-2)
    return np.stack((front, back), axis=2).reshape(-1, 3, 3)


class SpringRunoff:
    def __init__(self, scene: Scene, *, release_time: float = RELEASE_TIME, width=.17):
        self.scene = scene
        self.release_time = release_time
        self.path = _route(scene)
        stride = np.diff(self.path[:, :2], axis=0)
        distances = np.linalg.norm(stride, axis=1)
        slope = np.maximum(.007, -np.diff(self.path[:, 2])/distances)
        self.width = width
        depth = .032
        hydraulic_radius = width*depth/(width+2.*depth)
        # A shallow-flow approximation to travel time using Manning resistance.
        self.speeds = hydraulic_radius**(2./3.) * np.sqrt(slope)/.028
        self.travel = np.r_[0., np.cumsum(distances/self.speeds)]
        self.length = np.r_[0., np.cumsum(distances)]
        self.arrival_time = self.release_time + self.travel[-1]
        self.source = tuple(self.path[0])
        self.mouth = tuple(self.path[-1])
        axis = np.gradient(self.path[:, :2], axis=0)
        axis /= np.linalg.norm(axis, axis=1, keepdims=True)
        self.normal = np.stack((-axis[:, 1], axis[:, 0]), axis=1)

    def ripples_at(self, time: float) -> tuple[Ripple, ...]:
        rings = []
        for delay, strength in ((0., 1.), (.17, .71), (.39, .53), (.66, .37)):
            age = time-self.arrival_time-delay
            if 0. <= age < 2.15:
                amplitude = .024*strength*np.exp(-1.03*age)
                rings.append(Ripple(self.mouth, .031+.51*age, amplitude, -1))
        return tuple(rings)

    def _channel(self, ages, offsets, *, lift):
        centers = np.column_stack([np.interp(ages, self.travel, side) for side in self.path[:, :2].T])
        sides = np.column_stack([np.interp(ages, self.travel, side) for side in self.normal.T])
        xy = centers[:, None, :] + sides[:, None, :]*offsets[..., None]
        return _surface(self.scene, xy, lift)

    def _inlet(self, age):
        strength = np.clip(age/.14, 0., 1.)*np.clip((FEED_DURATION-age)/.24, 0., 1.)
        across = self.normal[0]
        along = np.array((across[1], -across[0]))
        origin = self.path[0, :2] - .072*along
        angles = np.arange(14)*tau/14
        rim = (origin + (.119*np.cos(angles)*along[:, None]
                         + .092*np.sin(angles)*across[:, None]).T*np.sqrt(strength))
        ring = _surface(self.scene, rim, .023)
        center = np.broadcast_to(_surface(self.scene, origin, .024), ring.shape)
        faces = np.stack((center, ring, np.roll(ring, -1, axis=0)), axis=1)
        shade = np.array((95., 137., 149.)) + 14.*np.cos(angles-.40)[:, None]
        return faces, shade

    def mesh(self, time: float):
        """Water film, inlet and advected highlights as ordinary world geometry."""
        age = time-self.release_time
        front = min(age, self.travel[-1])
        back = max(0., age-FEED_DURATION)
        if front <= back:
            return None
        center = self.travel[(back < self.travel) & (self.travel < front)]
        ages = np.r_[back, center, front]
        distance = np.interp(ages, self.travel, self.length)
        width = .087*(self.width/.17)*(.87+.16*np.sin(13.*distance)+.32*(distance/self.length[-1])**3)
        if age < self.travel[-1]:
            width *= .25 + .75*np.clip((front-ages)/.12, 0., 1.)
        if back > 0.:
            width *= .20 + .80*np.clip((ages-back)/.22, 0., 1.)
        offsets = width[:, None]*np.array((-1., -.53, .12, .53, 1.))
        surface = self._channel(ages, offsets, lift=.023)
        triangles = [_ribbon_faces(surface)]
        bands = np.array(((65., 105., 113.), (92., 151., 164.),
                          (121., 175., 180.), (67., 108., 115.)))
        film = .92 + .10*np.sin(29.*(.5*(ages[:-1]+ages[1:])-age))
        color = [np.repeat((film[:, None, None]*bands).reshape(-1, 3), 2, axis=0)]
        emission = [np.full(len(triangles[-1]), .34)]

        if age < FEED_DURATION:
            faces, shade = self._inlet(age)
            triangles.append(faces)
            color.append(shade)
            emission.append(np.full(len(shade), .31))

        for birth, offset in ((.03, -.025), (.14, .031), (.27, -.017), (.39, .026),
                              (.58, -.042), (.73, .014), (.84, -.019), (.97, .032),
                              (1.14, -.024), (1.29, .029)):
            center_age = age-birth
            if back < center_age < front:
                times = np.array((max(back, center_age-.049), min(front, center_age+.025)))
                side = np.array(((offset-.015, offset+.013), (offset-.008, offset+.021)))
                flecks = self._channel(times, side, lift=.028)
                triangles.append(_ribbon_faces(flecks))
                color.append(np.array(((206., 241., 242.), (157., 214., 222.))))
                emission.append(np.full(2, .86))

        return (np.concatenate(triangles).astype(np.float32),
                np.concatenate(color).astype(np.float32),
                np.concatenate(emission).astype(np.float32))
