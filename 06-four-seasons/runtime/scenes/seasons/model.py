"""Autumn: a gust detaches leaves, and water responds to contact.

World coordinates are metres. X points right, Y away from the camera, Z up.
This module computes state independently of any RGB or ASCII renderer.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from math import atan2, cos, exp, hypot, isfinite, pi, sin, sqrt

import numpy as np

Vec2 = tuple[float, float]
Vec3 = tuple[float, float, float]

STEP = 1 / 240
DURATION = 7.0
GRAVITY = 9.81
AIR_DENSITY = 1.225
GRASS = .32
BANK_WIDTH = .96


def plus(a: Vec3, b: Vec3) -> Vec3:
    return a[0] + b[0], a[1] + b[1], a[2] + b[2]


def minus(a: Vec3, b: Vec3) -> Vec3:
    return a[0] - b[0], a[1] - b[1], a[2] - b[2]


def scale(v: Vec3, gain: float) -> Vec3:
    return v[0] * gain, v[1] * gain, v[2] * gain


def mix(a: Vec3, b: Vec3, weight: float) -> Vec3:
    return plus(a, scale(minus(b, a), weight))


@dataclass(frozen=True)
class Camera:
    width: int = 1080
    height: int = 1296
    eye_height: float = 5.4
    focal: float = 1120.
    pitch: float = .098
    offset_x: float = 0.
    offset_y: float = 0.

    @property
    def principal_x(self):
        return self.width/2+self.offset_x

    @property
    def principal_y(self):
        return self.height/2+self.offset_y

    def project(self, position: Vec3) -> Vec2:
        x, y, z = position
        c, s = cos(self.pitch), sin(self.pitch)
        h = z - self.eye_height
        depth = c*y - s*h
        return self.principal_x + self.focal*x/depth, self.principal_y - self.focal*(s*y+c*h)/depth

    def on_plane(self, pixel: Vec2, elevation: float) -> Vec3:
        q = (self.principal_y - pixel[1]) / self.focal
        c, s = cos(self.pitch), sin(self.pitch)
        depth = (elevation - self.eye_height) * (c+q*s)/(q*c-s)
        return self.at_depth(pixel, depth)

    def at_depth(self, pixel: Vec2, y: float) -> Vec3:
        q = (self.principal_y - pixel[1]) / self.focal
        c, s = cos(self.pitch), sin(self.pitch)
        h = y * (q*c-s)/(c+q*s)
        return (pixel[0]-self.principal_x)*(c*y-s*h)/self.focal, y, h+self.eye_height


@dataclass(frozen=True)
class Scene:
    camera: Camera
    pond: tuple[Vec3, ...]
    trunk: tuple[Vec3, ...]
    crown: tuple[Vec3, ...]
    cottage: tuple[Vec3, ...]
    forest: tuple[Vec3, ...]
    mountain: tuple[Vec3, ...]
    gust_depth: float = 18.
    gust_velocity: Vec3 = (2.10,-4.70,.22)
    water_roughness: Vec2 = (.071,.012)
    water_glint: float = 0.
    bank_spread: float = 1.

    @cached_property
    def bank_edges(self):
        edges = []
        for start, end in zip(self.pond, self.pond[1:] + self.pond[:1]):
            x, y, _ = start
            dx, dy, _ = minus(end, start)
            length = hypot(dx, dy)
            normal = (-dy/length, dx/length)
            width = self.bank_spread*(BANK_WIDTH-.38*(1.+normal[1]))
            edges.append((x, y, dx, dy, length, normal, width))
        return tuple(edges)

    def ground_height(self, x, y):
        """Height of the turf above (or of the bank below) the pond plane."""
        wide_bank = self.bank_spread>1.
        ratio_sq = np.full_like(x,5.29 if wide_bank else 1.,dtype=float)
        submerged = np.zeros_like(x, dtype=bool)
        for sx, sy, dx, dy, length, _, width in self.bank_edges:
            along = np.clip(((x-sx)*dx+(y-sy)*dy)/(length*length), 0., 1.)
            dist_sq = (x-sx-along*dx)**2 + (y-sy-along*dy)**2
            ratio_sq = np.minimum(ratio_sq, dist_sq/(width*width))
            if dy:
                crosses = (sy > y) != (sy+dy > y)
                submerged ^= crosses & (x < sx+dx*(y-sy)/dy)
        radial = np.sqrt(ratio_sq)
        ratio = np.minimum(radial,1.)
        height = GRASS*ratio*(.59+.41*ratio)
        if wide_bank:
            # A low roll along the slope. The shore and the level turf stay fixed.
            roll = .29 + .26*np.sin(1.6*x+.95*y) + .15*np.sin(3.33*x-1.92*y)
            height += GRASS*ratio*(1.-ratio)*roll
            apron = np.maximum(0.,1.-((radial-1.08)/1.17)**2)**2
            hollow = .052+.091*(.5+.5*np.sin(1.61*x-1.07*y))
            height -= ratio**2*(3.-2.*ratio)*apron*hollow
        return np.where(submerged, -height, height)

    def is_water(self, position: Vec2) -> bool:
        x, y = position
        inside = False
        previous_x, previous_y, _ = self.pond[-1]
        for edge_x, edge_y, _ in self.pond:
            if (previous_y > y) != (edge_y > y):
                crossing = edge_x + (previous_x-edge_x)*(y-edge_y)/(previous_y-edge_y)
                if x < crossing:
                    inside = not inside
            previous_x, previous_y = edge_x, edge_y
        return inside


def scene_from_reference() -> Scene:
    camera = Camera()
    root = camera.on_plane((345, 855), GRASS)
    # Trace the open water at the grass line. Close the contour off-camera.
    shore = (
        (150, 1028), (160, 1006), (182, 988), (218, 974), (261, 959),
        (320, 949), (390, 939), (470, 928), (551, 922), (632, 921),
        (710, 915), (790, 913), (850, 908), (930, 903), (1010, 901),
        (1080, 899), (1160, 896), (1160, 1246), (1080, 1232),
        (1040, 1226), (980, 1219), (920, 1213), (860, 1205), (800, 1196),
        (738, 1187), (680, 1178), (622, 1164), (565, 1151), (500, 1138),
        (441, 1124), (382, 1109), (323, 1097), (271, 1084), (229, 1072),
        (187, 1053), (163, 1042),
    )
    pond = []
    for a, b in zip(shore, shore[1:] + shore[:1]):
        pond.extend(tuple((1-t)*left+t*right for left, right in zip(a, b)) for t in (.15, .85))
    crown = (
        (26, 628), (78, 364), (209, 150), (384, 96), (548, 218),
        (645, 367), (692, 567), (554, 692), (383, 740), (154, 716),
    )
    house_depth = camera.on_plane((855, 811), GRASS)[1]
    return Scene(
        camera=camera,
        pond=tuple(camera.on_plane(point, 0) for point in pond),
        trunk=(root, camera.at_depth((349, 740), root[1]), camera.at_depth((377, 569), root[1])),
        crown=tuple(camera.at_depth(point, root[1]) for point in crown),
        cottage=tuple(camera.at_depth(point, house_depth) for point in (
            (720, 805), (720, 742), (778, 653), (940, 669), (1008, 739),
            (1002, 805), (848, 812), (848, 742), (778, 653),
        )),
        forest=tuple(camera.at_depth(point, 41) for point in (
            (0, 749), (98, 713), (235, 729), (385, 666), (525, 725),
            (664, 668), (735, 598), (879, 564), (993, 476), (1080, 507),
        )),
        mountain=tuple(camera.at_depth(point, 440) for point in (
            (0, 586), (219, 644), (451, 581), (646, 469), (812, 408), (912, 386), (1080, 441),
        )),
    )


SCENE = scene_from_reference()


@dataclass(frozen=True)
class Leaf:
    anchor: Vec3
    mass: float
    area: float
    break_force: float
    initial_angle: float
    camber: float


LEAVES = tuple(
    Leaf(SCENE.camera.at_depth(pixel, depth), mass, area, threshold, angle, camber)
    for pixel, depth, mass, area, threshold, angle, camber in (
        ((589, 565), 18.4, .00073, .0040, .019, -.45, .95),
        ((650, 531), 18.1, .00059, .0033, .024, .65, -.78),
        ((552, 623), 17.5, .00078, .0045, .030, -.90, .52),
        ((627, 602), 17.9, .00064, .0036, .028, .35, -1.0),
    )
)
def wind_at(t: float, point: Vec3, strength: float, scene: Scene = SCENE) -> Vec3:
    x, y, _ = point
    # The gust reaches the left side first. Its strength also varies in depth.
    time_from_peak = t - 1.02 - .075*(x-scene.trunk[-1][0])
    pulse = exp(-.5*(time_from_peak/.69)**2) * exp(-.018*(y-scene.gust_depth)**2)
    return scale(plus((.22,-.18,0.),scale(scene.gust_velocity,pulse)),strength)


@dataclass(frozen=True)
class Pose:
    position: Vec3
    velocity: Vec3
    angle: float
    spin: float
    phase: str
    drag: Vec3 = (0., 0., 0.)


@dataclass(frozen=True)
class Event:
    leaf: int
    time: float
    position: Vec3
    velocity: Vec3
    surface: str


@dataclass(frozen=True)
class Ripple:
    position: Vec3
    radius: float
    amplitude: float
    leaf: int


@dataclass(frozen=True)
class Frame:
    time: float
    wind: Vec3
    sway: Vec3
    leaves: tuple[Pose, ...]


@dataclass(frozen=True)
class Simulation:
    frames: tuple[Frame, ...]
    releases: tuple[Event, ...]
    impacts: tuple[Event, ...]

    @property
    def duration(self) -> float:
        return self.frames[-1].time

    def at(self, time: float) -> Frame:
        time = max(0., min(self.duration, time))
        cursor = time / STEP
        i = int(cursor)
        a, b = self.frames[i], self.frames[min(i+1, len(self.frames)-1)]
        fraction = cursor-i
        contacts = {event.leaf: event for event in self.impacts if a.time < event.time <= b.time}
        leaves = []
        for index, (p, q) in enumerate(zip(a.leaves, b.leaves)):
            hit = contacts.get(index)
            phase = p.phase if time < b.time else q.phase
            position = mix(p.position, q.position, fraction)
            velocity = mix(p.velocity, q.velocity, fraction)
            drag = mix(p.drag, q.drag, fraction)
            if hit is not None:
                if time < hit.time:
                    until_contact = (time-a.time)/(hit.time-a.time)
                    position = mix(p.position, hit.position, until_contact)
                    velocity = mix(p.velocity, hit.velocity, until_contact)
                    drag = p.drag
                else:
                    position, velocity, phase, drag = hit.position, q.velocity, q.phase, q.drag
            leaves.append(Pose(position, velocity, p.angle+(q.angle-p.angle)*fraction,
                               p.spin+(q.spin-p.spin)*fraction, phase, drag))
        return Frame(time, mix(a.wind,b.wind,fraction), mix(a.sway,b.sway,fraction), tuple(leaves))

    def ripples_at(self, time: float) -> tuple[Ripple, ...]:
        rings = []
        for hit in self.impacts:
            if hit.surface != "water":
                continue
            elapsed = time-hit.time
            impact_speed = -hit.velocity[2]
            for delay, speed, weight in ((0., .47, 1.), (.14, .36, .52)):
                age = elapsed-delay
                if 0. <= age < 3.:
                    amplitude = .010 * impact_speed * weight * exp(-1.08*age)
                    rings.append(Ripple(hit.position, .015+speed*age, amplitude, hit.leaf))
        return tuple(rings)


def drag_acceleration(leaf: Leaf, relative: Vec3, angle: float) -> Vec3:
    effective_area = leaf.area * (.35 + .65*cos(angle)**2)
    force_factor = .5 * AIR_DENSITY * effective_area * sqrt(sum(x*x for x in relative))
    return scale(relative, force_factor/leaf.mass)


def fly(leaf: Leaf, pose: Pose, wind: Vec3) -> Pose:
    relative = minus(wind, pose.velocity)
    speed = sqrt(sum(x*x for x in relative))
    drag = drag_acceleration(leaf, relative, pose.angle)
    air_angle = atan2(relative[2], relative[0])
    torque = 3.1*speed*(sin(2*(air_angle-pose.angle))+.31*leaf.camber)
    spin = pose.spin + (torque-1.4*pose.spin)*STEP
    # A reduced rotation-induced cross-flow force, perpendicular to the flow.
    sideways = (-relative[2], relative[1]*.16, relative[0])
    lift = scale(sideways, .28*spin)
    velocity = plus(pose.velocity, scale(plus(plus(drag, lift), (0.,0.,-GRAVITY)), STEP))
    return Pose(plus(pose.position, scale(velocity, STEP)), velocity,
                pose.angle+spin*STEP, spin, "air", drag)


def touchdown(a: Pose, b: Pose, scene: Scene = SCENE) -> tuple[float, Vec3, str] | None:
    """Intersect the step with the water plane or the sloping ground."""
    x, y, z = b.position
    if z > GRASS or z > max(0., float(scene.ground_height(x, y))):
        return None
    above, below = 0., 1.
    for _ in range(16):
        fraction = (above+below)/2
        x, y, z = mix(a.position, b.position, fraction)
        if z > max(0., float(scene.ground_height(x, y))):
            above = fraction
        else:
            below = fraction
    x, y, _ = mix(a.position, b.position, below)
    height = float(scene.ground_height(x, y))
    return below, (x, y, max(0., height)), "water" if height < 0 else "ground"


def drift(pose: Pose, breeze: Vec3, scene: Scene = SCENE) -> Pose:
    current = (breeze[0]*.055, breeze[1]*.055, 0.)
    velocity = mix(pose.velocity, current, 1-exp(-6.5*STEP))
    position = plus(pose.position,scale(velocity,STEP))
    angle_residual = (pose.angle+pi/2) % pi-pi/2
    angle = pose.angle-angle_residual*(1-exp(-8*STEP))
    if not scene.is_water(position[:2]):
        water, land = 0., 1.
        for _ in range(12):
            middle = (water+land)/2
            if scene.is_water(mix(pose.position, position, middle)[:2]):
                water = middle
            else:
                land = middle
        x, y, _ = mix(pose.position, position, land)
        return Pose((x, y, float(scene.ground_height(x, y))), (0.,0.,0.), angle, 0., "ground")
    return Pose(position,velocity,angle,0.,"water")


def simulate(*, wind_scale: float = 1., scene: Scene = SCENE, leaf_specs: tuple[Leaf, ...] = LEAVES,
             wind_field=wind_at, release_after=None) -> Simulation:
    if not isfinite(wind_scale) or wind_scale < 0.:
        raise ValueError("Wind strength must be finite and nonnegative.")
    sway = sway_speed = (0.,0.,0.)
    leaves = tuple(Pose(leaf.anchor, (0.,0.,0.), leaf.initial_angle, 0., "attached") for leaf in leaf_specs)
    frames, releases, impacts = [], [], []
    for i in range(round(DURATION/STEP)+1):
        time = i*STEP
        wind = wind_field(time, scene.trunk[-1], wind_scale, scene)
        frames.append(Frame(time, wind, sway, leaves))
        pressure = hypot(wind[0],wind[1])
        force = scale((wind[0],wind[1],0.), .105*pressure)
        acceleration = minus(minus(force,scale(sway,19.)),scale(sway_speed,4.8))
        sway_speed = plus(sway_speed,scale(acceleration,STEP))
        sway = plus(sway,scale(sway_speed,STEP))
        updated = []
        for k, (leaf, pose) in enumerate(zip(leaf_specs, leaves)):
            if pose.phase == "attached":
                position = plus(leaf.anchor,sway)
                breeze = wind_field(time,position,wind_scale,scene)
                drag = drag_acceleration(leaf,minus(breeze,sway_speed),leaf.initial_angle)
                loose = release_after is None or time>=release_after[k]
                if loose and sqrt(sum(v*v for v in drag))*leaf.mass > leaf.break_force:
                    releases.append(Event(k,time+STEP,position,sway_speed,"air"))
                    pose = Pose(position,sway_speed,leaf.initial_angle,.65*leaf.camber,"air",drag)
                else:
                    pose = Pose(position,sway_speed,leaf.initial_angle,0.,"attached",drag)
            elif pose.phase == "air":
                next_pose = fly(leaf,pose,wind_field(time,pose.position,wind_scale,scene))
                hit = touchdown(pose,next_pose,scene)
                if hit is None:
                    pose = next_pose
                else:
                    fraction, position, surface = hit
                    velocity = mix(pose.velocity,next_pose.velocity,fraction)
                    impacts.append(Event(k,time+fraction*STEP,position,velocity,surface))
                    planar = (velocity[0]*.13,velocity[1]*.13,0.) if surface == "water" else (0.,0.,0.)
                    pose = Pose(position,planar,next_pose.angle,0.,surface)
            elif pose.phase == "water":
                pose = drift(pose,wind_field(time,pose.position,wind_scale,scene),scene)
            updated.append(pose)
        leaves = tuple(updated)
    return Simulation(tuple(frames),tuple(releases),tuple(sorted(impacts,key=lambda hit: hit.time)))
