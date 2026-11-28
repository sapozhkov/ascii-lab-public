"""Gliding dynamics, bird geometry and the 16-second camera orbit."""

from dataclasses import dataclass, replace
import math
from math import cos, radians, sin, tau

import numpy as np


FPS = 24


MASS, AREA, AIR_DENSITY = .702, .156, 1.225


GRAVITY = np.array((0., 0., -9.81))


UP = np.array((0., 0., 1.))


TORSO = [(-.018,.192), (.010,.205), (.023,.187), (.028,.158), (.037,.125),
         (.052,.095), (.064,.054), (.065,-.029), (.055,-.100), (.034,-.158),
         (.012,-.193), (-.025,-.184), (-.046,-.138), (-.061,-.074),
         (-.059,.028), (-.048,.087), (-.032,.124), (-.026,.162)]


WING = [(.038,.066), (.106,.099), (.200,.110), (.288,.095), (.352,.065),
        (.388,.027), (.390,-.025), (.354,-.082), (.289,-.116), (.196,-.138),
        (.111,-.139), (.047,-.105)]


PRIMARY = [
    ((.330,.058), (.516,.024), .020),
    ((.328,.036), (.518,-.023), .020),
    ((.321,.014), (.491,-.076), .020),
    ((.311,-.012), (.449,-.124), .023),
    ((.298,-.034), (.395,-.162), .025),
]


SECONDARY = [
    ((.254,-.022), (.326,-.139), .027),
    ((.207,-.039), (.272,-.158), .027),
    ((.153,-.036), (.210,-.159), .028),
    ((.102,-.023), (.151,-.158), .028),
]


def unit(vector):
    return vector / np.linalg.norm(vector)


def smooth(value):
    value = np.clip(value, 0., 1.)
    return value * value * (3. - 2. * value)


@dataclass
class Pose:
    position: np.ndarray
    velocity: np.ndarray
    bank: float
    roll_rate: float
    tip: float
    lift: np.ndarray
    drag: np.ndarray


@dataclass(frozen=True)
class FlightSetup:
    start: tuple
    heading: tuple
    bank: float
    goal: tuple
    frames: int
    time_scale: float


GLIDE = FlightSetup((1.02, -1.61, 2.94), (-.68, .73), -9.,
                    (-.80, 2.35, 2.40), 108, .12)


def forces(position, velocity, bank):
    # The streak of rising air is a small spatial perturbation in this study.
    thermal = .54 * math.exp(-((position[0] + .08)**2 + (position[1] - .16)**2) / .73)
    air = velocity - np.array((0., 0., thermal))
    speed = np.linalg.norm(air)
    forward = unit(air)
    right = unit(np.cross(forward, UP))
    level_up = np.cross(right, forward)
    force_up = level_up * math.cos(bank) + right * math.sin(bank)
    pressure_area = .5 * AIR_DENSITY * speed**2 * AREA
    cl = .84 + .09 * abs(math.sin(bank))
    cd = .034 + .073 * cl**2
    return pressure_area * cl * force_up / MASS, -pressure_area * cd * forward / MASS


def flight(setup=GLIDE):
    position = np.array(setup.start)
    velocity = np.r_[9.1 * unit(np.array(setup.heading)), -.77]
    bank, roll_rate, tip = math.radians(setup.bank), 0., 0.
    goal = np.array(setup.goal)
    step = setup.time_scale / (FPS * 4)
    samples = []
    for sub in range(4 * setup.frames):
        lift, drag = forces(position, velocity, bank)
        if sub % 4 == 0:
            samples.append(Pose(position.copy(), velocity.copy(), bank, roll_rate, tip, lift, drag))
        course = unit(velocity[:2])
        desired = unit(goal[:2] - position[:2])
        error = math.atan2(course[1] * desired[0] - course[0] * desired[1], np.dot(course, desired))
        target = float(np.clip(1.24 * error, -.47, .47))
        roll_rate += (125. * (target - bank) - 14. * roll_rate) * step
        bank += roll_rate * step
        tip += (.028 * roll_rate - tip) * (step / .11)
        velocity += (lift + drag + GRAVITY) * step
        position += velocity * step
    return samples


def vane(root, tip, width):
    root, tip = np.asarray(root), np.asarray(tip)
    direction = tip - root
    cross = unit(np.array((-direction[1], direction[0]))) * width
    return np.array((root - cross*.38, root + cross*.52,
                     root + direction*.55 + cross*.62, tip + cross*.14,
                     tip - cross*.15, root + direction*.73 - cross*.50))


def geometry(pose):
    forward = unit(pose.velocity)
    level_right = unit(np.cross(forward, UP))
    level_up = np.cross(level_right, forward)
    right = level_right * math.cos(pose.bank) - level_up * math.sin(pose.bank)
    up = np.cross(right, forward)

    def world(points, side=0):
        points = np.asarray(points)
        span = points[:, 0]
        flex = (abs(span) / .52)**2 * (.065 - side * pose.tip * .78)
        flex *= (side != 0)
        return pose.position + span[:, None] * right + points[:, 1, None] * forward + flex[:, None] * up

    surfaces = []
    for i in range(-2, 3):
        root = (i*.016, -.111)
        end = (i*(.034 + .007*abs(pose.bank)), -.292 + abs(i)*.012)
        surfaces.append((world(vane(root, end, .035)), world([root, end]), .36, 0))
    joints = list(world([(0., .192), (0., 0.), (0., -.284)]))
    for side in (-1, 1):
        sweep = 1. - .11*abs(pose.bank)
        tip_reach = 1. - .03*max(0., side*pose.roll_rate)
        wrist = (.345, .056)
        for root, end, thickness in SECONDARY + PRIMARY:
            end = (end[0]*tip_reach, end[1] - .050*(1.-sweep))
            geom = vane(root, end, thickness) * (side,1)
            axis = np.array([root, end]) * (side,1)
            primary = root[0] > .29
            surfaces.append((world(geom, side), world(axis, side), .90 if primary else .57, side))
        surfaces.append((world(np.asarray(WING) * (side, 1), side),
                         world([(.046*side,.049), (.344*side,.033)], side), .40, side))
        joints.extend(world(np.array([wrist, (.517*tip_reach, -.018)])*(side,1), side))
    surfaces.append((world(TORSO), world([(0., .144), (0., -.154)]), .16, 0))
    return surfaces, np.asarray(joints)


COLS, ROWS = 144, 128


CW, CH = 6, 12


WIDTH, HEIGHT = COLS * CW, ROWS * CH


SUN = unit(np.array((-.34, .28, .90)))


VERTICAL_TANGENT = .89


FOCAL = HEIGHT / (2 * VERTICAL_TANGENT)


CROSS = 66


A2_FRAME = 27


A2_FLIGHT = FlightSetup((-5.90082524, 7.20960598, 9.37266133), (.57357644, -.81915204), -5.,
                        (-.73863731, -.16276242, 8.67266133), 132, .24)


def packed(mesh):
    return np.ascontiguousarray(mesh, dtype=np.float32)


def camera_path(poses, layout="checkpoint"):
    # The path slides sideways past the near tree and then eases its aim upward.
    # At CROSS the lens is geometrically on the ray through the bird's centre.
    crossing = poses[CROSS].position
    height = 1.65
    aperture = crossing - SUN * ((crossing[2]-height)/SUN[2])
    pivot = smooth(CROSS/(len(poses)-1))
    framing = smooth(A2_FRAME/(len(poses)-1))
    cameras = []
    for i in range(len(poses)):
        phase = smooth(i/(len(poses)-1))
        travel = phase - pivot
        offset = (.64,-.12,.06) if layout == "a2" else (.90,-.16,.07)
        eye = aperture + np.array(offset)*travel
        if layout == "a2":
            aim = (-.551531 + .094*(phase-framing), .6061547 - .104*(phase-framing), .81)
        elif layout == "reference":
            aim = (-.320 + .105*travel, .613 - .13*travel, .81)
        else:
            aim = (-.105 + .16*travel, .46 - .20*travel, .89)
        forward = unit(np.array(aim))
        right = unit(np.cross(forward,UP))
        upward = np.cross(right,forward)
        if layout == "a2":
            angle = math.radians(-19.)
            right,upward = (right*math.cos(angle)+upward*math.sin(angle),
                            upward*math.cos(angle)-right*math.sin(angle))
        cameras.append(np.stack((eye,right,upward,forward)))
    return cameras


def screen(points, camera, directions=False):
    eye,right,up,forward = camera
    rel = np.asarray(points) if directions else np.asarray(points)-eye
    depth = rel @ forward
    return np.stack((WIDTH/2 + FOCAL*(rel @ right)/depth,
                     HEIGHT/2 - FOCAL*(rel @ up)/depth), axis=-1)


def wings(pose):
    surfaces,joints = geometry(pose)
    triangles = []
    for polygon, _, reflectance, _ in surfaces:
        center = polygon.mean(axis=0)
        color = np.array((.025,.019,.014)) * (1 + reflectance*.65)
        for a,b in zip(polygon, np.roll(polygon,-1,axis=0)):
            triangles.append(np.r_[center,a,b,color,0.])
    return packed(triangles), surfaces, joints


def record(index, pose, camera, joints, metrics):
    forest_light,lens,bird_clear = map(float,metrics)
    return dict(t=index/FPS,eye=camera[0].tolist(),p=pose.position.tolist(),
                v=pose.velocity.tolist(),lift=pose.lift.tolist(),drag=pose.drag.tolist(),
                xy=screen(pose.position,camera).tolist(),joints=screen(joints,camera).tolist(),
                sun_xy=screen(SUN,camera,directions=True).tolist(),
                lens=lens,forest=forest_light,bird=bird_clear)


DURATION = 20


SHORT_DURATION = 16


SUBFRAMES = 12


LOOP_CROSSING_SECONDS = 3.


ANGLED_LOOP_DEGREES = 115.


CAMERA_AXIS_A = np.array((-.115, .521, -.074))


CAMERA_AXIS_B = np.array((-.334, -.074, .069))


def sample_pose(poses, source):
    sample = source * SUBFRAMES
    earlier = int(sample)
    fraction = sample - earlier
    left, right = poses[earlier:earlier + 2]
    attributes = ("position", "velocity", "bank", "roll_rate", "tip", "lift", "drag")
    return replace(left, **{
        name: getattr(left, name) + (getattr(right, name) - getattr(left, name)) * fraction
        for name in attributes
    })


def orbit_camera(cameras, poses, time, crossing_time, phase_bias=0.):
    reference = cameras[CROSS]
    crossing = poses[CROSS * SUBFRAMES].position
    distance_to_lens = (crossing[2] - reference[0, 2]) / SUN[2]
    aperture = crossing - SUN * distance_to_lens
    angle = tau * (time - crossing_time) / DURATION
    angle += phase_bias * sin(angle)
    sine, rise = sin(angle), 1. - cos(angle)
    eye = aperture + CAMERA_AXIS_A * sine + CAMERA_AXIS_B * rise
    forward = unit(reference[3] + reference[1] * .11 * sine + reference[2] * .07 * rise)
    right = unit(reference[1] - forward * np.dot(reference[1], forward))
    return np.array((eye, right, np.cross(right, forward), forward))


def loop_motion(cameras, poses, index, *, orbit_time=None):
    time = index / FPS
    source = CROSS + 7.4 * (time - LOOP_CROSSING_SECONDS)
    source -= .251 * max(time - 6., 0.)**2
    camera_time = time if orbit_time is None else orbit_time
    camera = orbit_camera(cameras, poses, camera_time, LOOP_CROSSING_SECONDS, phase_bias=.32)
    return sample_pose(poses, source), camera


def short_loop_motion(cameras, poses, index):
    time = index / FPS
    # Keep the opening on the original clock. Gain the four seconds along the
    # same orbit, with the original velocity and acceleration at both ends.
    progress = max(0., (time - 8.) / (SHORT_DURATION - 8.))
    advance = progress**3 * (10. + progress * (-15. + 6. * progress))
    orbit_time = time + (DURATION - SHORT_DURATION) * advance
    return loop_motion(cameras, poses, index, orbit_time=orbit_time)


def angled_loop_states(states):
    # Rotate the eye around its position at the eclipse. The camera keeps its
    # original aim, and the forest and the bird stay in world coordinates.
    pivot = states[round(LOOP_CROSSING_SECONDS * FPS)][1][0]
    angle = radians(ANGLED_LOOP_DEGREES)
    cosine, sine = cos(angle), sin(angle)
    rotation = np.array(((cosine, -sine, 0.), (sine, cosine, 0.), (0., 0., 1.)))
    rotated = []
    for pose, camera in states:
        view = camera.copy()
        view[0] = pivot + rotation @ (camera[0] - pivot)
        rotated.append((pose, view))
    return rotated
