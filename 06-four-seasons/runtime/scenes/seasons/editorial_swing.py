"""Orchard swing with a rider and seasonal service at the branch."""

from math import cos, pi, sin, tau

import numpy as np

from .cottage import _Mesh
from .editorial_basket import _walk_fraction, _walkway
from .model import GRASS, GRAVITY
from .year_events import _pack, _rod


CYCLE = 42.
ROPE_LENGTH = 2.08
BRANCH_JOINT = 250
LADDER_JOINT = 246
RAIL_WOOD = (164, 111, 65)
RUNG_WOOD = (193, 147, 86)
HEMP = (213, 176, 109)
REMOVE_START, REMOVE_END = 15.84, 19.54
STOW, REHANG = 18.00, 36.29
REMOVAL_CLOCK = (
    (REMOVE_START,16.45,16.76,17.14,17.62,18.17,18.26,18.67,18.94,19.17,REMOVE_END),
    (31.7,33.78,34.78,35.48,36.16,36.76,37.02,37.63,38.43,39.23,41.50),
)
RIDER_HOME = (9.10, 14.65)
WORKER_HOME = (37.86, 41.95)


def _ease(value):
    x = min(1., max(0., value))
    return x * x * (3. - 2. * x)


def _progress(time, start, end):
    return _ease((time - start) / (end - start))


def _pendulum():
    """Integrate gravity, drag, wind and the rider's two forward passes.

    Rider extension is timed to the swing, following the observed phase
    dependence in https://doi.org/10.1103/PhysRevE.107.044203.
    """
    step = 1. / 120.
    ticks = round(CYCLE / step)
    time = np.arange(ticks) * step
    summer_age = (time - 41.19 + CYCLE/2.) % CYCLE - CYCLE/2.
    wind = 1.68 * np.exp(-(summer_age / .25)**2)
    wind += .95 * np.exp(-((time - 37.10) / .30)**2)
    wind += 4.08 * np.exp(-((time - 4.41) / .205)**2)
    wind += 2.53 * np.exp(-((time - 7.38) / .19)**2)
    wind += .63 * np.exp(-((time - 5.85) / .21)**2)
    # The rider puts their feet down near the second return and damps the arc.
    drag = .82 + 5. * np.exp(-((time - 8.90) / .20)**2)
    angle, angular_speed = 0., 0.
    result = np.empty(ticks)
    # The spare cycle removes the startup transient before exporting the loop.
    for i in range(2 * ticks):
        index = i % ticks
        result[index] = angle
        angular_speed += step * (wind[index] - GRAVITY * sin(angle) / ROPE_LENGTH - drag[index] * angular_speed)
        angle += step * angular_speed
    return result


def _ladder(mesh, base, top, across, light):
    rail_gap = .234 * across
    rail_color = np.asarray(RAIL_WOOD) * light
    rung_color = np.asarray(RUNG_WOOD) * light
    for side in (-1., 1.):
        _rod(mesh, base + side * rail_gap, top + side * rail_gap, .041, rail_color)
    spine = top - base
    for rung in np.linspace(.11, .91, 8):
        center = base + rung * spine
        _rod(mesh, center - rail_gap, center + rail_gap, .031, rung_color)


def _coil(mesh, support, across, light):
    # A single coiled length over a rung, draped as three loose turns.
    color = np.asarray(HEMP) * light
    for turn in range(3):
        radial = .105 - .012 * turn
        points = [support + across * (radial * cos(angle) + .023 * turn)
                  + (0., -.04 - .014 * turn, .142 * sin(angle) - .097)
                  for angle in np.linspace(0., tau, 13)]
        for start, stop in zip(points, points[1:]):
            _rod(mesh, start, stop, .014, color)


def _worker(mesh, scene, ground_xy, hands, ladder_across, gait, footholds=None, home_walk=None):
    """A worker braces both feet and applies force through the ladder rung."""
    height = lambda xy: float(scene.ground_height(*xy))
    if home_walk is not None:
        height,forward = home_walk
    ground = height(ground_xy)
    support = ground if footholds is None else max(ground,float(np.mean(footholds[:,2]))-.053)
    lean = _ease((hands[2] - support - .16) / 1.29)
    ground = support
    pelvis = np.r_[ground_xy + (-.05, .045), ground + .51 + .30 * lean]
    shoulders = np.r_[ground_xy + (.12, -.025), ground + .69 + .61 * lean]
    head = shoulders + (.043, -.014, .20)
    coat, trousers = (133, 185, 201), (78, 86, 78)
    _rod(mesh, pelvis, shoulders, .157, coat, radius_end=.177)
    _rod(mesh, head - (0., 0., .078), head + (0., 0., .077), .086, (157, 109, 77))
    _rod(mesh, head + (0., 0., .035), head + (0., 0., .093), .104, (91, 72, 53))
    for side in (-1., 1.):
        hip = pelvis + (0., side * .088, 0.)
        boot_xy = ground_xy + (side * .164, side * .089)
        lift = 0.
        if gait is not None:
            travelled, direction, weight = gait
            stride = 1.45 if home_walk is not None else .63
            phase = (travelled / stride + (0. if side < 0. else .5)) % 1.
            return_step = _ease((phase - .64) / .36)
            if home_walk is None:
                boot_xy[0] += direction * stride * weight * (.34 - phase + return_step)
            else:
                boot_xy += forward * stride * weight * (.34 - phase + return_step)
            lift = .145 * sin(pi * return_step) * weight
        sole = (np.r_[boot_xy, height(boot_xy) + .053 + lift]
                if footholds is None else footholds[int(side>0.)])
        knee = (hip + sole) * .5 + (.15 * (1. - lean), -.04 * side, .038)
        _rod(mesh, hip, knee, .069, trousers)
        _rod(mesh, knee, sole, .055, trousers)
        _rod(mesh, sole - (.075, 0., 0.), sole + (.096, 0., 0.), .048, (59, 49, 44))
        shoulder = shoulders + (0., .12 * side, 0.)
        grip = hands + ladder_across * (.142 * side)
        if home_walk is not None:
            arm_swing = .16*sin(tau*phase)*gait[2]
            grip = shoulder + np.r_[arm_swing*forward,-.50]
        elbow = (shoulder + grip) * .5 + (-.055, .047 * side, -.10)
        _rod(mesh, shoulder, elbow, .048, coat)
        _rod(mesh, elbow, grip, .035, coat)
        _rod(mesh, grip - (0., 0., .024), grip + (0., 0., .026), .034, (158, 111, 79))


def _rider(mesh, scene, time, anchor, seat, normal, home_route=None):
    end = 10.06 if home_route is None else RIDER_HOME[1]
    if not 2.73<=time<=end:
        return
    board = _progress(time,3.96,4.31)
    step_off = _progress(time,8.75,9.10)
    carried = board*(1.-step_off)
    approach = _progress(time,2.73,3.99)
    leaving = _progress(time,8.94,10.06)
    near = anchor[:2]+(-.15,.18)
    concealed = np.asarray(scene.camera.on_plane((184.,833.),GRASS)[:2])
    journey = approach*(1.-leaving)
    xy = concealed+(near-concealed)*journey
    phase = np.linalg.norm(xy-concealed)/.54
    forward = np.array((1.,0.))
    returning = home_route is not None and time>=8.94
    height = lambda xy: float(scene.ground_height(*xy))
    if returning:
        xy,station,forward = home_route.at(time)
        phase = station/1.0
        height = home_route.height
    lean = (-.14+normal[0]*.31)*carried
    hip = (np.r_[xy,height(xy)+.54] * (1.-carried)
           +(seat+(.045,.092,.085))*carried)
    shoulder = hip+(lean,-.033,.415)
    head = shoulder+(-.025,-.008,.145)
    jacket, scarf, trousers = (143,210,224),(247,143,70),(117,85,66)
    if returning:
        accent = _progress(time,9.1,9.6)
        jacket = np.array(jacket)+accent*np.array((15.,25.,27.))
    _rod(mesh, hip, shoulder, .124, jacket, radius_end=.152)
    _rod(mesh, shoulder+(0.,0.,.010), shoulder+(0.,0.,.092), .078, scarf)
    _rod(mesh, head-(0.,0.,.057), head+(0.,0.,.069), .072, (204,152,109))
    _rod(mesh, head+(0.,0.,.042), head+(0.,0.,.092), .087, (130,82,52))
    kick = _ease((.30-normal[0])/.88)
    for side in (-1.,1.):
        root = hip+(0.,.077*side,-.018)
        stepping = phase+(0. if side<0. else .5)
        pace = float(sin(tau*stepping))
        walking = 1.-_progress(time,3.92,4.15)*(1.-_progress(time,8.97,9.26))
        stride = .26 if returning else .20
        foot_xy = xy+forward*stride*pace*walking+np.array((-forward[1],forward[0]))*.103*side
        grounded = np.r_[foot_xy,height(foot_xy)+.048+.100*max(0.,cos(tau*stepping))*walking]
        bent = hip+(.218,.099*side,-.192)
        hanging = bent+(.052+.220*kick,.015*side,-.303+.139*kick)
        ankle = grounded*(1.-carried)+hanging*carried
        knee = ((root+grounded)*.5+(.049,.018*side,.012))*(1.-carried)+bent*carried
        _rod(mesh,root,knee,.060,trousers)
        _rod(mesh,knee,ankle,.044,trousers)
        _rod(mesh,ankle-(.057,0.,0.),ankle+(.081,0.,.008),.043,(60,57,56))
        upper = shoulder+(0.,side*.096,-.035)
        reaching = board*(1.-_progress(time,8.77,9.07))
        walking_hand = upper+(.065*pace*walking,side*.016,-.308)
        grip = seat+(.51+.079*side)*normal+(.004,.026*side,.005)
        hand = walking_hand*(1.-reaching)+grip*reaching
        elbow = .50*(upper+hand)+(.057,side*.025,-.048)
        _rod(mesh,upper,elbow,.041,jacket)
        _rod(mesh,elbow,hand,.034,jacket)
        _rod(mesh,hand-(0.,0.,.025),hand+(0.,0.,.019),.032,(181,132,93))


def _disc(mesh, seat, normal):
    right = np.cross((0., 1., 0.), normal)
    spokes = [cos(angle) * right + sin(angle) * np.array((0., 1., 0.))
              for angle in np.linspace(0., tau, 12, endpoint=False)]
    rim = [seat + .279 * spoke for spoke in spokes]
    mesh.prism([point - normal * .064 for point in rim], rim,
               (128, 75, 41), (181, 120, 63))


class ShoreWalk:
    """A grounded, distance-timed walk along the far shore into the cottage."""

    def __init__(self, start, timing, bends, doorway, height):
        self.timing = timing
        self.height = height
        self.path,self.distance,self.heading = _walkway((start,*bends,*doorway))

    def at(self,time):
        station = self.distance[-1]*_walk_fraction(time,*self.timing)
        xy = np.array([np.interp(station,self.distance,axis) for axis in self.path.T])
        angle = np.interp(station,self.distance,self.heading)
        return xy,station,np.array((cos(angle),sin(angle)))


class OrchardSwing:
    def __init__(self, scene, tree, motion, *, doorway=None, walk_height=None, permanent=False):
        self.scene, self.tree, self.motion = scene, tree, motion
        self.permanent = permanent
        self.angles = _pendulum()
        base_x, base_y = -4.24, 18.91
        self.ladder_base = np.array((base_x, base_y, scene.ground_height(base_x, base_y) + .049))
        self.ladder_storage = np.array((-6.46, 19.72))
        delta = tree.points[LADDER_JOINT] - self.ladder_base
        self.ladder_length = np.linalg.norm(delta)
        self.ladder_heading = np.r_[delta[:2] / np.linalg.norm(delta[:2]), 0.]
        self.ladder_across = np.cross((0., 0., 1.), self.ladder_heading)
        self.rider_home = self.worker_home = None
        if doorway is not None:
            rider_start = tree.points[BRANCH_JOINT,:2]+(-.15,.18)
            self.rider_home = ShoreWalk(rider_start,RIDER_HOME,
                                       ((-2.1,18.81),(.93,19.45),(3.79,19.89)),doorway,walk_height)
        if doorway is not None and not permanent:
            self.ladder_storage = np.array((-3.83,19.17))
            rest = self.ladder_storage-.49*self.ladder_length*np.array((.18,-.98))+(-.35,.43)
            self.worker_home = ShoreWalk(rest,WORKER_HOME,((-.7,19.78),(3.79,19.63)),
                                         doorway,walk_height)

    def _seating(self, time, pivot):
        phase = time * 120.
        index = int(phase)
        along = phase - index
        angles = self.angles
        theta = (1. - along) * angles[index] + along * angles[(index + 1) % len(angles)]
        direction = np.array((sin(theta), 0., -cos(theta)))
        if self.permanent:
            return pivot + ROPE_LENGTH*direction, -direction
        autumn = _progress(time,17.52,STOW)
        spring = _progress(time,REHANG,37.33)
        length = .34+(ROPE_LENGTH-.34)*spring
        if time<STOW:
            length = ROPE_LENGTH-(ROPE_LENGTH-.34)*autumn
        return pivot + length*direction, -direction

    def _swing(self, mesh, time, anchor, snow_depth):
        _rod(mesh,anchor+(0.,0.,-.092),anchor+(0.,0.,-.015),.039,(173,126,74))
        if not self.permanent and STOW<=time<REHANG:
            return
        seat, normal = self._seating(time, anchor)
        _rod(mesh, anchor, seat, .026, HEMP)
        _rod(mesh, seat - normal * .018, seat + normal * .068, .051, (191, 144, 85))
        right = np.cross((0., 1., 0.), normal)
        _disc(mesh,seat,normal)
        handling = 17.59<=time<STOW or REHANG<=time<=37.33
        if handling and not self.permanent:
            _coil(mesh,anchor-normal*.25,right,.92)
        if self.permanent and snow_depth>.01:
            _rod(mesh,seat+normal*.069,seat+normal*(.069+.19*snow_depth),
                 .22,(207,224,228),radius_end=.20)
        _rider(mesh,self.scene,time,anchor,seat,normal,self.rider_home)

    def _preparation(self, mesh, time, branch):
        moved = _progress(time, 33.78, 34.78) * (1. - _progress(time, 38.43, 39.23))
        lift = _progress(time, 34.78, 35.48) * (1. - _progress(time, 37.60, 38.43))
        # The rails slide on their feet. Their feet stay planted under vertical load.
        base_xy = self.ladder_storage * (1. - moved) + self.ladder_base[:2] * moved
        base = np.r_[base_xy, self.scene.ground_height(*base_xy) + .049]
        delta = branch - self.ladder_base
        rest_angle = pi - .011
        raised_angle = np.arctan2(delta[2], np.linalg.norm(delta[:2]))
        angle = rest_angle + (raised_angle - rest_angle) * lift
        heading = np.r_[delta[:2] / np.linalg.norm(delta[:2]), 0.] * moved + np.array((.18, -.98, 0.)) * (1. - moved)
        heading /= np.linalg.norm(heading)
        direction = np.r_[heading[:2] * cos(angle), sin(angle)]
        length = self.ladder_length * (1. - lift) + np.linalg.norm(delta) * lift
        top = base + length * direction
        across = np.cross((0., 0., 1.), heading)
        light = .56 + .44 * moved
        _ladder(mesh, base, top, across, light)
        return base, top, across

    def _service(self, mesh, time, base, top, across, attachment, removal=False, edit=None):
        if not 31.7 <= time <= 41.50:
            return None
        hand = base + .49 * (top - base)
        working = hand[:2] + (-.35, .43)
        edge = np.array((-11.5, working[1]))
        if removal:
            edge = np.asarray(self.scene.camera.on_plane((179.,835.),GRASS)[:2])
        in_field = _progress(time, 31.7, 33.78) * (1. - _progress(time, 39.23, 41.50))
        hips = edge * (1. - in_field) + working * in_field
        walking = None
        grip = _progress(time, 33.42, 33.78) * (1. - _progress(time, 39.23, 39.60))
        if time < 33.78 or time > 39.23:
            distance = np.linalg.norm(hips - edge)
            walking = (distance, 1., 1. - grip) if time < 33.78 else (
                np.linalg.norm(working - edge) - distance, -1., 1. - grip)
        carried_hand = np.r_[hips + (.17, -.09), self.scene.ground_height(*hips) + .91]
        hands = carried_hand * (1. - grip) + hand * grip
        home_walk = None
        if self.worker_home is not None and not removal and edit>=WORKER_HOME[0]:
            hips,distance,direction = self.worker_home.at(edit)
            weight = _progress(edit,WORKER_HOME[0],WORKER_HOME[0]+.38)
            weight *= 1.-_progress(edit,WORKER_HOME[1]-.45,WORKER_HOME[1])
            walking = (distance,1.,weight)
            hands = np.r_[hips+.17*direction,self.scene.ground_height(*hips)+.91]
            home_walk = (self.worker_home.height,direction)
        climb = _progress(time,35.42,36.16)*(1.-_progress(time,37.02,37.63))
        footholds = None
        if climb>0.:
            hips = hips+climb*(.43*(top-base)[:2]+(.12,-.31))
            rung = (.04+.49*climb)*(top-base)
            footholds = np.stack((base+rung-across*.14,base+rung*.78+across*.14))
            footholds[:,2] += .054
            tied = _progress(time,35.87,36.30)*(1.-_progress(time,36.76,37.34))
            hands = hands*(1.-tied)+(attachment+(0.,0.,-.17))*tied
        _worker(mesh, self.scene, hips, hands, across, walking, footholds,home_walk)
        return hands

    def mesh(self, time, pose_time=None, snow_depth=0.):
        time = float(time % CYCLE)
        points = self.tree.points
        if pose_time is not None:
            response, _ = self.tree._wind(self.motion)
            points = self.tree._pose(pose_time, self.motion, response)
        mesh = _Mesh()
        anchor = points[BRANCH_JOINT]
        self._swing(mesh, time, anchor, snow_depth)
        if self.permanent:
            return _pack(mesh)
        removal = REMOVE_START<=time<=REMOVE_END
        service = np.interp(time,*REMOVAL_CLOCK) if removal else time
        if self.worker_home is not None and not removal and time>=36.52:
            service = np.interp(time,(36.52,WORKER_HOME[0],WORKER_HOME[1],CYCLE),
                                (36.52,39.23,41.50,CYCLE))
        base, top, across = self._preparation(mesh, service, points[LADDER_JOINT])
        hands = self._service(mesh, service, base, top, across, anchor, removal,time)
        if hands is not None and (removal and time>=STOW or 31.7<=time<REHANG):
            packed = hands+(0.,-.035,-.18)
            tied = anchor+(0.,0.,-.34)
            transfer = _progress(time,STOW,18.36) if removal else 1.-_progress(time,35.72,REHANG)
            bundled = tied+(packed-tied)*transfer
            _disc(mesh,bundled,np.array((0.,0.,1.)))
            _coil(mesh,bundled+(0.,0.,.16),across,.91)
        return _pack(mesh)


class OrchardBench:
    """A low wooden bench on the far bank, with snow on the exposed slats."""

    def __init__(self, scene):
        x,y = scene.camera.on_plane((536.,815.),GRASS)[:2]
        self.center = np.array((x,y,float(scene.ground_height(x,y))))
        x,y,z = self.center
        self.seat = (x-.88,x+.88,y-.25,y+.23)
        bench = _Mesh()
        bench.box(*self.seat,z+.415,z+.508,(134,106,77))
        for offset in (-.664,.664):
            leg = x+offset
            for depth in (y-.171,y+.187):
                floor = float(scene.ground_height(leg,depth))
                top = z+(.875 if depth>y else .44)
                bench.box(leg-.053,leg+.053,depth-.046,depth+.046,floor,top,(110,84,61))
        for height in (.63,.79):
            bench.box(x-.85,x+.85,y+.179,y+.249,z+height,z+height+.103,(150,114,79))
        self.wood = _pack(bench)

    def snow(self, snow_depth):
        amount = _ease((snow_depth-.008)/.205)
        if amount<=.002:
            return None
        x,y,z = self.center
        snow = _Mesh()
        self._cap(snow,x,y,z+.507,amount,.237,
                  ((-.87,.022),(-.69,.157),(-.37,.182),(-.07,.153),
                   (.24,.195),(.55,.148),(.76,.099),(.86,.015)))
        self._cap(snow,x,y+.211,z+.891,amount,.061,
                  ((-.79,.011),(-.56,.052),(-.26,.065),(.08,.037),
                   (.36,.063),(.60,.048),(.77,.009)))
        return _pack(snow)

    @staticmethod
    def _cap(mesh, x, y, height, amount, half_depth, outline):
        def section(offset, hood):
            crest = amount*hood
            return [(x+offset,y-half_depth,height-.012),
                    (x+offset,y-.89*half_depth,height+.41*crest),
                    (x+offset,y-.20*half_depth,height+crest),
                    (x+offset,y+.72*half_depth,height+.72*crest),
                    (x+offset,y+half_depth,height-.012)]

        slices = [section(offset,hood) for offset,hood in outline]
        for start,end in zip(slices,slices[1:]):
            mesh.prism(start,end,(212,230,237),(197,218,229))
