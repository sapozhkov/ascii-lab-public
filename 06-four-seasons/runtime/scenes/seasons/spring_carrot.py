"""The first visiting rook leaves the apple tree to forage on the near bank."""

from math import atan2, cos, pi, sin, tau

import numpy as np

from .cottage import _Mesh
from .editorial_snowman import WinterSnowman
from .world import smooth
from .year_events import _pack, _place, _rod, _rook


ROOK_DESCENT, ROOK_LAND = 34.48, 35.33
PECKS = (35.61, 35.93, 36.23, 36.55)
ROOK_TAKEOFF, ROOK_AWAY = 36.85, 37.76
REMAINDER = (1., .73, .47, .23, 0.)


def carrot_remaining(time):
    return REMAINDER[np.searchsorted(PECKS,time,side='right')]


def carrot_mesh(pose, time):
    remaining = carrot_remaining(time)
    if pose is None or remaining<=0.:
        return None
    base,axis = pose
    mesh = _Mesh()
    WinterSnowman._carrot(mesh,base,remaining*axis)
    return _pack(mesh)


class CarrotRook:
    def __init__(self, scene, carrot):
        self.scene = scene
        self.base,self.axis = carrot
        middle = self.base+.45*self.axis
        position = middle[:2]+(.39,-.235)
        self.root = np.r_[position,float(scene.ground_height(*position))]
        face = middle[:2]-position
        self.heading = atan2(face[1],face[0])
        self.forward = np.r_[face/np.linalg.norm(face),0.]
        self.side = np.cross((0.,0.,1.),self.forward)
        self.exit = np.array(scene.camera.at_depth((-165.,820.),11.8))

    def _standing(self, time):
        bird = _Mesh()
        peck = int(np.argmin(np.abs(np.asarray(PECKS)-time)))
        age = time-PECKS[peck]
        reach = smooth((age+.143)/.143)*(1.-smooth((age-.023)/.121))
        up = np.array((0.,0.,1.))
        forward,side,root = self.forward,self.side,self.root
        hip = root-.059*forward+(.201-.034*reach)*up
        breast = hip+.167*forward+(.056-.040*reach)*up
        tail = hip-.271*forward-.053*up
        _rod(bird,hip,breast,.109,(46,52,65),radius_end=.097)
        for sign in (-1.,1.):
            shoulder = hip+.095*side*sign+.072*up
            flank = hip+.108*side*sign-.035*up
            bird.triangle(tail,shoulder,flank,(30,37,50))
            bird.triangle(tail,hip+.091*up,shoulder,(42,49,62))
            leg = root+sign*.051*side+.03*forward
            leg[2] = float(self.scene.ground_height(*leg[:2]))
            _rod(bird,hip+sign*.047*side-.04*up,leg+.039*up,.018,(93,88,83))
            toe = leg+.075*forward
            toe[2] = float(self.scene.ground_height(*toe[:2]))+.015
            _rod(bird,leg+.019*up,toe,.016,(105,98,90))
        relaxed = breast+.205*forward+.079*up
        contact = self.base+self.axis*(.84*REMAINDER[peck])+.011*up
        tip = (1.-reach)*relaxed+reach*contact
        angle = forward*(1.-.39*reach)-.78*reach*up
        angle /= np.linalg.norm(angle)
        head = tip-.138*angle
        _rod(bird,breast,head,.076,(54,61,75),radius_end=.069)
        _rod(bird,head-.031*angle,head+.051*angle,.071,(46,54,68),radius_end=.052)
        _rod(bird,head+.030*angle,tip,.029,(108,106,103),radius_end=.008)
        return _pack(bird)

    def _flight(self, time, branch, landing):
        start,end = (ROOK_DESCENT,ROOK_LAND) if landing else (ROOK_TAKEOFF,ROOK_AWAY)
        u = (time-start)/(end-start)
        body = self.root+(0.,0.,.235)
        a,b = (branch+(0.,0.,.29),body) if landing else (body,self.exit)
        direction = b-a
        # Wing thrust builds speed from rest. Banking and flaring remove speed before foot contact.
        distance = .5-.5*cos(pi*u) if landing else u*u*(2.25-1.25*u)
        origin = a+distance*direction
        origin[2] += (-.28 if landing else .23)*sin(pi*u)**2
        bearing = atan2(direction[1],direction[0])
        turn = smooth((u-.69)/.31) if landing else 1.-smooth(u/.30)
        heading = bearing+turn*atan2(sin(self.heading-bearing),cos(self.heading-bearing))
        flare = smooth((u-.70)/.30) if landing else 0.
        pitch = (.20 if not landing else -.31+.64*flare)*sin(pi*u*.92)
        bank = .25*sin(pi*u)*(1.-flare)
        phase = tau*3.52*(time-start)+(.28 if landing else 1.22)
        size = 1.10+.23*sin(pi*u)
        return _place(_rook(phase,bank),origin,heading,pitch,bank,size)

    def mesh(self, time, branch):
        if time<ROOK_LAND:
            return self._flight(time,branch,landing=True)
        if time<ROOK_TAKEOFF:
            return self._standing(time)
        if time<ROOK_AWAY:
            return self._flight(time,branch,landing=False)
        return None
