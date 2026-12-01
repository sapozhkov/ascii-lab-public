"""Small on-ice and spring visitors, driven by the orchard's world geometry."""

from math import atan2, cos, pi, sin, tau

import numpy as np

from .cottage import _Mesh
from .editorial_basket import _joint
from .spring_carrot import ROOK_DESCENT
from .year_events import _pack, _place, _rod, _rook
from .world import smooth


class Skater:
    start = 25.45
    end = 28.67
    turn_start = .69
    turn_length = 1.27
    coast_speed = 3.05
    jacket = (129,53,48)
    sleeves = ((139,58,52),(136,56,51))
    hat = (134,48,47)

    def __init__(self, scene):
        self.scene = scene
        self.samples = np.linspace(0.,self.end-self.start,390)
        t = self.samples
        self.headings = pi+pi*smooth((t-self.turn_start)/self.turn_length)
        forward = np.stack((np.cos(self.headings),np.sin(self.headings)),axis=1)
        thrust = .18*np.sin(tau*2.25*t) + .10*np.sin(tau*4.5*t-.4)
        self.speed = self.coast_speed+thrust
        velocity = forward*self.speed[:,None]
        step = np.diff(t)[:,None]
        offset = np.vstack(((0.,0.),np.cumsum(.5*(velocity[:-1]+velocity[1:])*step,axis=0)))
        self.positions = np.array(scene.camera.on_plane((1141.,1016.),0.)[:2])+offset

    def pose(self, time):
        age = time-self.start
        point = np.array([np.interp(age,self.samples,axis) for axis in self.positions.T])
        heading = float(np.interp(age,self.samples,self.headings))
        return point,heading

    def mesh(self, time):
        if not self.start<=time<self.end:
            return None
        point,head = self.pose(time)
        if not self.scene.is_water(point):
            return None
        age = time-self.start
        phase = tau*1.08*age
        tilt = smooth((age-self.turn_start+.14)/.40)
        tilt *= 1.-smooth((age-self.turn_start-self.turn_length+.31)/.47)
        lean = .13*sin(phase)+.31*tilt
        hip = np.array((-.045,.37*lean,.76+.05*cos(2.*phase)))
        shoulder = hip+(.28,.09*lean,.38)
        cap = shoulder+(.10,0.,.24)
        figure = _Mesh()
        _rod(figure,hip,shoulder,.205,self.jacket,radius_end=.221)
        _rod(figure,shoulder+(.07,0.,.10),cap,.109,(222,160,107),radius_end=.122)
        _rod(figure,cap,cap+(0.,0.,.095),.132,self.hat,radius_end=.105)
        for side in (-1.,1.):
            kick = side*sin(phase)
            off = max(0.,kick)
            pelvis = hip+(0.,side*.11,0.)
            foot = np.array((-.49*off+.13*(1.-off),side*(.17+.37*off),.074+.16*off))
            knee = _joint(pelvis,foot,.405,.395,np.array((1.,0.,.14)))
            _rod(figure,pelvis,knee,.089,(56,73,92),radius_end=.071)
            _rod(figure,knee,foot,.070,(48,63,82),radius_end=.057)
            toe = foot+(.188,.075*side,.008)
            _rod(figure,foot+(-.09,0.,0.),toe,.053,(40,46,58),radius_end=.043)
            _rod(figure,foot+(-.095,0.,-.053),toe+(0.,0.,-.046),.026,(167,201,212))
            near = shoulder+(0.,side*.15,0.)
            elbow = near+(-.03+.14*kick,side*(.14+.10*off),-.18)
            wrist = elbow+(-.09+.20*kick,side*.17,-.06)
            _rod(figure,near,elbow,.079,self.sleeves[0],radius_end=.065)
            _rod(figure,elbow,wrist,.062,self.sleeves[1],radius_end=.044)
        return _place(_pack(figure),np.array((*point,.016)),head,bank=.055*lean)


class WideSkater(Skater):
    start = 25.36
    end = 29.52
    turn_start = .91
    turn_length = 1.88
    coast_speed = 3.35
    jacket = (41,62,146)
    sleeves = ((55,81,163),(65,94,171))
    hat = (237,198,72)


def _perched_rook():
    mesh = _Mesh()
    _rod(mesh,(-.17,0.,.14),(.11,0.,.23),.094,(39,45,57),radius_end=.083)
    _rod(mesh,(.065,0.,.24),(.18,0.,.30),.065,(35,39,51),radius_end=.052)
    _rod(mesh,(.155,0.,.302),(.263,0.,.296),.026,(103,98,91),radius_end=.008)
    mesh.triangle((-.075,-.075,.155),(-.30,-.05,.084),(-.133,-.002,.20),(25,32,43))
    mesh.triangle((-.075,.075,.155),(-.30,.05,.084),(-.133,.002,.20),(25,32,43))
    for side in (-1.,1.):
        _rod(mesh,(-.02,side*.036,.125),(.045,side*.04,.016),.014,(66,69,75))
    return _pack(mesh)


class VisitingRooks:
    def __init__(self, world, motion, *, forager=None):
        self.world = world
        self.motion = motion
        self.forager = forager
        self.ridge_clearance = 0.
        self.departure_clearance = (0.,0.,0.)
        tree = world.tree
        ends = np.unique(tree.leaf_starts)
        pixels,_ = world.projection(tree.points[ends])
        xy = pixels[:,:2]
        goals = np.array(((445.,490.),(586.,552.),(695.,613.)))
        self.nodes = tuple(ends[np.argmin(np.linalg.norm(xy-goal,axis=1))] for goal in goals)
        self.folded = _perched_rook()

    def mesh(self, time, tree_time):
        return self.meshes(time,tree_time)[0]

    def meshes(self, time, tree_time):
        if not 32.9<=time<=38.25:
            return None,None
        world = self.world
        tree = world.tree
        response,_ = tree._wind(self.motion)
        joints = tree._pose(tree_time,self.motion,response)
        pieces,forage = [],None
        for k,node in enumerate(self.nodes):
            arrive,land = 32.9+.24*k,34.12+.29*k
            leave,away = 36.18+.15*k,37.52+.17*k
            if time<arrive or time>=away:
                continue
            branch = joints[node]+(0.,-.065,.09)
            if k==0 and self.forager is not None and time>=ROOK_DESCENT:
                forage = self.forager.mesh(time,branch)
                continue
            if land<=time<leave:
                face = pi+.33*sin(2.2*(time-land)+k)
                pieces.append(_place(self.folded,branch,face,size=1.59))
                continue
            landing = time<land
            if landing:
                border = world.camera.at_depth((1200.+31*k,285.+43*k),27.+k)
                progress = (time-arrive)/(land-arrive)
                ratio = 1.-(1.-progress)**2.0
                origin = np.array(border)*(1.-ratio)+branch*ratio
                origin[2] += .51*sin(pi*progress)
                delta = branch-border
                wing = .4+.6*smooth((1.-progress)/.28)
            else:
                border = world.camera.at_depth((1138.+23*k,313.+29*k),24.+k)
                progress = (time-leave)/(away-leave)
                ratio = progress**1.27
                origin = branch*(1.-ratio)+np.array(border)*ratio
                origin[2] += .28*sin(pi*progress)
                delta = np.array(border)-branch
                wing = .5+.5*smooth(progress/.13)
            origin[2] += .175*wing
            if self.ridge_clearance:
                rise, height = (.22,1.) if landing else (.12,1.28)
                clearance = self.ridge_clearance*height
                if not landing:
                    clearance += self.departure_clearance[k]*(1.-.35*smooth((progress-.20)/.68))
                origin[2] += clearance*smooth(progress/rise)*smooth((1.-progress)/.28)
            phase = tau*(3.3+.11*k)*(time-arrive)+k
            bank = .18*sin(phase*.29)
            pitch = atan2(delta[2],np.hypot(*delta[:2]))*.45
            pieces.append(_place(_rook(phase,bank),origin,atan2(delta[1],delta[0]),pitch,bank,1.36))
        flock = tuple(np.concatenate(parts) for parts in zip(*pieces)) if pieces else None
        return flock,forage
