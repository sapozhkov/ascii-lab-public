"""A summer porch scene. Hands, grill and smoke share the orchard geometry."""

from math import cos, pi, sin, tau

import numpy as np

from .cottage import _Mesh
from .editorial_basket import _joint
from .winter_roof import _to_world
from .world import smooth
from .year_events import _pack, _rod


def _move(a,b,value):
    return (1.-value)*a+value*b


def _phase(time,start,end):
    return float(smooth((time-start)/(end-start)))


def _figure(mesh, ground, head, tread, gait, bend, coat, hands=None):
    forward = np.array((cos(head),sin(head),0.))
    across = np.array((-sin(head),cos(head),0.))
    up = np.array((0.,0.,1.))
    footfall = sin(tread)
    hip = ground+up*(.88-.24*bend+.028*gait*cos(2.*tread))
    chest = hip+up*.46+forward*(.09+.26*bend)
    neck = chest+up*.15+forward*.025
    _rod(mesh,hip,chest,.182,coat,radius_end=.212)
    _rod(mesh,neck,neck+up*.17,.099,(220,163,111),radius_end=.112)
    _rod(mesh,neck+up*.15,neck+up*.235,.123,(76,56,58),radius_end=.100)
    for index,side in enumerate((-1.,1.)):
        stride = side*footfall
        ankle = (ground+across*(side*.12)+forward*(.32*gait*stride)
                 +up*(.064+.17*gait*max(0.,stride)))
        pelvis = hip+across*(side*.10)
        knee = _joint(pelvis,ankle,.44,.43,forward)
        _rod(mesh,pelvis,knee,.086,(69,76,83),radius_end=.073)
        _rod(mesh,knee,ankle,.074,(66,73,83),radius_end=.058)
        _rod(mesh,ankle-.075*forward,ankle+.14*forward,.066,(52,45,44),radius_end=.055)
        shoulder = chest+across*(.18*side)-up*.022
        wrist = (shoulder-up*.60+forward*(-.23*gait*stride+.06) if hands is None else hands[index])
        elbow = _joint(shoulder,wrist,.32,.30,across*side-up*.20)
        _rod(mesh,shoulder,elbow,.083,coat,radius_end=.062)
        _rod(mesh,elbow,wrist,.062,coat,radius_end=.041)
        _rod(mesh,wrist-up*.03,wrist+up*.025,.043,(214,146,90))


class PorchPicnic:
    def __init__(self,scene):
        self.scene = scene
        self.home = _to_world(scene,(-.82,.48,.63))[:2]
        self.step = np.array(scene.camera.on_plane((818.,817.),.32)[:2])
        self.cook = np.array(scene.camera.on_plane((770.,838.),.32)[:2])
        self.guest = np.array(scene.camera.on_plane((821.,829.),.32)[:2])
        self.face = self._heading(self.step,self.cook)
        self.born = np.arange(5.42,7.47,.13)
        self.drift = np.random.default_rng(42037).uniform(-1.,1.,(len(self.born),3))

    def _ground(self,xy):
        return np.array((*xy,max(0.,float(self.scene.ground_height(*xy)))))

    @staticmethod
    def _heading(a,b):
        x,y = b-a
        return float(np.arctan2(y,x))

    def _route(self,time,start,arrive,destination):
        value = _phase(time,start,arrive)
        if value<.27:
            return _move(self.home,self.step,value/.27)
        return _move(self.step,destination,(value-.27)/.73)

    def door(self,time,returns=()):
        stretches = ((3.31,3.63,3.98,4.25),(5.01,5.22,5.43,5.70),
                     (7.68,7.94,8.24,8.49))
        opened = max(_phase(time,a,b)*(1.-_phase(time,c,d)) for a,b,c,d in (*stretches,*returns))
        if opened<.003:
            return None
        mesh = _Mesh()
        y = .401
        inside = np.array(((-1.171,y,.638),(-.463,y,.638),(-.463,y,1.91),(-1.171,y,1.91)))
        mesh.quad(*_to_world(self.scene,inside),(32,24,23))
        hinge = np.array((-1.167,y-.014,0.))
        axis = np.array((cos(1.20*opened),-sin(1.20*opened),0.))
        for u,v in zip(np.linspace(0.,.69,8)[:-1],np.linspace(0.,.69,8)[1:]):
            a,b = hinge+axis*u,hinge+axis*v
            board = np.array((a+(0.,0.,.64),b+(0.,0.,.64),b+(0.,0.,1.91),a+(0.,0.,1.91)))
            mesh.quad(*_to_world(self.scene,board),(89,57,42))
        return _pack(mesh)

    @staticmethod
    def _tray(mesh, center, angle, lit):
        x,y,z = center
        mesh.box(x-.41,x+.41,y-.26,y+.26,z-.14,z-.075,(71,67,67))
        for side in (-1.,1.):
            edge = x+.39*side
            mesh.box(edge-.035,edge+.038,y-.265,y+.265,z-.081,z+.063,(79,79,80))
            lip = y+.247*side
            mesh.box(x-.39,x+.39,lip-.034,lip+.029,z-.081,z+.068,(63,66,71))
            for end in (-1.,1.):
                corner = np.array((x+.34*side,y+.21*end,z-.13))
                _rod(mesh,corner,corner+(.035*side,.037*end,-.58),.028,(80,77,76))
        if lit<=.01:
            return
        for index,along in enumerate(np.linspace(-.34,.32,13)):
            glow = (.63+.37*sin(index*2.7+angle*4.))
            bary = np.array((112.,47.,30.))+lit*glow*np.array((138.,81.,28.))
            mesh.box(x+along-.014,x+along+.019,y-.17,y+.18,z-.054,z-.029,bary,.25*lit)
        for i in range(4):
            u = y-.145+.092*i
            _rod(mesh,(x-.44,u,z+.035),(x+.44,u,z+.035),.009,(164,151,131))
            for j in range(4):
                v = x-.30+j*.154+.017*sin(angle+i)
                mesh.box(v-.042,v+.050,u-.029,u+.028,z+.036,z+.079+.012*cos(angle+j),
                         (167+int(42*sin(.56*i+1.04*j+angle)),83,47))

    def meshes(self,time):
        if not 3.51<=time<=8.44:
            return None,None
        mesh = _Mesh()
        carrying = time<5.25 or time>=7.36
        forward = np.array((cos(self.face),sin(self.face),0.))
        if time<5.25:
            place = self._route(time,3.51,5.18,self.cook)
        elif time>=7.36:
            place = self._route(8.44+7.36-time,7.36,8.44,self.cook)
        else:
            place = self.cook
        facing = self.face+pi*_phase(time,7.49,7.85)
        moving = (_phase(time,3.55,3.80)*(1.-_phase(time,4.77,5.12)) if time<5.25
                  else _phase(time,7.47,7.74)*(1.-_phase(time,8.26,8.44)))
        ground = self._ground(place)
        mounting = 1.-_phase(time,4.95,5.25) if time<5.25 else _phase(time,7.36,7.69)
        reach_direction = np.array((cos(facing),sin(facing),0.))
        center = ground+(0.,0.,.73+.22*mounting)+reach_direction*(.43+.11*(1.-mounting))
        lit = _phase(time,5.26,5.61)*(1.-_phase(time,7.20,7.72))
        self._tray(mesh,center,(time-5.45)*.85,lit)
        if carrying:
            hands = (center+(-.33,-.10,.045), center+(.33,-.10,.045))
        else:
            reach = _phase(time,5.39,5.92)*(1.-_phase(time,7.06,7.29))
            near = ground+(.10,-.19,.62)
            hands = (_move(near,center+(-.39,.05,.055),reach),ground+(.28,.20,.70))
        _figure(mesh,ground,facing,tau*1.17*time,moving,.30*(1.-mounting),(222,162,93),hands)
        if 5.13<=time<=7.62:
            guest_time = min(time,5.15+7.62-time)
            friend_xy = self._route(guest_time,5.13,5.84,self.guest)
            speed = 1.-_phase(guest_time,5.56,5.84)
            heading = self._heading(self.guest,self.cook)+(pi if time>7.15 else 0.)
            _figure(mesh,self._ground(friend_xy),heading,tau*time,speed,.028,(111,145,151))
        smoke = _Mesh()
        origin = self._ground(self.cook)+(0.,0.,1.0)+.54*forward
        for birth,drift in zip(self.born,self.drift):
            age = time-birth
            if not .015<age<.74:
                continue
            center = origin+age*np.array((.42,-.06,.85))+drift*(.015+.095*age)
            radius = .026+.060*age
            x,y,z = center
            brightness = 1.-age/.74
            smoke.quad((x-radius,y,z),(x,y,z+1.5*radius),(x+radius,y,z),
                       (x,y,z-radius),(154+68*brightness,162+59*brightness,153+57*brightness),.48)
        return _pack(mesh),_pack(smoke) if smoke.triangles else None
