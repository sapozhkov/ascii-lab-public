"""A short autumn harvest gesture on the dry bank in the orchard's world coordinates."""

from dataclasses import dataclass
from math import cos, floor, pi, sin, sqrt, tau

import numpy as np

from .cottage import _Mesh
from .editorial_timeline import model_clock
from .model import GRASS, GRAVITY
from .orchard import LEAF_SPECS
from .orchard_cottage import FRONT, RIDGE
from .orchard_tree import OrchardTree
from .year_events import _pack, _rod
from .year_model import OrchardYear, transition


ENTER, ARRIVE = 8.35, 13.72
SET_DOWN, LIFT_START, STAND = 13.95, 15.20, 15.58
LEAVE, EXIT = 15.67, 21.35
RELEASES = ((10,10.72),(13,11.49))
EXTRA_RELEASES = ((5,10.24),(6,10.94),(12,11.25),(23,12.04),(45,13.26))
PICKUPS = (14.28,14.53)
DROPS = (14.82,15.03)
COAT, SLEEVE = (200, 129, 79), (174, 97, 61)
VEST, SCARF = (238, 202, 132), (163, 76, 47)
TROUSER, BOOT, SKIN = (83, 89, 97), (66, 50, 40), (219, 161, 111)
UP = np.array((0., 0., 1.))


def _unit(vector):
    return vector/np.linalg.norm(vector)


def _joint(start, end, upper, lower, pole):
    """Keep the hand or foot at its contact while solving the intermediate joint."""
    delta = end-start
    distance = np.linalg.norm(delta)
    axis = delta/distance
    along = np.clip((distance**2+upper**2-lower**2)/(2.*distance), 0., distance)
    bend = np.sqrt(max(0., upper**2-along**2))
    direction = pole-axis*np.dot(pole,axis)
    if bend == 0. or np.linalg.norm(direction)<1.e-6:
        return start+along*axis
    return start+along*axis+bend*_unit(direction)


def _ellipse(radius_x, radius_y, height, count=12):
    return np.array([(radius_x*cos(i*tau/count),radius_y*sin(i*tau/count),height)
                     for i in range(count)])


def _basket():
    geometry = _Mesh()
    bands = ((0.,.187,.138),(0.046,.204,.152),(.171,.245,.177),(.240,.255,.184))
    hull = [_ellipse(rx,ry,z) for z,rx,ry in bands]
    for index,(lower,upper) in enumerate(zip(hull,hull[1:])):
        for i in range(len(lower)):
            j = (i+1)%len(lower)
            dark = ((i+index)%3==1)
            tone = (145,89,45) if dark else (208,144,73)
            geometry.quad(lower[i],lower[j],upper[j],upper[i],tone)
    mouth = _ellipse(.222,.154,.211)
    for i,a in enumerate(hull[-1]):
        j = (i+1)%len(mouth)
        geometry.quad(a,hull[-1][j],mouth[j],mouth[i],(228,165,91))
        geometry.triangle(mouth[i],mouth[j],(0.,0.,.189),(109,66,39))
    arc = [np.array((-.240*cos(i*pi/10),-.026,.243+.230*sin(i*pi/10)))
           for i in range(11)]
    for a,b in zip(arc,arc[1:]):
        _rod(geometry,a,b,.019,(225,163,88))
    return _pack(geometry)


def _walkway(controls):
    """Resample the dry path by distance so sketched corners cannot change the gait."""
    knots = np.asarray(controls)
    tangent = np.vstack((knots[1]-knots[0],.5*(knots[2:]-knots[:-2]),knots[-1]-knots[-2]))
    u = np.linspace(0.,1.,31)[:,None]
    pieces = []
    for a,b,va,vb in zip(knots[:-1],knots[1:],tangent[:-1],tangent[1:]):
        pieces.append((1.-3.*u**2+2.*u**3)*a+(u-2.*u**2+u**3)*va
                      +(3.*u**2-2.*u**3)*b+(u**3-u**2)*vb)
    route = np.concatenate([section[:-1] for section in pieces]+[knots[-1:]])
    length = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(route,axis=0),axis=1))]
    dxy = np.gradient(route,axis=0)
    headings = np.unwrap(np.arctan2(dxy[:,1],dxy[:,0]))
    return route,length,headings


def _walk_fraction(time, start, end, ramp=.53):
    """Integrate a constant walking pace with a short acceleration and braking."""
    duration = end-start
    t = float(np.clip(time-start,0.,duration))
    if t<ramp:
        length = .5*t*t/ramp
    elif t>duration-ramp:
        length = duration-ramp-.5*(duration-t)**2/ramp
    else:
        length = t-.5*ramp
    return length/(duration-ramp)


class FallingApple:
    """Compute the one bounce and rolling stop measured from the branch pose."""

    def __init__(self,scene,origin,velocity,surface,color):
        self.surface,self.color = surface,color
        self.radius = -float(surface[...,2].min())
        self.origin,self.velocity = origin,np.asarray(velocity)
        first,last = 0.,1.6
        for _ in range(24):
            t = .5*(first+last)
            end = self._flight(t)
            if end[2] > scene.ground_height(*end[:2])+self.radius:
                first = t
            else:
                last = t
        self.contact = .5*(first+last)
        self.impact = self._flight(self.contact)
        self.up_speed = .17*GRAVITY*self.contact
        self.bounce_duration = 2.*self.up_speed/GRAVITY
        self.travel = self.bounce_duration+.19
        self.roll = .62*self.velocity[:2]
        self.scene = scene
        self.rest = self.position(self.contact+self.travel)

    def _flight(self,t):
        return self.origin+self.velocity*t-(.5*GRAVITY*t*t)*UP

    def position(self,age):
        if age<self.contact:
            return self._flight(age)
        t = min(age-self.contact,self.travel)
        distance = t-.5*t*t/self.travel
        xy = self.impact[:2]+self.roll*distance
        bounce = max(0.,self.up_speed*t-.5*GRAVITY*t*t)
        return np.array((*xy,float(self.scene.ground_height(*xy))+self.radius+bounce))


@dataclass(frozen=True)
class BasketPose:
    hip: np.ndarray
    shoulder: np.ndarray
    forward: np.ndarray
    feet: tuple
    grip: tuple
    basket: np.ndarray


class AutumnBasket:
    def __init__(self,scene,tree=None,motion=None):
        self.scene = scene
        self.basket = _basket()
        self.house = np.asarray(scene.camera.at_depth((888.,478.),20.45))
        self.wall_scale = (self.house[2]-GRASS)/(RIDGE-GRASS)
        self.mark = np.array((-4.14,17.20))
        self.rim = self.mark+(.44,+.04)
        porch = [self._house_point(-.82,y,GRASS)[:2] for y in (.73,.10,-.58)]
        self.path,self.distance,self.bearing = _walkway((*porch,(3.79,19.63),(.93,19.18),
                                                        (-1.70,18.59),(-3.42,17.55),self.mark))
        self.bearing -= tau if self.bearing[0]>0. else 0.
        tree = OrchardTree(scene,LEAF_SPECS) if tree is None else tree
        self.apples = []
        for slot,(index,time) in enumerate(RELEASES+EXTRA_RELEASES):
            points = tree.points
            if motion is not None:
                response,_ = tree._wind(motion)
                points = tree._pose(OrchardYear.source_time(model_clock(time)),motion,response)
            origin = points[tree.fruit_nodes[index]]
            surface = tree.fruit_faces[index]*1.27
            size = len(surface)
            colors = ((255.,82.,56.),(250.,165.,67.),(255.,125.,62.),(225.,72.,45.))
            ripe = np.array(colors[slot%len(colors)])
            albedo = tree.fruit_colors[index*size:(index+1)*size]
            bright = .47*albedo+.53*ripe
            push = ((-.072,.41,0.),(.028,.41,0.),(-.13,.23,0.),
                    (.12,.34,0.),(.06,.43,0.),(-.19,.64,0.),(.19,.62,0.))[slot]
            self.apples.append(FallingApple(scene,origin,push,surface,bright))

    @staticmethod
    def detached_indices(time):
        return tuple(index for index,release in RELEASES+EXTRA_RELEASES if time>=release)

    def _house_point(self,x,y,z):
        return np.array((self.house[0]+x+.677*y,
                         self.house[1]-.091*x+.112*y-.38*max(-y,0.),
                         GRASS+(z-GRASS)*self.wall_scale))

    def _ground(self,point):
        ground = float(self.scene.ground_height(*point))
        dx,dy = point-self.house[:2]
        y = (dy+.091*dx)/(.173607 if dy+.091*dx>=0. else .553607)
        x = dx-.677*y
        if -1.29<x<-.22 and -.57<y<.78:
            # The rendered porch consists of four narrow stair treads.
            height = GRASS
            for near,top in ((-.55,.378),(-.373,.46),(-.196,.548),(-.019,.633)):
                height += (top-height)*transition(y,near-.026,near+.014)
            return max(ground,GRASS+(height-GRASS)*self.wall_scale)
        return ground

    def _station(self,time):
        if time<ARRIVE:
            return self.distance[-1]*_walk_fraction(time,ENTER,ARRIVE-.09)
        return self.distance[-1]*(1.-_walk_fraction(time,LEAVE,EXIT))

    def _place(self,time):
        station = self._station(time)
        return np.array([np.interp(station,self.distance,axis) for axis in self.path.T])

    def _direction(self,time):
        bearing = float(np.interp(self._station(time),self.distance,self.bearing))
        if time>=LEAVE:
            angle = bearing+pi
        elif time<ARRIVE:
            approach = transition(time,ARRIVE-.42,ARRIVE)
            angle = bearing+approach*(-.83-bearing)
        else:
            follow = transition(time,STAND-.14,LEAVE)
            angle = -.83+follow*(self.bearing[-1]+pi+.83)
        return np.array((cos(angle),sin(angle),0.))

    def _feet(self,time,forward):
        if time < ARRIVE:
            first,last = ENTER,ARRIVE
        elif time <= LEAVE:
            first,last = ARRIVE,ARRIVE
        else:
            first,last = LEAVE,EXIT
        positions = []
        period = .63
        for index,sign in enumerate((-1.,1.)):
            phase = (time-first)/period+.5*index
            cycle = floor(phase)
            stance = first+(cycle+.29-.5*index)*period
            reach = transition(phase-cycle,.58,1.)
            endpoints = []
            for beat in (stance,stance+period):
                t = float(np.clip(beat,first,last))
                heading = self._direction(t) if first!=last else forward
                side = np.array((-heading[1],heading[0]))
                center = self._place(t)+sign*(.122*side+.114*heading[:2])
                endpoints.append(np.array((*center,self._ground(center)+.093)))
            before,after = endpoints
            swing = .142*sin(pi*reach)*min(1.,np.linalg.norm(after-before)/.26)
            positions.append(before+reach*(after-before)+swing*UP)
        return tuple(positions)

    def _hand(self,time,index,basket):
        sign = (-1.,1.)[index]
        grip = basket+np.array((sign*.106,-.027,.449))
        prepare = transition(time,SET_DOWN+.045+index*.085,PICKUPS[index])
        touch = self.apples[index].rest+.057*UP
        carry = transition(time,PICKUPS[index],DROPS[index])
        rim = basket+np.array((sign*.100,.014,.392))
        hand = touch+carry*(rim-touch)+.31*sin(pi*carry)*UP
        hold = transition(time,DROPS[index]+.09,LIFT_START)
        return grip+prepare*(1.-hold)*(hand-grip)

    def _apple(self,time,index,basket,hand):
        fruit = self.apples[index]
        release = RELEASES[index][1]
        if time<release:
            return None
        pocket = basket+np.array(((-.100,.100)[index],.014,.237))
        if time>=DROPS[index]:
            t = time-DROPS[index]
            drop = max(0.,.098-.5*GRAVITY*t*t)
            return pocket+drop*UP
        if time>=PICKUPS[index]:
            return hand-.057*UP
        return fruit.position(time-release)

    def pose(self,time):
        forward = self._direction(time)
        dip = transition(time,ARRIVE-.07,PICKUPS[0]-.03)-transition(time,DROPS[0]+.09,STAND)
        body = self._place(time)
        ground = self._ground(body)
        crouch = .605*dip
        pace = min(1.,4.*np.linalg.norm(self._place(time+.13)-body))
        gait = pace*.033*cos(tau*(time-ENTER)/.315)
        hip = np.array((*body,ground+.879-crouch+gait))-.052*dip*forward
        shoulder = hip+(.065+.043*pace+.373*dip)*forward+(.465-.225*dip)*UP+(.042*dip,0.,0.)

        carried = body+forward[:2]*.467+(0.,-.13)
        reach = transition(time,ARRIVE-.06,SET_DOWN)-transition(time,STAND-.22,LEAVE)
        base = carried+reach*(self.rim-carried)
        rise = 1.-transition(time,ARRIVE-.07,SET_DOWN)+transition(time,LIFT_START,STAND)
        basket = np.array((*base,self._ground(base)+.445*rise))
        grip = tuple(self._hand(time,index,basket) for index in range(2))
        return BasketPose(hip,shoulder,forward,self._feet(time,forward),grip,basket)

    def _door(self, geometry, time):
        enter = transition(time,8.23,8.58)-transition(time,8.99,9.47)
        leave = transition(time,EXIT-.70,EXIT-.43)-transition(time,EXIT-.09,EXIT+.37)
        open_amount = enter+leave
        if open_amount<=0.:
            return
        left,right,y = -1.171,-.469,FRONT-.119
        low,high = .647,1.90
        project = self._house_point
        geometry.quad(project(left,y,low),project(right,y,low),project(right,y,high),
                      project(left,y,high),(36,29,25))
        angle = 1.30*open_amount
        for i in range(8):
            a,b = (right-left)*np.array((i/8,(i+1)/8-.002))
            def swing(distance,z):
                return project(right-distance*cos(angle),y-.022-distance*sin(angle),z)
            geometry.quad(swing(a,low),swing(b,low),swing(b,high),swing(a,high),
                          (105+5*(i%3),70+3*(i%3),46+2*(i%3)))

    def mesh(self,time):
        if time<=8.23 or time>=EXIT+.37:
            return None
        pose = self.pose(time)
        geometry = _Mesh()
        self._door(geometry,time)
        for i,fruit in enumerate(self.apples):
            if i<len(RELEASES):
                apple = self._apple(time,i,pose.basket,pose.grip[i]) if time<EXIT else None
                surface = fruit.surface
            else:
                age = time-EXTRA_RELEASES[i-len(RELEASES)][1]
                frost = 1.-transition(time,17.8,19.82)
                apple = fruit.position(age) if age>=0. and frost>.01 else None
                surface = fruit.surface*frost
                if apple is not None:
                    apple -= (1.-frost)*fruit.radius*UP
            if apple is not None:
                for triangle,color in zip(surface+apple,fruit.color):
                    geometry.triangle(*triangle,color)
        if time<ENTER or time>=EXIT:
            return _pack(geometry)
        hip,shoulder,forward = pose.hip,pose.shoulder,pose.forward
        side = np.cross(UP,forward)
        _rod(geometry,hip-.08*UP,shoulder,.166,COAT,radius_end=.181)
        _rod(geometry,hip+.07*UP+.102*forward,shoulder+.109*forward,.106,VEST,radius_end=.095)
        neck = shoulder+.085*UP
        _rod(geometry,shoulder,neck,.087,SCARF)
        head = neck+.064*forward
        _rod(geometry,head+.01*UP,head+.175*UP,.109,SKIN,radius_end=.092)
        brim = head+.150*UP
        _rod(geometry,brim,brim+.028*UP,.144,(133,84,54))
        _rod(geometry,brim+.025*UP,brim+.094*UP,.113,(210,163,94),radius_end=.092)
        for sign,ankle,hand in zip((-1.,1.),pose.feet,pose.grip):
            leg = hip+sign*.099*side
            knee = _joint(leg,ankle,.454,.429,forward)
            _rod(geometry,leg,knee,.094,TROUSER,radius_end=.076)
            _rod(geometry,knee,ankle,.077,TROUSER,radius_end=.059)
            toe = ankle+.130*forward-.026*UP
            _rod(geometry,ankle-.067*forward,toe,.062,BOOT,radius_end=.067)
            arm = shoulder+sign*.146*side-.037*UP
            elbow = _joint(arm,hand,.344,.327,-.53*UP+sign*.61*side-.17*forward)
            _rod(geometry,arm,elbow,.083,SLEEVE,radius_end=.062)
            _rod(geometry,elbow,hand,.061,COAT,radius_end=.041)
            _rod(geometry,hand-.028*UP,hand+.026*UP,.043,SKIN)
        triangles,colors,emission = _pack(geometry)
        basket, wicker, shaded = self.basket
        return (np.concatenate((triangles,basket+pose.basket)).astype(np.float32),
                np.concatenate((colors,wicker)),np.concatenate((emission,shaded)))
