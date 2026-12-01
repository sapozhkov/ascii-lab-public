"""Packed snow, the winter figure, and the last ball on the near bank."""

from math import cos, floor, pi, sin, tau

import numpy as np

from .cottage import _Mesh
from .editorial_basket import _walk_fraction
from .editorial_timeline import SNOWMAN_HEAD
from .model import GRASS, GRAVITY
from .year_events import _pack, _rod
from .year_model import transition


ARRIVAL = 23.39
RELEASE = 24.27
LEAVE = 25.96
ADULT_EXIT = 26.48
ENTER = 22.53
CHILD_ENTER, CHILD_ARRIVAL = 21.65, 24.41
CHILD_REACH, CARROT_TOUCH, CARROT_SEATED = 24.48, 24.83, 25.04
CHILD_LEAVE, CHILD_EXIT = 25.74, 27.94
CHILD_EXIT_EXTENSION = 1.64

BASE_RADIUS, MID_RADIUS, HEAD_RADIUS = .411, .293, .222
SNOW = (247, 244, 231)
SHADE = (135, 166, 190)
COAT = (173, 72, 49)
CUFF = (139, 53, 44)
TROUSERS = (54, 67, 81)
BOOT = (46, 44, 45)
MITTEN = (80, 58, 55)
HAT = (183, 101, 69)
FLEECE = (233, 193, 120)
SKIN = (197, 142, 100)
CHILD_COAT = (36, 142, 117)
CHILD_CUFF = (41, 166, 136)
CHILD_HAT = (125, 70, 142)
CARROT = (247, 116, 36)
CARROT_ROOT = np.array((.106,-.153,-.049))
CARROT_AXIS = np.array((.269,-.188,.015))
CARROT_CARRY_AXIS = np.array((.035,-.028,.325))
CARROT_RELEASE_HEAT = 25.75
# Local rate of the spring thaw at the time the nose loses its support.
CARROT_HEAT_PER_SECOND = 7.8
CARROT_GROUND_SLIDE = .18
CARROT_DRIFT = np.array((.52,-.29))
UP = np.array((0.,0.,1.))


def _snow_integrity(heat):
    return 1.-transition(heat,2.3,31.5)


def _round(mesh, centre, radius, height, color, *, frosted=False):
    """A small round solid, with normals oriented outwards."""
    rings = []
    for j in range(1, 7):
        angle = pi*j/7
        ring = [(radius*sin(angle)*cos(tau*i/12), radius*sin(angle)*sin(tau*i/12), height*cos(angle))
                for i in range(12)]
        rings.append(np.asarray(ring)+centre)
    top, bottom = centre+(0., 0., height), centre-(0., 0., height)
    def shade(*vertices):
        if not frosted:
            return color
        midpoint = np.mean(vertices,axis=0)-centre
        lateral = midpoint[0]/radius
        upright = midpoint[2]/height
        lit = transition(.58+.73*lateral+.29*upright,0.,1.)
        return np.array(SHADE)+(np.asarray(color)-SHADE)*lit
    for i in range(12):
        following = (i+1) % 12
        mesh.triangle(top,rings[0][i],rings[0][following],shade(top,rings[0][i],rings[0][following]))
        for upper, lower in zip(rings[:-1], rings[1:]):
            points = (upper[i],lower[i],lower[following],upper[following])
            mesh.quad(*points,shade(*points))
        mesh.triangle(bottom,rings[-1][following],rings[-1][i],shade(bottom,rings[-1][following],rings[-1][i]))


def _joint(upper, lower, preferred, first_length, second_length):
    """Bend a two-segment limb while retaining its hand or foot contact."""
    axis = lower-upper
    span = np.linalg.norm(axis)
    axis /= max(span, 1e-6)
    span = min(span,first_length+second_length-.002)
    along = (span*span+first_length*first_length-second_length*second_length)/(2.*span)
    bend = preferred-axis*np.dot(axis,preferred)
    bend /= max(np.linalg.norm(bend), 1e-6)
    offset = np.sqrt(max(0.,first_length*first_length-along*along))
    return upper+axis*along+bend*offset


def _boot_path(distance, side):
    stride = .69
    offset = .5 if side>0 else 0.
    clock = distance/stride+offset
    whole = floor(clock)
    cycle = clock-whole
    swing = transition(cycle,.56,1.)
    reach = (whole-offset+swing)*stride-distance+.18
    lift = .138*sin(pi*swing)
    return reach,lift


# Alternating contacts measured from the stance at the finished snowman.
_RETREAT = (
    ((RELEASE,0.),(24.45,0.),(24.75,-.34),(24.91,-.34),(25.17,-.64),(25.31,-.64),
     (25.55,-1.04),(25.70,-1.04),(25.91,-1.43),(26.04,-1.43),(26.37,-1.97)),
    ((RELEASE,0.),(24.68,0.),(24.99,-.46),(25.15,-.46),(25.41,-.89),(25.54,-.89),
     (25.82,-1.31),(25.94,-1.31),(26.19,-1.73),(26.27,-1.73),(ADULT_EXIT,-2.08)),
)


class WinterSnowman:
    def __init__(self, scene, *, child=False, external_carrot=False):
        self.scene = scene
        self.child = child
        self.external_carrot = external_carrot
        self.x, self.y = -3.28, 9.58
        self.floor = float(scene.ground_height(self.x,self.y))+.018
        self.origin = np.array((self.x,self.y,self.floor))
        self.stand_x = self.x-.79
        self.offscreen_x = -5.34
        self.head = self.origin+(0.,0.,1.28)
        self.pickup = self._root(self.stand_x)+(.39,-.015,.91)
        self.child_start = np.array(scene.camera.on_plane((-75.,1397.),GRASS)[:2])
        child_stand = self.origin[:2]+(.66,-.54)
        approach = child_stand-self.child_start
        self.child_distance = np.linalg.norm(approach)
        self.child_direction = approach/self.child_distance

        release_integrity = _snow_integrity(CARROT_RELEASE_HEAT)
        self.carrot_launch = self._melting_head(release_integrity)+CARROT_ROOT*release_integrity
        self.carrot_rest_axis = CARROT_AXIS.copy()
        self.carrot_rest_axis[2] = 0.
        self.carrot_rest_axis *= np.linalg.norm(CARROT_AXIS)/np.linalg.norm(self.carrot_rest_axis)
        lo,hi = 0.,.35
        for _ in range(20):
            t = (lo+hi)*.5
            point = self._carrot_flight(t)
            if point[2]>self._carrot_support(point[:2]):
                lo = t
            else:
                hi = t
        self.carrot_contact = (lo+hi)*.5

    def _root(self, x):
        y = self.y+.045
        return np.array((x,y,float(self.scene.ground_height(x,y))+.018))

    def _person_pose(self, time):
        incoming = time<=ARRIVAL
        going = time>=RELEASE
        if incoming:
            progress = transition(time,ENTER,ARRIVAL)
            x = self.offscreen_x+(self.stand_x-self.offscreen_x)*progress
            effort = transition(progress,0.,.22)*(1.-transition(progress,.77,1.))
            distance = x-self.offscreen_x
        elif going:
            back = transition(time,24.49,24.90)
            leave = transition(time,24.86,LEAVE)
            x = self.stand_x-.295*back+(self.offscreen_x-self.stand_x+.295)*leave
            x -= .64*transition(time,25.61,ADULT_EXIT)
            effort = transition(time,24.49,24.71)*(1.-transition(time,26.21,ADULT_EXIT))
            distance = self.stand_x-x
        else:
            x,effort,distance = self.stand_x,0.,0.
        root = self._root(x)
        turn = transition(time,24.69,25.02)
        heading = pi*(1.-turn)
        forward = np.array((-cos(heading),.45*sin(heading),0.))
        forward /= max(np.linalg.norm(forward),1e-6)
        side = np.array((-forward[1],forward[0],0.))
        bob = .043*effort*(.55+.45*cos(tau*distance/.69))
        lean = transition(time,23.39,23.84)*(1.-transition(time,24.12,24.37))
        dip = .09*sin(pi*transition(time,23.37,23.83))
        hip = root+(0.,0.,.795+bob-.43*dip)
        shoulder = hip+forward*(.04+.15*lean)+np.array((0.,0.,.475-dip))
        return root,hip,shoulder,forward,side,effort,distance

    def _departing_boot(self,time,direction):
        contacts = _RETREAT[int(direction>0.)]
        for (start,left),(end,right) in zip(contacts,contacts[1:]):
            if time<=end:
                move = transition(time,start,end)
                planted = left==right
                distance = left+(right-left)*move
                lift = 0. if planted else .116*sin(pi*move)
                break
        else:
            distance,lift = contacts[-1][1],0.
        x = self.stand_x+distance
        y = self.y+.045+direction*.107
        return np.array((x,y,float(self.scene.ground_height(x,y))+.069+lift))

    def _head_ball(self, time, root):
        if time<=ARRIVAL:
            return root+(.39,-.015,.91)
        lift = transition(time,ARRIVAL,SNOWMAN_HEAD)
        rest = self.head+(0.,0.,.042*(1.-transition(time,SNOWMAN_HEAD,RELEASE)))
        return self.pickup*(1.-lift)+rest*lift+(0.,0.,.093*4.*lift*(1.-lift))

    def _person(self, mesh, time, carried):
        root,hip,shoulder,forward,side,effort,distance = self._person_pose(time)
        _rod(mesh,hip-(0.,0.,.068),shoulder,.175,COAT,radius_end=.195)
        _rod(mesh,shoulder-(0.,0.,.076),shoulder+(0.,0.,.035),.151,FLEECE,radius_end=.125)
        head = shoulder+(0.,0.,.168)+forward*.026
        _round(mesh,head,.094,.119,SKIN)
        _rod(mesh,head+(0.,0.,.063),head+(0.,0.,.171),.126,HAT,radius_end=.093)
        _round(mesh,head+(0.,0.,.173),.045,.037,FLEECE)
        for direction in (-1.,1.):
            leg = hip+direction*.085*side
            if time>=RELEASE:
                boot = self._departing_boot(time,direction)
            else:
                step,lift = _boot_path(distance,direction)
                boot = root+direction*.107*side+forward*(step*effort)
                boot[2] = float(self.scene.ground_height(boot[0],boot[1]))+.069+lift*effort
            knee = _joint(leg,boot,forward,.397,.39)
            _rod(mesh,leg,knee,.091,TROUSERS,radius_end=.071)
            _rod(mesh,knee,boot,.070,TROUSERS,radius_end=.055)
            _rod(mesh,boot-.083*forward,boot+.133*forward,.065,BOOT,radius_end=.057)
            upper = shoulder+direction*.169*side-(0.,0.,.054)
            arm_swing = .20*effort*cos(tau*distance/.69+.5*pi*(direction+1.))
            relaxed = hip+direction*.224*side+forward*(.06+arm_swing)+(0.,0.,-.088)
            contact = carried+direction*.157*side-forward*.078-(0.,0.,.052)
            grip = 1.-transition(time,RELEASE,RELEASE+.17)
            hand = grip*contact+(1.-grip)*relaxed
            elbow = _joint(upper,hand,direction*.58*side-(0.,0.,.83),.342,.352)
            _rod(mesh,upper,elbow,.079,COAT,radius_end=.066)
            _rod(mesh,elbow,hand,.063,CUFF,radius_end=.045)
            _round(mesh,hand,.063,.052,MITTEN)

    def _snow_body(self, mesh, time, heat):
        setup = transition(time,20.65,22.43)
        integrity = _snow_integrity(heat)
        if setup*integrity<=.003:
            return 0.
        spread = setup**.37*integrity**.63
        height = setup*integrity
        lower = self.origin+(0.,0.,.370*height)
        middle = self.origin+(0.,0.,.875*height)
        _round(mesh,lower,BASE_RADIUS*spread,BASE_RADIUS*height,SNOW,frosted=True)
        _round(mesh,middle,MID_RADIUS*spread,MID_RADIUS*height,(253,251,235),frosted=True)
        if setup>.91 and integrity>.06:
            for i in range(3):
                coal = middle+(-.022,-(.288-.022*i)*spread,(.094-.107*i)*height)
                _round(mesh,coal,.051*spread,.047*height,(47,53,52))
            for side,tilt in ((-1.,.19),(1.,.27)):
                joint = middle+(.22*side*spread,-.04,.02*height)
                elbow = middle+(.39*side*spread,-.065,(.08+.10*side)*height)
                tip = middle+(.65*side*spread,-.084,tilt*height)
                branch = (96,79,60)
                _rod(mesh,joint,elbow,.045*spread,branch,radius_end=.034*spread)
                _rod(mesh,elbow,tip,.034*spread,branch,radius_end=.019*spread)
                fork = elbow+.63*(tip-elbow)
                _rod(mesh,fork,tip+np.array((side*.036,-.012,.103))*height,
                     .023*spread,branch,radius_end=.011*spread)
        return integrity

    def _melting_head(self, integrity):
        slump = (1.-integrity)*integrity*.17
        return self.origin+(slump,0.,1.28*integrity)

    def _carrot_support(self, xy):
        return max(float(self.scene.ground_height(*xy))+.060,
                   float(self.scene.ground_height(*(xy+self.carrot_rest_axis[:2])))+.008)

    def _carrot_flight(self, time):
        dx,dy = CARROT_DRIFT*time
        return self.carrot_launch+(dx,dy,-.5*GRAVITY*time*time)

    def carrot_pose(self, time, heat):
        """Return the staged nose's world base and axis once it leaves the child's hand."""
        if not self.child or time<CARROT_SEATED:
            return None
        integrity = _snow_integrity(heat)
        if heat<CARROT_RELEASE_HEAT:
            return self._melting_head(integrity)+CARROT_ROOT*integrity,CARROT_AXIS.copy()

        age = (heat-CARROT_RELEASE_HEAT)/CARROT_HEAT_PER_SECOND
        if age<self.carrot_contact:
            turn = transition(age,0.,self.carrot_contact)
            axis = CARROT_AXIS*(1.-turn)+self.carrot_rest_axis*turn
            axis *= np.linalg.norm(CARROT_AXIS)/np.linalg.norm(axis)
            return self._carrot_flight(age),axis

        sliding = min(age-self.carrot_contact,CARROT_GROUND_SLIDE)
        travel = self.carrot_contact+sliding-.5*sliding*sliding/CARROT_GROUND_SLIDE
        xy = self.carrot_launch[:2]+CARROT_DRIFT*travel
        return np.array((*xy,self._carrot_support(xy))),self.carrot_rest_axis.copy()

    def _snow_head(self, mesh, head, integrity, time):
        _round(mesh,head,HEAD_RADIUS*integrity**.63,HEAD_RADIUS*integrity,SNOW,frosted=True)
        if integrity<.015:
            return
        brim = head+np.array((0.,0.,.155))*integrity
        top = brim+np.array((0.,0.,.065))*integrity
        _rod(mesh,brim,top,.234*integrity,(65,57,66),radius_end=.218*integrity)
        _rod(mesh,top,top+np.array((0.,0.,.114))*integrity,.146*integrity,
             (74,63,67),radius_end=.128*integrity)
        if self.child:
            if time>=CARROT_SEATED and not self.external_carrot:
                self._carrot(mesh,head+CARROT_ROOT*integrity,CARROT_AXIS,integrity)
        else:
            front = head+(0.,-.193*integrity,-.064*integrity)
            _rod(mesh,front,front+(.047,-.162,.012)*np.asarray(integrity),.045*integrity,
                 (237,112,47),radius_end=.008*integrity)
        for side in (-1.,1.):
            eye = head+(side*.083,-.209,.036)*np.asarray(integrity)
            _round(mesh,eye,.040*integrity,.043*integrity,(43,43,45))
        scarf = head+(0.,0.,-.187*integrity)
        _rod(mesh,scarf,scarf+(0.,0.,.085*integrity),.187*integrity,(177,66,52),radius_end=.178*integrity)
        _rod(mesh,scarf+(-.166,-.058,.02)*np.asarray(integrity),
             scarf+(-.232,-.075,-.20)*np.asarray(integrity),.046*integrity,(158,68,54))

    @staticmethod
    def _carrot(mesh, base, axis, size=1.):
        _rod(mesh,base,base+axis*size,.060*size,CARROT,radius_end=.008*size)

    def _child_point(self, distance):
        return self.child_start+distance*self.child_direction

    def _child_foot(self, distance, side, going, pace):
        stride = .49
        travel = self.child_distance-distance if going else distance
        offset = .5 if side>0 else 0.
        phase = travel/stride+offset
        step = transition(phase%1.,.56,1.)
        planted = (floor(phase)-offset+step)*stride
        along = np.clip(self.child_distance-planted if going else planted,
                        -CHILD_EXIT_EXTENSION,self.child_distance)
        position = distance+(along-distance)*pace
        dx,dy = self.child_direction
        xy = self._child_point(position)+.097*side*np.array((-dy,dx))
        lift = .074*sin(pi*step)*pace
        return np.array((*xy,float(self.scene.ground_height(*xy))+.052+lift))

    def _child(self, mesh, time):
        approach = _walk_fraction(time,CHILD_ENTER,CHILD_ARRIVAL,ramp=.46)
        departure = _walk_fraction(time,CHILD_LEAVE,CHILD_EXIT,ramp=.46)
        distance = approach*self.child_distance-departure*(self.child_distance+CHILD_EXIT_EXTENSION)
        xy = self._child_point(distance)
        start = -CHILD_EXIT_EXTENSION if time>=CHILD_LEAVE else 0.
        pace = transition(distance,start,start+.34)*(1.-transition(distance,self.child_distance-.39,self.child_distance))
        direction = self.child_direction
        lateral = np.array((-direction[1],direction[0],0.))
        face = transition(time,CHILD_ARRIVAL,24.60)
        turn = transition(time,25.45,CHILD_LEAVE+.08)
        target = self.head[:2]-xy
        heading = face*target/np.linalg.norm(target)+(1.-face)*direction
        heading = (1.-turn)*heading-turn*direction
        forward = np.array((*heading/np.linalg.norm(heading),0.))
        side = np.array((-forward[1],forward[0],0.))
        root = np.array((*xy,float(self.scene.ground_height(*xy))))
        raise_hand = transition(time,CHILD_REACH,CARROT_TOUCH)
        lower_hand = transition(time,CARROT_SEATED,25.43)
        press = transition(time,CARROT_TOUCH,CARROT_SEATED)
        reach = raise_hand-lower_hand
        hip = root+UP*(.646+.023*pace*cos(tau*distance/.245))
        shoulder = hip+forward*(.085+.04*reach)+UP*(.367+.025*reach)
        head = shoulder+.052*forward+.144*UP
        _rod(mesh,hip-.058*UP,shoulder,.133,CHILD_COAT,radius_end=.152)
        _round(mesh,head,.080,.096,SKIN)
        _rod(mesh,head+.043*UP,head+.124*UP,.108,CHILD_HAT,radius_end=.083)
        _round(mesh,head+.13*UP,.035,.033,(203,146,201))

        nose_base = self.head+CARROT_ROOT+(1.-press)*.16*CARROT_AXIS
        for direction in (-1.,1.):
            leg = hip+direction*.089*lateral
            foot = self._child_foot(distance,direction,time>=CHILD_LEAVE,pace)
            knee = _joint(leg,foot,forward,.311,.301)
            _rod(mesh,leg,knee,.070,TROUSERS,radius_end=.052)
            _rod(mesh,knee,foot,.052,TROUSERS,radius_end=.047)
            _rod(mesh,foot-.062*forward,foot+.098*forward,.049,BOOT,radius_end=.042)
            upper = shoulder+direction*.122*side-.034*UP
            swing = .117*pace*cos(tau*distance/.49+.5*pi*(direction+1.))
            relaxed = hip+direction*.160*side+forward*(.12+swing)+.029*UP
            hand = relaxed
            if direction>0.:
                if time<CARROT_SEATED:
                    axis = (1.-raise_hand)*CARROT_CARRY_AXIS+raise_hand*CARROT_AXIS
                    carried = relaxed-.57*CARROT_CARRY_AXIS
                    base = (1.-raise_hand)*carried+raise_hand*nose_base
                    self._carrot(mesh,base,axis)
                    hand = base+.57*axis
                else:
                    contact = nose_base+.57*CARROT_AXIS
                    hand = (1.-lower_hand)*contact+lower_hand*relaxed
            elbow = _joint(upper,hand,direction*.6*side-.85*UP,.259,.250)
            _rod(mesh,upper,elbow,.059,CHILD_COAT,radius_end=.049)
            _rod(mesh,elbow,hand,.049,CHILD_CUFF,radius_end=.035)
            _round(mesh,hand,.048,.043,CHILD_HAT)

    def mesh(self, time, heat=0.):
        """Mesh at one master second, with the spring thaw driven by scene heat."""
        if time<=20.65 or time>=39.:
            return None
        geometry = _Mesh()
        integrity = self._snow_body(geometry,time,heat)
        if ENTER<=time<ADULT_EXIT:
            root = self._person_pose(time)[0]
            carried = self._head_ball(time,root)
            self._person(geometry,time,carried)
        if ENTER<=time<LEAVE:
            self._snow_head(geometry,carried,1.,time)
        elif time>=LEAVE and integrity>.003:
            self._snow_head(geometry,self._melting_head(integrity),integrity,time)
        if self.child and CHILD_ENTER<=time<CHILD_EXIT:
            self._child(geometry,time)
        return _pack(geometry) if geometry.triangles else None
