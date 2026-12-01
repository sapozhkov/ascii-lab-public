"""Spring flight, rowing and landing a fish in the orchard's world coordinates."""

from math import atan2, cos, exp, pi, sin, tau

import numpy as np

from .cottage import _Mesh
from .model import Ripple
from .world import HOUSE, LAND, SKY


BIRDS, BOAT, FISH = 25, 26, 36
FLIGHT = (22.2, 25.0)
ROWING = (28., 34.92)

# Loose offsets in the flock, followed by individual wingbeat frequency,
# phase and size. Rook frequency is centred on the field observations of Ling
# et al. (2018), https://doi.org/10.1098/rsif.2018.0653.
ROOKS = (
    (-1.35, .30, -.12, 3.50, .12, 1.04),
    (.56, 1.65, 1.00, 3.25, 2.43, .91),
    (1.67, .25, -.83, 3.66, 4.71, .96),
    (3.03, .94, .14, 3.36, 1.61, .96),
    (4.68, -.17, -.25, 3.16, 5.55, .92),
)
PLUMAGE = (26, 30, 38)
PRIMARIES = (22, 26, 34)

HULL = (
    (-.98, .25, .36), (-.70, .42, .30), (-.34, .49, .27),
    (.16, .50, .27), (.60, .38, .30), (.90, .18, .37), (1.09, .025, .43),
)
WOOD = (151, 87, 43)
GUNWALE = (208, 139, 77)
INSIDE = (105, 66, 43)
COAT = (197, 183, 141)
HAT = (221, 170, 99)
SKIN = (186, 136, 93)

# The fixed-seat strokes follow reach, catch, drive, extraction and feathered
# recovery. See https://pmc.ncbi.nlm.nih.gov/articles/PMC11499098/.
STEERING_TIMES = (0., .76, 1.50, 2.55, 3.55, 4.55, 5.27, 6.92)
STEERING = (-2.27, -2.96, -3.47, -4.42, -5.46, -6.12, -6.24, -6.45)
DRIVES = ((.28, .63, .93), (3.25, .75, 1.63), (4.91, .71, 1.39))
PATIENT_DRIVES = (DRIVES[0], (4.22, .75, 1.63), (5.48, .71, 1.39))
STARBOARD_LAG = .055
ROW_STEP = 1/120
FISH_PICKUP, FLOAT_DOWN, FISH_BITE = 1.16, 1.62, 1.87
FISH_SURFACE, FISH_ABOARD, ROD_STOWED = 2.18, 2.95, 3.20


def _ease(progress):
    value = np.clip(progress, 0., 1.)
    return value*value*(3.-2.*value)


def _pack(mesh):
    return tuple(np.asarray(part, dtype=np.float32)
                 for part in (mesh.triangles, mesh.albedo, mesh.emission))


def _place(mesh, origin, heading, pitch=0., bank=0., size=1.):
    """Place mesh coordinates whose x-axis points forward and z-axis points up."""
    forward = np.array((cos(heading)*cos(pitch), sin(heading)*cos(pitch), sin(pitch)))
    side = np.array((-sin(heading), cos(heading), 0.))
    up = np.cross(forward, side)
    axes = np.stack((forward, side*cos(bank)+up*sin(bank), up*cos(bank)-side*sin(bank)))
    vertices, colors, emission = mesh
    return (vertices @ axes*size+origin).astype(np.float32), colors, emission


def _rook(phase, bank):
    bird = _Mesh()
    body = ((-.185, 0, .005), (.002, -.063, -.006), (.133, 0, .018), (.002, .063, -.006))
    for i, a in enumerate(body):
        b = body[(i+1) % len(body)]
        bird.triangle(a, b, (.025, 0, .062), PLUMAGE)
        bird.triangle(b, a, (.035, 0, -.058), PRIMARIES)
    head = ((.10, -.037, .025), (.181, -.023, .019),
            (.181, .023, .019), (.10, .037, .025))
    for i, a in enumerate(head):
        b = head[(i+1) % len(head)]
        bird.triangle(a, b, (.135, 0, .070), PLUMAGE)
        bird.triangle(b, a, (.133, 0, -.006), PLUMAGE)
    bird.triangle(head[1], (.245, 0, .023), head[2], (52, 51, 54))
    bird.quad((-.12,-.031,.004),(-.25,-.077,-.018),(-.27,.060,-.015),(-.12,.033,.004), PLUMAGE)

    # Upper arm, wrist and overlapping primary feathers. The wrist lags the
    # shoulder and folds on recovery, so the two outlines change within a beat.
    for side in (-1, 1):
        angle = .68*cos(phase)-.10 + side*.10*bank
        wrist = -.19+.33*cos(phase-.65)
        lift = sin(angle)

        def vertex(x, y):
            arm = min(y, .255)
            hand = max(0., y-.255)
            return (x-.12*hand*(1.+sin(phase)),
                    side*(.035+arm*cos(angle)+hand*cos(angle+wrist)),
                    .014+arm*lift+hand*sin(angle+wrist))

        front, rear = vertex(.082,0), vertex(-.117,0)
        elbow, inner = vertex(.048,.178), vertex(-.135,.210)
        knuckle, wrist_back = vertex(.002,.316), vertex(-.124,.298)
        bird.quad(front, elbow, inner, rear, PLUMAGE)
        bird.quad(elbow, knuckle, wrist_back, inner, PLUMAGE)
        fingers = ((-.032,.459),(-.070,.474),(-.111,.454),(-.152,.416),(-.177,.372))
        for index, (x, span) in enumerate(fingers):
            base = vertex(-.006-index*.030,.319-index*.024)
            rear_base = vertex(-.037-index*.029,.303-index*.023)
            bird.quad(base,vertex(x+.013,span-.013),vertex(x-.012,span),rear_base,PRIMARIES)
    return _pack(bird)


def _flight_mesh(elapsed):
    parts = []
    for offset_x, offset_y, offset_z, hz, initial, size in ROOKS:
        phase = tau*hz*elapsed+initial
        crosswind = .27*sin(1.85*elapsed+initial)
        bank = .23*sin(1.70*elapsed+initial*.3)
        origin = (14.25-13.9*elapsed+offset_x+crosswind,
                  19.8+5.25*elapsed+offset_y+.56*sin(elapsed+initial),
                  9.46+.74*elapsed+offset_z+.14*sin(1.40*elapsed+initial)+.033*sin(phase))
        heading = atan2(5.25+.56*cos(elapsed+initial), -13.9+.50*cos(1.85*elapsed+initial))
        parts.append(_place(_rook(phase,bank), origin, heading, .05+.068*sin(phase), bank, size))
    return tuple(np.concatenate(parts) for parts in zip(*parts))


def _rowing_path(drives=DRIVES):
    times = np.arange(round((ROWING[1]-ROWING[0])/ROW_STEP)+1)*ROW_STEP
    heading = np.interp(times,STEERING_TIMES,STEERING)
    radius = round(.19/ROW_STEP)
    window = np.hanning(2*radius+1)
    yaw = np.convolve(np.pad(heading,radius,mode='edge'),window/window.sum(),mode='valid')
    thrust = np.full(times.shape,.085)
    balance = np.zeros_like(times)
    for side, lag, effort in ((-1.,0.,1.10),(1.,STARBOARD_LAG,.90)):
        for catch, duration, power in drives:
            phase = np.clip((times-catch-lag)/duration,0.,1.)
            blade_pressure = .5*effort*power*np.sin(pi*phase)**1.25
            thrust += blade_pressure
            balance += side*blade_pressure
    linear_speed = np.empty_like(times)
    roll = np.zeros_like(times)
    roll_rate = 0.
    linear_speed[0] = 1.77
    for i in range(1,len(times)):
        previous = linear_speed[i-1]
        linear_speed[i] = previous+ROW_STEP*(thrust[i-1]-.118*previous*previous)
        roll_rate += ROW_STEP*(-.77*balance[i-1]-8.1*roll[i-1]-2.7*roll_rate)
        roll[i] = roll[i-1]+ROW_STEP*roll_rate
    velocity = np.column_stack((np.cos(yaw),np.sin(yaw)))*linear_speed[:,None]
    positions = np.vstack(((0.,0.),np.cumsum((velocity[1:]+velocity[:-1])*.5*ROW_STEP,axis=0)))
    return np.column_stack((positions,yaw,linear_speed,roll))


def _hull_mesh():
    boat = _Mesh()
    for side in (-1,1):
        levels = ((.44,.017),(.73,.112),(.92,.208),(1.,None))
        planks = (tuple(int(channel*.64) for channel in WOOD), WOOD, (170,102,53))
        hull = [[(x,side*span*width,z if z is not None else rim) for x,width,rim in HULL]
                for span,z in levels]
        for row, (below, above) in enumerate(zip(hull,hull[1:])):
            for a,b,c,d in zip(below,below[1:],above[1:],above):
                face = (a,b,c,d) if side < 0 else (d,c,b,a)
                boat.quad(*face,planks[row])
        for a,b in zip(hull[-1],hull[-1][1:]):
            nudge = np.array((0.,-.038*side,-.022))
            boat.quad(a,b,b+nudge,a+nudge,GUNWALE)
        boat.quad(hull[0][0],(-.98,0,.017),(-.98,0,.35),hull[-1][0],WOOD)
    boat.box(-.90,.78,-.20,.20,.095,.135,INSIDE)
    boat.box(-.16,.05,-.42,.42,.227,.273,(162,110,65))
    boat.box(-.77,-.61,-.40,.40,.227,.265,WOOD)
    return _pack(boat)


def _rod(mesh, start, end, radius, color, *, radius_end=None):
    start, end = np.asarray(start), np.asarray(end)
    axis = end-start
    unit = axis/np.linalg.norm(axis)
    across = np.cross(unit,(0.,0.,1.)) if abs(unit[2]) < .90 else np.cross(unit,(1.,0.,0.))
    across /= np.linalg.norm(across)
    normal = np.cross(unit,across)
    spokes = [cos(i*tau/6)*across+sin(i*tau/6)*normal for i in range(6)]
    mesh.prism([start+radius*spoke for spoke in spokes],
               [end+(radius if radius_end is None else radius_end)*spoke for spoke in spokes], color)


def _stroke(time, drives=DRIVES):
    """Fore-aft sweep, immersed blade fraction and the rower's reach."""
    index = sum(time>=catch for catch,_,_ in drives)-1
    if index<0:
        catch = drives[0][0]
        return -.70,float(_ease((time-catch+.14)/.19)),0.
    catch,drive,_ = drives[index]
    finish = catch+drive
    if time<=finish:
        phase = (time-catch)/drive
        drive_progress = float(_ease(phase))
        immersion = _ease((time-catch+.14)/.19)*(1.-_ease((time-finish+.12)/.22))
        return -.70+1.38*drive_progress,float(immersion),drive_progress
    next_catch = drives[index+1][0] if index+1<len(drives) else finish+.92
    return_progress = float(_ease((time-finish)/(next_catch-finish)))
    immersion = 1.-_ease((time-finish+.12)/.22)
    if index+1<len(drives):
        immersion += _ease((time-next_catch+.14)/.19)
    return .68-1.38*return_progress,float(immersion),1.-return_progress


def _tackle_clock(elapsed, wait):
    if wait==0. or elapsed<=FLOAT_DOWN:
        return elapsed
    if elapsed>=FISH_BITE+wait:
        return elapsed-wait
    return FLOAT_DOWN+(elapsed-FLOAT_DOWN)*(FISH_BITE-FLOAT_DOWN)/(FISH_BITE+wait-FLOAT_DOWN)


def _oar(elapsed, side, drives=DRIVES, wait=0.):
    lag = STARBOARD_LAG if side>0 else 0.
    angle,immersion,pull = _stroke(elapsed-lag,drives)
    extend = float(_ease((elapsed-.04)/.41))
    angle = 1.26*(1.-extend)+angle*extend
    fishing = _fishing_weight(_tackle_clock(elapsed,wait))
    angle = angle*(1.-fishing)+1.34*fishing
    pitch = -.048-.238*immersion+.06*fishing
    pivot = np.array((-.095,side*.498,.322))
    arm = np.array((-sin(angle)*cos(pitch),side*cos(angle)*cos(pitch),sin(pitch)))
    return pivot-.47*arm,pivot+1.43*arm,arm,immersion,pull


def _fishing_weight(elapsed):
    return float(_ease((elapsed-FISH_PICKUP)/.28)*(1.-_ease((elapsed-2.88)/.32)))


def _fishing_grip(elapsed):
    lift = float(_ease((elapsed-FISH_BITE)/.61))
    lower = float(_ease((elapsed-2.71)/.36))
    return np.array((-.37+.19*lift, .21-.17*lift, .62+.43*lift-.33*lower))


def _rower_and_oars(elapsed, drives=DRIVES, wait=0.):
    geometry = _Mesh()
    pull = _stroke(elapsed-STARBOARD_LAG*.5,drives)[2]
    hip = np.array((-.045,0.,.363))
    shoulder = hip+np.array((-.25+.37*pull,.021*sin(pi*pull),.45+.024*sin(pi*pull)))
    tackle_time = _tackle_clock(elapsed,wait)
    fishing = _fishing_weight(tackle_time)
    shoulder = shoulder*(1.-fishing)+np.array((-.16,.075,.83))*fishing
    head = shoulder+(-.025-.040*(1.-pull),0.,.151)
    _rod(geometry, hip, shoulder, .165, COAT, radius_end=.181)
    _rod(geometry, head-(0,0,.053), head+(0,0,.088), .087, SKIN, radius_end=.074)
    brim = head+(0,0,.066)
    _rod(geometry, brim, brim+(0,0,.025), .126, HAT, radius_end=.119)
    _rod(geometry, brim+(0,0,.019), brim+(0,0,.075), .086, HAT, radius_end=.072)
    for side in (-1.,1.):
        handle, blade, forward, immersion, _ = _oar(elapsed,side,drives,wait)
        joint = shoulder+(0.,side*.151,-.045)
        held = _fishing_grip(tackle_time)+(0.,.045*(side-1.),-.08*(1.-side)/2.)
        grip = (1.-fishing)*handle+fishing*held
        elbow = (joint+grip)*.5+(.048+.058*pull,side*(.046+.047*pull),-.055)
        _rod(geometry, joint, elbow, .051, COAT)
        _rod(geometry, elbow, grip, .038, COAT, radius_end=.036)
        _rod(geometry, grip-forward*.028, grip+forward*.014, .045, SKIN)
        knee = np.array((-.41,side*.14,.29))
        _rod(geometry, hip+(0,side*.07,0),knee,.072,(67,69,69))
        _rod(geometry, knee,(-.65,side*.13,.165),.064,(67,69,69))
        _rod(geometry, handle, blade-forward*.22, .023, (204,153,100))
        _rod(geometry,(-.095,.498*side,.263),(-.095,.498*side,.330),.036,(106,97,83))
        tangent = np.cross(forward,(0.,0.,1.))
        vertical = np.cross(tangent,forward)
        feather = pi*.48*(1.-immersion)
        face = tangent*sin(feather)+vertical*cos(feather)
        shoulder_blade = blade-forward*.22
        geometry.quad(shoulder_blade-face*.031,shoulder_blade+face*.031,
                      blade+face*.090,blade-face*.090,(168,113,67))
    return _pack(geometry)


def _world_point(local, origin, heading, roll):
    x,y,z = local
    across = y*cos(roll)-z*sin(roll)
    return origin+np.array((x*cos(heading)-across*sin(heading),x*sin(heading)+across*cos(heading),
                            y*sin(roll)+z*cos(roll)))


def _fish_mesh(phase):
    fish = _Mesh()
    rings = ((.29,.021,.026),(.18,.087,.105),(-.02,.106,.137),(-.22,.067,.087),(-.38,.024,.039))
    turns = np.arange(8)*tau/8
    outline = np.array([[(x,y*cos(a)+.051*sin(phase+2.8*x)*(1.-x/.29)**2/4.,z*sin(a))
                         for a in turns] for x,y,z in rings])
    for left,right in zip(outline,outline[1:]):
        for j in range(len(turns)):
            k = (j+1)%len(turns)
            face = (212,227,178) if 3<=j<8 else (121,169,129)
            fish.quad(left[k],left[j],right[j],right[k],face,.22)
    tail = float(outline[-1,:,1].mean())
    tip = tail+.072*sin(phase-1.15)
    core = (-.51,.5*(tail+tip),0.)
    for point in ((-.59,tip,.105),(-.59,tip,-.097)):
        fish.triangle((-.35,tail,0.),core,point,(135,180,152),.19)
    fish.triangle((-.03,0.,.114),(-.17,0.,.188),(-.25,0.,.077),(155,184,114))
    return _pack(fish)


def _splash(mesh, position, age, heading, gain):
    for offset, kick, height, size in ((-.87,.84,1.16,.043),(-.44,1.20,1.39,.048),
                                        (.02,1.39,1.63,.051),(.55,1.08,1.28,.044),
                                        (.93,.77,1.13,.037)):
        # An impulse from the blade gives droplets a short ballistic arc.
        z = .018+height*gain*age-4.905*age*age
        if z <= .016:
            continue
        angle = heading+pi+offset
        x,y,_ = position+age*kick*np.array((cos(angle),sin(angle),0.))
        radius = size*(1.-.85*age)
        speed_z = height*gain-9.81*age
        streak = radius*(1.+abs(speed_z))
        fill = (151,193,193)
        mesh.triangle((x-radius,y,z),(x+radius,y,z),(x,y,z+streak),fill,.20)
        mesh.triangle((x,y-radius,z),(x,y+radius,z),(x,y,z+streak),fill,.20)


class YearEvents:
    def __init__(self, scene, *, fishing_wait=0.):
        self.scene = scene
        self.fishing_wait = fishing_wait
        self.drives = PATIENT_DRIVES if fishing_wait else DRIVES
        self.fish_surface = FISH_SURFACE+fishing_wait
        self._hull = _hull_mesh()
        self._path = _rowing_path(self.drives)
        self._start = np.asarray(scene.camera.on_plane((1140.,1004.),0.))
        contacts = []
        for catch,drive,power in self.drives:
            for side,lag,effort in ((-1.,0.,1.),(1.,STARBOARD_LAG,.80)):
                for change,is_entry in ((catch+lag,True),(catch+lag+drive,False)):
                    samples = np.arange(change-.12,change+.15,ROW_STEP)
                    tips = [self._blade_tip(float(t),side) for t in samples]
                    crossed = [i for i in range(1,len(tips)) if (tips[i][2]<0.)==is_entry
                               and (tips[i-1][2]<0.)!=is_entry]
                    if not crossed:
                        continue
                    i = crossed[0]
                    portion = tips[i-1][2]/(tips[i-1][2]-tips[i][2])
                    point = (1.-portion)*tips[i-1]+portion*tips[i]
                    moment = samples[i-1]+portion*ROW_STEP
                    strength = power*effort*(.74 if is_entry else .44)
                    contacts.append((ROWING[0]+moment,point,strength))
        self._contacts = tuple(sorted(contacts,key=lambda event:event[0]))
        hull,_,_,_ = self._rowing_pose(self.fish_surface)
        x,y = scene.camera.project((hull[0],hull[1],0.))
        self._fish_water = np.asarray(scene.camera.on_plane((x-93.,y+33.),0.))

    def _rowing_pose(self, elapsed):
        elapsed = float(np.clip(elapsed,0.,ROWING[1]-ROWING[0]))
        step = elapsed/ROW_STEP
        index = min(int(step),len(self._path)-2)
        fraction = step-index
        x,y,yaw,speed,roll = self._path[index]*(1.-fraction)+self._path[index+1]*fraction
        origin = self._start+np.array((x,y,-.034+.007*sin(.54*x+2.26*y)))
        return origin,yaw,speed,roll

    def _blade_tip(self, elapsed, side):
        origin, angle, _, roll = self._rowing_pose(elapsed)
        _,tip,_,_,_ = _oar(elapsed,side,self.drives,self.fishing_wait)
        return _world_point(tip,origin,angle,roll)

    def _fishing_mesh(self, elapsed, origin, heading, roll):
        clock = elapsed
        elapsed = _tackle_clock(clock,self.fishing_wait)
        if elapsed<=FISH_PICKUP or (self.fishing_wait and elapsed>=FISH_ABOARD+.27):
            return None,None
        # The rod bends under line tension. Fish and line share the same
        # endpoint, as in Iwatsubo et al., doi:10.1299/jsmemecj.2011._J231013-1.
        use = _fishing_weight(elapsed)
        docked = _world_point((-.05,.13,.19),origin,heading,roll)
        water = self._fish_water
        haul = float(_ease((elapsed-FISH_SURFACE)/(FISH_ABOARD-FISH_SURFACE)))
        rail = _world_point((-.14,.12,.65),origin,heading,roll)
        mouth = (1.-haul)*water+haul*rail
        mouth += np.array((-.39,.014,1.07))*sin(pi*haul)
        sink = float(_ease((elapsed-FISH_BITE)/(FISH_SURFACE-FISH_BITE)))
        mouth[2] += -.59*(1.-haul)*sink*(1.-sink)
        if elapsed>FISH_ABOARD:
            down = float(_ease((elapsed-FISH_ABOARD)/.27))
            mouth = (1.-down)*rail+down*docked
        tackle,fish = None,None
        if elapsed<ROD_STOWED:
            gear = _Mesh()
            holder = _world_point((-.36,.13,.19),origin,heading,roll)
            hand = holder*(1.-use)+use*_world_point(_fishing_grip(elapsed),origin,heading,roll)
            aim = water[:2]-hand[:2]
            aim /= max(np.linalg.norm(aim),1e-6)
            overhead = .25+.55*float(_ease((elapsed-FISH_BITE)/.56))
            pole_dir = np.array((*(aim*cos(overhead)),sin(overhead)))
            shelf = np.array((cos(heading),sin(heading),-.06))
            pole = (1.-use)*shelf+use*pole_dir
            pull = float(_ease((elapsed-FISH_BITE)/.17))*(1.-haul*.81)
            bend = .23*pull*(1.-float(_ease((elapsed-FISH_ABOARD)/.21)))
            u = np.linspace(0.,1.,7)
            chain = hand+u[:,None]*pole*1.46
            chain[:,2] -= bend*u*u
            for j,(start,end) in enumerate(zip(chain,chain[1:])):
                _rod(gear,start,end,.032-.0038*j,(167+10*j,137+11*j,79+10*j),radius_end=.028-.0033*j)
            release = np.clip((elapsed-FISH_PICKUP)/(FLOAT_DOWN-FISH_PICKUP),0.,1.)
            float_point = chain[-1]*(1.-release)+water*release
            float_point[2] = chain[-1,2]*(1.-release**2)+.042-.19*sin(pi*sink)
            if self.fishing_wait and FLOAT_DOWN<=elapsed<FISH_BITE:
                drift = (clock-FLOAT_DOWN)/(FISH_BITE+self.fishing_wait-FLOAT_DOWN)
                float_point += sin(pi*drift)*np.array((.055*sin(5.*clock),.035,.022*sin(11.*clock)))
            line_to = float_point if elapsed<FISH_SURFACE else mouth
            stowing = float(_ease((elapsed-3.00)/.20))
            line_to = (1.-stowing)*line_to+stowing*chain[-1]
            if np.linalg.norm(line_to-chain[-1])>.005:
                _rod(gear,chain[-1],line_to,.009,(197,217,180),radius_end=.007)
            if elapsed<FISH_SURFACE and float_point[2]>=-.01:
                _rod(gear,float_point-(0,0,.036),float_point+(0,0,.052),.050,(240,122,67),radius_end=.037)
            tackle = _pack(gear)
        if elapsed>=FISH_SURFACE:
            age = elapsed-FISH_SURFACE
            splash = .35*sin(29.*age)*exp(-1.6*age)
            down = float(_ease((elapsed-FISH_ABOARD)/.27))
            pitch = 1.18*(1.-down)+splash-.44*sin(pi*haul)
            turn = heading+pi+splash
            axis = np.array((cos(turn)*cos(pitch),sin(turn)*cos(pitch),sin(pitch)))
            body = mouth-axis*.29
            fish = _place(_fish_mesh(27.*age*exp(-.61*age)),body,turn,pitch,splash*.7)
        return tackle,fish

    def meshes(self, time):
        if FLIGHT[0] <= time < FLIGHT[1]:
            return ((_flight_mesh(time-FLIGHT[0]),BIRDS,SKY),)
        if ROWING[0] <= time < ROWING[1]:
            elapsed = time-ROWING[0]
            origin,yaw,_,roll = self._rowing_pose(elapsed)
            rower = _rower_and_oars(elapsed,self.drives,self.fishing_wait)
            mesh = tuple(np.concatenate((hull,part)) for hull,part in zip(self._hull,rower))
            placed = _place(mesh,origin,yaw,bank=roll)
            splash = _Mesh()
            for contact,position,gain in self._contacts:
                age = time-contact
                if .012 < age < .36 and self.scene.is_water(position[:2]):
                    heading = self._rowing_pose(contact-ROWING[0])[1]
                    _splash(splash,position,age,heading,gain)
            fish_age = elapsed-self.fish_surface
            if 0.<fish_age<.32 and self.scene.is_water(self._fish_water[:2]):
                _splash(splash,self._fish_water,fish_age,yaw-.4,1.11)
            if splash.triangles:
                placed = tuple(np.concatenate(parts) for parts in zip(placed,_pack(splash)))
            gear,fish = self._fishing_mesh(elapsed,origin,yaw,roll)
            if gear is not None:
                placed = tuple(np.concatenate(parts) for parts in zip(placed,gear))
            body = ((placed,BOAT,HOUSE),)
            return body if fish is None else (*body,(fish,FISH,LAND))
        return ()

    def ripples_at(self, time):
        rings = []
        fish_age = time-(ROWING[0]+self.fish_surface)
        if 0.<=fish_age<1.33 and self.scene.is_water(self._fish_water[:2]):
            rings.append(Ripple(tuple(self._fish_water),.065+.69*fish_age,.038*exp(-2.18*fish_age),-1))
        for contact,position,gain in self._contacts:
            age = time-contact
            if 0. <= age < 1.30 and self.scene.is_water(position[:2]):
                rings.append(Ripple(tuple(position),.049+.61*age,.023*gain*exp(-2.10*age),-1))
        # Weak diverging wake originates at each earlier stern position.
        elapsed = time-ROWING[0]
        if 0. < elapsed < ROWING[1]-ROWING[0]+.8:
            last_mark = int(elapsed/.20)
            for mark in range(max(0,last_mark-5),last_mark+1):
                moment = mark*.20
                age = elapsed-moment
                if moment >= ROWING[1]-ROWING[0] or age < .035:
                    continue
                origin,yaw,speed,_ = self._rowing_pose(moment)
                x,y = origin[:2]-.89*np.array((cos(yaw),sin(yaw)))
                if self.scene.is_water((x,y)):
                    rings.append(Ripple((x,y,0.),.045+.36*age,.0058*speed*exp(-2.6*age),-1))
        return tuple(rings)
