"""Impulse response over the concrete floor, in the fixed frame of the braced hands."""
import numpy as np
import cv2
import support18 as body
from study import X,Y,blur
from hearing import flash
from skin18 import Skin,UP,unit,project
from grip import LENGTHS,OFFSETS

SIZE=249
CELL=.010
ORIGIN=np.array([124.,75.])
Z,A=np.mgrid[:SIZE,:SIZE].astype('f')
A=(A-ORIGIN[0])*CELL
Z=(Z-ORIGIN[1])*CELL
SITES=[body.state(t)[side][2][[0,2]] for side,t in zip(body.SIDES,body.CONTACTS)]


from brace25 import reach
from palm25 import Skin


class Concrete:
    def __init__(self):
        # Same leapfrog update as the dial experiment, now on a metric surface.
        # Speed is slowed to read the two impacts in the space of a few frames.
        rng=np.random.default_rng(7218)
        grit=rng.random(A.shape).astype('f')
        rough=cv2.GaussianBlur(grit,(0,0),1.7)
        seam=np.abs(Z-.262-.078*A+.05*(rough-.5))
        crack=np.abs(Z-.60+.25*A+.033*np.sin(A*19)+.17*(rough-.5))
        self.rock=np.float32(.045+.13*grit+.7*np.maximum(rough-.49,0)+.41*(grit>.935))
        self.rock+=np.float32(.48*np.exp(-(seam/.009)**2)+.32*np.exp(-(crack/.008)**2))
        # Short break intersecting the joint. One irregular surface feature
        # stays fixed to the slab as the viewpoint drops and then lifts.
        line=np.abs(A+.084+.19*Z-.012*np.sin(23*Z)-.038*(rough-.5))
        self.rock+=np.float32(.39*np.exp(-(line/.010)**2)*(Z<.25))
        self.rock+=np.float32((grit>.985)*.35)
        boundary=np.minimum.reduce([A+1.24,1.24-A,Z+.75,1.73-Z])
        c2=np.float32(.29+.08*(rough-.5)-.16*np.exp(-(seam/.012)**2))
        damping=np.float32(.984-.19*np.clip(1-boundary/.19,0,1))
        vel=np.zeros_like(grit)
        displacement=np.zeros_like(grit)
        pulse=np.zeros_like(grit)
        trace=np.zeros_like(grit)
        self.frames={}
        for n in range(364,414):
            for sub in range(10):
                tick=10*n-9+sub
                for i,t in enumerate(body.CONTACTS):
                    if tick!=round(t*300):continue
                    x,z=SITES[i]
                    r2=((A-x)**2+(Z-z-.026)**2)/.022**2
                    vel+=1.72*(1-.49*r2)*np.exp(-.5*r2)
                vel+=c2*cv2.Laplacian(displacement,cv2.CV_32F)
                vel*=damping
                displacement+=vel
                mag=np.abs(displacement)
                pulse=np.maximum(.935*pulse,mag)
                trace=np.maximum(.993*trace,np.clip((mag-.038)*4,0,1))
            self.frames[n]=np.float32(np.tanh(pulse*3.5)*(.19+.85*self.rock)
                                     +trace*(.06+.90*self.rock)+.33*np.abs(cv2.Laplacian(displacement,cv2.CV_32F)))

    def floor(self,n,f,cy,state):
        angle=state['pitch']
        c,s=np.cos(angle),np.sin(angle)
        down=(Y-cy)/(.665*f)
        d=state['height']/np.maximum(.05,s+c*down)
        x=d*(X-68)/f
        z=d*(c-s*down)
        tex=self.frames[n]
        def sample(a):
            return cv2.remap(a,np.float32(x/CELL+ORIGIN[0]),np.float32(z/CELL+ORIGIN[1]),cv2.INTER_LINEAR)
        # The last stumbling footfall and fragments of the ringing glass
        # reveal the approaching plane before the wrists touch it. Seams
        # foreshorten as the gaze lifts and do not follow the hands.
        t=n/30
        stumble=flash(t-12.13,.078,.182,.137)
        contact=flash(t-min(body.CONTACTS),.079,.272,.165)
        joint=np.exp(-((np.abs(x+.022*z)-.218)/(.007+.003*d))**2)
        scar=np.exp(-((z+.12*x-.74)/(.009+.002*d))**2)
        material=sample(self.rock)
        grazing=np.clip((s+c*down)*3,0,1)*np.exp(-d/2.25)
        relief=material+.43*joint+.43*scar
        light=sample(tex)+grazing*(1.78*stumble+.33*contact)*relief+.53*joint*contact*grazing
        # Grains on the concrete return the short impulse. Their
        # horizontal anchor stays in metres during the changing perspective.
        glints=sample(np.maximum(self.rock-.55,0.))
        light+=.34*glints*grazing*contact
        for i,site in enumerate(SITES):
            d2=(x-site[0])**2+(z-site[1]-.041)**2
            light+=np.exp(-d2/.021)*flash(n/30-body.CONTACTS[i],.022,.045,.12)*(.35+sample(self.rock))
            light*=1-.44*np.exp(-d2/.009)
        light*=np.clip((s+c*down)*4,0,1)
        return .44*light


def optics(t):
    s=body.state(t)
    a=1-body.decay(t-12.07,22)
    b=1-body.decay(t-13.045,13)
    return s,a*(1-b),b


def collapse(n,base,model,concrete):
    t=n/30
    st,aim,up=optics(t)
    pitch=st['pitch']
    f,cy=model.lens(t)
    scene=base
    if n in concrete.frames:
        scene=scene+concrete.floor(n,f,cy,st)*(.51+.95*model.dust)
    for i in range(2):
        rods=reach(st,i,t)
        mesh=Skin(f,cy,pitch)
        mesh.arm(rods,t)
        mask,light=mesh.raster()
        tap=flash(t-body.CONTACTS[i],.029,.138,.28)
        load=st['forces'][i]/400
        # A close return from the hand, then a lower continuous response
        # as the forearm loads. The other hand hears the same floor.
        near=flash(t-min(body.CONTACTS),.06,.23,.26)
        early=flash(t-12.18,.085,.196,.19)
        power=min(1.26,.33*early+.72*tap+.57*near+.25*load+.27*flash(t-body.CONTACTS[i],.08,.45,.18))
        response=light*(.56+.92*model.dust)
        shadow=blur(mask,2.3)
        rim=np.maximum(0.,mask-blur(mask,1.45))
        emerge=1-body.decay(t-12.065,25)
        scene=scene*(1-mask*emerge)*(1-.94*emerge*np.clip(2.3*shadow,0,1))+power*(.82*response+.18*blur(response,1.18)+.46*rim)
    return scene
