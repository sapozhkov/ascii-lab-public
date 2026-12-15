"""14C. Retargeted stride and partial acoustic returns in the 14B camera."""
import cv2
import numpy as np
from body14 import Performance, w, unit
from study import blur, X, Y
from retarget15 import Runner, weight

rng=np.random.default_rng(1572)
field=rng.standard_normal((192,192)).astype('f')
speckle=rng.random((160,135))


def noise(x,y):
    return cv2.remap(field,x.astype('f'),y.astype('f'),cv2.INTER_CUBIC,borderMode=cv2.BORDER_WRAP)


def axes(p):
    up=unit(p['shoulder']-p['hip'])
    back=unit(np.cross(p['r_shoulder']-p['l_shoulder'],up))
    return np.column_stack([back,up,np.cross(up,back)])


class Echo(Performance):
    def __init__(self):
        super().__init__(True)
        self.base=Performance(True)
        self.runner=Runner(self.base)

    def pose(self,a,t):
        return self.runner.pose(a,t)

    def rig(self,a,t,C):
        old=super().rig(a,t,C)
        if not weight(a,t):return old
        top,axis,n,r,size,root,loop,seam,tug=old
        source=self.base.pose(a,t)
        p=self.pose(a,t)
        turn=axes(p)@axes(source).T
        def move(x):
            return p['shoulder']+turn@(x-source['shoulder'])
        return move(top),turn@axis,turn@n,turn@r,size,move(root),move(loop),move(seam),tug

    def anchor(self,t,C):
        return w.project(self.rig(w.actors[0],t,C)[6],C)

    def response(self,a,t,C,shape,p,level,grains,amp,feet,step,strength):
        hard,bits,amp,feet=super().response(a,t,C,shape,p,level,grains,amp,feet,step,strength)
        return .74*level+.26*hard,bits,amp,feet

    @property
    def dust(self):
        row=int(20-self.shift)
        return speckle[row:row+108]

    def scatter(self,a,t,p,scale,level,silhouette,grains,step,strength,amp,loop):
        # One continuous field over the body AND the pack. Sample in local
        # metres so the holes expand with approach and span both film gates.
        x,y,z=p['hip']
        u=(X-x)/scale
        v=(Y-y)*1.5/scale
        d=self.dust
        offset=35 if a.name=='light' else 0
        # Different reflecting patches for each outgoing call. The envelope
        # is nearly zero at the change of call unless a foot is on the floor.
        phase=2.4*t+offset
        patch=.85*noise(6*u+phase,7*v-1.2*t)+.55*noise(15*u-offset,15*v+phase)
        foot=np.clip(.29+v,0,1)
        # A footfall is local. A click returns from the whole height.
        presence=np.clip(.22+.78*strength+.64*step*foot+.70*max(0.,amp-strength-.36*step),0.,1.)
        gain=np.clip(.46+patch*.54+.44*presence+.88*(d-.5),.018,1.48)
        sigma=np.clip(scale*.031,1.0,3.45)
        mist=blur(level,sigma)
        scatter=(.36*level+.75*mist)*gain*(.48+1.11*d)*(.55+.54*presence)
        scatter+=.16*blur(level,2.35*sigma)
        scatter*=.80-.18*np.clip((scale-55)/42,0,1)
        if 8.72<t<12.2 and a.name=='heavy':
            scatter+=.52*blur(loop,.85)
        if a.name=='light' and 10.42<t<11.8:
            scatter+=.35*blur(self.sleeve,.96)
        return scatter,blur(silhouette,sigma),grains|(scatter>.34)&(d>.79)

    def draw(self,t,C,light,anchor):
        diff=super().draw(t,C,light,anchor)-light
        return np.maximum(0,light+(.52*diff+.48*blur(diff,1.30))*(.76+.52*self.dust))
