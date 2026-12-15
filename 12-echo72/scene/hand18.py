"""18. One continuous first-person shot, after 17L."""
import numpy as np
from hand17 import Pursuit,w
from skin18 import Skin
from study import blur
from hearing import flash


class Listener(Pursuit):
    def draw(self,t,C,light,anchor):
        if t>=12.0:return light
        result=self.webbing_return(t,C,light)
        mesh=Skin(C[3],C[4])
        for rods in self.joints(t):
            if max(r[1][2] for r in rods)>.115:mesh.arm(rods,t)
        mask,scatter=mesh.raster()
        presence=sum(flash(t-s,.026,.054,.126) for s in w.hunter if 0<t-s<.42)
        voice=sum(flash(t-s,.025,.062,.19) for s in w.CALL if 0<t-s<.61)
        power=min(.94,.69*presence+.57*voice) if t<8.91 else 1.
        field=scatter*(.48+1.06*self.dust)
        field=.74*field+.26*blur(field,1.16)
        field+=.50*np.maximum(0.,mask-blur(mask,1.35))
        return np.maximum(0.,result*(1-.94*mask)+power*field)

from floor18 import collapse, Concrete, optics
from hand17 import h
from hearing import listen,overload,shark_fill
from study import X


class Fall(Listener):
    def __init__(self):
        super().__init__()
        self.floor=Concrete()

    def lens(self,t):
        C=h.cam(t)
        st,aim,up=optics(t)
        return C[3]+aim*(96-C[3]),C[4]+aim*(54-C[4])

    def cam(self,t):
        c=super().cam(t)
        if 11.90<t<14.65:
            s,aim,b=optics(t)
            f,cy=self.lens(t)
            c[7]=s['height']
            c[3]=f
            c[4]=cy-.665*f*np.tan(s['pitch'])+self.shift
            # The body brakes at a fixed spot. Yaw is transferred back to
            # the pursuit once the supporting hands leave the ground.
            freeze=h.cam(12.38)
            release=1.-h.g.step(t-13.246,13)
            if t>=12.38:c[:3]+=release*(freeze[:3]-c[:3])
        return c

    def field(self,n):
        t=n/30
        self.shift=0
        if 12.12<=t<13.21:
            # The floor fills the downward field of view under the fading ring.
            light=overload(t,np.zeros_like(X),self.cam(t))
        else:
            light,letters,_=listen(t,performance=self)
        if 12.0<=t<13.73:
            light=collapse(n,light,self,self.floor)
            letters=shark_fill(light)
        return light,letters
