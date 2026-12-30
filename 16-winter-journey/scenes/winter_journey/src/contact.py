"""Snow pass for shot 3. SI units, t in real train seconds. See SNOW.md."""
import check as c
import os
big=os.getenv("SURGE")=="1"
import motion as m
import numpy as np
import ctypes as ct
from snow import Snow, Flight, _integrate
from pathlib import Path

root=Path(__file__).resolve().parent
lib=ct.CDLL(str(root/('travel.dylib' if os.getenv('CONTINUOUS')=='1' else 'express.dylib' if os.getenv('EXPRESS')=='1' else 'blanket.dylib' if os.getenv('BLANKET')=='1' else 'landing.dylib' if os.getenv('LANDING')=='1' else 'packed.dylib' if os.getenv('PACKED')=='1' else 'surge.dylib' if big else 'contact.dylib')))
for name in ('bindtex','render','points','project'):
    getattr(lib,name).argtypes=getattr(m.lib,name).argtypes
    getattr(lib,name).restype=None
lib.bindtex(m.images.ctypes.data)
lib.profile.argtypes=[m.ptr,ct.c_int]
lib.profile.restype=None
lib.project.argtypes=[m.ptr,ct.c_int]
lib.project.restype=None
m.lib=c.lib=lib

def depth(s,x):
    a=np.ascontiguousarray(np.column_stack((s,x)),np.float32)
    lib.profile(a,len(a))
    return a[:,0].astype(float)

class Wedge(Snow):
    """One mass budget. Cut a strip, slide on one face, then fly or settle."""
    def __init__(self,dx=.105,step=1/120):
        self.dt=step
        gen=np.random.default_rng(5303)
        width=1.7
        speed=20.
        n=12
        ds=np.arange(86.,125.,dx)
        j,k,l=np.indices((len(ds),2*n,2)).reshape(3,-1)
        s=ds[j]+dx*gen.random(len(j))
        x=(k-n+gen.uniform(.02,.98,len(j)))*width/n
        h=depth(s,x)
        keep=h>.0001
        s,x,h,l=s[keep],x[keep],h[keep],l[keep]
        side=self.side=np.sign(x)
        u=abs(x)
        f=np.clip(h/.83,0,1)
        self.mass=100*h*dx*(width/n)*np.where(l==0,.78,.22)
        r=lambda:gen.random(len(s))
        self.kind=np.where(l==0,0,np.where(r()<.66,2,1))
        self.grain=r()
        # Actual leading point of the steel at x. The nose enters before the ends.
        self.s=s
        self.u=u
        self.press=(.065+.54*h)/speed
        self.hit=(s+30.58-.982+.57735*u)/speed-self.press
        # Inelastic projection onto the wing, with losses to compaction.
        yaw=np.pi/3
        self.slide=speed*np.cos(yaw)*np.sin(yaw)*(.65+.24*r())
        self.z0=.028+h*np.where(l==0,.10+.79*r(),.68+.44*r())
        # Upward redirection by the compressed strip, reduced for the bed load.
        self.lift=(.69+4.62*f**1.38)*(.56+.62*r())*np.where(l==0,.72,1.05)
        self.lift*=.83+.27*np.clip(x/1.7,-1,1)
        self.lift+=1.6*f*np.maximum(side,0)*np.where(l==0,.61,1.22)
        self.lift+=1.55*f*np.exp(-u**2/.26)
        # An entrained fraction starts collapsing into suspended powder near the edge.
        # Kinetic energy bound in the ground frame for this inelastic impulse.
        self.lift=np.minimum(self.lift,.95*np.sqrt(400-self.slide**2-(20-.57735*self.slide)**2))
        self.a=9.81*.72
        self.duration=(width-u)/self.slide
        self.duration*=np.where(self.kind==2,.35+.63*r(),1.)
        self.duration=np.minimum(self.duration,.245)+self.press
        self.born=self.hit+self.duration
        self.origin=self.born*speed-30.58
        self.thick=(.022+.23*h)*(.05+r())
        self.start=self.face(np.arange(len(u)),self.duration)
        self.velocity=np.column_stack((speed-.57735*self.slide,
                                        side*self.slide,self.lift-self.a*(self.duration-self.press)))
        # Impact breaks off a fraction of the wet grains. Keep the rest ballistic.
        self.breakup=np.where(self.kind==2,.045+.22*r(),np.inf)
        drag=3*1.25*.65/(4*180*(.028+.10*r()))
        flakes=9.81/(.68+.50*r())**2
        self.landed=np.zeros_like(s)
        self.rest=np.zeros_like(self.start)
        self.groups=[]
        ang=(130-self.origin-26)/210
        wind=np.column_stack((1.6*np.sin(ang)-.5*np.cos(ang),
                              1.6*np.cos(ang)+.5*np.sin(ang),np.zeros_like(s)))
        for mask in (self.kind!=2,self.kind==2):
            ix=np.flatnonzero(mask)
            path,life=_integrate(self.start[ix],self.velocity[ix],drag[ix],self.breakup[ix],flakes[ix],wind[ix],0.,step)
            self.landed[ix]=self.born[ix]+life
            self.rest[ix]=path[-1]
            self.groups.append((ix,path))
        assert np.max(np.linalg.norm(self.velocity,axis=1))<=speed
    def face(self,i,a):
        # Pressure at the leading lip mobilises a short wedge ahead of the blade.
        # Until the steel reaches the parcel it piles up in the rail frame.
        gap=np.maximum(0,self.press[i]-a)
        a=np.maximum(0,a-self.press[i])
        x=self.u[i]+self.slide[i]*a
        z=np.maximum(.035,self.z0[i]+a*(self.lift[i]-.5*self.a*a))
        y=.982-.57735*x-.122*(z-.065)+self.thick[i]+20*gap
        return np.column_stack((y,x*self.side[i],z))
    def contact(self,t):
        ix=np.flatnonzero((self.hit<=t)&(t<self.born))
        age=t-self.hit[ix]
        p=self.face(ix,age)
        return Flight(np.full(len(ix),20*t-30.58),*p.T,self.mass[ix],age,np.zeros(len(ix),bool),ix)
    def packet(self,t):
        out=[]
        for f,on in [(self.contact(t),True),(self.flight(t),False)]:
            ix=f.index
            r=np.cbrt(f.mass/100)
            fine=self.kind[ix]!=0
            size=np.where(f.dust,.21+.62*f.age,r*np.where(fine,.41,.93)*np.clip(1.14-f.age,.42,1.))
            opacity=np.where(f.dust,.090/(1+f.age*2.8),np.where(fine,.79,1.06)*np.clip(1.24-f.age,.32,1.))
            cat=np.where(f.dust,5,np.where(fine,4,3))
            out.append(np.column_stack((f.origin,f.forward,f.right,f.up,size,opacity,cat)))
        i=self.landed<=t
        mass=self.mass[i]
        out.append(np.column_stack((self.origin[i],self.rest[i],mass,-np.ones_like(mass),mass*0)))
        return np.ascontiguousarray(np.vstack(out),np.float32)

sim=Wedge()
if big:
    from surge import Drift
    sim=Drift(sim)
m.sim=c.sim=sim
m.slices=sim.packet
