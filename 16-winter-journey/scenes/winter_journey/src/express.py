"""Final #53 assembly. The same clock and track as journey and weight."""
import os
os.environ['EXPRESS']='1'
from weight import *
import weight as ref
from register import wall

class Fracture(Dense):
    def bind(self,s,x,h,k,over,roll,drag,flakes):
        super().bind(s,x,h,k,over,roll,drag,flakes)
        # A small loaded corner of the free lip. Keep a bonded core
        # and strip away an irregular tail of smaller fragments.
        self.shard=np.full(len(s),-1)
        dist=(s-106.65)**2+(x+.72)**2+(.63*(self.start[:,2]-1.49))**2
        nearby=np.flatnonzero((k==1)&(self.block==42))
        order=nearby[np.argsort(dist[nearby])]
        rng=np.random.default_rng(316)
        groups=[order[:5]]+[order[i:i+1] for i in range(5,9)]
        for j,ids in enumerate(groups):
            self.shard[ids]=j
            mass=self.mass[ids].sum()
            # Momentum and energy are limited in the frame of the wedge.
            v=np.array([26.35,-6.24,5.67])
            if j:v+=rng.uniform([-1.85,-.89,-.65],[1.05,1.15,.68])
            assert np.linalg.norm(v-[20,0,0])<20
            self.velocity[ids]=v
            self.kind[ids]=0
            self.breakup[ids]=np.inf
            drag[ids]=.011*np.cbrt(1.25/mass)
        self.shards=groups

    def chips(self,t):
        f=self.flight(t)
        ids=self.shard[f.index]
        rows=[]
        for j in np.unique(ids[ids>=0]):
            q=ids==j
            mass=f.mass[q].sum()
            avg=lambda a:np.average(a[q],weights=f.mass[q])
            # Angular core, density of compacted snow. The smaller
            # fragments each have a solid interior and a porous rim.
            r=np.cbrt(3*mass/(4*np.pi*265))
            pos=np.array([avg(a) for a in f[:4]])
            age=avg(f.age)
            if j<2:
                rows.append([*pos,r,age,40008+j])
            else:
                # Strained edges break into gravel. Conserve the packet
                # mass and zero the mass-weighted relative impulse.
                rng=np.random.default_rng(813+int(j))
                weights=rng.uniform(.2,1.,9+j)**2
                weights/=weights.sum()
                kick=rng.normal(size=(len(weights),3))*[.46,.32,.37]
                kick-=np.average(kick,axis=0,weights=weights)
                spread=(1-np.exp(-1.8*age))/1.8
                for n,(w,v) in enumerate(zip(weights,kick)):
                    rows.append([pos[0],*(pos[1:]+v*spread),r*np.cbrt(w),age,40108+20*j+n])
        return np.array(rows,'f').reshape(-1,7)
    def packet(self,t):
        return np.vstack((super().packet(t),self.chips(t)))

class Final(Heavy):
    def __init__(self):
        Drift.__init__(self,ref.sim.layers[0],Fracture())
        self.upper=self.layers[1]

sim=base.sim=engine.sim=c.sim=m.sim=Final()
m.slices=sim.packet
def convert(raw,t):
    if t<=15.75:return m.grid.ascii_frame(raw)
    # Ease into locked exposure before nearby windows fill the meter.
    z=np.clip((t-15.75)/.66,0,1)
    if z==1:return m.grid.ascii_frame(raw,3.85)
    y=m.grid.samples(raw).mean(0)@m.grid.G
    auto=np.clip(.90/np.percentile(y,95),2.15,6.3)
    return m.grid.ascii_frame(raw,auto+(3.85-auto)*z*z*(3-2*z))

def shot(i):
    t=i/24
    # Short exposure through the camera pass, sampled around a centre pose.
    if 360<=i<=391:
        a=m.scene(t-1/288)
        b=m.scene(t+1/288)
        raw=.26*(a+b)+.48*m.scene(t)
    else:raw=m.scene(t)
    im=c.frame(t,raw,lambda a:convert(a,t))
    if 314<=i<398 or i>=420:
        name,key=(('weight.py','def bind(') if i<337 else
                  ('express.py','def bind(') if i<359 else
                  ('express.py','def chips(') if i<381 else
                  ('weight.py','def runout(') if i<398 else
                  ('express.h','C coachSide('))
        im.paste(c.panel(name,key),(0,1296))
    return raw,im
base.full_shot=full_shot=shot
