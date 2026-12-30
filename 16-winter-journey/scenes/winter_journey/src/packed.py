"""Two cohesion lengths on the same ridge, track and timebase as surge.py."""
from surge import Crest, Drift
import numpy as np

class Packed(Crest):
    def __init__(self,slab):
        self.slab=slab
        super().__init__()

    def bind(self,s,x,h,k,over,roll,drag,flakes):
        # A jagged shear plane slopes across the buried shoulder.
        span=.94 if self.slab else .36
        u=s+.54*x+.12*np.sin(5*x+.65*s)
        v=x+.12*np.sin(3.3*s+2*x)
        # Jittered fracture nuclei on the shear plane, no regular tile grid.
        gen=np.random.default_rng(53001)
        sites=gen.uniform([u.min()-span,-2.1],[u.max()+span,2.1],
                          (int(np.ptp(u)*4.2/span**2),2))
        dist=(u[:,None]-sites[:,0])**2+(.81*(v[:,None]-sites[:,1]))**2
        order=np.argpartition(dist,1,axis=1)[:,:2]
        edge_gap=np.diff(np.sqrt(np.take_along_axis(dist,order,axis=1)),axis=1).ravel()
        keys=np.stack((order[:,0],k+2*roll,np.sign(x)),axis=1)
        _,g=np.unique(keys,axis=0,return_inverse=True)
        g=g.ravel()
        w=self.mass
        total=np.bincount(g,w)
        mean=lambda a:np.bincount(g,w*a)/total
        rng=np.random.default_rng(407)
        noise=rng.uniform(-1,1,len(total))
        # A compacted ridge dissipates part of the rebound. Lower ridges
        # roll out sideways below the headlamp, the cap is thrown higher.
        vel=self.velocity
        low=(k==0)&~roll
        vel[low,2]*=.42
        vel[low,1]+=np.sign(x[low])*1.1
        vel[k==1,2]*=.89
        vel[roll,2]*=.62
        vel[roll,1]+=np.sign(x[roll])*2.5
        # The loaded inner lip is riding over the wedge. The visible top
        # rolls over a compressed core, keeping the centre of the fan full.
        face=(np.abs(x)<.68)&(k==0)&~roll
        vel[face,1]=.15*vel[face,1]-.6
        vel[face,2]*=1.67
        vel[face,0]*=1.11
        vel[:,2]*=1+(.25 if self.slab else .17)*noise[g]
        # Slower, far less elastic fragments on the loaded near shoulder.
        soft=(x<-.61)&low
        vel[soft,2]*=.63
        vel[soft,1]*=.81
        vel[soft,0]*=.91
        vel[face,1]-=.95
        # Inelastic exchange of momentum inside the original snow block.
        mix=.83 if self.slab else .57
        for a in vel.T:
            a+=mix*(mean(a)[g]-a)
        self.velocity=vel
        # Only the stripped edge can become suspended fines.
        edge=edge_gap<.14*span
        fines=edge&(self.grain<(.29 if self.slab else .62))
        self.kind[:]=np.where(fines,2,0)
        self.breakup[:]=np.where(fines,(.48 if self.slab else .26)+
                                  .18*over+.12*self.grain,np.inf)
        drag[:]=.024+.009*(1+noise[g])
        drag[roll]=.047
        self.block=g
        self.noise=noise
        self.total=total
        self.span=span
        assert np.linalg.norm(vel-[20,0,0],axis=1).max()<20

    def packet(self,t):
        out=[]
        for f in (self.contact(t),self.flight(t)):
            if hasattr(self,'shard'):
                mask=self.shard[f.index]<0
                f=type(f)(*(q[mask] for q in f))
            ix=f.index
            age=f.age
            r=np.cbrt(f.mass/100)
            dt=np.maximum(0,age-self.breakup[ix])
            # Coarse grains share a compact opaque envelope. Only broken
            # fines spread into a semi-transparent wind-driven volume.
            radius=np.minimum(.72,r*1.82+age*.175+.88*dt)
            load=f.mass/(radius**2+.001)
            tau=load*.49/(1+12*dt+9*age**3)
            shell=np.minimum(.62,r*2.3+age*.56)
            fill=f.mass*(.65 if self.slab else .48)/(.001+shell**2)/(1+24*age**3+50*dt**2)
            out.append(np.column_stack((f.origin,f.forward,f.right,f.up,shell,fill,6+0*r)))
            out.append(np.column_stack((f.origin,f.forward,f.right,f.up,radius,tau,6+0*r)))
            mask=~f.dust
            w=f.mass[mask]
            g=self.block[ix[mask]]
            ng=len(self.total)
            M=np.bincount(g,w,minlength=ng)
            j=np.flatnonzero((M>.28)&(self.noise>-.55))
            avg=lambda a:np.bincount(g,w*a[mask],minlength=ng)[j]/M[j]
            # Ragged faceted centres, plus a loose granular outer skin.
            scale=np.cbrt(M[j]/100)*(.36+.11*self.noise[j])
            # Follow the same compact interior through landing. Do not
            # re-centre on the few remaining airborne grains as one side falls.
            a=avg(age)
            done=self.landed<=t
            ids=self.block[done]
            binned=lambda values:np.bincount(ids,values,minlength=ng)[j]
            settled=self.mass[done]
            divisor=M[j]+binned(settled)
            xyz=[(avg(v)*M[j]+binned(settled*d))/divisor
                 for v,d in zip((f.origin,f.forward,f.right,f.up),
                                (self.origin[done],*self.rest[done].T))]
            if hasattr(self,'erode'):
                scale=self.erode(j,a,scale,M[j],xyz)
            out.append(np.column_stack((*xyz,scale,a,8+j+100000*self.slab)))
            delta=self.kick[ix]*np.minimum(.26,age*.39)[:,None]
            out.append(np.column_stack((f.origin,f.forward+delta[:,0],f.right+delta[:,1],
                         f.up+delta[:,2],.009+.024*self.grain[ix]**2,
                         .42+.49*self.grain[ix],7+0*r))[mask])
        done=self.landed<=t
        mass=self.mass[done]
        out.append(np.column_stack((self.origin[done],self.rest[done],mass,-np.ones_like(mass),mass*0)))
        return np.ascontiguousarray(np.vstack(out),np.float32)
