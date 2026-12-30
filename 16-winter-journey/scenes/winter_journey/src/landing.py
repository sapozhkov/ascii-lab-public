"""Cohesive B, contact with a snow shoulder and a small secondary spray."""
import numpy as np
from packed import Packed,Drift
from contact import lib,m,ct,Flight,Wedge
lib.surface.argtypes=[m.ptr,ct.c_int]
lib.surface.restype=None

def project(s,y,x):
    # Exact projection from the ejection tangent back onto the final R=210 bend.
    return s+210*np.arctan2(y,210+x), np.hypot(210+x,y)-210

def bed(s,x):
    a=np.ascontiguousarray(np.column_stack((s,x)),np.float32)
    lib.surface(a,len(a))
    return np.where((np.abs(x)>1.71)&(s>106),np.maximum(0,a[:,0]),0)

def intercept(p):
    # Search on the descending branch. Keep the original launch and forces.
    p.vhit=np.zeros_like(p.rest)
    for ids,path in p.groups:
        life=p.landed[ids]-p.born[ids]
        step=np.maximum(0,(life/p.dt).astype(int)-1)
        k=np.arange(len(ids))
        pos=path[step,k]
        v=(pos-path[np.maximum(0,step-1),k])/p.dt
        p.vhit[ids]=v
        s,x=project(p.origin[ids],*pos[:,:2].T)
        good=(np.abs(x)>1.65)&(s>105.5)&(s<172)&(np.abs(x)<7.2)
        # Work backwards to the last point above the surface.
        k=k[good]
        for _ in range(135):
            if not len(k):break
            idx=ids[k]
            j=step[k]
            a=path[j,k];b=path[j+1,k]
            s,x=project(p.origin[idx],*a[:,:2].T)
            A=a[:,2]-bed(s,x)
            s,x=project(p.origin[idx],*b[:,:2].T)
            B=b[:,2]-bed(s,x)
            hit=(A>0)&(B<=0)&(b[:,2]<a[:,2])
            if np.any(hit):
                z=idx[hit]
                f=A[hit]/(A[hit]-B[hit])
                p.rest[z]=a[hit]+f[:,None]*(b[hit]-a[hit])
                p.landed[z]=p.born[z]+(j[hit]+f)*p.dt
                p.vhit[z]=(b[hit]-a[hit])/p.dt
            k=k[(A<=0)&(j>0)&~hit]
            step[k]-=1
    p.ground_s,p.ground_x=project(p.origin,*p.rest[:,:2].T)

class Shoulder(Packed):
    vent=10.
    def bind(self,s,x,h,k,over,roll,drag,flakes):
        super().bind(s,x,h,k,over,roll,drag,flakes)
        self.upper=k==1
        # The glancing upper flow vents sideways around the packed centre.
        cap=(k==1)&(self.velocity[:,2]>8)
        # Keep the central slab. Outer strips have an escape path on
        # the wing. Rotate the outgoing velocity to widen the skirts.
        g=self.block
        side=np.bincount(g,self.mass*abs(x))/self.total
        opening=np.clip((side[g]-.93)/.47,0,1)
        self.velocity[cap,1]+=np.sign(x[cap])*1.48*over[cap]
        outer=opening*self.vent
        self.velocity[:,1]+=np.sign(x)*outer
        self.velocity[:,0]+=(20-self.velocity[:,0])*np.minimum(.66,outer*.052)
        self.velocity[:,2]*=(1-np.minimum(.31,outer*.022))
        # Limit speed in the train frame to less than that of incoming snow.
        dv=self.velocity-[20,0,0]
        self.velocity[:]=[20,0,0]+dv*np.minimum(1.,19.55/np.linalg.norm(dv,axis=1))[:,None]
        # On the windward slope the compressed bank tips the outgoing
        # sheet upward. Behind the lip it spills outward at a lower angle.
        # Use the broad slope only (ignore the centimetre-scale ripples).
        ridge=(s-106.50+.73*x+.34*np.sin(3*x))
        slope=-2*ridge/np.where(ridge<0,4.25,3.15)**2
        t=np.clip(.56+2.20*slope,.03,1.20)
        self.velocity[k==1,2]*=t[k==1]
        self.velocity[:,1]+=np.sign(x)*(k==1)*np.maximum(.90-t,0)*2.3
        dv=self.velocity-[20,0,0]
        self.velocity[:]=[20,0,0]+dv*np.minimum(1.,19.55/np.linalg.norm(dv,axis=1))[:,None]
        # Differences in outgoing velocities pull the less coherent cap apart.
        g=self.block
        mean=lambda a:np.bincount(g,self.mass*a)/self.total
        self.cap=mean(k)
        self.width=np.cbrt(self.total/100)
        vel=np.stack([mean(u) for u in self.velocity.T],axis=1)
        # A thick lower block transmits shear while the upper lip vents.
        # Internal impulses reduce the spread around the mass-weighted
        # velocity. Do not move the centre of mass to a chosen screen point.
        hold=.92*np.clip((self.total[g]-12)/24,0,1)*(k==0)
        self.velocity+=hold[:,None]*(vel[g]-self.velocity)
        heights=mean(self.start[:,2])
        self.start[:,2]+=hold*(heights[g]-self.start[:,2])
        self.sigma=np.sqrt(mean(np.sum((self.velocity-vel[g])**2,axis=1)))
        self.fast=vel[:,2]>7.1
        assert np.linalg.norm(self.velocity-[20,0,0],axis=1).max()<20
    def __init__(self):
        super().__init__(True)
        intercept(self)
        g=self.block
        valid=(self.landed-self.born<self.breakup)&(abs(self.ground_x)>1.83)&(abs(self.ground_x)<5.96)&(self.ground_s>110)
        w=self.mass*valid
        M=np.bincount(g,w)
        mean=lambda a:np.bincount(g,w*a)/np.maximum(.00001,M)
        energy=mean(np.maximum(-self.vhit[:,2],0)**2)
        # Work needed to compact a lens of snow, with a crush pressure
        # parameter, contact footprint and energy cap. Remainder dissipates.
        R=np.cbrt(M/180)*.64
        penetration=np.minimum(.49*R,.46*M*energy/(2*4100*np.pi*R**2+.0001))
        self.strikes=[]
        for j in np.flatnonzero((M>1.9)&(penetration>.01)):
            self.strikes.append((j,mean(self.landed)[j],mean(self.ground_s)[j],
                                 mean(self.ground_x)[j],R[j],penetration[j],M[j]))
        # A bonded lower cluster touches with its bottom rim. The remaining
        # depth is taken up by crushing, so release the first chips there.
        reach=np.minimum(.28,.69*R[g])*np.clip((M[g]-12)/27,0,1)*valid
        earlier=reach/np.maximum(2.,-self.vhit[:,2])
        self.landed-=earlier
        self.rest[:,:2]-=earlier[:,None]*self.vhit[:,:2]
        self.ground_s,self.ground_x=project(self.origin,*self.rest[:,:2].T)
        self.rest[:,2]=bed(self.ground_s,self.ground_x)
        self.strikes=[(j,mean(self.landed)[j],mean(self.ground_s)[j],
                        mean(self.ground_x)[j],r,h,weight)
                      for j,_,_,_,r,h,weight in self.strikes]
        # Break off a fraction of the incoming mass. The centre is absorbed.
        rng=np.random.default_rng(5512)
        u=rng.random(len(g));q=rng.uniform(-np.pi,np.pi,len(g))
        self.fraction=valid*np.minimum(.19,energy[g]*.0034)
        self.intensity=np.minimum(1.0,(M[g]/40)**1.5)*np.minimum(1,energy[g]/31)
        self.fraction*=.22+.78*self.intensity
        vn=np.maximum(-self.vhit[:,2],0)
        self.vz=np.minimum(3.85,vn*(.12+.58*u**1.2))*(.67+.33*self.intensity)
        self.vy=self.vhit[:,0]*.17+np.cos(q)*vn*.52
        self.vx=self.vhit[:,1]*.24+np.sin(q)*vn*.55
        self.fraction[self.vz<.43]=0
        self.duration=2*self.vz/9.81
        for _ in range(4):
            ds=self.vy*self.duration
            dx=self.vx*self.duration
            rise=bed(self.ground_s+ds,self.ground_x+dx)-self.rest[:,2]
            self.duration=(self.vz+np.sqrt(np.maximum(0,self.vz**2-19.62*rise)))/9.81
        self.fraction[self.duration<.055]=0
        kinetic=np.sum(self.mass*self.fraction*(self.vx**2+self.vy**2+self.vz**2))
        assert kinetic<np.sum(self.mass*np.sum(self.vhit**2,axis=1))
        self.jetMass=self.mass*self.fraction
    def erode(self,j,a,scale,mass,xyz):
        strain=self.sigma[j]*a/np.maximum(.1,self.width[j])
        fracture=np.maximum(0,strain-.33)
        # Fast upper groups spread back into the constituent grains.
        strength=np.where(self.fast[j],4.9,.27)
        # Concentrated remnants crush as soon as their lower rim touches.
        s,x=project(*xyz[:3])
        gap=xyz[3]-bed(s,x)
        crush=np.clip((gap+.038)/(scale*.83+.001),.04,1.)
        return (scale/(1+strength*fracture**2))*crush
    def ejecta(self,t):
        age=t-self.landed
        ix=np.flatnonzero((self.fraction>0)&(age>=0)&(age<self.duration))
        a=age[ix]
        z=self.rest[ix,2]+self.vz[ix]*a-4.905*a*a
        return Flight(self.ground_s[ix],self.vy[ix]*a,self.ground_x[ix]+self.vx[ix]*a,z,
                    self.jetMass[ix],a,np.zeros(len(ix),bool),ix)
    def packet(self,t):
        out=super().packet(t)
        # Keep the non-fragmenting cores in front of a thinner entrained wake.
        out=out[out[:,5]>=0]
        # Loose grains broaden and lose contrast close to the lens.
        loose=out[:,6]==7
        out[loose,5]*=np.clip(.28+.50*out[loose,3],.24,.99)
        done=t>=self.landed
        ids=np.flatnonzero(done)
        left=self.mass[ids]-self.jetMass[ids]
        def deposit(s,x,w):
            return np.column_stack((s,0*s,x,0*x,w,-np.ones_like(w),w*0))
        parts=[out,deposit(self.ground_s[ids],self.ground_x[ids],left)]
        ix=np.flatnonzero((self.fraction>0)&(t>=self.landed+self.duration))
        parts.append(deposit(self.ground_s[ix]+self.vy[ix]*self.duration[ix],
                             self.ground_x[ix]+self.vx[ix]*self.duration[ix],self.jetMass[ix]))
        f=self.ejecta(t)
        r=np.cbrt(f.mass/118)
        a=f.age
        parts.append(np.column_stack((f.origin,f.forward,f.right,f.up,
                                      r*(.57+1.31*self.grain[f.index]**3)+.009,(.41+2.35*self.intensity[f.index])/(1+4*a+32*a*a),-3+0*a)))
        parts.append(np.column_stack((f.origin,f.forward,f.right,f.up,
                                 r*(2.60+8.6*a),.38/(1+5*a),6+0*a)))
        parts.append(np.column_stack((f.origin,f.forward,f.right,f.up+r,
                                      r*(.12+.13*self.grain[f.index]),(.26+.28*self.grain[f.index])/(1+3*a),7+0*a)))
        # Air displaced by a strike entrains a small veil of surface grains.
        # Its optical budget comes from the fragments, not a second mass source.
        for j,hit,s,x,r,h,M in self.strikes:
            dt=t-hit
            if M>4 and 0<dt<1.05:
                for n in range(6):
                    q=j*13.31+n*2.4
                    decay=(1-np.exp(-dt*5.2))/5.2
                    u=decay*(2.9+np.sin(q))
                    y=decay*(2.1+3.7*np.cos(q))
                    l=decay*3.2*np.sin(q)
                    z=bed(np.array([s+y]),np.array([x+l]))[0]+u-.31*dt
                    rad=r*(.33+1.34*np.sqrt(dt))
                    tau=.073*M*(1-np.exp(-dt*24))*np.exp(-dt*4.8)
                    parts.append(np.array([[s,y,x+l,z,rad,tau,-4]]))
            age=t-hit
            if age>=0:parts.append(np.array([[s,0,x,age,r*1.55,h,-2]]))
        return np.ascontiguousarray(np.vstack(parts),np.float32)

class Powder(Drift):
    def __init__(self):
        lower=Wedge()
        intercept(lower)
        super().__init__(lower,Shoulder())
        self.upper=self.layers[1]
    def flight(self,t):
        f=super().flight(t); a=self.upper.ejecta(t)
        return Flight(*(np.concatenate((x,y)) for x,y in zip(f,a)))
    def balance(self,t):
        u=self.upper
        e=u.ejecta(t).mass.sum()
        resting=self.mass[self.landed<=t].sum()-e
        f=self.flight(t)
        err=self.mass[self.hit<=t].sum()-resting-self.contact(t).mass.sum()-f.mass.sum()
        assert abs(err)<1e-6
        return [self.contact(t).mass.sum(),f.mass.sum(),f.mass[f.dust].sum(),e,resting,err]
