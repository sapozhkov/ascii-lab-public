"""Two-phase discharge of the same finite ridge as blanket.py. SI units."""
from blanket import *
import descent as base
from landing import Shoulder, Powder, Drift, project, bed, Flight
previous=base.sim

class Dense(Shoulder):
    def bind(self,s,x,h,k,over,roll,drag,flakes):
        super().bind(s,x,h,k,over,roll,drag,flakes)
        g=self.block
        v=self.velocity
        # The leading face deflects the upper skin upward. Confined snow
        # leaves the lower lip in a shallow sheet. No increase in gravity.
        low=k==0
        skin=(k==1)&(self.grain<.22)&(v[:,2]>6.8)
        free=(k==1)&~skin
        v[low,2]*=.38+.106*self.noise[g[low]]+.085*over[low]
        v[free,2]*=.59+.07*self.noise[g[free]]
        # Outward pressure of the wedge acts even at the centre seam.
        v[low,1]+=np.sign(x[low])*(1.15+.85*over[low])
        v[free,1]+=np.sign(x[free])*1.2
        # Confined flow at the centre of the blade feeds the forward lip.
        front=np.clip((1.16-abs(x))/.64,0,1)*over*(k==1)
        v[:,1]*=1-.76*front
        v[:,2]*=1+.18*front*free
        v[:,0]+=front*1.55
        drag[k==1]*=.88
        # The compact middle of the wedge carries more forward momentum.
        core=np.clip((1.32-abs(x))/.72,0,1)*over*low
        v[:,1]*=1-.27*core
        v[:,0]*=.96+.08*core
        self.kick[low]*=.31
        self.kick[k==1]*=.72
        drag[low]*=.83
        self.kind[skin]=2
        self.breakup[skin]=.32+.38*self.grain[skin]+.06*over[skin]
        dv=v-[20,0,0]
        v[:]=[20,0,0]+dv*np.minimum(1.,19.55/np.linalg.norm(dv,axis=1))[:,None]
        mean=lambda u:np.bincount(g,self.mass*u)/self.total
        vg=np.stack([mean(a) for a in v.T],axis=1)
        self.sigma=np.sqrt(mean(np.sum((v-vg[g])**2,axis=1)))
        self.fast=self.cap>.5

    def __init__(self):
        super().__init__()
        self.vz*=.37
        self.vx*=.70
        self.vy*=.78
        self.duration=2*self.vz/9.81
        for _ in range(5):
            rise=bed(self.ground_s+self.vy*self.duration,self.ground_x+self.vx*self.duration)-self.rest[:,2]
            self.duration=(self.vz+np.sqrt(np.maximum(0,self.vz**2-19.62*rise)))/9.81
        self.jetMass*=.49*(self.duration>.055)
        self.fraction=self.jetMass/self.mass
        # Project horizontal impact velocity onto the receiving track frame.
        phi=(self.ground_s-self.origin)/210
        a,b,z=self.vhit.T
        ds=a*np.cos(phi)-b*np.sin(phi)
        dx=b*np.cos(phi)+a*np.sin(phi)
        self.slide=np.column_stack((ds*.31,dx*.33))
        self.speed=np.linalg.norm(self.slide,axis=1)
        self.unit=self.slide/np.maximum(.001,self.speed[:,None])
        s,x=self.ground_s,self.ground_x
        slope=(bed(s+.12*self.unit[:,0],x+.12*self.unit[:,1])-self.rest[:,2])/.12
        self.brake=9.81*np.clip(.68+slope,.43,1.4)
        self.stop=self.speed/self.brake
        self.range=self.speed**2/(2*self.brake)
        run=(abs(x)>1.75)&(abs(x)<6.7)&(s>105.6)&(self.landed-self.born<self.breakup)
        self.moving=(self.mass-self.jetMass)*run*.88
        self.fixed=self.mass-self.jetMass-self.moving
        self.runners=np.flatnonzero(self.moving>0)
        assert (self.fixed>=0).all()
        assert np.all(np.sum(self.slide**2,axis=1)<=np.sum(self.vhit**2,axis=1)+1e-5)

    def fraction_done(self,t):
        return np.clip((t-self.landed)/np.maximum(.001,self.stop),0,1)

    def runout(self,t):
        f=self.fraction_done(t)
        ix=np.flatnonzero((self.moving>0)&(t>=self.landed)&(f<1))
        age=t-self.landed[ix]
        d=(self.speed[ix]-.5*self.brake[ix]*age)*age
        s=self.ground_s[ix]+d*self.unit[ix,0]
        x=self.ground_x[ix]+d*self.unit[ix,1]
        w=self.moving[ix]*(1-f[ix])
        return Flight(s,0*s,x,bed(s,x),w,age,np.zeros(len(ix),bool),ix)

    def settled(self,t):
        # Shed snow along the runout in proportion to momentum lost.
        f=self.fraction_done(t)
        ids=self.runners[f[self.runners]>0]
        a,b=np.nonzero(f[ids,None]>np.arange(5)*.2)
        j=ids[a]
        step=np.minimum(.2,f[j]-.2*b)
        u=.2*b+.5*step
        d=self.range[j]*u*(2-u)
        s=self.ground_s[j]+d*self.unit[j,0]
        x=self.ground_x[j]+d*self.unit[j,1]
        return s,x,step*self.moving[j]

    def packet(self,t):
        out=super().packet(t)
        out=out[out[:,5]>=0]
        out[out[:,6]==-4,5]*=.37
        # Retain the projected optical mass as a turbulent sheet spreads.
        q=(out[:,6]==6)&(out[:,3]>0)
        factor=1+.21*np.clip(out[q,3]/2,0,1)
        out[q,4]*=factor
        out[q,5]/=factor**2
        def deposit(s,x,w):
            return np.column_stack((s,0*s,x,0*x,w,-np.ones_like(w),w*0))
        j=np.flatnonzero(t>=self.landed)
        parts=[out,deposit(self.ground_s[j],self.ground_x[j],self.fixed[j]),deposit(*self.settled(t))]
        e=np.flatnonzero((self.fraction>0)&(t>=self.landed+self.duration))
        parts.append(deposit(self.ground_s[e]+self.vy[e]*self.duration[e],
                             self.ground_x[e]+self.vx[e]*self.duration[e],self.jetMass[e]))
        f=self.runout(t)
        s,x,z,w=f.origin,f.right,f.up,f.mass
        # Compress a layer on the local bed. Reconstruct thickness from
        # surrounding mass instead of drawing a separate sphere per clod.
        if len(s):
            u=(s-100)/.15
            v=x/.15+80
            a,b=[np.clip(np.floor(q).astype(int),0,n-2) for q,n in ((u,650),(v,160))]
            du,dv=u-a,v-b
            sheet=np.zeros((650,160),np.float32)
            corners=[(a,b,(1-du)*(1-dv)),(a+1,b,du*(1-dv)),(a,b+1,(1-du)*dv),(a+1,b+1,du*dv)]
            for i,j,k in corners:np.add.at(sheet,(i,j),k*w)
            H=cv2.GaussianBlur(sheet,(7,7),.93)/(.15**2*94)
            depth=sum(k*H[i,j] for i,j,k in corners)
            # Repose limits the steep face. Deep cells spread at their toes.
            depth=.91*np.tanh(depth/.91)
            # The visible leading edge tumbles as the sheet rolls over itself.
            travel=f.age*(self.speed[f.index]-.5*f.age*self.brake[f.index])
            phase=travel/(.18+.19*depth)+2*np.pi*self.grain[f.index]
            tip=.33*depth*np.sin(phase)
            lateral=tip*self.unit[f.index,1]
            along=tip*self.unit[f.index,0]
            lip=depth*(.70+.38*np.cos(phase))
            r=np.cbrt(w/118)
            radius=r*2.35
            tau=w*.63/(radius**2+.001)
            parts.append(np.column_stack((s,0*s,x,z+.45*depth,radius,tau,6+0*s)))
            parts.append(np.column_stack((s+along,0*s,x+lateral,z+lip,r*1.43,tau*1.48,-3+0*s)))
        return np.ascontiguousarray(np.vstack(parts),np.float32)

class Heavy(Powder):
    def __init__(self):
        Drift.__init__(self,previous.layers[0],Dense())
        self.upper=self.layers[1]
    def balance(self,t):
        contact,flight,fines,e,rest,err=super().balance(t)
        u=self.upper
        flow=u.runout(t).mass.sum()
        trail=u.settled(t)[2].sum()
        fixed=u.fixed[t>=u.landed].sum()+u.jetMass[t>=u.landed+u.duration].sum()
        low=self.layers[0]
        delta=rest-flow-trail-fixed-low.mass[t>=low.landed].sum()
        assert abs(delta)<1e-6
        return [contact,flight,fines,e,flow,rest-flow,err,delta]

base.sim=engine.sim=c.sim=m.sim=sim=Heavy()
m.slices=sim.packet
def shot(i):
    raw,im=original(i)
    if 314<=i<398:
        key=('def bind(' if i<337 else 'def packet(' if i<354 else 'def runout(' if i<378 else 'def settled(')
        im.paste(c.panel('weight.py',key),(0,1296))
    return raw,im
original=base.full_shot
base.full_shot=full_shot=shot
