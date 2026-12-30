"""Two regimes across one drift: blade contact plus breaking crest. SI units."""
from pathlib import Path
import numpy as np
from snow import Snow, Flight, _integrate
def crest_height(s,x):
    # Wind-loaded shoulder points across the near rail. The lee face is short.
    k=s-106.50+.73*x+.34*np.sin(3*x)
    ridge=np.exp(-(k/np.where(k<0,4.25,3.15))**2)
    return 1.0*ridge*(1-.14*np.sin(2.2*x+.21*s)+.060*np.cos(4.1*x-1.3*s)+.038*np.sin(3*s+3*x))
class Crest(Snow):
    def __init__(self):
        self.dt=1/120
        rng=np.random.default_rng(530321)
        dx=.082
        width=1.7
        n=32
        i,j,k=np.indices((int(27/dx),n,2)).reshape(3,-1)
        s=91+(i+rng.random(len(i)))*dx
        x=((j+rng.random(len(j)))*2/n-1)*width
        h=crest_height(s,x)
        ok=h>.008
        s,x,h,k=s[ok],x[ok],h[ok],k[ok]
        rand=lambda:rng.random(len(s))
        self.mass=100*dx*2*width/n*h*np.where(k==0,.67,.33)
        # Upper and lower parcels share the same advance of the pressure front.
        over=np.clip((h-.155)/.78,0,1)
        offset=.982-.57735*abs(x)
        heave=.17+.305*np.exp(-((s-107.45+.49*x)/np.where(s<107.45-.49*x,4.4,3.4))**2)+h*(np.where(k==0,.16,.84)+.32*rand())
        run=.09+h*(.34+.69*rand())
        self.hit=(s+30.58-offset-run)/20.
        self.born=self.hit+run/37.
        self.origin=s
        self.z=heave
        self.start=np.column_stack((x*0,x,heave+.18*h))
        # Leading compressed snow is a ramp. Apply a dissipative normal
        # impulse in the frame of the machine, then transform it back.
        upright=(k==1)|(rand()<.32)
        lateral=np.where(upright,.025+.14*abs(x),.30+.16*abs(x))
        lateral+=.055*np.sin(s*1.6+3*x)+.11*(rand()-.5)
        lateral*=np.sign(x)
        lateral-=.050*over
        elev=.17+(.375+.153*rand())*over+.09*(rand()-.5)
        # The lower interior strips entrain a low roll against the cutting edge.
        roll=(k==0)&(np.abs(x)<.90)&(self.mass>.025)&(np.sin(s*147.2+x*192.8)<.40)
        lateral[roll]*=.28
        elev[roll]*=.28
        nrm=np.column_stack((np.ones(len(x)),lateral,np.tan(elev)))
        nrm/=np.linalg.norm(nrm,axis=1)[:,None]
        e=.03+(.42+.235*rand())*over
        e[roll]=.12*over[roll]
        self.velocity=nrm*((1+e)*20*nrm[:,0])[:,None]
        assert np.linalg.norm(self.velocity-[20,0,0],axis=1).max()<20.001
        self.kind=np.where((k==1)|(rand()<.34),2,0)
        self.breakup=np.where(self.kind==2,.12+over*(.18+.26*rand()),np.inf)
        self.grain=rand()
        self.kind[roll]=2
        self.breakup[roll]=.34+.105*self.grain[roll]
        # A surface clump and its small accompanying fragments share one mass packet.
        self.kick=rng.normal(0,1,(len(s),3))*[.78,2.37,2.04]
        self.kick[:,1]+=np.sign(x)*over*1.15
        drag=3*1.25*.65/(4*220*(.076+.12*rand()))
        flakes=9.81/(.70+.42*rand())**2
        if hasattr(self,"bind"):self.bind(s,x,h,k,over,roll,drag,flakes)
        self.rest=np.zeros_like(self.start)
        self.landed=np.zeros_like(s)
        self.groups=[]
        ang=(130-s-26)/210
        wind=np.column_stack((1.6*np.sin(ang)-.5*np.cos(ang),1.6*np.cos(ang)+.5*np.sin(ang),x*0))
        for mask in [self.kind!=2,self.kind==2]:
            ix=np.flatnonzero(mask)
            path,life=_integrate(self.start[ix],self.velocity[ix],drag[ix],self.breakup[ix],flakes[ix],wind[ix],0.,self.dt)
            self.groups.append((ix,path))
            self.rest[ix]=path[-1]
            self.landed[ix]=self.born[ix]+life
    def contact(self,t):
        ix=np.flatnonzero((self.hit<=t)&(t<self.born))
        age=t-self.hit[ix]
        z=self.z[ix]+(self.start[ix,2]-self.z[ix])*age/(self.born[ix]-self.hit[ix])
        return Flight(self.origin[ix],np.zeros_like(z),self.start[ix,1],z,self.mass[ix],age,np.zeros(len(ix),bool),ix)
    def packet(self,t):
        out=[]
        for f in [self.contact(t),self.flight(t)]:
            ix=f.index
            r=np.cbrt(f.mass/100)
            age=f.age
            # Finite volumes broaden due to velocity dispersion, then fragment.
            spread=age*(.54+.65*self.grain[ix])
            cloud=np.maximum(0,age-self.breakup[ix])
            size=np.minimum(.73,r*1.06+spread+.29*cloud)
            load=f.mass/(size**2+.001)
            tau=load*(.69+.36*np.minimum(1,cloud*8))/(1+2.6*cloud+age+188*np.maximum(age-.50,0)**3+52*cloud**2)
            out.append(np.column_stack((f.origin,f.forward,f.right,f.up,size,tau,np.full(len(ix),6.))))
            # Bright individual fragments share each packet's position and velocity.
            part=~f.dust
            split=self.kick[ix]*(.58*(1-np.exp(-age/.58)))[:,None]
            split[:,0]+=r
            out.append(np.column_stack((f.origin,f.forward+split[:,0],f.right+split[:,1],
                    f.up+split[:,2],.007+.031*self.grain[ix]**3,
                    .48+.42*self.grain[ix],np.full(len(ix),7.)))[part])
            out.append(np.column_stack((f.origin,f.forward,f.right,f.up,r*.31,.62+0*r,np.full(len(ix),4.)))[part])
        done=self.landed<=t
        mass=self.mass[done]
        out.append(np.column_stack((self.origin[done],self.rest[done],mass,-np.ones_like(mass),mass*0)))
        return np.ascontiguousarray(np.vstack(out),np.float32)

class Drift:
    def __init__(self,low,crest=None):
        self.layers=(low,crest or Crest())
        for key in ['hit','mass','kind','landed','born']:
            setattr(self,key,np.concatenate([getattr(u,key) for u in self.layers]))
    def combine(self,fn,t):
        a,b=[getattr(u,fn)(t) for u in self.layers]
        return Flight(*(np.concatenate((x,y)) for x,y in zip(a,b)))
    def contact(self,t):return self.combine('contact',t)
    def flight(self,t):return self.combine('flight',t)
    def packet(self,t):return np.vstack([u.packet(t) for u in self.layers])
