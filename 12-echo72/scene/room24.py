"""Corridor geometry. Fixed waiting chairs in the existing window bay."""
from pathlib import Path
import cv2
import numpy as np
import hearing
from body14 import draw
from study import X,Y
from world import eye

original=hearing.corridor


def bench():
    parts=[]
    def strip(p,q,g):
        parts.append((np.array([p,q],float),g))
    def tube(a,b,r,g=.8):
        a,b=map(np.array,(a,b))
        v=b-a
        v=v/np.linalg.norm(v)
        u=np.cross(v,[1,0,0] if abs(v[0])<.7 else [0,1,0])
        u*=r/np.linalg.norm(u)
        w=np.cross(v,u)
        k=np.linspace(0,2*np.pi,10)[:,None]
        rim=u*np.cos(k)+w*np.sin(k)
        strip(a+rim,b+rim,g)
    # Common crossbar, two cast feet and the bare bracket of the missing shell.
    x0=-.245
    s=.60
    tube([x0,.327,4.59],[x0+s*3,.327,4.59],.046,.66)
    for x in [x0+.22,x0+3*s-.22]:
        for z in [4.33,4.86]:
            tube([x,.315,4.59],[x,.035,z],.033,.82)
            tube([x-.05,.02,z],[x+.05,.02,z],.022,.64)
    for x in [x0+.84,x0+.99]:
        tube([x,.34,4.59],[x,.435,4.73],.019,.56)
    for j in (0,2):
        x=x0+s*(j+.5)
        section=np.array([[.4,4.31],[.44,4.32],[.458,4.36],[.435,4.58],
                          [.43,4.67],[.46,4.72],[.51,4.75],[.875,4.84],[.908,4.86]])
        def profile(q):
            return [[x+q*(.255-.028*max(0,(y-.77)/.14)),y+.027*q*q,z-.044*q*q] for y,z in section]
        for a,b in zip(np.linspace(-1,.75,8),np.linspace(-.75,1,8)):
            strip(profile(a),profile(b),.29 if abs(a+.125)<.75 else .50)
        for q in (-1,1):
            pts=profile(q)
            for a,b in zip(pts,pts[1:]):tube(a,b,.021,1.04)
        for k in (1,8):tube(profile(-1)[k],profile(1)[k],.026,1.12)
        # Outer arms curl up from the beam.
        x+=(-1 if not j else 1)*.29
        pts=[[x,.32,4.6],[x,.48,4.4],[x,.59,4.38],[x,.65,4.42],[x,.66,4.68],[x,.63,4.77]]
        for a,b in zip(pts,pts[1:]):tube(a,b,.024,.88)
    result=[]
    for p,g in parts:
        a,b,c=np.moveaxis(p,-1,0)
        q=np.stack([-.365+(a-x0)*.885,b,c+.035],axis=-1)
        result.append((q,g*.90))
    # A pair of broken cable tails falls from a single remaining conduit.
    parts=[]
    for shift,length in ((.0,1.29),(.11,.98)):
        ts=np.linspace(0,1,24)
        line=[[-3.72+1.20*(1-np.exp(-5*t))+.10*np.sin(6*t)+shift,2.72-length*t,3.13-.15*t] for t in ts]
        for a,b in zip(line,line[1:]):tube(a,b,.018,.63)
    # Two handles and the lip of the shallow drawer already present below the door.
    for y in [.76,.43]:
        for x in [-1.89,-1.54,-1.18]:
            tube([x,y,2.68],[x+.15,y,2.68],.019,.69)
    for x in [-1.975,-.94]:
        tube([x,.61,2.71],[x,.61,2.42],.018,.66)
        tube([x,.61,2.42],[x,.435,2.42],.018,.52)
    strip([[-1.975,.61,2.42],[-.94,.61,2.42]],[[-1.975,.435,2.42],[-.94,.435,2.42]],.14)
    tube([-1.975,.61,2.42],[-.94,.61,2.42],.019,.85)
    tube([-1.975,.435,2.42],[-.94,.435,2.42],.014,.57)
    tube([-1.54,.52,2.394],[-1.37,.52,2.394],.022,1.07)
    return result+parts


PARTS=bench()


def furnished(C):
    echo,delay,d,gx,gy,gz,gain=original(C)
    x,z,yaw,f,cy=C[:5]
    s=5;h,w=X.shape
    shape=(h*s,w*s)
    buf=np.zeros(shape,np.float32)
    out=np.zeros((*shape,3),np.float32)
    for p,g in PARTS:
        a,b,c=np.moveaxis(p,-1,0)
        depth=np.sin(yaw)*(a-x)+np.cos(yaw)*(c-z)
        if depth.min()<.12:continue
        u=68+f*(np.cos(yaw)*(a-x)-np.sin(yaw)*(c-z))/depth
        v=cy+.665*f*(eye(C)-b)/depth
        xyz=np.stack([s*u-.5,s*v-.5,1/depth,np.full_like(u,g),u*0,u*0],axis=-1)
        draw(np.ascontiguousarray(xyz,np.float32),p.shape[1],2,out,buf,w*s,h*s)
    cover=buf>np.repeat(np.repeat(1/d,s,axis=0),s,axis=1)
    def mean(a):return a.reshape(h,s,w,s).mean((1,3))
    hit=mean(cover)
    if not hit.any():return echo,delay,d,gx,gy,gz,gain
    k=hit>.075
    dist=hit/np.maximum(1e-6,mean(cover*buf))
    refl=mean(cover*out[:,:,0])
    dx=(gx-x)/d;dy=(gy-eye(C))/d;dz=(gz-z)/d
    d[k]=dist[k]
    gx[k]=x+dx[k]*d[k];gy[k]=eye(C)+dy[k]*d[k];gz[k]=z+dz[k]*d[k]
    travel=d*np.sqrt(dx*dx+dy*dy+dz*dz)
    delay[k]=2*travel[k]/343
    # The first call illuminates the bay. The chase directs the beam down the aisle.
    beam=.19+.81*np.exp(-((yaw+.24)/.49)**2)
    gain[k]=.19*refl[k]
    echo[k]=(1-hit[k])*echo[k]+refl[k]*np.exp(-travel[k]/12)*beam
    return echo,delay,d,gx,gy,gz,gain
