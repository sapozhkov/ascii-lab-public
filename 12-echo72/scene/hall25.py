"""A beam seat, desk, trolley and storage at the edge of the existing echo corridor."""
import numpy as np
import cv2
from body14 import draw
from room24 import PARTS, furnished
from study import X, Y
from world import eye


class Steel:
    def __init__(self):
        self.parts=[]

    def panel(self,p,q,g):
        self.parts.append((np.array([p,q],float),g))

    def bar(self,a,b,r,g=.84):
        a,b=np.asarray(a),np.asarray(b)
        v=(b-a)/np.linalg.norm(b-a)
        u=np.cross(v,[1,0,0] if abs(v[0])<.7 else [0,1,0])
        u*=r/np.linalg.norm(u)
        theta=np.linspace(0,2*np.pi,9)[:,None]
        ring=u*np.cos(theta)+np.cross(v,u)*np.sin(theta)
        self.panel(a+ring,b+ring,g)

    def box(self,a,b,g=.12):
        a,b=np.asarray(a),np.asarray(b)
        for n in range(3):
            i,j=(n+1)%3,(n+2)%3
            u=np.eye(3)[i]*(b-a)
            v=np.eye(3)[j]*(b-a)
            for origin in (a,a+np.eye(3)[n]*(b-a)):
                self.panel([origin,origin+u],[origin+v,origin+v+u],g*(1.24 if n==1 else .86))

    def shelf(self,a,b,z,w,y,g):
        self.box([a,y-.046,z],[b,y,z+w],.19)
        for x in (a,b):self.bar([x,y,z],[x,y,z+w],.024,g*.86)
        for q in (z,z+w):self.bar([a,y,q],[b,y,q],.025,g)


def layout():
    m=Steel()
    a,b,z,w=3.33,4.45,4.495,.53
    m.shelf(a,b,z,w,.785,1.4)
    for x in (a+.065,b-.065):
        for depth in [z+.049,z+w-.052]:
            m.bar([x,.755,depth],[x,.02,depth],.026,1.13)
        m.bar([x,.195,z+.049],[x,.195,z+w-.052],.018,.76)
    m.box([a+.046,.594,z+.039],[a+.49,.745,z+.51],.23)
    m.bar([a+.176,.66,z+.008],[a+.332,.66,z+.008],.021,1.3)
    # The bent lip of an empty in-tray on top.
    m.shelf(b-.40,b-.076,z+.16,.29,.849,.61)
    m.box([b-.42,.785,z+.16],[b-.38,.91,z+.45],.29)
    # Low rolling cart. Both shelves and the end handle are visible in profile.
    a,b,z,w=6.60,7.45,4.49,.46
    for x in (a,b):
        for depth in (z,z+w):
            m.bar([x,.115,depth],[x,.96 if x==a else .81,depth],.022,1.12)
            m.bar([x,.145,depth],[x+.048,.081,depth],.022,.61)
            for theta in np.arange(10)*np.pi/5:
                def rim(t):return [x+.046+.056*np.cos(t),.072+.056*np.sin(t),depth]
                m.bar(rim(theta),rim(theta+np.pi/5),.017,1.03)
        if x==a:
            m.bar([x,.96,z],[x,.96,z+w],.026,1.17)
    for y in (.247,.75):
        m.shelf(a,b,z,w,y,1.14)
        m.bar([a,y+.066,z+w],[b,y+.066,z+w],.012,.67)
    # Storage in the distant bay. Keep an open strip in the middle of the exit.
    a,b,z,w=18.15,19.18,4.53,.50
    m.box([a,.09,z],[b,1.18,z+w],.102)
    for y in (.115,.408,.782,1.18):
        m.bar([a,y,z],[b,y,z],.019,.75)
        m.bar([a,y,z],[a,y,z+w],.019,.57)
    for x in (a,b):
        m.bar([x,0,z],[x,1.18,z],.023,.8)
    for y in (.32,.676,1.062):
        m.bar([a+.36,y,z-.04],[b-.36,y,z-.04],.023,1.)
    for p,g in PARTS:
        if p[:,:,2].min()<4:continue
        q=p.copy()
        q[:,:,0]+=20.84
        q[:,:,2]=6.49-q[:,:,2]
        m.panel(q[0],q[1],g*1.12)
    return m.parts


def pack():
    parts=layout()
    batches=[]
    for size in sorted({len(p[0]) for p,g in parts}):
        items=[(p,g) for p,g in parts if len(p[0])==size]
        a=np.stack([p for p,_ in items])
        batches.append((a,np.array([g for _,g in items])[:,None,None]))
    return batches


BATCHES=pack()


def corridor(C):
    echo,delay,d,gx,gy,gz,gain=furnished(C)
    x,z,yaw,f,cy=C[:5]
    scale=4
    h,w=np.array(X.shape)*scale
    buf=np.zeros((h,w),'f')
    out=np.zeros((h,w,3),'f')
    for p,g in BATCHES:
        a,b,c=np.moveaxis(p,-1,0)
        dep=np.sin(yaw)*(a-x)+np.cos(yaw)*(c-z)
        u=68+f*(np.cos(yaw)*(a-x)-np.sin(yaw)*(c-z))/np.maximum(dep,.06)
        v=cy+.665*f*(eye(C)-b)/np.maximum(dep,.06)
        ok=(dep>.06).all((1,2)) & (u>=0).any((1,2)) & (u<135).any((1,2)) & (v>=0).any((1,2)) & (v<108).any((1,2))
        if not ok.any():continue
        a=np.zeros((*u[ok].shape,6),'f')
        a[:,:,:,0]=scale*u[ok]-.5
        a[:,:,:,1]=scale*v[ok]-.5
        a[:,:,:,2]=1/dep[ok]
        a[:,:,:,3]=g[ok]
        for part in a:draw(part,part.shape[1],2,out,buf,w,h)
    def mean(a):return cv2.resize(a,(135,108),interpolation=cv2.INTER_AREA)
    cover=np.float32(buf>cv2.resize(1/d,(w,h),interpolation=cv2.INTER_NEAREST))
    hit=mean(cover)
    if not hit.any():return echo,delay,d,gx,gy,gz,gain
    k=hit>.07
    dist=hit[k]/np.maximum(1e-6,mean(cover*buf)[k])
    strength=mean(cover*out[:,:,0])[k]
    ratio=dist/d[k]
    gx[k]=x+(gx[k]-x)*ratio
    gy[k]=eye(C)+(gy[k]-eye(C))*ratio
    gz[k]=z+(gz[k]-z)*ratio
    d[k]=dist
    r=np.sqrt((gx[k]-x)**2+(gy[k]-eye(C))**2+(gz[k]-z)**2)
    delay[k]=2*r/343
    # A side-on metal edge rings on the near pass. Far objects return less detail.
    directivity=np.clip((yaw-.18)/.66,0.,1.)
    power=directivity*np.exp(-np.maximum(0.,r-3.15)/3.9)
    power*=np.where((gx[k]>6)&(gx[k]<8),.79,1.)
    gain[k]=.54*power*strength
    echo[k]=echo[k]*(1-hit[k])+strength*power*.82
    return echo,delay,d,gx,gy,gz,gain
