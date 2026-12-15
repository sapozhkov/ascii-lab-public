"""20. Take up slack in the shoulder strap, then transmit the load to the runner."""
import math
import numpy as np
from hand17 import Arm, g, h, w, MIRROR
from hand19 import Runner as Previous
from study import blur
from skin18 import Skin

START, END = 8.80, 10.45
UP=np.array([0.,1.,0.])


def response():
    # Short flexor effort against the free play of the strap. The slack
    # length refers to travel along the pull, not to the depth of the pack.
    x=np.zeros(3)
    v=x.copy()
    k=np.array([29.,24.,18.])
    samples=[]
    for i in range(w.index(END)+1):
        age=i/w.HZ-g.CONTACT
        squeeze=g.step(age+.021,35.)
        drive=squeeze*(1.-g.step(age-.155,16.))
        tension=max(0.,x[0]-.24)/.76
        # Free loop, heavier pack, then inertia of the shoulder girdle.
        target=np.array([drive,tension,x[1]])
        v+=w.dt*(k*k*(target-x)-1.52*k*v)
        x+=v*w.dt
        samples.append([*x,tension])
    return np.array(samples)


LOAD=response()


def envelope(t):
    return g.step(t-START,22.)*(1.-g.step(t-9.56,14.))


def recoil(t):
    twist=LOAD[w.index(t),2]
    # Turn the shoulder on the loaded side towards the listener about
    # the spine. Tilt back from the hips, letting the far side continue.
    a=.29*twist
    c,s=math.cos(a),math.sin(a)
    b=.079*twist
    u,v=math.cos(b),math.sin(b)
    return np.array([[u,-v,0.],[v,u,0.],[0.,0.,1.]])@np.array([[c,0.,s],[0.,1.,0.],[-s,0.,c]])


class Reach(Arm):
    def approach(self,t,C,a):
        point=super().approach(t,C,a)
        if t<=8.90:return point
        # Sweep up on the free side of the loop. The leading phalanges
        # need room to pass over the rim before they can hook behind it.
        gap=g.CONTACT-t
        sweep=g.step(t-8.90,22.)*g.step(gap,22.)
        return point+sweep*np.array([.127,-.037,-.128])


def opposition(rods,t):
    # Distal thumb used to end inside the middle finger. Bring its pad
    # against the radial edge of the folded webbing instead.
    strength=g.step(t-9.115,32.)*(1.-g.step(t-w.FREE,19.))
    if not strength:return rods
    wrist,hand=rods[1][:2]
    palm=g.unit(hand-wrist)
    base,joint=rods[18][:2]
    across=g.unit(wrist+.036*palm-base)
    normal=np.cross(palm,across)
    target=wrist+.091*palm-.050*across+.041*normal
    ray=g.unit(target-base)
    pole=-across+.4*normal
    pole=g.unit(pole-(pole@ray)*ray)
    span=np.linalg.norm(target-base)
    d=(span**2+.047**2-.041**2)/(2*span)
    knuckle=base+d*ray+math.sqrt(.047**2-d*d)*pole
    start=base
    for i,desired in [(18,knuckle-base),(19,target-knuckle)]:
        p,q,r,s=rods[i]
        end=start+np.linalg.norm(q-p)*g.unit((1.-strength)*(q-p)+strength*desired)
        rods[i]=(start,end,r,s)
        start=end
    return rods


class Runner(Previous):
    def __init__(self):
        super().__init__()
        self.left=Reach(True,self.left.velocity*MIRROR)

    def joints(self,t):
        arms=super().joints(t)
        if arms and 9.115<t<12.74:opposition(arms[0],t)
        return arms

    def pose(self,a,t):
        pose=super().pose(a,t)
        if a.name!='heavy' or not g.CONTACT<t<END:return pose
        origin=pose['hip']
        turn=recoil(t)
        return {key:origin+turn@(p-origin) if key.split('_')[-1] in
                ('shoulder','neck','head','elbow','wrist','palm') else p for key,p in pose.items()}

    def scatter(self,a,t,p,scale,level,silhouette,grains,step,strength,amp,loop):
        echo,mask,bits=super().scatter(a,t,p,scale,level,silhouette,grains,step,strength,amp,loop)
        if a.name=='heavy' and g.CONTACT<t<END:
            # Keep the local scrape on the actual shoulder and upper back
            # while they pivot. The existing sound envelope still gates it.
            _,bag,twist,_=LOAD[w.index(t)]
            load=max(0.,.38*bag+twist)
            a0=p['l_shoulder'][:2]
            spine=p['shoulder'][:2]
            zone=g.ridge(a0,spine,.124*scale,.162*scale)
            zone+=.68*g.ridge(spine,p['head'][:2],.105*scale,.088*scale)
            echo+=load*zone*(.16*level+.63*blur(level,1.5))*(.53+.94*self.dust)
        return echo,mask,bits

    @staticmethod
    def visibility(t,power):
        power=Previous.visibility(t,power)
        if g.CONTACT<t<END:
            power=min(1.,power*(1.+.88*max(0.,LOAD[w.index(t),2])))
        return power

    def rig(self,a,t,C):
        old=super().rig(a,t,C)
        if a.name!='heavy' or not START<t<END:return old
        top,axis,n,r,size,root,loop,seam,tug=old
        pull,bag,twist,tension=LOAD[w.index(t)]
        if twist:
            hip=super().pose(a,t)['hip']
            turn=recoil(t)
            top,root,loop,seam=[hip+turn@(p-hip) for p in (top,root,loop,seam)]
            axis,n,r=turn@axis,turn@n,turn@r
        # Pick up the loose run over the back panel, clear of the neck.
        up=g.unit(axis)
        side=envelope(t)
        loop=loop+side*(.045*r+.057*n-.040*up)
        seam=seam+side*(.061*r+.014*n)
        direction=g.unit(.42*r+.87*n-1.02*up)
        loop=loop+.086*pull*direction
        ride=.042*bag*direction
        seam=seam+ride
        # Once the webbing runs out, project the pickup point back
        # inside both lengths. The arm IK receives this corrected point.
        for end,limit in ((seam,.169),(root,.341)):
            chord=loop-end
            extra=max(0.,np.linalg.norm(chord)-limit)
            loop=loop-side*extra*g.unit(chord)
        return top+ride,axis,n,r,size,root,loop,seam,tug

    def band(self,t,C):
        _,axis,_,_,_,root,loop,seam,_=self.rig(w.actors[0],t,C)
        # Centre line across the knuckles. The two ends run to the
        # shoulder and panel. Before loading the shoulder run sags.
        rods=self.joints(t)[0]
        wrist,end=rods[1][:2]
        across=g.unit(wrist+.036*g.unit(end-wrist)-rods[18][0])
        side=h.world_point(across,C)-h.world_point(np.zeros(3),C)
        hold=g.step(t-g.CONTACT+.055,30.)*envelope(t)
        edge=loop-.047*hold*side
        fold=loop+.044*hold*side
        loose=.038*(1.-min(1.,1.6*LOAD[w.index(t),3]))*(1.-g.step(t-g.CONTACT-.1,20.))
        bend=.46*root+.54*edge-loose*UP
        return [root,bend,edge,loop,fold,seam,seam-.16*axis]

    def webbing_return(self,t,C,light):
        base=super().webbing_return(t,C,light)
        if not START<t<END:return base
        points=[w.project(q,C) for q in self.band(t,C)]
        width=.010-.001*min(1.,LOAD[w.index(t),3])
        band=np.maximum.reduce([g.ridge(p[:2],q[:2],width*C[3]/p[2],width*C[3]/q[2])
                                for p,q in zip(points,points[1:])])
        tension=min(1.,LOAD[w.index(t),3])
        # The coat and pack return the same scrape in the area of contact.
        p=points[0]
        q=points[-1]
        near=g.ridge(p[:2],q[:2],.085*C[3]/p[2],.14*C[3]/q[2])
        cloth=(.56+.24*tension)*(.44+1.16*self.dust)*(band**.73-.28*band**3)
        signal=light*(1.+.18*near)*(1.-.96*band**.15)+cloth
        return base+envelope(t)*(signal-base)

    def draw(self,t,C,light,anchor):
        if not START<t<END:return super().draw(t,C,light,anchor)
        result=self.webbing_return(t,C,light)
        mesh=Skin(C[3],C[4])
        for arm in self.joints(t):
            if max(r[1][2] for r in arm)>.115:mesh.arm(arm,t)
        mask,scatter=mesh.raster()
        # Local acoustic shadow separates the knuckles from the coat.
        shadow=blur(mask,1.45)
        strength=envelope(t)
        result*=1.-strength*np.minimum(.91,2.1*shadow)
        field=scatter*(.48+1.06*self.dust)
        field=.74*field+.26*blur(field,1.16)
        field+=.50*np.maximum(0.,mask-blur(mask,1.35))
        if t<8.91:
            from hearing import flash
            presence=sum(flash(t-s,.026,.054,.126) for s in w.hunter if 0<t-s<.42)
            voice=sum(flash(t-s,.025,.062,.19) for s in w.CALL if 0<t-s<.61)
            field*=min(.94,.69*presence+.57*voice)
        return np.maximum(0.,result*(1-.94*mask)+field)
