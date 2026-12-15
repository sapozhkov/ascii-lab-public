"""#72. Body catches up to the pull. A second hand reaches just before the flash."""
import math
import numpy as np
from hand20 import Runner as Previous, LOAD, w, h, g
from hearing import flash

BEGIN=11.34


def reaction():
    # Responses to the force on the strap. The feet and the pelvis keep
    # moving with the old stride. Chest and neck have different inertia.
    q=np.zeros(2)
    dq=q.copy()
    k=np.array([24.,25.])
    samples=[]
    for _,bag,_,tension in LOAD:
        target=np.array([.58*tension+.42*bag,q[0]])
        dq+=w.dt*(k*k*(target-q)-k*np.array([1.42,1.35])*dq)
        q+=w.dt*dq
        samples.append(q.copy())
    return np.array(samples)


DRIVE=reaction()


def yield_at_knees(p,drop):
    # Solve toward the original knee poles. The heavy runner's feet
    # continue their planted or airborne stride without a translation.
    out=p.copy()
    for key,v in p.items():
        if key.split('_')[-1] not in ('ankle','heel','toe','knee'):
            out[key]=v+drop
    for side in ('l_','r_'):
        old,knee,foot=[p[side+k] for k in ('hip','knee','ankle')]
        thigh=np.linalg.norm(old-knee)
        shin=np.linalg.norm(foot-knee)
        hip=old+drop
        d=np.linalg.norm(foot-hip)
        ray=(foot-hip)/d
        pole=knee-old
        pole=g.unit(pole-ray*(ray@pole))
        along=(d*d+thigh*thigh-shin*shin)/(2*d)
        out[side+'knee']=hip+ray*along+pole*math.sqrt(max(0.,thigh**2-along**2))
    return out


def tilt(x,z):
    # Z turns the chest towards the listener (-X), X towards the pulling
    # side (+Z). Pivot in world space, independent of the camera pan.
    c,s=math.cos(x),math.sin(x)
    a,b=math.cos(z),math.sin(z)
    return np.array([[a,-b,0.],[c*b,c*a,-s],[s*b,s*a,c]])


def reach(t,shoulder,target):
    # Extend from the low guard. The shoulder leads, the elbow unfolds
    # and the wrist follows the moving shoulder seam. No second contact.
    age=t-BEGIN
    lift=g.step(age,8.3)
    open_hand=g.step(age-.086,11.5)
    extend=g.step(age-.085,7.9)
    s=shoulder+lift*np.array([-.017,.026,.047])
    low=s+np.array([.010,-.436,.221])
    aim=target+np.array([.139,-.060,-.163])
    wrist=low+(aim-low)*np.array([extend,lift,lift])
    ray=g.unit(wrist-s)
    d=min(h.UPPER+h.FORE-.012,np.linalg.norm(wrist-s))
    wrist=s+d*ray
    pole=np.array([.64,-.88,-.22])
    bend=g.unit(pole-ray*(ray@pole))
    m=(h.UPPER**2-h.FORE**2+d*d)/(2*d)
    elbow=s+ray*m+bend*math.sqrt(h.UPPER**2-m*m)
    fore=g.unit(wrist-elbow)
    palm=g.unit(fore+open_hand*np.array([-.184,.14,-.23]))
    # A knuckle axis stays well defined when the fingers aim directly
    # along the view. The right thumb remains on the viewer's left.
    lateral=np.array([.76,.65,.15])
    across=g.unit(lateral-(lateral@palm)*palm)
    normal=np.cross(across,palm)
    knuckle=wrist+.094*palm
    rods=[(elbow,wrist,.038,.029),(wrist,knuckle,.029,.032)]
    radii=(.0115,.0098,.0084,.0063)
    for j,(off,length) in enumerate(zip(g.OFFSETS,g.LENGTHS)):
        base=knuckle+off*across+(1-length/.096)*(.006*palm+.028*normal)
        rods.append((wrist,base,.023,.014))
        unfurl=g.step(age-.023-.011*j,13.2)
        flex=np.radians([6.+2*j,13.+2*j,5.])+(1.-unfurl)*np.radians([25.,43.,19.])
        for i,angle in enumerate(np.cumsum(flex)):
            axis=g.unit(palm*math.cos(angle)+normal*math.sin(angle)+off*(2+8.5*unfurl)*across)
            tip=base+axis*length*(.46,.30,.24)[i]
            rods.append((base,tip,radii[i],radii[i+1]))
            base=tip
    base=wrist+.036*palm-.019*across
    for i,(length,r,sr) in enumerate([(.047,.021,.014),(.041,.014,.009)]):
        direction=g.unit((.78-.2*open_hand)*palm-(.35+.55*open_hand-.27*i)*across+.38*normal)
        tip=base+length*direction
        rods.append((base,tip,r,sr))
        base=tip
    return rods+[(s,elbow,.052,.038)]


class Runner(Previous):
    def __init__(self):
        super().__init__()
        # Pitch of the skull about its own centre, after the collar moves.
        self.states['heavy'][:len(DRIVE),2]-=.40*DRIVE[:,1]

    def pose(self,a,t):
        p=super().pose(a,t)
        if a.name!='heavy' or not g.CONTACT<t<10.45:return p
        chest,head=DRIVE[w.index(t)]
        rot=tilt(.353*chest,.260*chest)
        neck=tilt(.627*head,.56*head)
        hip=p['hip']
        base=hip+rot@(p['shoulder']-hip)
        result=p.copy()
        for key,v in p.items():
            if key in ('neck','head'):
                result[key]=base+neck@(v-p['shoulder'])
            elif key.split('_')[-1] in ('shoulder','elbow','wrist','palm'):
                result[key]=hip+rot@(v-hip)
        return yield_at_knees(result,np.array([0.,-.061*head,0.]))

    def rig(self,a,t,C):
        rig=super().rig(a,t,C)
        if a.name!='heavy' or not 8.86<t<10.45:return rig
        top,axis,n,r,size,root,loop,seam,tug=rig
        chest,head=DRIVE[w.index(t)]
        # Grip the shoulder run nearer its buckle. Under tension, the loose
        # section draws the pack in instead of stretching across the frame.
        hold=g.step(t-8.86,20.)*(1.-g.step(t-9.57,13.))
        seam=seam-.086*hold*r
        hip=super().pose(a,t)['hip']
        rot=tilt(.353*chest,.260*chest)
        drop=np.array([0.,-.061*head,0.])
        top,root,loop,seam=[hip+rot@(q-hip)+drop for q in (top,root,loop,seam)]
        # The taut run is drawn toward the hunter's left shoulder.
        # It does not rotate as a rigid part of the jacket.
        pull,bag,twist,_=LOAD[w.index(t)]
        delta=loop-root
        force=g.unit(np.array([-.96,.023,.255]))
        brace=g.step(t-9.29,17.)*(1.-g.step(t-9.57,14.))
        load=min(1.,.29*pull+.52*bag+.53*twist+.62*head+.59*brace)
        tightened=g.unit((1.-load)*g.unit(delta)+load*force)
        limit=min(.24,np.linalg.norm(delta))
        loop=loop+hold*(root+limit*tightened-loop)
        # Gather the free seam on the cloth panel rather than extending
        # the short tail of the strap under the palm.
        seam=seam+hold*max(0.,np.linalg.norm(loop-seam)-.165)*g.unit(loop-seam)
        return top,rot@axis,rot@n,rot@r,size,root,loop,seam,tug

    def joints(self,t):
        arms=super().joints(t)
        if BEGIN<t<12.0:
            C=h.cam(t)
            seam=self.pose(w.actors[0],t)['l_shoulder']
            target=h.metric(w.project(seam,C),C)
            arms.append(reach(t,self.right.shoulder(t,C)[0],target))
        return arms

    @staticmethod
    def visibility(t,power):
        power=Previous.visibility(t,power)
        if BEGIN<t<w.RING+.08:
            power=max(power,.86*flash(t-11.28,.045,.28,.36))
        return power

    def response(self,a,t,C,shape,p,level,grains,amp,feet,step,strength):
        level,grains,amp,feet=super().response(a,t,C,shape,p,level,grains,amp,feet,step,strength)
        if a.name=='heavy' and BEGIN<t<w.RING+.08:
            amp=max(amp,.45*flash(t-BEGIN,.10,.24,.25))
        return level,grains,amp,feet

    def scatter(self,a,t,p,scale,level,silhouette,grains,step,strength,amp,loop):
        echo,mask,bits=super().scatter(a,t,p,scale,level,silhouette,grains,step,strength,amp,loop)
        if a.name=='heavy' and BEGIN<t<w.RING+.08:
            zone=g.ridge(p['l_shoulder'][:2],p['head'][:2],.19*scale,.12*scale)
            echo+=zone*level*(.40+.78*self.dust)*flash(t-BEGIN,.10,.30,.28)
        return echo,mask,bits
