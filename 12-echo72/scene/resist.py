"""Projected hand of the person struggling to pull their pack free."""
import numpy as np, math, cv2
from study import dice,blur
def resistance(t):
    # Critically damped response of the free forearm to each attempt.
    def lift(age):
        x=max(0,age)*18
        return 1-(1+x)*math.exp(-x)
    return sum(lift(t-start)-lift(t-stop) for start,stop in [(9.54,10.30)])
def palm(t,C,power,light,performance=None):
    from world import pose,actors,project
    w=resistance(t)
    if w<.02:return light
    p=getattr(performance,"contact_pose",pose)(actors[0],t)
    wrist=p['l_wrist']
    towards=wrist-p['l_elbow']
    towards/=np.linalg.norm(towards)
    across=np.cross(towards,[1.,0.,0.])
    across/=np.linalg.norm(across)
    hand=np.zeros((648,540),np.uint8)
    def line(p,q,r):
        a,b=project(p,C),project(q,C)
        u,v=[tuple(np.rint(q[:2]*[4,6]).astype(int)) for q in (a,b)]
        cv2.line(hand,u,v,255,max(1,round(8*r*C[3]/a[2])),cv2.LINE_AA)
    knuckle=wrist+.082*towards
    line(p['l_elbow'],wrist,.038)
    line(wrist,knuckle,.037)
    for i,l in enumerate((.068,.088,.094,.082)):
        off=(i-1.5)*.022
        root=knuckle+off*across
        line(wrist,root,.014)
        end=root+l*(towards+off*9*across)
        line(root,end,.0098)
    line(wrist+.03*towards,wrist+.081*towards+.078*across,.014)
    m=cv2.resize(hand,(135,108),interpolation=cv2.INTER_AREA)/255
    pressed=light*(1-.98*m)+(.55*m+.72*np.maximum(0,m-blur(m,1.7)))*power*(.52+.85*dice)
    if hasattr(performance,'contact_pose'):
        # Only the rubbing contact adds the bright near-hand return.
        # The normal body silhouette remains visible after separation.
        return light+min(1.,1.5*w)*(pressed-light)
    return pressed


def response(age,k):
    u=max(0.,age)*k
    return 1-(1+u)*math.exp(-u)
def gesture(t,p):
    lift=response(t-10.36,10)
    snap=response(t-11.26,17)
    follow=response(t-11.49,12)
    blend=response(t-10.17,12)*(1-response(t-11.83,14))
    sh=p['r_shoulder']
    pitch=-.91+1.34*lift+.81*snap-1.96*follow
    sweep=-.22+2.99*snap
    def unit(pitch,yaw):
        c=math.cos(pitch)
        return np.array([-c*math.sin(yaw),math.sin(pitch),-c*math.cos(yaw)])
    elbow=sh+.278*unit(pitch,sweep)
    wrist=elbow+.249*unit(.12+1.33*lift-1.38*snap-.86*follow,.25+2.83*snap)
    for key,target in [('r_elbow',elbow),('r_wrist',wrist)]:
        p[key]=p[key]+blend*(target-p[key])
