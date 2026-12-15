"""Sprint in the existing first-person shot. One contact clock for echoes and audio."""
import numpy as np
from body14 import w
from study import box, blur
from probe_run15 import Echo
from drive16 import Drive
from effort16 import Effort



class Sprint(Echo):
    def __init__(self):
        super().__init__()
        self.original=Echo()
        self.drive=Drive(self.original)
        self.steps=self.drive.steps
        self.effort={a.name:Effort(a,self.drive) for a in w.actors}

    def pose(self,a,t):
        p=self.drive.pose(a,t)
        return self.effort[a.name].pose(t,p)

    def scatter(self,a,t,p,scale,level,silhouette,grains,step,strength,amp,loop):
        echo,mask,bits=super().scatter(a,t,p,scale,level,silhouette,grains,step,strength,amp,loop)
        effort=self.drive.state(a,t).weight
        if effort:
            # A broken, local return on the moving sleeve and elbow. Never
            # draw outside the visible surface or light the far arm through the pack.
            focus=np.zeros_like(echo)
            for k in ('l_','r_'):
                for joint in (p[k+'elbow'],p[k+'wrist'],.5*(p[k+'elbow']+p[k+'wrist'])):
                    near=np.clip((p['shoulder'][2]+.18-joint[2])/.25,0.,1.)
                    focus=np.maximum(focus,near*box(*joint[:2],.106*scale,.074*scale))
            coat=blur(silhouette,.94)
            echo+=effort*(.49*focus+.10*box(*p['shoulder'][:2],.28*scale,.16*scale))*coat*(.2+1.75*self.dust)
        return echo,mask,bits

    def response(self,a,t,C,shape,p,level,grains,amp,feet,step,strength):
        level,grains,amp,feet=super().response(a,t,C,shape,p,level,grains,amp,feet,step,strength)
        # The lead foot slaps the floor during the push. Let it sound
        # briefly through the dark gap between successive calls.
        effort=self.drive.state(a,t).weight
        if effort>0:
            amp=max(amp,(.48+.36*effort)*step,effort*(.77*step+.69*strength))
        return level,grains,amp,feet
