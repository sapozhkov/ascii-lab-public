"""Echoes from torn cloth, forearm, palm and digits. All radii in metres."""
import numpy as np
import cv2
from grip08 import unit
from body14 import draw
from study import blur, dice

T=np.linspace(0.,2*np.pi,33)[None,:,None]
CS,SN=np.cos(T),np.sin(T)
UP=np.array([0.,1.,0.])


def turn(points,angle):
    c,s=np.cos(angle),np.sin(angle)
    return np.asarray(points)@np.array([[1,0,0],[0,c,-s],[0,s,c]])


def project(points,f,cy,pitch):
    points=turn(points,pitch)
    d=np.maximum(.045,points[...,2])
    return np.stack([68+f*points[...,0]/d,cy-.665*f*points[...,1]/d],-1)


class Skin:
    def __init__(self,f,cy,pitch=0.):
        self.f=f
        self.cy=cy
        self.pitch=pitch
        self.parts=[]

    def segment(self,a,b,across,profile,ratio=1.,kind='skin',phase=0.):
        d=b-a
        ray=unit(d)
        y=unit(np.cross(ray,across))
        if y@y<.5:y=unit(np.cross(ray,UP))
        x=np.cross(y,ray)
        u,r,albedo=np.asarray(profile).T[:, :,None,None]
        edge=CS*x+SN*y
        local=np.sin(3*T+u*5)+.43*np.sin(7*T-8*u)
        noise=1.+.024*local
        if kind=='cloth':
            # Loose shirt ends at the elbow. The frayed lip is part of
            # the same mesh. Its folds compress on the inside of the joint.
            kink=4*T-4*u+.54*np.sin(T*3+phase)
            grain=np.sin(29*u+2.5*CS+np.sin(5*T))
            noise=1.+.092*np.sin(kink)+.041*grain+.025*np.sin(11*T+u)
            fold=.62*np.sin(T*4+.7*np.cos(T)+phase+u*3)+.38*np.cos(7*T-2*u)
            if np.max(u)<.5:
                # The near flap of the torn shirt hangs past the rolled
                # seam. A scalloped cut follows the yarn, not a circular band.
                lip=np.clip((u+.04)/.317,0,1)
                tooth=np.maximum(0.,np.sin(5*T-1.2))**6
                fringe=lip**2*(.068+.082*local+.087*tooth+.035*np.sin(15*T))
                noise+=.14*fold+.04*np.cos(T*11+u*5)
            else:
                fringe=(.089*local+.042*np.sin(11*T)+.017*np.sin(15*T))*u**4
            u=u+fringe
            albedo=albedo*np.maximum(.07,.94+.19*grain+.20*np.sin(kink)+.69*fold)
        elif kind=='fore':
            noise+=.034*np.sin(4*T+u*3)+.029*np.cos(T*8-u*2)
            albedo=albedo*(.92+.21*np.cos(5*T-2*u)+.16*np.sin(8*T+3*u))
        elif kind=='palm':
            noise+=.046*np.cos(8*T+u)
            albedo=albedo*(1+.18*np.cos(10*T))
        q=a+u*d+r*noise*(x*CS+y*SN*ratio)
        self.parts.append((q,np.broadcast_to(edge,q.shape),np.broadcast_to(albedo,q[:,:,:1].shape)))

    def arm(self,rods,t=0.):
        shoulder,elbow=rods[-1][:2]
        wrist,hand=rods[1][:2]
        across=unit(rods[14][1]-rods[2][1])
        palm=unit(hand-wrist)
        fore=unit(wrist-elbow)
        upper=unit(elbow-shoulder)
        pole=unit(np.cross(upper,fore))
        bend=1.-upper@fore
        normal=unit(np.cross(palm,across))
        if normal@wrist>0:normal=-normal
        # Upper arm, rolled cloth and its exposed return seam. The loose
        # section just below the elbow is foreshortened as the forearm bends.
        self.segment(shoulder,elbow,pole,[(0,.066,.38),(.41,.057,.44),(.77,.049,.55),
            (.95,.043,.62),(1,.041,.5),(1.09,.013,.3)])
        self.segment(shoulder,elbow,pole,[(0,.087,.21),(.32,.078,.37),(.55,.076,.54),
            (.65,.062,.18),(.72,.08,.67),(.79,.069,.33),(.84,.081,.65),(.90,.064,.22),
            (.96,.069,.64),(.98,.052,.24)],.95,'cloth',bend)
        self.segment(elbow,wrist,across,[(-.11,.012,.25),(-.07,.036,.45),(.02,.044,.45),
            (.16,.051,.58),(.25,.050,.63),(.47,.043,.62),(.66,.034,.6),(.84,.028,.44),
            (.92,.031,.64),(.96,.031,.54),(1.04,.026,.35)],.89,'fore')
        # The folded edge catches on the biceps and the fabric bunches
        # across the proximal forearm. No rigid cylinder from wrist to elbow.
        self.segment(elbow,wrist,pole,[(-.22,.043,.24),(-.12,.065,.59),(-.06,.068,.48),
            (.015,.064,.37),(.07,.074,.74),(.155,.059,.39),(.21,.068,.76),
            (.264,.063,.52),(.277,.048,.14)],.95,'cloth',bend+.2)
        # Raised extensors track the forearm. Knuckles sit on the individual
        # metacarpal rays and remain distinct even in the closed fist.
        self.segment(wrist,hand,across,[(-.16,.016,.38),(-.09,.03,.49),(.15,.034,.57),
            (.55,.044,.55),(.86,.045,.64),(1,.041,.50),(1.09,.022,.38)],.54,'palm')
        for i,j in enumerate([2,6,10,14]):
            base=rods[j][1]
            tendon=wrist+.013*normal+.44*(base-hand)
            self.segment(tendon,base+.010*normal,across,[(0,.004,.44),(.52,.007,.84),(.86,.009,.73),
                      (1.,.011,1.12),(1.10,.004,.68)],.8)
            for k in range(1,4):
                p,q,r,s=rods[j+k]
                self.segment(p,q,across,[(-.32,.42*r,.46),(-.13,1.03*r,.8),(.05,1.05*r,.95),
                                         (.35,.99*r,.75),(.82,s,.64),(1.04,.93*s,.83),(1.24,.4*s,.62)])
        for p,q,r,s in rods[18:20]:
            self.segment(p,q,palm,[(-.18,.45*r,.3),(0,r,.68),(.46,.91*r,.78),(.91,s,.69),(1.1,.8*s,.86),(1.19,.22*s,.52)])

    def raster(self):
        if not self.parts:return np.zeros_like(dice),np.zeros_like(dice)
        pts,norm,gain=map(np.concatenate,zip(*self.parts))
        pos=turn(pts,self.pitch)
        normal=turn(norm,self.pitch)
        depth=pos[:,:,2]
        valid=depth>.028
        z=np.maximum(.03,depth)
        x=68+self.f*pos[:,:,0]/z
        y=self.cy-.665*self.f*pos[:,:,1]/z
        view=pos/np.maximum(.01,np.linalg.norm(pos,axis=2,keepdims=True))
        mu=np.abs((view*normal).sum(axis=-1))
        ret=(.23+.55*mu**2+.63*(1-mu)**3)*gain[:,:,0]
        ret*=np.clip(.84+.43*normal[:,:,1]-.27*normal[:,:,0],.32,1.42)
        vertices=np.stack([4*x-.5,6*y-.5,np.where(valid,1/z,-1000.),ret,np.ones_like(z),z],-1).astype('f')
        buf=np.zeros((648,540),'f')
        pix=np.zeros((648,540,3),'f')
        i=0
        for q,_,_ in self.parts:
            draw(vertices[i:i+len(q)],vertices.shape[1],len(q),pix,buf,540,648)
            i+=len(q)
        echo,mask,range_sum=cv2.split(cv2.resize(pix,(135,108),interpolation=cv2.INTER_AREA))
        dist=range_sum/np.maximum(.001,mask)
        # Accentuate surface breaks at overlapping fingers, the rolled hem
        # and the elbow rather than outlining each bone.
        far=cv2.dilate(dist,np.ones((3,3),'uint8'))
        edge=mask*np.clip((far-dist-.009)/.042,0.,1.)
        rim=np.maximum(0.,mask-blur(mask,1.1))
        signal=echo+.25*edge+.94*rim+.53*(echo-blur(echo,.92))
        return mask,np.maximum(0,signal)
