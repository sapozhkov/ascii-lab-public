"""Dorsal wrist, palm heel and fingertip returns, only in the bracing shot."""
import numpy as np
import skin18
import support18
from skin18 import CS,SN,unit,UP
from hearing import flash


class Skin(skin18.Skin):
    def arm(self,rods,t=0.):
        # Keep the shirt, elbow, extensor ridges and phalanges of the approved hand.
        super().arm(rods,t)
        elbow,wrist=rods[0][:2]
        palm=unit(rods[1][1]-wrist)
        fore=unit(wrist-elbow)
        lateral=unit(rods[14][1]-rods[2][1])
        lateral=unit(lateral-palm*(palm@lateral))
        self.parts.pop(4) # flat palm
        self.parts.pop(2) # separate forearm
        # One continuous tube from elbow through both styloids to knuckles.
        # Ring normals follow the joint instead of two intersecting end caps.
        curve=np.array([
            [-.306,0,.027,.025,.37],[-.283,0,.043,.039,.48],
            [-.240,0,.051,.045,.59],[-.210,0,.050,.042,.61],
            [-.156,0,.043,.035,.57],[-.094,0,.035,.030,.53],
            [-.057,0,.030,.026,.50],[-.034,0,.029,.023,.45],
            [-.019,0,.031,.025,.59],[-.008,.002,.032,.024,.57],
            [-.002,.008,.031,.022,.54],[0,.019,.034,.022,.55],
            [0,.037,.040,.023,.57],[0,.057,.043,.022,.59],
            [0,.071,.045,.019,.57],[0,.081,.042,.017,.54],
            [0,.090,.032,.013,.61],[0,.097,.015,.010,.52],[0,.099,.003,.003,.37]])
        u,v,a,b,g=curve.T
        centres=wrist+u[:,None]*fore+v[:,None]*palm
        dirs=np.gradient(centres,axis=0)
        dirs/=np.linalg.norm(dirs,axis=1)[:,None]
        rise=np.cross(dirs,lateral)
        rise/=np.linalg.norm(rise,axis=1)[:,None]
        across=np.cross(rise,dirs)
        normal=CS*across[:,None]+SN*rise[:,None]
        arc=a[:,None,None]*CS*across[:,None]+b[:,None,None]*SN*rise[:,None]
        surface=centres[:,None]+arc*(1+.026*np.sin(6*skin18.T+18*u[:,None,None]))
        # Flesh below the wrist and at the metacarpal heads bears on the slab.
        # Deform only the skin and cuff. The solver owns all joint positions.
        pad=np.interp(u+v,[-.03,-.008,.002,.018,.042,.06,.074,.096],
                      [0,.007,.010,.008,.003,.005,.005,0])
        inward=np.maximum(0.,-normal[:,:,1])
        surface[:,:,1]-=pad[:,None]*inward**2
        self.parts.append((surface,normal,g[:,None,None]*(.94+.1*np.cos(5*skin18.T))))
        # The thumb metacarpal is embedded in the thenar mound. The
        # two shorter links project from this web rather than the wrist.
        root,ip=rods[18][:2]
        self.segment(.64*wrist+.36*root,ip,lateral,
                     [(0,.013,.41),(.29,.021,.51),(.5,.022,.54),(.75,.018,.64),(1,.011,.62)],.85)
        self.segment(rods[2][1]-.019*palm,root+.48*(ip-root),palm,
                     [(0,.014,.52),(.35,.013,.47),(.68,.012,.46),(1,.013,.55)],.77)
        for j in (5,9,13,17,19):
            p,q,r,s=rods[j]
            self.segment(p,q,lateral,[(.64,s,.73),(.88,1.03*s,.87),(1.,.94*s,.98),
                                        (1.12,.71*s,.8),(1.20,.16*s,.51)],.88)
        ground=-support18.state(t)['height']
        for xyz,_,_ in self.parts:
            xyz[:,:,1]=np.maximum(ground,xyz[:,:,1])
        self.t=t

    def raster(self):
        mask,light=super().raster()
        # The closer hand is picked out by the fading stumble and glass.
        # Fade back to the original strength before the first palm hits.
        approach=flash(self.t-12.19,.070,.223,.044)
        return mask,light*(1+1.84*approach)
