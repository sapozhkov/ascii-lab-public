"""A dry leaf lifts on the autumn bank, then sticks in coarse grass."""

from math import cos, exp, sin

import numpy as np

from .model import GRASS


class BankLeaf:
    def __init__(self, scene):
        self.scene = scene
        self.origin = np.array(scene.camera.on_plane((285.,1118.),GRASS)[:2])
        self.shape = np.array(((0.,-.095,0.),(.057,-.027,.014),(.046,.052,.010),
                               (0.,.105,0.),(-.046,.052,.010),(-.057,-.027,.014)))
        self.colour = np.array(((197.,109.,41.),(216.,145.,56.),(232.,166.,70.),
                                (165.,76.,33.),(206.,127.,44.),(232.,156.,54.)))

    def mesh(self, time):
        if not 13.35<=time<=22.:
            return None
        age = time-14.7
        rolling = max(0.,age)
        # Ground drag limits the travel to half a metre; the grazing arcs are
        # two short hops of the folded leaf with successively smaller lift.
        x,y = self.origin+(1.-exp(-4.1*rolling))*np.array((.54,.19))
        ground = self.scene.ground_height(x,y)
        hop = .13*abs(sin(11.2*rolling))*exp(-3.2*rolling)
        angle = 5.2*(1.-exp(-3.8*rolling))
        turn = np.array(((1.,0.,0.),(0.,cos(angle),-sin(angle)),(0.,sin(angle),cos(angle))))
        visible = min(1.,max(0.,(22.-time)/2.2))
        if visible<=0.:
            return None
        p = self.shape@turn.T*visible+np.array((x,y,ground+.080+hop))
        faces = np.stack((np.repeat(p.mean(axis=0)[None],len(p),axis=0),p,np.roll(p,-1,axis=0)),axis=1)
        return faces.astype(np.float32),self.colour,np.zeros(len(faces),np.float32)
