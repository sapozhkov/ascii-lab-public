"""Darker orchard studies with different sizes of letters on the same model."""

from dataclasses import dataclass

import cv2
import numpy as np

from .orchard_grade import OrchardGrade
from .world import BARK, DISTANCE, HOUSE, LAND, REFLECTION, ROOF, SKY, TREE, WATER, smooth


@dataclass(frozen=True)
class InkStyle:
    name: str
    cell: tuple[int, int]
    exposure: tuple[float, ...]
    compact: bool = False
    quiet_slate: bool = False


STYLES = {
    'copper': InkStyle('Copper print',(10,16),(.73,.71,.83,.87,.93,.79,.87,.99,.87,.86,.94)),
    'letters': InkStyle('Large letters',(12,18),(.68,.70,.82,.88,.93,.77,.85,.99,.93,.84,.95),True),
    'dusk': InkStyle('Blue hour',(12,18),(.52,.56,.65,.76,.85,.66,.76,1.,.84,.74,.95),
                     compact=True,quiet_slate=True),
}


class OrchardInk(OrchardGrade):
    def __init__(self, style):
        self.style = style
        self.exposure = np.asarray(style.exposure,dtype=np.float32)
        self.uses_compact_glyphs = style.compact

    def texture(self, choose, glyphs, tags, light, locked, firs, waves):
        protected = glyphs
        local = cv2.GaussianBlur(light,(0,0),1.15)
        leaf = tags==TREE
        bright = leaf & (local>.39) & (light>local-.075)
        shaded = leaf & (light<local-.048)
        bark = tags==BARK
        wall = tags==HOUSE
        slate = tags==ROOF
        water = tags==WATER
        glyphs = np.where(leaf,choose('aefhknoprsuvxy'),glyphs)
        glyphs = np.where(shaded,choose('  .:rcisv'),glyphs)
        glyphs = np.where(bright,choose('BDGEKPRSaeouM'),glyphs)
        glyphs = np.where(bark,choose('HIkklYjJNMbh'),glyphs)
        glyphs = np.where(wall,choose('IHFEnrLhMktc'),glyphs)
        glyphs = np.where(wall & (light>local+.025),choose('HENFZk'),glyphs)
        glyphs = np.where(slate,choose('nrvxNV-=v'),glyphs)
        glyphs = np.where((tags==DISTANCE) & ~firs,choose('   r.vx: /^'),glyphs)
        glyphs = np.where(firs,choose('  irljv/|'),glyphs)
        glyphs = np.where(tags==LAND,choose('  i,r. c v '),glyphs)
        glyphs = np.where(tags==SKY,choose('      . r:  '),glyphs)
        glyphs = np.where(water,choose('   .-~_  :'),glyphs)
        glyphs = np.where(water & waves,choose('-~==_ -'),glyphs)
        glyphs = np.where(tags==REFLECTION,choose(' r.~_-sc '),glyphs)
        compact = None
        if self.uses_compact_glyphs:
            compact = (shaded | (bark & (light<local-.025)) | ((tags==DISTANCE)|firs) |
                       (tags==LAND) | (tags==SKY) | (water & ~waves)) & ~locked
            if self.style.quiet_slate:
                quiet_slate = slate & ~locked & (light<local+.035)
                glyphs = np.where(quiet_slate,choose('n .rxiz '),glyphs)
                compact |= quiet_slate
        return np.where(locked,protected,glyphs),compact

    def levels(self, target, separation, tags, light, waves):
        target = target*self.exposure[tags]
        leaf = tags==TREE
        bark = tags==BARK
        depth = cv2.GaussianBlur(light,(0,0),1.15)
        shadow = smooth((depth-light-.018)/.085)
        target -= .022*shadow*(leaf|bark)
        target += .027*leaf*smooth((light-.34)/.22)
        separation -= .16*shadow*leaf
        separation *= np.where(tags==SKY,.62,np.where(tags==LAND,.53,1.))
        separation *= np.where(tags==DISTANCE,.76,np.where(tags==REFLECTION,.84,1.))
        separation *= np.where(tags==ROOF,.83,np.where(tags==WATER,.74,1.))
        separation += .15*waves+.025*bark
        return target,separation


class OrchardSceneryInk(OrchardGrade):
    """Keep architectural strokes and make the landscape's letters follow light."""

    exposure = np.array((.69,.78,.88,.90,.99,.81,.92,1.,.96,.86,.96),np.float32)

    def texture(self, choose, glyphs, tags, light, locked, firs, waves):
        original = glyphs
        local = cv2.GaussianBlur(light,(0,0),1.05)
        turf = tags==LAND
        grass_tops = turf & (light>local+.012)
        water = tags==WATER
        stone = (tags==DISTANCE) & ~firs
        leaf = tags==TREE
        highlights = leaf & (light>.38)
        shadow = leaf & (light<.23)

        glyphs = np.where(tags==SKY,choose('    . i r e   c '),glyphs)
        glyphs = np.where(turf,choose('   riensavcj.,'),glyphs)
        glyphs = np.where(grass_tops,choose('abnrvceiksw'),glyphs)
        glyphs = np.where(firs,choose('  iwlrnjyv/|'),glyphs)
        glyphs = np.where(stone,choose(' . rxavn^/tz.'),glyphs)
        glyphs = np.where(stone & (light>local+.026),choose('/NKMVxrva'),glyphs)
        glyphs = np.where(water,choose('   unrvcs~.- '),glyphs)
        glyphs = np.where(water & waves,choose('~==-nsuvrz'),glyphs)
        glyphs = np.where(tags==REFLECTION,choose('  zrenus~_-.'),glyphs)
        glyphs = np.where(leaf,choose('aeonlrcsukhv'),glyphs)
        glyphs = np.where(shadow,choose('   .lnri;v'),glyphs)
        glyphs = np.where(highlights,choose('aOoRBDMExsh'),glyphs)
        return np.where(locked,original,glyphs),None

    def levels(self, target, separation, tags, light, waves):
        leaf = tags==TREE
        sun = smooth((light-.12)/.39)
        target = target*self.exposure[tags]
        target = np.where(leaf,.022+1.05*light+.038*sun,target)
        separation = np.where(leaf,.24+.40*sun,separation)
        separation *= np.where(tags==SKY,.78,np.where(tags==LAND,.67,1.))
        separation *= np.where(tags==WATER,.75,1.)
        separation += .04*waves
        return target,separation
