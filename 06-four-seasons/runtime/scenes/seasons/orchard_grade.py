"""Daylight color for the orchard. Use the scene's own shading for both ink and paper."""

import numpy as np

from .world import BARK, DISTANCE, LAND, REFLECTION, ROOF, SKY, TREE, WATER, WINDOW, WINDOW_REFLECTION, smooth


LUMA = np.array((.2126,.7152,.0722),np.float32)
PIGMENTS = np.array((
    (126,163,214),(148,146,53),(87,114,155),(144,100,58),(199,108,32),
    (61,103,135),(112,127,151),(255,195,78),(151,115,74),(77,116,142),
    (253,168,53),
),np.float32)/255

# Targets are cell-mean luminance. Contrast specifies the difference between
# the glyph and the surface behind it, independently of that mean.
LIFT = np.array((.218,.190,.035,.063,.013,.126,.079,.220,.024,.064,.107),np.float32)
GAIN = np.array((.69,.70,.92,.95,.95,.79,.93,.82,.86,.91,.88),np.float32)
CONTRAST = np.array((-.105,.43,.31,.59,.55,.40,.55,.43,.59,.40,.49),np.float32)


class OrchardGrade:
    uses_compact_glyphs = False

    def texture(self, choose, glyphs, tags, light, locked, firs, waves):
        return glyphs,None

    def levels(self, target, separation, tags, light, waves):
        return target,separation

    @staticmethod
    def fruit(rgb, labels):
        r,g,b = np.moveaxis(rgb,-1,0)
        return (labels==TREE) & (r>1.79*g) & (b>.54*g) & (r>79.)

    @staticmethod
    def color(light, chroma):
        high = np.maximum(chroma.max(axis=-1),1e-5)
        low = np.maximum(-chroma.min(axis=-1),1e-5)
        fit = np.minimum(1.,np.minimum((1-light)/high,light/low))
        return light[...,None]+chroma*fit[...,None]

    def __call__(self, rgb, tags, firs, waves, fruit, coverage):
        color = rgb/255
        light = color@LUMA
        highlights = (tags==TREE)*smooth((light-.26)/.43)
        target = LIFT[tags]+GAIN[tags]*light+.105*highlights
        target += .048*waves-.043*firs+.07*fruit
        separation = CONTRAST[tags]+.24*waves-.09*firs
        target,separation = self.levels(target,separation,tags,light,waves)
        target = np.clip(target,.057,.91)
        paper_light = np.clip(target-coverage*separation,.035,.925)
        ink_light = np.clip(paper_light+separation,.045,.995)

        tint = PIGMENTS[tags].copy()
        tint[firs] = (.155,.29,.262)
        tint[fruit] = (.83,.19,.13)
        amber = (tags==REFLECTION) & (rgb[...,0]>1.15*rgb[...,2])
        tint[amber] = (.53,.38,.23)
        chroma = .59*(color-light[...,None])+.41*(tint-(tint@LUMA)[...,None])
        paper = self.color(paper_light,.94*chroma)
        tint_strength = 1.19-.49*smooth((ink_light-.62)/.38)
        ink = self.color(ink_light,chroma*tint_strength[...,None])
        return 255*paper,255*(ink-paper)
