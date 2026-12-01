"""Daylight palette measured in E.png, indexed by the model's own lighting."""

import numpy as np

from .orchard_grade import LUMA
from .world import BARK, DISTANCE, HOUSE, LAND, REFLECTION, ROOF, SKY, TREE, WATER, WINDOW, WINDOW_REFLECTION


# Stops are model luminance (0–255) and reference RGB, darkest to lightest.
# Broad areas use paired 1.5/10/50/90/98.5 percentiles on the 108 x 81 grid.
ROCK, APPLE = 11,12
RAMPS = {
    SKY: ((126,137,156,176,190),((103,145,195),(109,150,199),(128,165,210),(154,183,219),(173,196,226)),12),
    LAND: ((54,65,100,141,159),((65,59,32),(72,75,30),(97,96,35),(119,117,44),(127,128,49)),49),
    DISTANCE: ((30,36,43,69,114),((22,35,32),(27,41,41),(34,50,47),(47,63,60),(66,78,76)),32),
    HOUSE: ((46,62,75,120,131),((35,25,16),(48,36,25),(82,68,55),(118,107,95),(127,117,104)),65),
    TREE: ((29,40,64,95,123),((55,35,16),(68,45,21),(113,72,33),(157,103,43),(190,130,60)),66),
    WATER: ((45,63,77,91,100),((24,42,41),(31,48,46),(53,80,93),(75,100,123),(83,107,131)),38),
    ROOF: ((48,62,73,86,104),((45,50,56),(57,62,71),(68,73,81),(78,82,91),(94,97,105)),54),
    WINDOW: ((140,165,188,205,227),((153,94,36),(194,127,51),(233,166,77),(255,194,98),(255,221,145)),64),
    BARK: ((37,41,64,77,91),((36,32,17),(44,38,18),(63,57,39),(106,86,56),(119,92,64)),62),
    REFLECTION: ((42,47,57,69,77),((34,41,36),(41,46,40),(75,67,47),(90,83,64),(107,99,85)),39),
    WINDOW_REFLECTION: ((56,75,99,127,155),((77,65,40),(106,83,45),(143,102,49),(191,134,65),(228,166,90)),55),
    ROCK: ((64,77,102,130,147),((61,91,115),(68,102,133),(79,111,142),(110,137,167),(121,141,173)),46),
    APPLE: ((35,53,70,89,110),((72,36,17),(103,45,20),(143,60,24),(175,82,29),(197,106,43)),63),
}


def reference_inks(colour, tags, rock, apples, coverage):
    material = tags.copy()
    material[rock] = ROCK
    material[apples] = APPLE
    light = (colour*LUMA).sum(axis=-1)
    target = np.empty_like(colour)
    paper = np.empty_like(colour)
    height = np.broadcast_to(np.linspace(0.,1.,tags.shape[0])[:,None], tags.shape)
    # The glyph covers only part of a cell. Fit the perceived mean, while
    # letting ink carry more relief than paper. The base remains quiet in sky.
    for tag,(stops,pigments,contrast) in RAMPS.items():
        take = material==tag
        ramp = np.asarray(pigments)
        tone = np.stack([np.interp(light[take],stops,c) for c in ramp.T],axis=-1)
        if tag in (TREE,LAND,REFLECTION):
            # Retain small modelled hue changes, e.g. leaf litter and the warm mirror.
            chroma = colour[take]-light[take,None]
            tone += .42*(chroma-(ramp[2]-ramp[2]@LUMA))
        if tag == SKY:
            # Atmospheric light increases toward the horizon. Keep the
            # softer lateral variation from the scene's own sky lighting.
            horizon = np.stack([np.interp(height[take], (0.,.07,.15,.25,.33), c)
                                for c in ((105,115,131,153,176),
                                          (147,155,167,183,197),
                                          (197,204,212,220,226))], axis=-1)
            tone = .20*tone+.80*horizon
        if tag == REFLECTION:
            # The water shader adds a cyan cast to the mirror. Recover the
            # copper hues only where the reflected light is already warm.
            warmth = np.clip((colour[take,0]-colour[take,2]+13.)/18.,0.,1.)
            tone += warmth[:,None]*(29.,7.,-13.)
        target[take] = tone
        relief = .09 if tag == SKY else .30
        paper[take] = tone + relief*(ramp[2]-tone) - coverage[take,None]*contrast
    paper = np.clip(paper,0,255)
    ink = np.clip(paper+(target-paper)/np.maximum(coverage[...,None],.10),0,255)
    return paper,ink
