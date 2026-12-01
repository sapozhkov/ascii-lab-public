"""Large-scale values and sparse contour strokes for the straight-row orchard."""

import cv2
import numpy as np

from .orchard_grade import LUMA, OrchardGrade
from .render_peninsula import WATER_TAGS
from .world import BARK, DISTANCE, HOUSE, LAND, REFLECTION, ROOF, SKY, TREE, WATER, WINDOW, smooth


MATTE = np.array((96.,111.,122.),np.float32)


class OrchardClarity:
    def __init__(self, world, camera):
        self.camera = camera
        _,depth,labels = world.base
        # Visible forest distance survives overlapping stands and their clearings.
        forest = (labels==DISTANCE) & ~world.mountain_mask() & (depth>0.)
        y = np.divide(world.ray_y,depth,out=np.zeros_like(depth),where=forest)
        # The planted spruce stands end at 70 m. Farther surfaces are
        # the wooded foothills in shadow below the rock face.
        stands = 1.-smooth((y-54.)/17.)
        self.air = self.weighted_cells(smooth((y-25.)/40.)*stands,forest)
        ground = (labels==LAND) & (depth>0.)
        x = world.ray_x[ground]/depth[ground]
        y = world.ray_y[ground]/depth[ground]
        above_water = np.zeros_like(depth)
        above_water[ground] = world.scene.ground_height(x,y)
        self.turf = self.weighted_cells(smooth(above_water/.32),ground)

    def weighted_cells(self, quantity, visible):
        weight = self.camera.cells(visible.astype(np.float32))
        total = self.camera.cells((visible*quantity).astype(np.float32))
        return total/np.maximum(weight,.001)

    def strokes(self, glyphs, source, light, tags, coverage, rock):
        rim,coherent,_ = self.camera.contours((source*LUMA).sum(axis=-1)/255.,light/255.)
        pick = self.camera.positions
        wet = coverage[list(WATER_TAGS)].sum(axis=0)
        edge = np.ones((3,3),np.uint8)
        near_water = cv2.dilate(wet,edge)>.52
        near_sky = cv2.dilate(coverage[SKY],edge)>.48
        near_wood = cv2.dilate(coverage[HOUSE]+coverage[ROOF],edge)>.46
        roof = (tags==ROOF) & (coverage[ROOF]<.91)
        timber = (tags==HOUSE) & near_wood & (coverage[ROOF]>.11)
        limbs = (tags==BARK) & (coverage[BARK]<.86)
        crest = rock & near_sky
        shore = (tags==LAND) & near_water & (wet>.06)
        mark = coherent & ((roof|timber|limbs)&(pick%4!=0) | (crest|shore)&(pick%3!=0))
        glyphs[mark] = rim[mark]

    def inks(self, paper, ink, before, after, tags, rock):
        # Keep the mean of a cell independent of the area of a slash or letter.
        target = paper+before[...,None]*(ink-paper)
        value = (target*LUMA).sum(axis=-1)
        small = cv2.GaussianBlur(value,(0,0),.82)
        wide = cv2.GaussianBlur(value,(0,0),4.0)
        planes = np.clip(.43*(small-wide),-15.,15.)
        sky = tags==SKY
        water = np.isin(tags,WATER_TAGS)
        forest = (tags==DISTANCE)&~rock
        planes = np.where(sky,0.,np.where(water,.34*planes,planes))
        planes += forest*(-4.+28.*self.air)
        planes += (tags==LAND)*(-10.+16.*self.turf)
        planes += (tags==BARK)*5.
        planes = np.where(tags==WINDOW,0.,planes)
        # Move along the current reference hue. Avoid lifting already hot cells.
        target += planes[...,None]*np.clip(target/np.maximum(value[...,None],1.),.72,1.24)
        # Reduce the repeating horizontal seams in sky, water and the far woods
        # without changing the face, baseline or the mean value of their type.
        gain = np.select((sky,water,forest,tags==LAND,tags==TREE),(.56,.64,.61,.74,.85),default=.93)
        difference = (ink-paper)*gain[...,None]
        paper = np.clip(target-after[...,None]*difference,0.,255.)
        return paper,np.clip(paper+difference,0.,255.)

    def matte_inks(self, paper, ink, area, tags, rock, flat):
        target = paper+area[...,None]*(ink-paper)
        value = (target*LUMA).sum(axis=-1)
        # Both dark and light marks print on cool mid-value stock. The deepest
        # forest ink stays coloured and the lit copper leaves retain room above it.
        light = np.interp(value,(12,37,61,93,125,158,189,225),
                                (9,21,46,89,142,180,207,237))
        light += (tags==TREE)*9.*smooth((value-47.)/64.)
        light += (tags==BARK)*22.*smooth((value-48.)/50.)
        light += (tags==HOUSE)*13.*smooth((value-51.)/60.)
        roof = tags==ROOF
        light[roof] = np.interp(value[roof],(45,60,70,77,90),(26,42,76,110,145))
        light[rock] = np.interp(value[rock],(42,75,93,115,141,160),(17,38,55,85,128,147))
        chroma = 1.48*(target-value[...,None])
        # Cool spruces behind the warm-lit timber. Confine the shift to the
        # grove around the building and trunk, below the mountain skyline.
        timber = np.isin(tags,(BARK,HOUSE,ROOF))
        distance = cv2.distanceTransform((~timber).astype(np.uint8),cv2.DIST_L2,3)
        grove = (tags==DISTANCE)&~rock
        nearby = grove*np.exp(-.5*(distance/3.8)**2)
        light -= 13.*nearby
        chroma += nearby[...,None]*(-10.,1.,12.)
        wood = np.isin(tags,(BARK,HOUSE))*(.36+.64*smooth((value-24.)/67.))
        light += 50.*wood
        chroma += wood[...,None]*(26.,-2.,-18.)
        slate = roof*(.20+.80*smooth((value-58.)/26.))
        light += 43.*slate
        chroma += slate[...,None]*(9.,0.,-7.)

        # The lit turf stands over the shaded water. Follow the perspective
        # shore in cell space and let the height of the bank break up the rim.
        wet = np.isin(tags,WATER_TAGS)
        from_water = cv2.distanceTransform((~wet).astype(np.uint8),cv2.DIST_L2,3)
        from_land = cv2.distanceTransform((tags!=LAND).astype(np.uint8),cv2.DIST_L2,3)
        bank = (tags==LAND)*np.exp(-.5*(from_water/4.)**2)
        grass = bank*(.18+.34*self.turf+.48*smooth((value-46.)/75.))
        light += 64.*grass
        chroma += grass[...,None]*(24.,2.,-17.)
        margin = wet*np.exp(-.5*(from_land/3.6)**2)
        light -= 30.*margin
        chroma += margin[...,None]*(-12.,1.,16.)
        copper = (tags==REFLECTION)*smooth((target[...,0]-target[...,2]+3.)/32.)
        light += 27.*copper
        chroma += copper[...,None]*(31.,3.,-23.)

        pigment = 255.*OrchardGrade.color(light.clip(7.,242.)/255.,chroma/255.)
        sky = tags==SKY
        haze = smooth((value[sky]-132.)/64.)[:,None]
        pigment[sky] = MATTE+(-2.,12.,32.)+haze*(23.,20.,14.)
        # On a common ground an isolated slash otherwise loses more of its
        # apparent value than the broad letters flanking it.
        weight = np.clip(.35/np.maximum(area,.10),.86,1.72)
        pigment = np.clip(MATTE+weight[...,None]*(pigment-MATTE),0.,255.).astype(np.float32)
        if flat:
            return MATTE,pigment
        # The wash spans several letters even at the sky line and water line.
        wash = cv2.GaussianBlur(target,(0,0),4.5)
        wash = MATTE+np.clip(.16*(wash-MATTE),-13.,13.)
        return wash,pigment
