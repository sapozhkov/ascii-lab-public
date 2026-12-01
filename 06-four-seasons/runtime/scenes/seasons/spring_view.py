"""Render spring on the same geometry and type grid as the winter handoff."""

import numpy as np

from .spring_bloom import SpringBlossoms
from .spring_model import SpringWeather, thaw_ice
from .spring_runoff import SpringRunoff
from .winter_view import WinterView, blend
from .world import LAND, TREE, smooth, u8


BLOSSOM = 22
RUNOFF = 23


class SpringMotion:
    def __init__(self, orchard, runoff):
        self.orchard = orchard
        self.runoff = runoff

    def at(self, time):
        return self.orchard.at(time)

    def ripples_at(self, time):
        return self.orchard.ripples_at(time)+tuple(self.runoff.ripples_at(time))


class SpringView(WinterView):
    def __init__(self, world):
        super().__init__(world)
        self.weather = SpringWeather()
        self.blossoms = SpringBlossoms(world.tree,self.motion)
        self.runoff = SpringRunoff(world.scene,release_time=self.weather.runoff_release)
        self.water_motion = SpringMotion(self.motion,self.runoff)
        self.winter_ice = super().ice_at(self.weather.last_winter)
        mountain_light = world.base[0][self.rock,0].astype(np.float32)
        ridge_height = world.camera.eye_height+world.ray_z[self.rock]/world.base[1][self.rock]
        self.ridge_snow = .62*smooth((ridge_height-38.)/28.)*smooth((mountain_light-67.)/125.)

    def ice_at(self, weather):
        return thaw_ice(self.winter_ice,weather.heat,self.distance,self.ice_exposure)

    def lay_snow(self, image, reverse, weather):
        snow = super().lay_snow(image,reverse,weather)
        if weather.heat<=0.:
            return snow

        rgb = image[0]
        exposed = (1-snow[self.land])*smooth(weather.heat/9.)
        land = rgb[self.land].astype(np.float32)
        light = smooth((land[:,1]-23.)/85.)
        meadow = land*(.74,1.12,.91)+light[:,None]*(4.,9.,7.)
        rgb[self.land] = u8(blend(land,meadow,.80*exposed))

        # The high, cool ridgeline retains snow after exposed parts of the bank clear.
        contrast = smooth(weather.heat/13.)
        remnant = self.ridge_snow*contrast
        snow[self.rock] = np.maximum(snow[self.rock],remnant)
        rock = rgb[self.rock].astype(np.float32)
        rgb[self.rock] = u8(blend(rock,(182.,206.,224.),remnant))
        return snow

    def seasonal_meshes(self, time, weather):
        return ((self.blossoms.mesh(time,weather.flowering),BLOSSOM,TREE),
                (self.runoff.mesh(time),RUNOFF,LAND))

    def seasonal_ink(self, time, weather, rgb, surfaces, paper, ink, glyphs, tags, material):
        cells = self.camera.type.cells
        petals = surfaces[BLOSSOM].astype(np.float32)
        cover = cells(petals)
        show = smooth(cover/.28)
        lit = cells(rgb[...,1].astype(np.float32)*petals)/np.maximum(cover,1e-5)
        light = smooth((lit-77.)/112.)
        ink = blend(ink,np.array((222.,136.,150.))+light[...,None]*(33.,100.,83.),.98*show)
        paper = blend(paper,np.array((109.,60.,68.))+light[...,None]*(61.,75.,63.),.68*show)
        flower_marks = self.camera.type.choose('aoxy%*O')
        glyphs[cover>.105] = flower_marks[cover>.105]

        flow = cells(surfaces[RUNOFF].astype(np.float32))
        water = smooth(flow/.57)
        paper = blend(paper,np.array((29.,63.,57.)),.76*water)
        ink = blend(ink,np.array((177.,221.,211.)),.89*water)
        runnel_marks = self.camera.type.choose('~|/firl')
        glyphs[flow>.18] = runnel_marks[flow>.18]
        return paper,ink
