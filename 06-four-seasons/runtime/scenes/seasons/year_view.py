"""Compose the orchard's four seasons with the Point D camera and glyph atlas."""

from dataclasses import replace

import numpy as np

from .render_world import CELL_H, CELL_W
from .spring_runoff import SpringRunoff
from .spring_view import BLOSSOM, RUNOFF, SpringView
from .winter_view import WinterView, blend
from .world import DISTANCE, LAND, REFLECTION, SKY, TREE, WINDOW, smooth, u8
from .year_canopy import YearCanopy
from .year_environment import YearEnvironment
from .year_events import BIRDS, BOAT, YearEvents
from .year_model import DURATION, OrchardYear, transition
from .year_smoke import ChimneyPlume


PETAL = 24


class YearMotion:
    def __init__(self, season, orchard, runoff, events):
        self.season = season
        self.orchard = orchard
        self.runoff = runoff
        self.events = events

    def at(self, time):
        state = self.season.at(time)
        if state.time<=7.:
            return self.orchard.at(state.source_time)
        frame = self.orchard.at(state.wind_time if state.time>=24. else state.source_time)
        wind = tuple(blend(np.asarray(frame.wind),self.orchard.at(0.).wind,state.loop_mix))
        return replace(frame,time=time,wind=wind,leaves=())

    def ripples_at(self, time):
        source = self.season.source_time(time)
        return (self.orchard.ripples_at(source)+self.runoff.ripples_at(source)
                +self.events.ripples_at(time))


class YearView(SpringView):
    def __init__(self, world):
        super().__init__(world)
        self.weather = OrchardYear()
        self.runoff = SpringRunoff(world.scene,release_time=self.weather.thaw.runoff_release,width=.245)
        self.environment = YearEnvironment(world)
        self.growing = YearCanopy(world.tree,self.motion,world.scene)
        self.events = YearEvents(world.scene)
        self.smoke = ChimneyPlume(world.scene)
        self.water_motion = YearMotion(self.weather,self.motion,self.runoff,self.events)
        leaves = self.canopy.leaf_particle_count
        self.visible_fruit = ~self.canopy.water[leaves:]
        caps = np.zeros((world.height,world.width),np.float32)
        fir = self.environment.surface
        caps.ravel()[fir.fir] = fir.fir_snow
        self.fir_snow = self.camera.type.cells(caps)

    def frame(self,time):
        state = self.weather.at(time)
        if time<=7.:
            rgb,labels = self.world.at(state.source_time,self.motion)
            return self.camera.frame(rgb,labels,self.motion,state.source_time)
        return self.weather_frame(time,state,source_time=state.source_time)

    def background(self, image, reverse, weather):
        self.environment.apply(image,reverse,weather,self.lighting_direction(weather))
        if weather.lamp<1.:
            for rgb,_,labels in (image,reverse):
                lit = labels==WINDOW
                rgb[lit] = u8(blend(np.array((76.,73.,59.)),rgb[lit],weather.lamp))

    def lighting_direction(self, weather):
        return None

    def lay_snow(self, image, reverse, weather):
        return WinterView.lay_snow(self,image,reverse,weather)

    def ice_at(self, weather):
        if weather.time<14.:
            return WinterView.ice_at(self,weather)
        if weather.time>=23.:
            return np.zeros_like(self.winter_ice)
        return super().ice_at(weather)

    def scene_tree(self, time, weather):
        if weather.time<22.25:
            return super().scene_tree(time,weather)
        pose = weather.wind_time if weather.time>=25.1 else weather.source_time
        growth = dict(leaf_out=weather.leaf_out,autumn_colour=weather.autumn_colour,
                      fruit_growth=weather.fruit_growth)
        tree = self.growing.mesh(weather.time,**growth,wind_time=pose)
        if weather.loop_mix>0.:
            calm = self.growing.mesh(weather.time,**growth,wind_time=0.)
            tree = (tree[0]*(1.-weather.loop_mix)+calm[0]*weather.loop_mix,tree[1],tree[2])
        return tree,None

    def surface_water(self, image, reverse, time, weather):
        self.world.water(image,reverse,time,self.water_motion,phase=weather.lake_phase,
                         wrap_phase=weather.loop_phase,wrap_mix=weather.loop_mix,
                         breeze=weather.breeze,gust_age=time-27.15,window_light=weather.lamp)

    def falling_objects(self, time):
        return self.canopy.fallen_mesh(time,fruit_on_camera=self.visible_fruit)

    def seasonal_meshes(self, time, weather):
        remaining = 1.-transition(time,23.18,25.65)
        blooms = self.blossoms.mesh(weather.source_time,weather.flowering,retention=remaining)
        return ((blooms,BLOSSOM,TREE),(self.runoff.mesh(weather.source_time),RUNOFF,LAND),
                (self.growing.petal_mesh(time),PETAL,LAND),*self.events.meshes(time))

    def seasonal_ink(self, time, state, rgb, surfaces, paper, ink, glyphs, tags, material):
        surfaces[BLOSSOM] |= surfaces[PETAL]
        cells = self.camera.type.cells
        green = state.leaf_out*(1.-state.autumn_colour)
        if green>0.:
            flower = cells(surfaces[BLOSSOM].astype(np.float32))
            foliage = (tags==TREE)*smooth(material[TREE]/.78)*(1.-smooth(flower/.21))*green
            paper = blend(paper,paper*(.68,1.10,1.04),foliage)
            ink = blend(ink,ink*(.65,1.13,1.07)+(0.,3.,2.),foliage)
            color = cells(rgb.astype(np.float32))
            reflection = (tags==REFLECTION)*smooth((color[...,1]-.96*color[...,0])/28.)
            reflection *= smooth((color[...,0]-.58*color[...,2])/19.)*green
            paper = blend(paper,paper*(.79,1.05,1.02),reflection)
            ink = blend(ink,ink*(.72,1.12,1.06),reflection)
        if state.winter>0.:
            frost = (tags==DISTANCE)*(~self.camera.rock)*smooth(self.fir_snow/.47)*state.winter
            ink = blend(ink,np.array((179.,210.,219.)),.68*frost)
            paper = blend(paper,np.array((52.,81.,90.)),.55*frost)
            sky = tags==SKY
            paper += (sky*state.winter)[...,None]*(3.,7.,13.)
            ink += (sky*state.winter)[...,None]*(2.,5.,12.)
        paper,ink = super().seasonal_ink(time,state,rgb,surfaces,paper,ink,glyphs,tags,material)
        if BIRDS in surfaces:
            covered = cells(surfaces[BIRDS].astype(np.float32))
            visible = covered>.12
            bird_marks = self.camera.type.choose('vVY/\\')
            glyphs[visible] = bird_marks[visible]
            ink = blend(ink,np.array((22.,36.,44.)),.96*smooth(covered/.37))
        if BOAT in surfaces:
            boat = surfaces[BOAT].astype(np.float32)
            covered = cells(boat)
            visible = covered>.14
            average = cells(rgb.astype(np.float32)*boat[...,None])/np.maximum(covered[...,None],1e-5)
            warm = np.clip(1.25*average+(19.,15.,10.),0.,255.)
            ink = blend(ink,warm,.94*smooth(covered/.48))
            hull_marks = self.camera.type.choose('LR=\\/|')
            glyphs[visible] = hull_marks[visible]
        self.smoke_ink(time,paper,ink,glyphs)
        return paper,ink

    def ink_for_weather(self, rgb, labels, weather, snow, ice, flakes, roof, moving,
                        paper, ink, glyphs, tags, material):
        paper,ink = super().ink_for_weather(rgb,labels,weather,snow,ice,flakes,roof,moving,
                                         paper,ink,glyphs,tags,material)
        if moving.any():
            mass = self.camera.type.cells(moving.astype(np.float32))
            lower = np.roll(mass,1,axis=0)
            lower[0] = 0.
            rim = smooth((lower-mass)/.57)*(self.camera.type.cells(roof.astype(np.float32))<.85)
            paper = blend(paper,np.array((41.,61.,76.)),.72*rim)
            ink = blend(ink,np.array((74.,97.,125.)),.60*rim)
        return paper,ink

    def smoke_ink(self, time, paper, ink, glyphs):
        centres,width,opacity = self.smoke.at(time)
        if not len(centres):
            return
        points,depth = self.world.projection(centres)
        cols,rows = self.camera.cells[1]+.5,self.camera.cells[0]+.5
        x,y = points[:,:2].T
        scale = width*self.world.camera.focal/depth
        plume = np.zeros_like(cols,dtype=np.float32)
        for px,py,r,alpha in zip(x,y,scale,opacity):
            distance = ((cols*CELL_W-px)**2+(rows*CELL_H-py)**2)/max(1.,r*r)
            plume = np.maximum(plume,alpha*np.exp(-distance*.5))
        smoke = plume>.075
        glyphs[smoke] = self.camera.type.choose('.:sco')[smoke]
        glyphs[plume>.47] = self.camera.type.choose('os%')[plume>.47]
        paper[:] = blend(paper,np.array((187.,198.,201.)),.33*plume)
        ink[:] = blend(ink,np.array((248.,245.,227.)),.98*plume)
