"""Revision of the checkpoint staging, with an optional off-camera sun pass."""

from dataclasses import replace

import numpy as np

from .editorial_basket import AutumnBasket
from .editorial_timeline import EditorialYear
from .editorial_view import SNOWMAN, EditorialView
from .revised_autumn import leaf_fall
from .revised_roof import RoofWeather
from .revised_weather import BranchPowder, OpenSkyPlume, lake_ice, sweep_direction
from .revised_winter_spring import Skater, VisitingRooks
from .spring_model import thaw_ice
from .winter_model import Snowflakes
from .winter_view import blend
from .world import BARK, LAND, SKY, falling_mesh, noise, smooth, u8
from .year_events import BIRDS
from .year_model import transition
from .year_view import YearMotion


EAVE_ICE, DRIPS, BRANCH_POWDER, SKATER = 32,33,34,35


class RevisedWeather(EditorialYear):
    def at(self,time):
        return replace(super().at(time),flowering=transition(time,30.65,34.38))


class RevisedMotion(YearMotion):
    def __init__(self, original, autumn):
        super().__init__(original.season,original.orchard,original.runoff,original.events)
        self.autumn = autumn

    def at(self, time):
        if time<=7.:
            return self.autumn.at(self.season.source_time(time))
        return super().at(time)

    def ripples_at(self, time):
        source = self.season.source_time(time)
        return self.autumn.ripples_at(source)+self.runoff.ripples_at(source)+self.events.ripples_at(time)


class RevisedView(EditorialView):
    def __init__(self, world, *, sun_pass=False):
        super().__init__(world)
        self.weather = RevisedWeather(self.weather.original)
        self.sun_pass = sun_pass
        self.reference_light = world.light_direction.copy()
        self.leaf_specs,self.leaf_motion = leaf_fall(world)
        self.basket = AutumnBasket(world.scene,world.tree,self.leaf_motion)
        self.visible_fruit[list(self.basket.detached_indices(16.))] = False
        self.water_motion = RevisedMotion(self.water_motion,self.leaf_motion)
        self.flakes = Snowflakes(world.camera,count=395)
        self.smoke = OpenSkyPlume(world.scene)
        self.roof_weather = RoofWeather(world.scene)
        self.branch_powder = BranchPowder(world.tree,self.motion)
        self.skater = Skater(world.scene)
        self.rooks = VisitingRooks(world,self.motion)
        rock = self.rock
        z = world.camera.eye_height+world.ray_z[rock]/world.base[1][rock]
        x = world.ray_x[rock]/world.base[1][rock]
        patch = .62+.38*noise(.14*x,.19*z)
        self.snowcap = .85*smooth((z-27.)/40.)*patch
        self.ice_shelter = .58*self.ice_exposure+.42*noise(.75*world.water_x[world.pond],
                                                        .46*world.water_y[world.pond])
        self.full_ice = lake_ice(self.weather.original.thaw.last_winter.freezing,self.distance,self.ice_shelter)

    def frame(self,time):
        stage = self.weather.at(time)
        sun = self.lighting_direction(stage)
        self.world.light_direction = self.reference_light if sun is None else sun
        return self.weather_frame(stage.time,stage,source_time=stage.source_time)

    def lighting_direction(self, weather):
        return sweep_direction(weather) if self.sun_pass else None

    def contact_shadows(self, image, ice, seasonal, weather):
        sun = self.lighting_direction(weather)
        if sun is None or weather.winter<.2:
            return
        subjects = {mark:mesh[0] for mesh,mark,_ in seasonal if mesh is not None}
        rgb,_,labels = image
        if SNOWMAN in subjects:
            shadow = self.environment.contact_shadow(subjects[SNOWMAN],sun,.16)
            local = (labels==LAND)&(shadow>.022)
            rgb[local] = u8(rgb[local]*(1.-shadow[local,None]*(.47,.36,.28)))
        ice_casters = [subjects[mark] for mark in (SNOWMAN,SKATER) if mark in subjects]
        frozen = ice>.84
        if ice_casters and frozen.any():
            shadow = self.environment.contact_shadow(np.concatenate(ice_casters),sun,.005)
            local = frozen&(shadow>.022)
            rgb[local] = u8(rgb[local]*(1.-shadow[local,None]*(.47,.36,.28)))

    def lay_snow(self, image, reverse, weather):
        snow = super().lay_snow(image,reverse,weather)
        cap = self.snowcap*(.96*smooth(weather.snow_depth/.13)+.54*weather.spring*smooth(weather.heat/10.))
        cap = np.minimum(cap,.91)
        rock = image[0][self.rock].astype(np.float32)
        shaded = smooth((rock[:,0]-62.)/84.)[:,None]
        powder = np.array((133.,168.,197.))+shaded*np.array((92.,73.,55.))
        image[0][self.rock] = u8(blend(rock,powder,cap))
        snow[self.rock] = np.maximum(snow[self.rock],cap)
        sun = self.lighting_direction(weather)
        if sun is not None and weather.snow_depth>0.:
            shade = self.environment.land_shadow(weather,sun)*snow[self.land]
            image[0][self.land] = u8(image[0][self.land]*(1.-shade[:,None]*(.48,.38,.28)))
        return snow

    def ice_at(self, weather):
        if weather.time<14.:
            return lake_ice(weather.freezing,self.distance,self.ice_shelter)
        return thaw_ice(self.full_ice,weather.heat,self.distance,self.ice_exposure)

    def flake_cells(self, time, weather, depth):
        return np.minimum(.93,super().flake_cells(time,weather,depth)*1.42)

    def scene_tree(self, time, weather):
        mesh,visible = super().scene_tree(time,weather)
        if weather.time<=7.:
            mesh = self.world.tree.mesh(time,self.leaf_motion)
        if visible is not None:
            tree = self.world.tree
            number,faces = tree.fruit_faces.shape[:2]
            for fruit in self.basket.detached_indices(weather.edit_time):
                first = len(visible)-(number-fruit)*faces
                visible[first:first+faces] = False
        return mesh,visible

    def falling_objects(self, time):
        if time<=6.:
            return falling_mesh(self.leaf_motion,time,self.leaf_specs)
        return super().falling_objects(time)

    def roof_layers(self, source_time, weather):
        settled,moving,ice,drops = self.roof_weather.meshes(source_time,weather)
        return settled,moving,(ice,EAVE_ICE,LAND),(drops,DRIPS,LAND)

    def branch_snow(self, source_time, weather):
        return None

    def seasonal_meshes(self, time, weather):
        edit = weather.edit_time
        original = tuple(item for item in super().seasonal_meshes(time,weather) if item[1]!=BIRDS)
        pose_time = weather.wind_time if time>=25.1 else weather.source_time
        return (*original,(self.branch_powder.mesh(pose_time,weather.snow_depth,weather.heat),BRANCH_POWDER,BARK),
                (self.skater.mesh(edit),SKATER,LAND),*self.rook_meshes(edit,pose_time))

    def rook_meshes(self, time, pose_time):
        return ((self.rooks.mesh(time,pose_time),BIRDS,SKY),)

    def seasonal_ink(self, time, state, rgb, surfaces, paper, ink, glyphs, tags, material):
        paper,ink = super().seasonal_ink(time,state,rgb,surfaces,paper,ink,glyphs,tags,material)
        cells = self.camera.type.cells
        for mark,level,letters in ((EAVE_ICE,.13,'|!il'),(DRIPS,.061,'.!i'),(BRANCH_POWDER,.35,'-wvY'),
                                   (SKATER,.31,'AXHTkL')):
            mask = surfaces[mark]
            if not mask.any():
                continue
            mask = mask.astype(np.float32)
            cover = cells(mask)
            select = cover>.43*level
            emphasis = smooth(cover/level)
            if mark==SKATER:
                colour = cells(rgb.astype(np.float32)*mask[...,None])/np.maximum(cover[...,None],1e-5)
                ink = blend(ink,colour*.99+(13.,9.,7.),.96*emphasis)
                paper = blend(paper,colour*.69,.81*emphasis)
            else:
                ink = blend(ink,np.array((210.,235.,251.)),.98*emphasis)
            glyphs[select] = self.camera.type.choose(letters)[select]
        return paper,ink
