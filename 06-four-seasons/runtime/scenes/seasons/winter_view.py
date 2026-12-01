"""Render the winter state with the approved orchard's camera and type grid."""

import cv2
import numpy as np

from .orchard import orchard_motion
from .orchard_letters import OrchardLetterCamera
from .orchard_reference_colour import reference_inks
from .render_world import CELL_H, CELL_W
from .winter_canopy import WinterCanopy
from .winter_model import Snowflakes, WinterWeather, ice_thickness
from .winter_roof import roof_snow
from .world import BARK, DISTANCE, LAND, ROOF, SKY, TREE, WATER, noise, smooth, u8
from .year_events import BIRDS


SNOW_MESH = 20
MOVING_SNOW = 21


def blend(first, second, amount):
    strength = amount[...,None] if isinstance(amount,np.ndarray) else amount
    return first+(second-first)*strength


class WinterView:
    track_rock = False
    ridge_underlay = None

    def __init__(self, world):
        self.world = world
        self.weather = WinterWeather()
        self.flakes = Snowflakes(world.camera)
        self.motion = orchard_motion(scene=world.scene)
        self.water_motion = self.motion
        self.canopy = WinterCanopy(world.tree,self.motion)
        self.camera = OrchardLetterCamera(world,clarity='spruce')
        base_rgb, inverse_depth, tag = world.base
        self.sky = tag==SKY
        self.land = tag==LAND
        self.forest = (tag==DISTANCE)&~world.mountain_mask()
        self.rock = world.mountain_mask()
        cells = self.camera.type.cells
        backdrop = cells(base_rgb.astype(np.float32))
        tags = cv2.resize(tag,self.camera.type.grid,interpolation=cv2.INTER_NEAREST)
        empty = np.zeros(tags.shape,dtype=bool)
        self.behind,_ = reference_inks(backdrop,tags,self.camera.rock & (tags==DISTANCE),empty,
                                      np.full(tags.shape,.24,np.float32))
        depth = 1/np.maximum(inverse_depth[self.land],.0001)
        x,y = world.ray_x[self.land]*depth,world.ray_y[self.land]*depth
        grain = .67*noise(.9*x,1.3*y)+.33*noise(4.2*x,4.0*y)
        shadow = np.clip((base_rgb[...,1][self.land].astype(np.float32)-40)/94,0,1)
        self.land_delay = .021+.16*grain
        self.snow_land = np.array((117.,146.,170.),np.float32)+shadow[:,None]*(107.,91.,77.)
        self.distance = self.shore_distance()
        wet_x,wet_y = world.water_x[world.pond],world.water_y[world.pond]
        self.ice_exposure = .68*noise(.51*wet_x,.74*wet_y)+.32*noise(2.1*wet_x,2.4*wet_y)
        streaks = noise(2.2*wet_x+3.,8.7*wet_y)
        self.ice_style = .72*self.ice_exposure+.28*streaks

    def shore_distance(self):
        x,y = self.world.water_x[self.world.pond],self.world.water_y[self.world.pond]
        square = np.full_like(x,np.inf)
        for sx,sy,dx,dy,length,_,_ in self.world.scene.bank_edges:
            along = np.clip(((x-sx)*dx+(y-sy)*dy)/length**2,0.,1.)
            square = np.minimum(square,(x-sx-along*dx)**2+(y-sy-along*dy)**2)
        return np.sqrt(square)

    def lay_snow(self, image, reverse, weather):
        rgb = image[0]
        cooling = float(smooth((3.3-weather.air_celsius)/10.1))
        rgb[self.sky] = u8(blend(rgb[self.sky].astype(np.float32),
                                 (120.,154.,184.),.54*cooling))
        reversed_rgb,_,reverse_tags = reverse
        mirror_sky = reverse_tags==SKY
        reversed_rgb[mirror_sky] = u8(blend(reversed_rgb[mirror_sky].astype(np.float32),
                                           (124.,154.,179.),.48*cooling))
        snow = np.zeros(self.sky.shape,np.float32)
        coverage = smooth((weather.snow_depth-self.land_delay)/.080)
        snow[self.land] = coverage
        rgb[self.land] = u8(blend(rgb[self.land].astype(np.float32),self.snow_land,coverage))
        forest = rgb[self.forest].astype(np.float32)
        lit = smooth((forest[:,1]-37.)/59.)
        frost = .54*lit*smooth((weather.snow_depth-.039)/.16)
        rgb[self.forest] = u8(blend(forest,(157.,188.,201.),frost))
        snow[self.forest] = frost
        rock = rgb[self.rock].astype(np.float32)
        dust = .62*smooth((rock[:,0]-48.)/99.)*smooth((weather.snow_depth-.031)/.145)
        rgb[self.rock] = u8(blend(rock,(177.,200.,217.),dust))
        snow[self.rock] = dust
        return snow

    def freeze(self, image, weather):
        rgb,depth,labels = image
        ice_mask = np.zeros(labels.shape,np.float32)
        if weather.freezing<=.52:
            return ice_mask
        pond = self.world.pond
        thickness = self.ice_at(weather)
        coverage = smooth(thickness/.035)
        visible = depth[pond]<self.world.water_depth[pond]
        coverage *= visible
        ice_mask[pond] = coverage
        frost = smooth((weather.snow_depth-.072)/.15)*smooth((thickness-.018)/.05)
        tint = np.array((71.,111.,145.))+self.ice_style[:,None]*np.array((39.,47.,54.))
        tint += frost[:,None]*np.array((60.,54.,51.))
        front = np.exp(-((thickness-.020)/.008)**2)*(thickness>0.)
        tint += front[:,None]*(51.,54.,52.)
        rgb[pond] = u8(blend(rgb[pond].astype(np.float32),tint,coverage))
        labels[pond] = np.where(coverage>.65,WATER,labels[pond])
        return ice_mask

    def ice_at(self, weather):
        return ice_thickness(weather.freezing,self.distance,self.ice_exposure)

    def seasonal_meshes(self, time, weather):
        return ()

    def seasonal_ink(self, time, weather, rgb, surfaces, paper, ink, glyphs, tags, material):
        return paper,ink

    def background(self, image, reverse, weather):
        pass

    def scene_tree(self, time, weather):
        return self.world.tree.mesh(time,self.motion),self.canopy.active_faces(time)

    def surface_water(self, image, reverse, time, weather):
        self.world.water(image,reverse,time,self.water_motion)

    def falling_objects(self, time):
        return self.canopy.fallen_mesh(time)

    def roof_layers(self, source_time, weather):
        return roof_snow(self.world.scene,source_time,weather.roof_load,separate=True)

    def branch_snow(self, source_time, weather):
        return self.canopy.branch_snow(source_time,weather.roof_load)

    def contact_shadows(self, image, ice, seasonal, weather):
        pass

    def flake_cells(self, time, weather, depth):
        positions, alpha = self.flakes.at(time,weather.flurry)
        pixels,distance = self.world.projection(positions)
        x,y = np.rint(pixels[:,:2]).astype(int).T
        inside = (x>=0)&(y>=0)&(x<self.world.width)&(y<self.world.height)&(distance>.15)
        x,y = x[inside],y[inside]
        front = pixels[inside,2]>depth[y,x]+1e-5
        layer = np.zeros(self.camera.rock.shape,np.float32)
        np.maximum.at(layer,(y[front]//CELL_H,x[front]//CELL_W),alpha[inside][front])
        return layer

    def ink_for_weather(self, rgb, labels, weather, snow, ice, flakes, roof, moving,
                        paper, ink, glyphs, tags, material):
        cells = self.camera.type.cells
        coverage = cells(snow)
        roof_cover = cells(roof.astype(np.float32))
        coverage = np.maximum(coverage,roof_cover)
        snowy = smooth(coverage/.73)
        iced = cells(ice)
        palette = cells(rgb.astype(np.float32))
        light = .21*palette[...,0]+.72*palette[...,1]+.07*palette[...,2]
        bare = float(smooth((weather.snow_depth-.024)/.098))
        if bare>0.:
            wood = material[BARK]
            twig = (wood>.105) & (wood<.84) & np.isin(tags,(BARK,SKY,DISTANCE))
            through = .85*bare*twig*(1.-smooth((wood-.36)/.48))
            paper = blend(paper,self.behind,through)
            ink = blend(ink,np.array((58.,49.,44.)),bare*twig*.78)
            edge,coherent,_ = self.camera.type.contours((labels==BARK).astype(np.float32),wood)
            visible = twig & coherent & (bare*wood>.075)
            glyphs[visible] = edge[visible]
        house = (tags==ROOF) | (roof_cover>.32)
        glyphs[(snowy>.62)&~house] = self.camera.type.choose('ENWMHNRZ')[(snowy>.62)&~house]
        ridge = (roof_cover>.54)&(self.camera.type.positions%7<2)
        glyphs[ridge] = ord('_')
        glyphs[(iced>.76)&(self.camera.type.positions%7<4)] = ord('-')
        skylight = smooth((light-83.)/127.)
        snowy_paper = np.array((55.,76.,100.))+skylight[...,None]*(73.,79.,79.)
        snowy_ink = np.array((148.,178.,205.))+skylight[...,None]*(96.,68.,47.)
        paper = blend(paper,snowy_paper,.87*snowy)
        ink = blend(ink,snowy_ink,.96*snowy)
        sheet_light = smooth((light-89.)/105.)
        ice_paper = np.array((40.,67.,91.))+sheet_light[...,None]*(40.,41.,45.)
        ice_ink = np.array((103.,148.,181.))+sheet_light[...,None]*(63.,58.,54.)
        paper = blend(paper,ice_paper,.90*iced)
        ink = blend(ink,ice_ink,.93*iced)
        mobile = cells(moving.astype(np.float32))
        highlight = smooth(mobile/.55)
        paper = blend(paper,np.array((150.,169.,178.)),.88*highlight)
        ink = blend(ink,np.array((251.,242.,218.)),.97*highlight)
        glyphs[mobile>.38] = self.camera.type.choose('OB8*@%')[mobile>.38]
        blot = (snowy<.85)&(flakes>.22)
        glyphs[blot] = self.camera.type.choose('.*+*')[blot]
        ink = blend(ink,np.array((239.,247.,253.)),flakes)
        return paper,ink

    def frame(self,time):
        weather = self.weather.at(time)
        if time<=6. or (weather.snow_depth==0. and time<6.15):
            rgb,labels = self.world.at(time,self.motion)
            return self.camera.frame(rgb,labels,self.motion,time)
        return self.weather_frame(time,weather,source_time=time)

    def canopy_light(self, weather):
        return 1.

    def projection_maps(self, weather, depth):
        return None

    def weather_frame(self, time, weather, *, source_time):
        world = self.world
        image = tuple(layer.copy() for layer in world.base)
        reverse = tuple(layer.copy() for layer in world.reflected)
        self.background(image,reverse,weather)
        snow = self.lay_snow(image,reverse,weather)
        tree,visible = self.scene_tree(source_time,weather)
        canopy_light = self.canopy_light(weather)
        for buffer, mirrored in ((image,False),(reverse,True)):
            world.draw(tree,buffer,TREE,mirrored=mirrored,bark_faces=len(world.tree.wood_points),
                       face_mask=visible,canopy_light=canopy_light)
        snow[image[2]!=world.base[2]] = 0.
        settled,moving,*roof_detail = self.roof_layers(source_time,weather)
        for mesh, material in ((settled,SNOW_MESH),(moving,MOVING_SNOW)):
            if mesh is not None and len(mesh[0]):
                world.draw(mesh,image,material)
                world.draw(mesh,reverse,material,mirrored=True)
        seasonal = (*roof_detail,*self.seasonal_meshes(time,weather))
        ridge = self.ridge_underlay
        underlay = None
        for mesh, label, _ in seasonal:
            if mesh is not None:
                if ridge is not None and label==BIRDS:
                    underlay = tuple(layer[ridge] for layer in (*image,snow))
                world.draw(mesh,image,label)
                world.draw(mesh,reverse,label,mirrored=True)
        self.surface_water(image,reverse,time,weather)
        ice = self.freeze(image,weather)
        self.contact_shadows(image,ice,seasonal,weather)
        falling = self.falling_objects(source_time)
        on_branches = self.branch_snow(source_time,weather)
        for mesh,label in ((falling,TREE),(on_branches,SNOW_MESH)):
            if mesh is not None and len(mesh[0]):
                world.draw(mesh,image,label)
        rgb,depth,labels = image
        mobile = labels==MOVING_SNOW
        snow_mesh = (labels==SNOW_MESH)|mobile
        flakes = self.flake_cells(source_time,weather,depth)
        labels[snow_mesh] = ROOF
        surfaces = {}
        for _, label, ordinary in seasonal:
            mask = labels==label
            snow[mask] = 0.
            labels[mask] = ordinary
            surfaces[label] = mask

        bird_maps = None
        if underlay is not None:
            bird_mask = surfaces[BIRDS]
            overlap = ridge & bird_mask
            overlap[ridge] &= np.isin(underlay[2],(SKY,DISTANCE))
            if overlap.any():
                # Birds keep their foreground projection. The terrain and sky
                # under their ink use their own material, colour and depth.
                bird_maps = self.projection_maps(weather,depth)
                selected = overlap[ridge]
                for layer,background in zip((*image,snow),underlay):
                    layer[overlap] = background[selected]

        rock_mask = None
        if self.track_rock:
            rock_mask = (self.rock & (labels==DISTANCE)).astype(np.float32)
        maps = self.projection_maps(weather,depth)
        if maps is not None:
            def warp(layer, sampling=cv2.INTER_NEAREST, *, projection=maps):
                data = layer.astype(np.uint8) if layer.dtype==bool else layer
                warped = cv2.remap(data,*projection,sampling,borderMode=cv2.BORDER_REPLICATE)
                return warped.astype(bool) if layer.dtype==bool else warped

            rgb = warp(rgb,cv2.INTER_LINEAR)
            if rock_mask is not None:
                rock_mask = warp(rock_mask,cv2.INTER_LINEAR)
            labels,snow,ice,snow_mesh,mobile = map(warp,(labels,snow,ice,snow_mesh,mobile))
            surfaces = {tag:warp(mask) if mask.any() else mask for tag,mask in surfaces.items()}
            if bird_maps is not None:
                surfaces[BIRDS] = warp(bird_mask,projection=bird_maps)
            dy,dx = np.s_[CELL_H//2::CELL_H,CELL_W//2::CELL_W]
            flake_x = (maps[0][dy,dx]+.5)/CELL_W-.5
            flake_y = (maps[1][dy,dx]+.5)/CELL_H-.5
            flakes = cv2.remap(flakes,flake_x,flake_y,cv2.INTER_NEAREST)

        def finish(paper, ink, glyphs, tags, material):
            paper,ink = self.ink_for_weather(rgb,labels,weather,snow,ice,flakes,snow_mesh,mobile,
                                             paper,ink,glyphs,tags,material)
            return self.seasonal_ink(time,weather,rgb,surfaces,paper,ink,glyphs,tags,material)

        return self.camera.frame(rgb,labels,self.water_motion,time,finish=finish,rock_mask=rock_mask)
