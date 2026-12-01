"""Direct light, transmitted foliage light, and normals of the orchard bank."""

from dataclasses import replace
from functools import partial

import numpy as np

from .model import GRASS
from .orchard import ORCHARD, orchard_backdrop, orchard_world
from .world import DISTANCE, TREE, World, u8


RELIEF_ORCHARD = replace(ORCHARD,bank_spread=1.78)
LIGHTS = {
    'raking': (np.array((.72,-.56,.44),np.float32),(1.21,1.06,.83)),
    'rim': (np.array((-.77,.48,.415),np.float32),(1.18,1.05,.89)),
}


def lit_orchard_world(width, height, light):
    return orchard_world(width,height,scene=RELIEF_ORCHARD,
                         world_factory=partial(OrchardLight,light=light))


# The foothills end at y=156 m. The nearest mountain faces begin at y=159 m.
MOUNTAIN_START = 158.


def relief_world(width, height, stage, *, camera=None, ridge=None):
    from .orchard_mountain import CREST, mountain_mesh, study_mountain_mesh

    scene = replace(RELIEF_ORCHARD,mountain=tuple(
        RELIEF_ORCHARD.camera.at_depth(point,440.) for point in CREST))
    lighting = OrchardMountainLight
    tree_profile = None
    if stage in ('environment','lettered-mountain','lettered-scene'):
        from .orchard_environment import OrchardEnvironment, environment_scene, forest_profile
        lighting = OrchardEnvironment
        scene = environment_scene(scene)
        tree_profile = forest_profile
    mountain = mountain_mesh if ridge is None else partial(study_mountain_mesh,profile=ridge)
    backdrop = partial(orchard_backdrop,mountain_factory=mountain,outline=CREST,
                       tree_profile=tree_profile)
    return orchard_world(width,height,scene=scene,backdrop_factory=backdrop,
                         world_factory=partial(lighting,light='raking',camera=camera))


class OrchardLight(World):
    shadow_strength = np.array((.54,.46,.34))

    def __init__(self, width, height, *, light, tree, **kwargs):
        direction, warmth = LIGHTS[light]
        self.light_direction = direction/np.linalg.norm(direction)
        self.sun_color = np.asarray(warmth,np.float32)
        rest_faces = tree.mesh(0.)[0]
        normal_area = np.cross(rest_faces[:,1]-rest_faces[:,0],rest_faces[:,2]-rest_faces[:,0])
        projected_area = .5*np.abs(np.sum(normal_area*self.light_direction,axis=1))
        centers = rest_faces.mean(axis=1)
        self.tree_light = tree._transmittance(centers,projected_area,self.light_direction)
        sky = np.array((0.,-.36,.933),np.float32)
        exposed_to_sky = .5*np.abs(np.sum(normal_area*sky,axis=1))
        self.sky_fill = tree._transmittance(centers,exposed_to_sky,sky)**.72
        self.wood_count = len(tree.wood_points)
        super().__init__(width,height,tree=tree,**kwargs)

    def shade(self, triangles, albedo, emission, label):
        if label != TREE or len(triangles)!=len(self.tree_light):
            return super().shade(triangles,albedo,emission,label)
        n = np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])
        n /= np.maximum(1e-8,np.linalg.norm(n,axis=1,keepdims=True))
        normal_light = np.sum(n*self.light_direction,axis=1)
        transmission = .35+.65*np.maximum(normal_light,-.35)
        transmission[:self.wood_count] = np.maximum(normal_light[:self.wood_count],0.)
        direct = (1.50*transmission*self.tree_light**.81)[:,None]*self.sun_color
        diffuse = np.array((.24,.30,.39),np.float32)+self.sky_fill[:,None]*(.20,.23,.27)
        return u8(albedo*(diffuse+direct)+np.array((4.,7.,12.))*(1-self.tree_light[:,None]))

    def ground(self, x, y, elevation):
        ground = super().ground(x,y,elevation).astype(np.float32)
        bank = (elevation>.001) & (elevation<GRASS-.002) & (y>3.) & (y<28.)
        x,y = x[bank],y[bank]
        step = .035
        dx = (self.scene.ground_height(x+step,y)-self.scene.ground_height(x-step,y))/(2*step)
        dy = (self.scene.ground_height(x,y+step)-self.scene.ground_height(x,y-step))/(2*step)
        sx,sy,sz = self.light_direction
        response = (-dx*sx-dy*sy+sz)/np.sqrt(1+dx**2+dy**2)
        gain = np.clip(1.+2.3*(response-sz),.44,1.57)
        ground[bank] *= gain[:,None]
        return u8(ground)


class OrchardMountainLight(OrchardLight):
    def shade(self, triangles, albedo, emission, label):
        colors = super().shade(triangles,albedo,emission,label)
        if label == DISTANCE:
            from .orchard_mountain import mountain_shade
            stone = triangles[:,:,1].mean(axis=1)>MOUNTAIN_START
            colors[stone] = mountain_shade(triangles[stone],albedo[stone],self.light_direction)
        return colors

    def mountain_mask(self):
        _, inverse_depth, material = self.base
        # ray_y / inverse_depth recovers world Y for each visible pixel.
        return ((material==DISTANCE) & (inverse_depth>0.) &
                (self.ray_y > MOUNTAIN_START*inverse_depth))
