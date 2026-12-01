"""Foreground turf, layered spruce stands and a thin cloud veil in the orchard."""

from dataclasses import fields
from functools import cached_property

import numpy as np

from .model import BANK_WIDTH, GRASS, Scene
from .orchard_light import MOUNTAIN_START, OrchardMountainLight
from .orchard_mountain import MountainInk
from .world import DISTANCE, LAND, SKY, World, noise, smooth, u8


class BankScene(Scene):
    @cached_property
    def meadow_bounds(self):
        shore = np.asarray(self.pond)[:,:2]
        margin = 2.3*BANK_WIDTH*self.bank_spread
        return shore.min(axis=0)-margin,shore.max(axis=0)+margin

    def ground_height(self, x, y):
        surface = super().ground_height(x,y)
        turf = smooth(np.maximum(surface,0.)/GRASS)
        # Two shallow swales in the near meadow run along the pond. Their
        # sloping flanks meet the original shore at zero height.
        near = y+.32*x+.14*np.sin(1.5*x)
        swales = .17*np.exp(-((near-7.43)/.50)**2)
        swales += .095*np.exp(-((near-8.80)/.36)**2)
        far = y-.11*x-.23*np.sin(.84*x)
        swales += .13*np.exp(-((far-18.55)/.51)**2)
        (left,front),(right,back) = self.meadow_bounds
        support = smooth((x-left)/.85)*smooth((right-x)/.85)
        support *= smooth((y-front)/.85)*smooth((back-y)/.85)
        root_x,root_y,_ = self.trunk[0]
        root_pad = smooth(((x-root_x)**2+(y-root_y)**2-.80**2)/1.8)
        foundation = 1.-smooth((x-2.8)/1.2)*smooth((y-18.6)/1.1)
        swales *= support*root_pad*foundation
        rim = np.clip(surface/GRASS,0.,1.)
        # Runoff cuts narrow sections into the earthen face below the grass.
        channels = .06+.11*(.5+.5*np.sin(1.48*x+.65*y))**2
        incision = (channels/GRASS)*3.*np.sqrt(rim)*(1.-rim)
        return (surface-turf*swales)*(1.-incision)


def environment_scene(scene):
    return BankScene(**{f.name:getattr(scene,f.name) for f in fields(Scene)})


def forest_profile(x, row, radius, lower):
    # Trees in the last two (near) stands have clearings between clustered spires.
    near = lower/73.
    thickets = max(np.exp(-((x-center)/width)**2) for center,width in
                   ((71.,24.),(432.,30.),(635.,22.),(728.,20.),
                    (822.,18.),(996.,21.),(1073.,18.)))
    row += near*(46.-118.*thickets)
    radius *= 1.+near*(.48*thickets-.13)
    # Two mature spruces share a clearing visible between the apple tree and
    # the roof. Shorter neighbours let their branches overlap the farther stand.
    opening = smooth((x-646.)/32.)*smooth((862.-x)/30.)
    row += 100.*near*opening
    if lower==73 and abs(x-709.)<5.:
        return 552.,.385
    if lower==73 and abs(x-786.)<5.:
        return 535.,.34
    return row,radius


class OrchardEnvironment(OrchardMountainLight):
    def sky(self, z):
        # A translucent high cloud sheet. The dip towards the horizon
        # lengthens the ray through the sheet. Render mirror rays identically.
        azimuth = self.ray_x/self.ray_y
        elevation = z/self.ray_y
        u = 3.1*azimuth+.82*elevation
        v = 5.2*elevation-.84*azimuth
        density = .74*noise(u+7.61,v-1.12)+.26*noise(2.1*u+4.,2.2*v+9.)
        tau = .80*smooth((density-.27)/.55)/np.maximum(.58,.80+elevation)
        air = super().sky(z).astype(np.float32)-np.array((12.,10.,5.))
        scatter = np.array((177.,186.,199.))
        towards_light = smooth((azimuth+.43)/.94)*smooth((.52-elevation)/.48)
        scatter = scatter+towards_light[...,None]*np.array((30.,24.,10.))
        transmission = np.exp(-tau)[...,None]
        return u8(air*transmission+scatter*(1.-transmission))

    def bank_light(self, x, y):
        step = .035
        height = self.scene.ground_height
        dx = (height(x+step,y)-height(x-step,y))/(2.*step)
        dy = (height(x,y+step)-height(x,y-step))/(2.*step)
        sx,sy,sz = self.light_direction
        direct = (-dx*sx-dy*sy+sz)/np.sqrt(1.+dx*dx+dy*dy)
        return np.clip(1.+3.25*(direct-sz),.50,1.60)

    def ground(self, x, y, elevation):
        # Turf tongues cover firmer patches lower down the slope. Saturated
        # ground is still exposed in the intervening drainage channels.
        turf = smooth(.5+.67*np.cos(1.72*x+.90*y))
        cover = .075*turf*smooth(elevation/.050)
        color = World.ground(self,x,y,elevation+cover).astype(np.float32)
        meadow = (y>3.) & (y<27.) & (elevation>0.) & (elevation<GRASS+.002)
        gain = self.bank_light(x[meadow],y[meadow])
        damp = 1.-smooth((elevation[meadow]+cover[meadow])/.15)
        wet = 1.-damp[:,None]*np.array((.31,.27,.13))
        color[meadow] *= gain[:,None]*wet
        return u8(color)

    def shade(self, triangles, albedo, emission, label):
        color = super().shade(triangles,albedo,emission,label)
        if label == LAND:
            centers = triangles.mean(axis=1)
            return u8(color*self.bank_light(centers[:,0],centers[:,1])[:,None])
        if label == DISTANCE:
            centers = triangles.mean(axis=1)
            forest = centers[:,1]<MOUNTAIN_START
            faces = triangles[forest]
            near = centers[forest,1]
            normals = np.cross(faces[:,1]-faces[:,0],faces[:,2]-faces[:,0])
            normals /= np.maximum(np.linalg.norm(normals,axis=1,keepdims=True),1.e-8)
            sun = np.maximum(np.sum(normals*self.light_direction,axis=1),0.)
            diffuse = np.array((.43,.55,.59))+sun[:,None]*np.array((.91,.91,.72))
            pine = albedo[forest]*diffuse
            # Occluding spruces retain contrast, with more airlight in the
            # longer paths to the farther stands and wooded foothills.
            transmission = np.exp(-.034*np.maximum(near-24.,0.))[:,None]
            color[forest] = u8(pine*transmission+(106.,137.,153.)*(1.-transmission))
        return color


class EnvironmentInk(MountainInk):
    def texture(self, choose, glyphs, tags, light, locked, firs, waves):
        glyphs,compact = super().texture(choose,glyphs,tags,light,locked,firs,waves)
        forest = (tags==DISTANCE) & ~self.mountain_mask & ~locked
        trees = np.where(light<.22,choose('i/vr|j tn'),choose('  ri n. sv'))
        return np.where(forest,trees,glyphs),compact

    def levels(self, target, separation, tags, light, waves):
        target,separation = super().levels(target,separation,tags,light,waves)
        forest = (tags==DISTANCE) & ~self.mountain_mask
        separation = np.where(forest,.095,np.where(tags==SKY,-.055,separation))
        separation = np.where(tags==LAND,.19,separation)
        target = np.where(forest,target+.07*smooth((light-.23)/.24),target)
        target = np.where(tags==LAND,target+.26*(light-.30),target)
        return target,separation
