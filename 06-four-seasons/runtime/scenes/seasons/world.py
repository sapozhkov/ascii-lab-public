"""Perspective view of the geometric autumn scene, with no image textures."""

from __future__ import annotations

import ctypes
from functools import lru_cache
from math import cos, sin
from pathlib import Path
import subprocess
import tempfile

import cv2
import numpy as np

from .model import BANK_WIDTH, GRASS, LEAVES, SCENE

SKY, LAND, DISTANCE, HOUSE, TREE, WATER, ROOF, WINDOW, BARK, REFLECTION, WINDOW_REFLECTION = range(11)
MATERIALS = 11
LIGHT = np.array((-.53, -.45, .712), np.float32)
HAZE = np.array((114., 145., 166.), np.float32)


@lru_cache(maxsize=1)
def rasterizer():
    source = Path(__file__).with_name("triangles.c")
    # Build inside a fresh private directory before loading the native rasterizer.
    with tempfile.TemporaryDirectory() as folder:
        compiled = Path(folder) / "triangles.so"
        subprocess.run(["cc", "-shared", "-fPIC", "-O3", str(source),
                        "-o", str(compiled), "-lm"], check=True)
        library = ctypes.CDLL(str(compiled))
    raster = library.rasterize
    floating = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
    byte = np.ctypeslib.ndpointer(dtype=np.uint8, flags="C_CONTIGUOUS")
    raster.argtypes = [floating, byte, byte, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                       floating, byte, byte]
    raster.restype = None
    return raster


def smooth(value):
    value = np.clip(value, 0., 1.)
    return value*value*(3.-2.*value)


def noise(x, y):
    """Continuous seeded value noise in world coordinates."""
    i, j = np.floor(x), np.floor(y)
    u, v = smooth(x-i), smooth(y-j)

    def lattice(a, b):
        raw = np.sin(127.1*a+311.7*b)*43758.5453
        return raw-np.floor(raw)

    lower = lattice(i,j)*(1-u)+lattice(i+1,j)*u
    upper = lattice(i,j+1)*(1-u)+lattice(i+1,j+1)*u
    return lower*(1-v)+upper*v


def u8(array):
    return np.ascontiguousarray(np.clip(array, 0, 255), dtype=np.uint8)


def grass_mesh(scene):
    """Grow blades and scatter leaf litter on the actual terrain surface."""
    rng = np.random.default_rng(72025)
    clusters = [rng.uniform((-6.0, 7.8), (6.2, 19.2), size=(2200, 2))]
    for x, y, dx, dy, length, normal, width in scene.bank_edges:
        count = round(75*length)
        centers = np.array((x, y)) + rng.random((count, 1))*np.array((dx, dy))
        offsets = rng.uniform(.12*width, width+.26, size=(count, 1))
        clusters.append(centers + offsets*normal)
    locations = np.concatenate(clusters)
    locations = locations[scene.ground_height(*locations.T)>.016]
    blades = np.repeat(locations, rng.integers(2, 7, size=len(locations)), axis=0)
    blades += rng.normal(0, .031, blades.shape)
    angle = rng.uniform(0, 2*np.pi, len(blades))
    direction = np.stack((np.cos(angle), np.sin(angle)), axis=-1)
    width = rng.uniform(.0035, .011, (len(blades), 1))*direction
    bases = np.stack((blades-width, blades+width), axis=1)
    base_height = scene.ground_height(bases[..., 0], bases[..., 1])
    keep = (base_height>.008).all(axis=1)
    growth = smooth((noise(4.8*blades[:,0], 5.2*blades[:,1])-.35)/.5)
    on_bank = 1.-smooth((base_height.mean(axis=1)-.04)/.27)
    length = rng.uniform(.024, .083, len(blades))*(.78+.75*growth+.34*on_bank)
    length = length[:,None]
    tips = blades+.44*length*direction
    xy = np.concatenate((bases, tips[:,None,:]), axis=1)[keep]
    z = np.column_stack((base_height-.006, base_height.mean(axis=1)+length[:,0]))[keep]
    tri = list(np.concatenate((xy, z[...,None]), axis=2))
    palette = np.array(((103,111,51),(115,121,54),(137,132,65),
                        (75,97,43),(126,119,66),(77,102,47)), np.float32)
    colors = list(palette[rng.integers(len(palette), size=len(z))]*rng.uniform(.88, 1.19, (len(z), 1)))
    litter = np.array(((179,110,43),(138,79,38),(156,96,47),(196,130,61),(118,73,42)))
    litter_xy = rng.uniform((-5.8, 7.), (5.9, 18.), size=(940, 2))
    root_x, root_y, _ = scene.trunk[0]
    drifts = rng.normal((root_x-.45, root_y-.6), (1.88, 1.40), size=(370, 2))
    litter_xy = np.concatenate((litter_xy, drifts))
    litter_z = scene.ground_height(*litter_xy.T)
    for (x,y), height in zip(litter_xy[litter_z>.035], litter_z[litter_z>.035]):
        s = rng.uniform(.026,.086)
        turn = rng.uniform(0,2*np.pi)
        axis = np.array((cos(turn),sin(turn),0.))
        normal = np.array((-axis[1],axis[0],0.))
        center = np.array((x,y,height+.009))
        bend = center+(0.,0.,.20*s)
        a,b,c,d = center-s*axis,center+.57*s*normal,center+s*axis,center-.57*s*normal
        tri.extend(((a,b,bend),(b,c,bend),(c,d,bend),(d,a,bend)))
        colors.extend((litter[rng.integers(len(litter))]*rng.uniform(.75,1.06),)*4)
    return np.asarray(tri, np.float32), np.asarray(colors, np.float32), np.zeros(len(tri), np.float32)


def falling_mesh(sim, time, leaves=LEAVES):
    triangles, colors = [], []
    palette = ((250,169,57),(238,143,51),(255,189,79),(221,127,45))
    for index, (leaf, pose) in enumerate(zip(leaves,sim.at(time).leaves)):
        if pose.phase == "attached":
            continue
        center = np.asarray(pose.position)
        height = np.sqrt(leaf.area)*1.1
        long = height*np.array((cos(pose.angle),0.,sin(pose.angle)))
        cross = height*np.array((-.13,.71,.08))
        a,b,c,d = center-long,center+cross,center+long,center-cross
        bend = center+np.array((0.,0.,.10*height))
        triangles.extend(((a,b,bend),(b,c,bend),(c,d,bend),(d,a,bend)))
        colors.extend((palette[index%len(palette)],)*4)
    if triangles:
        return np.asarray(triangles,np.float32),np.asarray(colors,np.float32),np.zeros(len(triangles),np.float32)
    return None


class World:
    light_direction = LIGHT
    shadow_strength = np.array((.32,.25,.18))

    def __init__(self, width, height, *, scene=SCENE, camera=None, cottage_offset=(0.,0.,0.),
                 tree=None, backdrop_factory=None, cottage_factory=None, extra_land=None):
        from .backdrop import backdrop_mesh
        from .cottage import cottage_mesh
        from .sway_tree import Tree

        self.width, self.height = width, height
        self.scene = scene
        self.camera = scene.camera if camera is None else camera
        self.tree = Tree(scene) if tree is None else tree
        self.raster = rasterizer()
        self.res_x = width/self.camera.width
        self.res_y = height/self.camera.height
        self.c, self.s = cos(self.camera.pitch), sin(self.camera.pitch)
        self.rows, self.cols = np.indices((height, width), dtype=np.float32)
        qx = ((self.cols+.5)/self.res_x-self.camera.principal_x)/self.camera.focal
        qz = (self.camera.principal_y-(self.rows+.5)/self.res_y)/self.camera.focal
        self.ray_y = self.c+self.s*qz
        self.ray_z = -self.s+self.c*qz
        self.ray_x = qx
        inverse = 1/np.minimum(self.ray_z, -.00001)
        floor_hit = (GRASS-self.camera.eye_height)*inverse
        lake_hit = -self.camera.eye_height*inverse
        self.water_depth = 1/lake_hit
        self.water_x = self.ray_x * lake_hit
        self.water_y = self.ray_y * lake_hit
        self.pond = self.pond_mask()
        self.shore_distance = cv2.distanceTransform(self.pond.astype(np.uint8),cv2.DIST_L2,3)
        self.shore_distance /= self.res_x
        self.shore_shadow = np.exp(-.42*self.shore_distance)
        self.fresnel = .28+.59*(1-np.abs(self.ray_z) / np.sqrt(
            self.ray_x**2+self.ray_y**2+self.ray_z**2))**2.4
        _, min_y, _, lake_h = cv2.boundingRect(self.pond.astype(np.uint8))
        self.lake = slice(max(0,min_y-70),min(height,min_y+lake_h+70))
        self.reflected = self.blank(self.sky(-self.ray_z))
        self.reflect_ground(lake_hit)
        backdrop = (backdrop_factory or backdrop_mesh)(scene)
        house = (cottage_factory or cottage_mesh)(scene, offset=cottage_offset)
        static = [(backdrop,DISTANCE), (house,HOUSE), (grass_mesh(scene),LAND)]
        if extra_land is not None:
            static.append((extra_land,LAND))
        self.base = self.blank(self.sky(self.ray_z))
        backdrop, depth, labels = self.base
        ground_hit = self.terrain_hit(floor_hit, lake_hit)
        ground_x, ground_y = self.ray_x*ground_hit, self.ray_y*ground_hit
        elevation = self.camera.eye_height+self.ray_z*ground_hit
        extent = (self.ray_z<0) & ~self.pond & (ground_y<41.)
        ground = self.ground(ground_x, ground_y, elevation)
        # Project shadows of the same geometry onto the ground plane.
        self.shade_ground(ground, (house,self.tree.mesh(0.,None)))
        backdrop[extent] = ground[extent]
        depth[extent] = 1/ground_hit[extent]
        labels[extent] = LAND
        for mesh, label in static:
            self.draw(mesh, self.base, label)
            if label != LAND:
                self.draw(mesh, self.reflected, label, mirrored=True)
        if extra_land is not None:
            self.draw(extra_land,self.reflected,LAND,mirrored=True)
        cabin, _, emission = house
        emitting_faces = cabin[emission>.5]
        self.window_gloss = None
        if len(emitting_faces):
            self.window_gloss = self.lamp_specular(emitting_faces.mean(axis=(0,1)))

    def pond_mask(self):
        # Sample at pixel centers, as the geometry rasterizer does.
        outline = np.asarray([self.camera.project(p) for p in self.scene.pond])
        outline *= (self.res_x,self.res_y)
        mask = np.zeros((self.height,self.width), dtype=bool)
        for (x,y), (u,v) in zip(outline, np.roll(outline,-1,axis=0)):
            if y == v:
                continue
            first = max(0, int(np.ceil(min(y,v)-.5)))
            last = min(self.height, int(np.ceil(max(y,v)-.5)))
            crossing = x+(np.arange(first,last)+.5-y)*(u-x)/(v-y)
            mask[first:last] ^= self.cols[first:last]+.5 < crossing[:,None]
        return mask

    def terrain_hit(self, floor, lake):
        """Find the ground surface along each ray near the pond."""
        shore = np.asarray(self.scene.pond)[:, :2]
        margin = BANK_WIDTH*self.scene.bank_spread
        if self.scene.bank_spread>1.:
            margin *= 2.3
        left, near_y = shore.min(axis=0)-margin
        right, far_y = shore.max(axis=0)+margin
        x, y = self.ray_x*floor, self.ray_y*floor
        near = (x>=left) & (x<=right) & (y>=near_y) & (y<=far_y) & ~self.pond
        rows, cols = np.nonzero(near)
        sloping = self.scene.ground_height(x[near], y[near]) < GRASS
        rows, cols = rows[sloping], cols[sloping]
        sample = rows, cols
        rx, ry, rz = self.ray_x[sample], self.ray_y[sample], self.ray_z[sample]
        above, below = floor[sample], lake[sample]
        for _ in range(12):
            hit = (above+below)/2
            height = self.scene.ground_height(rx*hit, ry*hit)
            air = self.camera.eye_height+rz*hit > height
            above = np.where(air, hit, above)
            below = np.where(air, below, hit)
        ground = floor.copy()
        ground[sample] = (above+below)/2
        return ground

    def reflect_ground(self, lake_hit):
        """Find where outgoing mirror rays run into the near-water slope."""
        band = (self.shore_distance>0) & (self.shore_distance<60.)
        rows, cols = np.nonzero(band)
        x, y = self.water_x[band], self.water_y[band]
        mid = GRASS/self.camera.eye_height
        reaches_land = self.scene.ground_height(x*(1+mid), y*(1+mid))>=0
        rows, cols = rows[reaches_land], cols[reaches_land]
        x, y = x[reaches_land], y[reaches_land]
        first = np.full_like(x, np.inf)
        for height in np.linspace(.025,GRASS-.001,12):
            gain = 1+height/self.camera.eye_height
            hit = self.scene.ground_height(x*gain,y*gain)>=height
            first = np.minimum(first, np.where(hit, gain, np.inf))
        visible = np.isfinite(first)
        sample = rows[visible], cols[visible]
        gain = first[visible]
        color, depth, labels = self.reflected
        # The face seen from water is shaded by the bank itself.
        color[sample] = u8(.63*self.ground(self.water_x[sample]*gain,self.water_y[sample]*gain,
                                         (gain-1)*self.camera.eye_height))
        depth[sample] = 1/(lake_hit[sample]*gain)
        labels[sample] = LAND

    def lamp_specular(self, lamp):
        """A rough-water lobe evaluated from the window and camera directions."""
        lake = self.lake
        x, y = self.water_x[lake], self.water_y[lake]
        viewer = np.stack((-x,-y,np.full_like(x,self.camera.eye_height)),axis=-1)
        source = np.stack((lamp[0]-x,lamp[1]-y,np.full_like(x,lamp[2])),axis=-1)
        view = viewer/np.linalg.norm(viewer,axis=-1,keepdims=True)
        incoming = source/np.linalg.norm(source,axis=-1,keepdims=True)
        half = view+incoming
        slope = half[...,:2]/half[...,2:3]
        radial = viewer[...,:2]/np.linalg.norm(viewer[...,:2],axis=-1,keepdims=True)
        along = np.sum(slope*radial,axis=-1)
        across = slope[...,0]*radial[...,1]-slope[...,1]*radial[...,0]
        roughness_along, roughness_across = self.scene.water_roughness
        lobe = np.exp(-.5*((along/roughness_along)**2+(across/roughness_across)**2))
        candidates = (lobe>.006) & self.pond[lake] & ((.18*source[...,0]+source[...,1])>0)
        x, y = x[candidates], y[candidates]
        in_shadow = np.zeros(len(x), dtype=bool)
        for height in np.linspace(.033,min(lamp[2],GRASS)-.001,10):
            t = height/lamp[2]
            in_shadow |= self.scene.ground_height(x+t*(lamp[0]-x),y+t*(lamp[1]-y))>=height
        gloss = np.zeros_like(lobe)
        gloss[candidates] = np.where(in_shadow, 0., lobe[candidates])
        return gloss

    def sky(self, z):
        height = smooth((z+.07)/.64)[...,None]
        color = np.array((171.,190.,202.))*(1-height) + np.array((84.,132.,181.))*height
        sx = self.ray_x/self.ray_y
        cloud = noise(5*sx+1., 16*z+4.2)*.72+noise(11*sx+18,29*z-6.3)*.28
        cloud = smooth((cloud-.49)/.32) * np.exp(-((z-.19)/.21)**2)
        light = np.exp(-((sx+.77)/.83)**2-((z-.18)/.41)**2)
        return u8(color+cloud[...,None]*(17,15,14)+light[...,None]*(19,10,3))

    def blank(self, image):
        return image, np.zeros((self.height,self.width),np.float32), np.zeros((self.height,self.width),np.uint8)

    def ground(self, x, y, elevation):
        x, y = np.clip(x,-130,130), np.minimum(y,230)
        broad = .55*noise(.53*x,.26*y)+.32*noise(1.34*x,.95*y)+.13*noise(4.4*x,3.9*y)
        grain = noise(44*x,44*y)
        grass = np.array((55,73,33)) + broad[...,None]*(63,58,33) + grain[...,None]*(16,18,10)
        root_x,root_y,_ = self.scene.trunk[0]
        distance = ((x-root_x)/3.3)**2+((y-root_y)/3.4)**2
        litter = smooth((noise(16*x,18*y)-.61)*4.5)*np.clip(.23+1.5*np.exp(-distance),0,1)
        straw = np.array((120,78,38))+grain[...,None]*(66,41,15)
        grass = grass*(1-litter[...,None])+straw*litter[...,None]
        damp = .84*(1-smooth(elevation/(.089+.051*broad)))
        soil = np.array((65,56,39))+grain[...,None]*(28,23,14)
        grass = grass*(1-damp[...,None])+soil*damp[...,None]
        mist = .69*(1-np.exp(-.010*np.maximum(y-14,0)))
        return u8(grass*(1-mist[...,None])+HAZE*mist[...,None])

    def projection(self, vertices):
        x,y,z = np.moveaxis(vertices,-1,0)
        dz = z-self.camera.eye_height
        distance = self.c*y-self.s*dz
        inverse = 1/np.maximum(distance,.15)
        vx = self.camera.principal_x*self.res_x+self.camera.focal*x*inverse*self.res_x
        vy = self.camera.principal_y*self.res_y-self.camera.focal*(self.s*y+self.c*dz)*inverse*self.res_y
        return np.ascontiguousarray(np.stack((vx,vy,inverse),axis=-1),dtype=np.float32), distance

    def shade_ground(self, ground, sources):
        shadow,depth,labels = self.blank(np.zeros_like(ground))
        tri = np.concatenate([mesh[0] for mesh in sources])
        height = np.maximum(0,tri[...,2]-GRASS)
        vertices = tri-height[...,None]*self.light_direction/self.light_direction[2]
        vertices[...,2] = GRASS
        points, distance = self.projection(vertices)
        mask = (distance>.15).all(axis=1)
        white = np.full((int(mask.sum()),3),255,np.uint8)
        ids = np.ones(mask.sum(),np.uint8)
        self.raster(points[mask],white,ids,len(ids),self.width,self.height,depth,shadow,labels)
        shade = cv2.GaussianBlur(shadow[...,0],(0,0),3.2*self.res_x)/255
        ground[:] = u8(ground*(1-shade[...,None]*self.shadow_strength))

    def draw(self, mesh, buffers, label, *, mirrored=False, bark_faces=0, face_mask=None,
             canopy_light=1.):
        triangles, albedo, emission = mesh
        shade = triangles
        if canopy_light==0.:
            color = World.shade(self,triangles,albedo,emission,label)
        else:
            color = self.shade(triangles,albedo,emission,label)
        if 0.<canopy_light<1.:
            open_light = World.shade(self,triangles,albedo,emission,label)
            color = u8(open_light*(1.-canopy_light)+color*canopy_light)
        if mirrored:
            shade = triangles*np.array((1,1,-1),dtype=np.float32)
        points, distance = self.projection(shade)
        front = np.all(distance>.15,axis=1)
        if face_mask is not None:
            front &= face_mask
        selected = points[front]
        ids = np.full(len(triangles),label,np.uint8)
        if label == HOUSE:
            ids[albedo[:,2] > albedo[:,0]+4] = ROOF
            ids[emission>.5] = WINDOW
        elif label == TREE:
            ids[:bark_faces] = BARK
        image,depth,labels = buffers
        self.raster(selected,color[front],ids[front],len(selected),self.width,self.height,depth,image,labels)

    def shade(self, triangles, albedo, emission, label):
        n = np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])
        n /= np.maximum(1e-8,np.linalg.norm(n,axis=1,keepdims=True))
        normal_light = np.sum(n*self.light_direction,axis=1)
        if label in (TREE,LAND):
            normal_light = np.abs(normal_light)
        light = .56+.49*np.maximum(0,normal_light)
        center = triangles.mean(axis=1)
        face_light = np.sqrt(light)[:,None]
        rgb = albedo*face_light + (1-face_light)*np.array((2,9,15))
        glow = np.minimum(1.,emission)[...,None]
        rgb = rgb*(1-glow)+albedo*glow
        fog = .62*(1-np.exp(-.008*np.maximum(center[:,1]-22,0)))
        return u8(rgb*(1-fog[:,None])+HAZE*fog[:,None])

    def water(self, images, reflection, time, sim, *, phase=None, wrap_phase=0., wrap_mix=0.,
              breeze=0., gust_age=0., window_light=1.):
        rgb, depth, ids = images
        lake = self.lake
        mask = self.pond[lake] & (depth[lake]<self.water_depth[lake])
        x,y = self.water_x[lake], self.water_y[lake]
        local_y = self.rows[lake]-lake.start
        xpos = self.cols[lake]
        phase = time if phase is None else phase
        film = .60*np.sin(3.8*x+5.7*y+.96*phase)+.40*np.sin(8.6*y-1.8*x-1.55*phase)
        patches = noise(3.6*x+.17*phase, 11.8*y)
        facets = (.58*np.sin(18.1*y+1.2*x+2.5*patches+.84*film+2.2*phase)
                  +.42*np.sin(26.2*y-2.4*x-1.9*phase))*(.42+.58*patches)
        heading = np.sin(3.1*y-1.1*x+.78*phase)
        if wrap_mix>0.:
            loop_film = .60*np.sin(3.8*x+5.7*y+.96*wrap_phase)+.40*np.sin(8.6*y-1.8*x-1.55*wrap_phase)
            loop_patches = noise(3.6*x+.17*wrap_phase,11.8*y)
            loop_facets = (.58*np.sin(18.1*y+1.2*x+2.5*loop_patches+.84*loop_film+2.2*wrap_phase)
                           +.42*np.sin(26.2*y-2.4*x-1.9*wrap_phase))*(.42+.58*loop_patches)
            film = film*(1.-wrap_mix)+loop_film*wrap_mix
            facets = facets*(1.-wrap_mix)+loop_facets*wrap_mix
            heading = heading*(1.-wrap_mix)+np.sin(3.1*y-1.1*x+.78*wrap_phase)*wrap_mix
        air = 0. if sim is None else np.hypot(*sim.at(time).wind[:2])*.17
        horizontal = 1.1*heading + air*film
        vertical = (1.7+air)*film+(4.2+.5*air)*facets
        gust = 0.
        if breeze>0.:
            distance = x+.28*y+4.8-6.4*gust_age
            gust = breeze*np.exp(-.5*(distance/(.83+.18*gust_age))**2)
            vertical += 22.*gust*np.sin(1.15*x+18.*y-14.1*gust_age)
        circles = np.zeros_like(x)
        if sim is not None:
            for ring in sim.ripples_at(time):
                offset = (np.hypot(x-ring.position[0],y-ring.position[1])-ring.radius)/.058
                crest = np.exp(-.5*offset**2)*min(1.,ring.amplitude/.014)
                circles = np.maximum(circles,crest)
                vertical += 4.5*crest*np.clip(offset,-1.7,1.7)
        map_x = (xpos+horizontal*self.res_x).astype(np.float32)
        map_y = (local_y+vertical*self.res_y).astype(np.float32)
        mirror = reflection[0][lake]
        # The same wave slopes soften every reflected surface, including the roof.
        rough = cv2.GaussianBlur(mirror,(0,0),2.3*self.res_x,sigmaY=19.*self.res_y)
        rough = cv2.addWeighted(rough,.82,mirror,.18,0.)
        warped = cv2.remap(rough,map_x,map_y,cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_REPLICATE)
        mirrored = cv2.remap(reflection[2][lake],map_x,map_y,cv2.INTER_NEAREST,
                             borderMode=cv2.BORDER_REPLICATE)
        materials = np.where(np.isin(mirrored,(HOUSE,ROOF,TREE,BARK)),REFLECTION,WATER)
        materials[mirrored==WINDOW] = WINDOW_REFLECTION
        fresnel = self.fresnel[lake][...,None]
        depth_color = np.array((27., 52., 54.))
        tint = warped*(.75,.86,.88)
        color = tint*fresnel+depth_color*(1-fresnel)
        glints = np.maximum(0., facets-.14)*noise(8*x, 19*y)*15
        if self.scene.water_glint:
            # Wider ripples carry broken highlights beyond the short capillary film.
            p = 7.8*y+.69*x
            wave_noise = 2.1*noise(1.2*x,2.6*y)
            wavetrain = np.sin(p-5.1*phase+wave_noise)
            if wrap_mix>0.:
                wavetrain = (1.-wrap_mix)*wavetrain+wrap_mix*np.sin(p-5.1*wrap_phase+wave_noise)
            glints += self.scene.water_glint*smooth((wavetrain-.63)/.37)*noise(3.1*x,4.4*y)
        glints += gust*(38.+76.*smooth((facets+.09)/.69))
        color += (film[...,None]*2+glints[...,None]+circles[...,None]*43)*(.51,.91,.96)
        color *= 1-.28*self.shore_shadow[lake][...,None]
        if self.window_gloss is not None:
            specular = self.window_gloss*(.21+.79*smooth((facets+.54)/1.02))*window_light
            specular *= 1-.62*self.shore_shadow[lake]
            color += specular[...,None]*(183.,108.,27.)
            materials[specular>.20] = WINDOW_REFLECTION
        rgb[lake][mask] = u8(color[mask])
        ids[lake][mask] = materials[mask]

    def at(self, time, sim=None):
        image = tuple(layer.copy() for layer in self.base)
        reverse = tuple(layer.copy() for layer in self.reflected)
        tree = self.tree.mesh(time,sim)
        self.draw(tree,image,TREE,bark_faces=len(self.tree.wood_points))
        self.draw(tree,reverse,TREE,mirrored=True,bark_faces=len(self.tree.wood_points))
        self.water(image,reverse,time,sim)
        if sim is not None:
            fallen = falling_mesh(sim,time,self.tree.leaves)
            if fallen is not None:
                self.draw(fallen,image,TREE)
        return image[0], image[2]
