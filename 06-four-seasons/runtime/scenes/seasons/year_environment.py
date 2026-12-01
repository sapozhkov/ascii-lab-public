"""Daylight, meadow, and high snow around the orchard through one year.

Solar geometry follows https://gml.noaa.gov/grad/solcalc/solareqns.PDF.
The snow masks represent branch interception and longer retention aloft
(Hedstrom & Pomeroy, 1998; Matiu et al., 2021, doi:10.5194/tc-15-1343-2021).
"""

from __future__ import annotations

from functools import lru_cache
from math import acos, atan2, cos, pi, radians, sin

import cv2
import numpy as np

from .model import GRASS
from .orchard_cottage import orchard_cottage
from .world import DISTANCE, LAND, SKY, noise, smooth, u8


# A fictional orchard by the Gosau foothills. Times are local solar time.
LATITUDE = radians(47.53)
LONGITUDE_DEGREES = 13.51
SEASON_DAYS = (298, 355, 120, 194)


def solar_declination(day: float) -> float:
    """NOAA fractional-year approximation at local noon, in radians."""
    year = 2.*pi*(day-1.)/365.
    return (.006918-.399912*cos(year)+.070257*sin(year)
            -.006758*cos(2.*year)+.000907*sin(2.*year)
            -.002697*cos(3.*year)+.001480*sin(3.*year))


def _east_north_up(declination, hour):
    cd, sd = cos(declination), sin(declination)
    return (-cd*sin(hour),
            cos(LATITUDE)*sd-sin(LATITUDE)*cd*cos(hour),
            sin(LATITUDE)*sd+cos(LATITUDE)*cd*cos(hour))


DECLINATIONS = np.array(tuple(solar_declination(day) for day in SEASON_DAYS))
# Match the approved October key: 26° high and to the right behind camera.
_reference = np.array((.72, -.56, .44))
_reference /= np.linalg.norm(_reference)
_altitude = _reference[2]
_declination = DECLINATIONS[0]
REFERENCE_HOUR = acos((_altitude-sin(LATITUDE)*sin(_declination))
                      /(cos(LATITUDE)*cos(_declination)))
_east, _north, _ = _east_north_up(_declination, REFERENCE_HOUR)
CAMERA_BEARING = atan2(_east, _north)-atan2(_reference[0], _reference[1])


def sun_direction(state):
    """World unit vector toward the off-camera sun for one seasonal state."""
    weights = np.array((state.autumn, state.winter, state.spring, state.summer))
    declination = float(np.sum(weights*DECLINATIONS))
    east, north, up = _east_north_up(declination, REFERENCE_HOUR+state.hour_angle)
    c, s = cos(CAMERA_BEARING), sin(CAMERA_BEARING)
    return np.array((east*c-north*s, east*s+north*c, up), dtype=np.float32)


def _points(world, depth, mirrored):
    distance = np.divide(1., depth, out=np.zeros_like(depth), where=depth>0.)
    direction = -1. if mirrored else 1.
    return np.stack((world.ray_x*distance, world.ray_y*distance,
                     direction*(world.camera.eye_height+world.ray_z*distance)), axis=-1)


def _normal_field(points):
    down, right = np.gradient(points, axis=(0, 1))
    normal = np.cross(down, right)
    length = np.linalg.norm(normal, axis=-1)
    normal /= np.maximum(length, 1.e-9)[..., None]
    return normal


class _SeasonalSurfaces:
    def __init__(self, world, buffer, mirrored):
        rgb, depth, labels = buffer
        points = _points(world, depth, mirrored)
        normal = _normal_field(points)
        distant = labels==DISTANCE
        forest = distant & (points[..., 1]<158.)
        rock = distant & ~forest
        self.land = np.flatnonzero(labels==LAND)
        self.fir = np.flatnonzero(forest)
        self.rock = np.flatnonzero(rock)
        self.sky = np.flatnonzero(labels==SKY)

        x, y, z = points.reshape(-1, 3)[self.land].T
        cover = .61*noise(.91*x, 1.14*y)+.39*noise(3.48*x, 3.26*y)
        self.grass = (.60+.37*smooth((cover-.22)/.62)).astype(np.float32)
        self.damp = (1.-smooth(z/.22)).astype(np.float32)
        self.light = smooth((rgb.reshape(-1, 3)[self.land, 1].astype(np.float32)-23.)/98.)

        x, y, z = points[forest].T
        up = np.abs(normal[forest, 2]) if mirrored else normal[forest, 2]
        whorls = noise(4.8*x+.37*y, 5.1*z-1.28*y)
        snow_shelf = smooth((up-.29)/.52)*smooth((whorls-.30)/.48)
        crown = smooth((z-.46)/1.8)
        depth_fade = np.exp(-.0085*np.maximum(0.,y-29.))
        self.fir_snow = (.80*snow_shelf*crown*depth_fade).astype(np.float32)

        x, y, z = points[rock].T
        strata = .61*noise(.19*x+.48*z, .15*y)+.39*noise(.53*x, .60*z)
        upper = np.abs(normal[rock, 2])
        grip = (.46+.54*smooth((upper-.13)/.75))*smooth((strata-.23)/.54)
        self.winter_rock = (.71*smooth((z-27.)/35.)*grip).astype(np.float32)
        self.spring_rock = (.78*smooth((z-57.)/20.)*grip).astype(np.float32)

        qz = world.ray_z.reshape(-1)[self.sky]
        height = (-qz if mirrored else qz)
        self.sky_low = (1.-smooth((height+.015)/.50)).astype(np.float32)

    def apply(self, rgb, state, daylight):
        pixels = rgb.reshape(-1, 3)
        if state.spring or state.summer or state.winter:
            land = pixels[self.land].astype(np.float32)
            plant = self.grass*(state.spring*.93+state.summer)
            summer = self.grass*state.summer
            land *= 1.+plant[:, None]*np.array((-.18,.075,-.035),np.float32)
            land += plant[:, None]*self.light[:, None]*np.array((1.,9.,5.),np.float32)
            land += summer[:, None]*self.light[:, None]*np.array((7.,4.,-2.),np.float32)
            land *= 1.-self.damp[:, None]*state.spring*np.array((.11,.075,.045),np.float32)
            land *= 1.-state.winter*np.array((.086,.08,.05),np.float32)
            pixels[self.land] = u8(land)

        if state.winter:
            fir = pixels[self.fir].astype(np.float32)
            powder = self.fir_snow*state.winter
            pixels[self.fir] = u8(fir + powder[:, None]*(np.array((160.,187.,199.))-fir))
        if state.winter or state.spring:
            stone = pixels[self.rock].astype(np.float32)
            fraction = state.winter*self.winter_rock+state.spring*self.spring_rock
            pixels[self.rock] = u8(stone + fraction[:, None]*(np.array((184.,202.,219.))-stone))

        # Let air colour respond gently to the length of the sun's atmospheric path.
        contrast = daylight-_altitude
        if abs(contrast)>1.e-5:
            sky = pixels[self.sky].astype(np.float32)
            change = contrast*((.40+.60*self.sky_low)[:, None]*np.array((9.,11.,14.)))
            pixels[self.sky] = u8(sky+change)


def _large_faces(faces, minimum):
    area = np.linalg.norm(np.cross(faces[:, 1]-faces[:, 0],
                                  faces[:, 2]-faces[:, 0]), axis=1)*.5
    return faces[area>minimum]


def _foliage_volume(faces):
    centers = faces.mean(axis=1)
    cells = np.floor(centers/.31).astype(np.int16)
    _, index, count = np.unique(cells, axis=0, return_inverse=True, return_counts=True)
    centers = np.column_stack([np.bincount(index, weights=axis)/count for axis in centers.T])
    keep = count>=3
    radius = .194+.012*np.minimum(np.sqrt(count[keep]), 4.)
    corners = np.array(((1.,0.,0.),(0.,1.,0.),(-1.,0.,0.),(0.,-1.,0.),
                        (0.,0.,.86),(0.,0.,-.86)), dtype=np.float32)
    volume = centers[keep, None, :]+radius[:, None, None]*corners
    return volume[:, ((0,1,4),(1,2,4),(2,3,4),(3,0,4),
                      (1,0,5),(2,1,5),(3,2,5),(0,3,5)), :].reshape(-1,3,3).astype(np.float32)


class YearEnvironment:
    """Recolour matched geometry and cast the orchard’s moving daylight shadow."""

    def __init__(self, world):
        self.world = world
        self.surface = _SeasonalSurfaces(world, world.base, False)
        self.mirror = _SeasonalSurfaces(world, world.reflected, True)
        house_mesh = orchard_cottage(world.scene)
        tree_mesh = world.tree.mesh(0.)
        house, tree = house_mesh[0].astype(np.float32), tree_mesh[0]
        wood = len(world.tree.wood_points)
        self.solid = np.concatenate((_large_faces(house, .022), _large_faces(tree[:wood], .006)))
        self.foliage = _foliage_volume(tree[wood:])
        neutral = np.full_like(world.base[0], 255)
        world.shade_ground(neutral, (house_mesh, tree_mesh))
        self.reference = neutral.reshape(-1, 3)[self.surface.land].astype(np.float32)/255.
        self.shadow_width = max(1, world.width//4)
        self.shadow_height = max(1, world.height//4)
        self.shadow_scale = np.array((self.shadow_width/world.width,
                                      self.shadow_height/world.height,1.), np.float32)

    def _cast(self, triangles, sun, plane=GRASS):
        vertices = triangles.copy()
        height = np.maximum(0., vertices[..., 2]-plane)
        vertices -= height[..., None]*sun/sun[2]
        vertices[..., 2] = plane
        points, distance = self.world.projection(vertices)
        selected = np.ascontiguousarray(points[(distance>.15).all(axis=1)]*self.shadow_scale)
        shape = (self.shadow_height,self.shadow_width)
        rgb = np.zeros((*shape,3), np.uint8)
        depth = np.zeros(shape,np.float32)
        mask = np.zeros(shape,np.uint8)
        white = np.full((len(selected),3),255,np.uint8)
        ids = np.ones(len(selected),np.uint8)
        self.world.raster(selected,white,ids,len(ids),shape[1],shape[0],depth,rgb,mask)
        return cv2.GaussianBlur(mask.astype(np.float32),(0,0),.78)

    @lru_cache(maxsize=20)
    def _shadows(self, x, y, z):
        direction = np.array((x, y, max(z, 1)), dtype=np.float32)
        return self._cast(self.solid, direction), self._cast(self.foliage, direction)

    def land_shadow(self, state, direction):
        key = tuple(np.rint(direction*1024).astype(int))
        solid, leaves = self._shadows(*key)
        cover = .94*state.autumn+.46*state.spring+state.summer
        shade = solid+(1.-solid)*leaves*cover
        shadow = cv2.resize(shade,(self.world.width,self.world.height),interpolation=cv2.INTER_LINEAR)
        return shadow.ravel()[self.surface.land]

    def contact_shadow(self, triangles, direction, plane):
        shadow = self._cast(triangles,direction,plane)
        return cv2.resize(shadow,(self.world.width,self.world.height),interpolation=cv2.INTER_LINEAR)

    def apply(self, image_tuple, reverse_tuple, state, direction=None):
        """Update lighting and seasonal materials in RGB, preserving depth and tags."""
        if direction is None and state.autumn>=1. and abs(state.hour_angle)<1.e-8:
            return
        override = direction is not None
        direction = sun_direction(state) if direction is None else direction
        self.surface.apply(image_tuple[0], state, direction[2])
        self.mirror.apply(reverse_tuple[0], state, direction[2])
        if direction[2]<=0.:
            return

        shadow = self.land_shadow(state,direction)
        strength = np.asarray(self.world.shadow_strength,dtype=np.float32)
        daylight = .70+.28*smooth((direction[2]-.22)/.40)
        target = (1.-shadow[:, None]*strength*daylight)/self.reference
        change = max(float(smooth((1.-state.autumn)/.58)),
                     float(smooth(abs(state.hour_angle)/.13)))
        if override:
            change = 1.
        pixels = image_tuple[0].reshape(-1, 3)
        pixels[self.surface.land] = u8(pixels[self.surface.land]*(1.+change*(target-1.)))
