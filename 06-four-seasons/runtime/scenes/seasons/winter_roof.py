"""Snow accumulation and local slab release on the Old Orchard roof.

The static roof–snow bond gives way to downslope gravity. The friction and
remaining shear resistance are staging coefficients, not calibrated slate data.
See https://www.mdpi.com/2075-5309/14/4/1036 for the interface mechanism.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from math import cos, pi, sin, sqrt

import numpy as np

from scenes.seasons.cottage import _Mesh
from scenes.seasons.model import GRASS, GRAVITY, Scene, Vec3
from scenes.seasons.orchard_cottage import LEFT_RAKE, RAKE_DEPTH, RIDGE, RIGHT_RAKE, _roof_height

LOAD_TIME = 9.30
RELEASE_TIME = 9.55

SLAB_START = .32
SLAB_END = 1.14
SLAB_NEAR = .17
SLAB_FAR = .86
CENTER_X = (SLAB_START+SLAB_END)/2
CENTER_Y = (SLAB_NEAR+SLAB_FAR)/2
CENTER_LIFT = .107
IMPACT_DECELERATION_TIME = .36
SNOW = (232, 242, 249)
MeshArrays = tuple[np.ndarray, np.ndarray, np.ndarray]


@dataclass(frozen=True)
class RoofEvent:
    phase: str
    position: Vec3
    velocity: Vec3


@dataclass(frozen=True)
class _Route:
    x: float
    y: float
    lift: float
    eave_after: float
    flight_time: float
    exit_x_velocity: float
    exit_z_velocity: float


def _slope(x, y):
    step = .0005
    return (_roof_height(x+step,y)-_roof_height(x-step,y))/(2*step)


_drop_per_metre = (_roof_height(CENTER_X,CENTER_Y)-_roof_height(RIGHT_RAKE,CENTER_Y))/(RIGHT_RAKE-CENTER_X)
# Horizontal component of inclined-plane gravity, with kinetic friction and residual drag.
_ACCELERATION = .76*GRAVITY*(_drop_per_metre-.26)/(1+.091**2+_drop_per_metre**2)


@lru_cache(maxsize=1024)
def _route(x, y, lift):
    at_edge = sqrt(2.*(RIGHT_RAKE-x)/_ACCELERATION)
    exit_x = _ACCELERATION*at_edge
    exit_z = _slope(RIGHT_RAKE,y)*exit_x
    drop = _roof_height(RIGHT_RAKE,y)-GRASS
    flight = (exit_z+sqrt(exit_z**2+2*GRAVITY*drop))/GRAVITY
    return _Route(x,y,lift,at_edge,flight,exit_x,exit_z)


_CENTER_ROUTE = _route(CENTER_X,CENTER_Y,CENTER_LIFT)
EAVE_TIME = RELEASE_TIME+_CENTER_ROUTE.eave_after
IMPACT_TIME = EAVE_TIME+_CENTER_ROUTE.flight_time
SETTLE_TIME = IMPACT_TIME+IMPACT_DECELERATION_TIME


def _track(route, time):
    since_release = max(0.,time-RELEASE_TIME)
    since_eave = since_release-route.eave_after
    impact_age = since_eave-route.flight_time
    y,lift = route.y,route.lift
    if since_eave < 0.:
        x = route.x+.5*_ACCELERATION*since_release**2
        vx = _ACCELERATION*since_release
        return (x,y,_roof_height(x,y)+lift),(vx,0.,_slope(x,y)*vx)
    if impact_age < 0.:
        x = RIGHT_RAKE+route.exit_x_velocity*since_eave
        z = _roof_height(RIGHT_RAKE,y)+lift+route.exit_z_velocity*since_eave-.5*GRAVITY*since_eave**2
        return (x,y,z),(route.exit_x_velocity,0.,route.exit_z_velocity-GRAVITY*since_eave)

    duration = IMPACT_DECELERATION_TIME
    age = min(impact_age,duration)
    velocity = .22*route.exit_x_velocity
    at_impact = RIGHT_RAKE+route.exit_x_velocity*route.flight_time
    x = at_impact+velocity*age*(1.-.5*age/duration)
    # Compaction transfers the slab into a low pile instead of a rigid sheet.
    z = GRASS+lift*(1.-.78*age/duration)
    return (x,y,z),(velocity*(1.-age/duration),0.,-.78*lift/duration if impact_age < duration else 0.)


def _to_world(scene, local):
    peak = scene.camera.at_depth((888.,478.),20.45)
    scale = (peak[2]-GRASS)/(RIDGE-GRASS)
    x,y,z = np.moveaxis(np.asarray(local),-1,0)
    return np.stack((peak[0]+x+.677*y,peak[1]-.091*x+.112*y-.38*np.maximum(-y,0.),
                     GRASS+(z-GRASS)*scale),axis=-1)


def roof_event(scene: Scene, time: float) -> RoofEvent:
    """Position and velocity of the marked slab center in the animation."""
    local, direction = _track(_CENTER_ROUTE,time)
    position = _to_world(scene,local)
    velocity = _to_world(scene,np.asarray(local)+direction)-position
    if time < LOAD_TIME:
        phase = "accumulating"
    elif time < RELEASE_TIME:
        phase = "loaded"
    elif time < EAVE_TIME:
        phase = "sliding"
    elif time < IMPACT_TIME:
        phase = "falling"
    elif time < SETTLE_TIME:
        phase = "impact"
    else:
        phase = "resting"
        velocity = (0.,0.,0.)
    return RoofEvent(phase,tuple(position),tuple(velocity))


def _border(x, y):
    if y == SLAB_NEAR:
        return y+.021*sin(6*x+.7)+.018*sin(13*x)
    if y == SLAB_FAR:
        return y+.037*sin(5*x-1.)+.016*cos(17*x)
    return y


def _sheet(mesh, x0, x1, y0, y1, load, *, slide_time=None):
    if x1-x0 < .008:
        return
    nx = max(3,round((x1-x0)/.13)+1)
    ny = max(3,round((y1-y0)/.105)+1)
    xs = np.linspace(x0,x1,nx)
    vertices = np.empty((nx,ny,3))
    sole = np.empty_like(vertices)
    for i,x in enumerate(xs):
        for j,y in enumerate(np.linspace(_border(x,y0),_border(x,y1),ny)):
            roughness = .58*sin(10.8*x+5.2*y)+.42*sin(4.1*x-17.8*y)
            lift = .039+load*(.117+.031*roughness)
            if slide_time is None:
                base = _roof_height(x,y)
                vertices[i,j] = x,y,base+lift
                sole[i,j] = x,y,base+.012
            else:
                vertices[i,j],_ = _track(_route(x,y,lift),slide_time)
                sole[i,j],_ = _track(_route(x,y,.012),slide_time)
    for i in range(nx-1):
        for j in range(ny-1):
            color = 1.+.023*sin(5.4*xs[i]+16.1*vertices[i,j,1])
            mesh.quad(vertices[i,j],vertices[i+1,j],vertices[i+1,j+1],vertices[i,j+1],np.asarray(SNOW)*color)
    edge = ([(i,0) for i in range(nx)]
            +[(nx-1,j) for j in range(1,ny)]
            +[(i,ny-1) for i in range(nx-2,-1,-1)]
            +[(0,j) for j in range(ny-2,0,-1)])
    for a,b in zip(edge,edge[1:]+edge[:1]):
        mesh.quad(sole[a],sole[b],vertices[b],vertices[a],(192,211,227))


def _pile(mesh, time, load):
    at_impact = IMPACT_TIME-.125
    progress = np.clip((time-at_impact)/.42,0.,1.)
    if progress <= 0.:
        return
    center,_ = _track(_CENTER_ROUTE,SETTLE_TIME)
    x,y = center[:2]
    angles = np.arange(15)*2*pi/15
    radius = np.sqrt(progress)
    near, rim = [], []
    for a in angles:
        segment = 1.+.17*cos(3*a+.8)+.12*sin(5*a)
        dx,dy = .36*radius*segment*cos(a),.42*radius*segment*sin(a)
        rim.append((x+dx,y+dy,GRASS+.012))
        near.append((x+.55*dx,y+.55*dy,GRASS+.12*progress*(1.+.14*cos(4*a))))
    crown = x-.024,y+.046,GRASS+.285*progress*load
    for i in range(len(rim)):
        j = (i+1)%len(rim)
        color = np.asarray(SNOW)*(.91+.045*cos(2*angles[i]))
        mesh.quad(rim[i],rim[j],near[j],near[i],color)
        mesh.triangle(near[i],near[j],crown,SNOW)


def _scatter(mesh, time, load):
    for index in range(8):
        age = time-IMPACT_TIME+.092-.021*index
        if age <= 0. or age >= .31:
            continue
        a = index*2.39996
        dz = (1.18+.16*(index%4))*age-.5*GRAVITY*age**2
        if dz < 0.:
            continue
        center,_ = _track(_CENTER_ROUTE,IMPACT_TIME)
        x = center[0]+.025+(.34+.64*cos(a))*age
        y = center[1]+.92*sin(a)*age
        z = GRASS+.047+dz
        r = (.046+.01*(index%3))*load
        rim = ((x-r,y,z),(x,y-r,z),(x+r,y,z),(x,y+r,z))
        for i in range(4):
            j = (i+1)%4
            mesh.triangle(rim[i],rim[j],(x,y,z+r*.73),SNOW)
            mesh.triangle(rim[j],rim[i],(x,y,z-r*.73),(184,205,222))


def _world_mesh(scene, mesh) -> MeshArrays:
    if mesh.triangles:
        return _to_world(scene,mesh.triangles),np.asarray(mesh.albedo),np.asarray(mesh.emission)
    return np.empty((0,3,3)),np.empty((0,3)),np.empty(0)


def roof_snow(
    scene: Scene, time: float, snow_load: float, *, separate: bool = False
) -> MeshArrays | tuple[MeshArrays, MeshArrays]:
    """Return one snow mesh, or separate stationary and moving meshes."""
    mesh = _Mesh()
    moving = _Mesh() if separate else mesh
    load = float(np.clip(snow_load,0.,1.))
    if load <= 0.:
        return (_world_mesh(scene,mesh), _world_mesh(scene,moving)) if separate else _world_mesh(scene,mesh)

    edge = RIGHT_RAKE*(.16+.84*sqrt(load))
    far = RAKE_DEPTH-.048
    _sheet(mesh,.013,edge,.044,SLAB_NEAR,load)
    _sheet(mesh,.013,edge,SLAB_FAR,far,load)
    _sheet(mesh,LEFT_RAKE*(.13+.87*sqrt(load)),-.012,.048,far,load)
    _sheet(mesh,.013,min(SLAB_START,edge),SLAB_NEAR,SLAB_FAR,load)

    # The slab entrains snow beneath its downhill edge and exposes the slates.
    swept,_ = _track(_route(SLAB_END,CENTER_Y,.039),time)
    _sheet(mesh,min(RIGHT_RAKE,swept[0]),edge,SLAB_NEAR,SLAB_FAR,load)
    slide_time = None if time < RELEASE_TIME else time
    slab_end = min(SLAB_END,edge)
    fracture = .067*np.clip((time-EAVE_TIME+.035)/.20,0.,1.)
    if fracture <= .008:
        pieces = ((SLAB_START,slab_end),)
    else:
        split = .57*slab_end+.43*SLAB_START
        pieces = ((SLAB_START,split-fracture/2),(split+fracture/2,slab_end))
    if time < SETTLE_TIME:
        slab_mesh = mesh if slide_time is None else moving
        for start,end in pieces:
            _sheet(slab_mesh,start,end,SLAB_NEAR,SLAB_FAR,load,slide_time=slide_time)
        _scatter(moving,time,load)
    _pile(mesh,time,load)
    stationary = _world_mesh(scene,mesh)
    return (stationary, _world_mesh(scene,moving)) if separate else stationary
