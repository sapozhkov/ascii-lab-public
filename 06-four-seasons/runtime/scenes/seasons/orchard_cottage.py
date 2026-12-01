"""Steep timber cottage on the far bank of the Old Orchard composition."""

from __future__ import annotations

import numpy as np

from scenes.seasons.cottage import _Mesh
from scenes.seasons.model import GRASS, Scene, Vec3

FRONT = .52
BACK = 2.63
LEFT = -1.54
RIGHT = 1.56
LEFT_RAKE = -1.84
RIGHT_RAKE = 1.98
RAKE_DEPTH = 2.80
RIDGE = 6.48
SILL = 1.10

CEDAR = (104, 76, 55)
TRIM = (115, 83, 58)
SLATE = (73, 86, 102)
STONE = (137, 131, 118)


def _roof_height(x, y):
    depth = y/RAKE_DEPTH
    ridge = RIDGE-.84*depth
    if x < 0:
        eave = 2.10-.22*depth
        run = x/LEFT_RAKE
    else:
        eave = 2.29-.19*depth
        run = x/RIGHT_RAKE
    return ridge+(eave-ridge)*run*(1.17-.17*run)


def _slate(mesh):
    def point(x, y, lift=0.):
        return x,y,_roof_height(x,y)+lift

    for edge, side in ((LEFT_RAKE,-1),(RIGHT_RAKE,1)):
        cuts = np.linspace(edge,0.,31)
        base_depths = np.linspace(0.,RAKE_DEPTH,11)
        for course, (low, high) in enumerate(zip(cuts[:-1],cuts[1:])):
            x0,x1 = sorted((low,high))
            for y0,y1 in zip(base_depths[:-1],base_depths[1:]):
                mesh.quad(point(x0,y0),point(x1,y0),point(x1,y1),point(x0,y1),(53,62,73))
                mesh.quad(point(x0,y1,-.055),point(x1,y1,-.055),
                          point(x1,y0,-.055),point(x0,y0,-.055),(72,51,37))
            cuts_y = np.arange(.09+(course%2)*.111,RAKE_DEPTH-.08,.222)
            cuts_y += mesh.rng.uniform(-.019,.019,len(cuts_y))
            tile_edges = np.concatenate(([0.],cuts_y,[RAKE_DEPTH]))
            for y0,y1 in zip(tile_edges[:-1],tile_edges[1:]):
                y0,y1 = y0+.005,y1-.005
                tone = mesh.tint(SLATE,.16)
                crown = mesh.rng.uniform(.030,.042)
                lift0,lift1 = (crown,.008) if side < 0 else (.008,crown)
                a,b,c,d = point(x0,y0,lift0),point(x1,y0,lift1),point(x1,y1,lift1),point(x0,y1,lift0)
                mesh.quad(a,b,c,d,tone)
                if side > 0:
                    mesh.quad(b,point(x1,y0),point(x1,y1),c,tone*.59)
                else:
                    mesh.quad(d,point(x0,y1),point(x0,y0),a,tone*.59)
        fascia = (point(edge,0,-.09),point(edge,RAKE_DEPTH,-.09),
                  point(edge,RAKE_DEPTH,.015),point(edge,0,.015))
        mesh.quad(*(fascia if side > 0 else fascia[::-1]),(68,52,41))
        runs = np.linspace(0.,edge,11)
        for a,b in zip(runs[:-1],runs[1:]):
            mesh.beam(point(a,-.026,-.029),point(b,-.026,-.029),.137,.118,(119,99,80))
            mesh.beam(point(a,.016,-.106),point(b,.016,-.106),.062,.098,(80,60,43))

    ridge_cuts = np.linspace(-.01,RAKE_DEPTH,14)
    for y0,y1 in zip(ridge_cuts[:-1],ridge_cuts[1:]):
        color = mesh.tint((94,103,112),.15)
        mesh.quad(point(-.04,y0,.043),point(.04,y0,.043),
                  point(.04,y1,.043),point(-.04,y1,.043),color)


def _boarding(mesh):
    for y,side in ((FRONT,-1),(BACK,1)):
        edges = np.linspace(LEFT,RIGHT,29)
        for x0,x1 in zip(edges[:-1],edges[1:]):
            face_y = y+side*mesh.rng.uniform(.013,.023)
            top0 = _roof_height(x0,y)-.06
            top1 = _roof_height(x1,y)-.06
            color = mesh.tint(CEDAR,.24)
            gap = .009
            face = ((x0,face_y,SILL-.01),(x1-gap,face_y,SILL-.01),
                    (x1-gap,face_y,top1),(x0,face_y,top0))
            mesh.quad(*(face if side < 0 else face[::-1]),color)
            seam = ((x1-gap,face_y,SILL-.01),(x1,face_y,SILL-.01),
                    (x1,face_y,top1),(x1-gap,face_y,top1))
            mesh.quad(*(seam if side < 0 else seam[::-1]),(66,47,35))
    for x, side in ((LEFT,-1),(RIGHT,1)):
        edges = np.linspace(FRONT,BACK,20)
        for y0,y1 in zip(edges[:-1],edges[1:]):
            face_x = x+side*mesh.rng.uniform(.009,.023)
            top0,top1 = _roof_height(x,y0)-.058,_roof_height(x,y1)-.058
            color = mesh.tint((92,68,49),.25)
            face = ((face_x,y0,SILL-.01),(face_x,y1-.009,SILL-.01),
                    (face_x,y1-.009,top1),(face_x,y0,top0))
            mesh.quad(*(face if side > 0 else face[::-1]),color)
            seam = ((face_x,y1-.009,SILL-.01),(face_x,y1,SILL-.01),
                    (face_x,y1,top1),(face_x,y1-.009,top1))
            mesh.quad(*(seam if side > 0 else seam[::-1]),(57,44,34))
    for z, left, right in ((3.38,-1.19,1.12),(4.87,-.62,.54)):
        mesh.beam((left,.405,z),(right,.405,z),.15,.18,TRIM)
        for x in (left+.07,right-.07):
            mesh.box(x-.041,x+.041,.275,.374,z-.128,z+.075,mesh.tint(TRIM,.16))
    mesh.beam((-.052,.43,4.89),(-.052,.43,6.12),.11,.13,(111,80,54))
    for x in (-.51,.47):
        mesh.beam((-.052,.43,4.86),(x,.43,min(_roof_height(x,.43)-.15,5.51)),.066,.10,(82,59,42))


def _front_window(mesh, center, z0, z1, width, *, lit):
    y = FRONT-.089
    left,right = center-width/2,center+width/2
    mesh.box(left-.08,right+.08,y-.013,y+.022,z0-.082,z1+.074,(62,45,31))
    for side in (left,right):
        mesh.box(side-.049,side+.049,y-.050,y+.006,z0-.063,z1+.064,TRIM)
    for height in (z0,z1):
        mesh.box(left-.063,right+.063,y-.056,y+.005,height-.048,height+.048,TRIM)
    if lit:
        colors = ((255,183,68),(255,156,46),(254,207,112),(255,181,57))
        for row, (bottom,top) in enumerate(((z0,(z0+z1)/2),((z0+z1)/2,z1))):
            for i,(start,end) in enumerate(((left,center),(center,right))):
                mesh.box(start,end,y-.030,y-.015,bottom,top,colors[row*2+i],.88+.033*(2*row+i))
    else:
        cuts = np.linspace(left,right,7)
        for start,end in zip(cuts[:-1],cuts[1:]):
            mesh.box(start+.006,end-.004,y-.028,y-.014,z0,z1,mesh.tint((105,76,52),.15))
    zmid = (z0+z1)/2
    mesh.box(center-.029,center+.029,y-.069,y-.020,z0,z1,(111,75,46))
    mesh.box(left,right,y-.068,y-.021,zmid-.028,zmid+.028,(112,76,48))
    mesh.box(left-.086,right+.086,y-.084,y+.018,z0-.084,z0-.044,(129,93,63))


def _entrance(mesh):
    left,right = -1.17,-.47
    y = FRONT-.050
    mesh.box(left-.107,right+.107,y-.02,y+.038,.63,1.98,(34,26,22))
    cuts = np.linspace(left,right,8)
    for x0,x1 in zip(cuts[:-1],cuts[1:]):
        mesh.box(x0+.004,x1-.004,y-.032,y-.017,.64,1.91,mesh.tint((65,46,34),.19))
    for x in (left-.034,right+.034):
        mesh.box(x-.031,x+.031,y-.062,y-.021,.65,2.00,(90,62,41))
    mesh.box(left-.07,right+.07,y-.064,y-.015,1.91,1.99,(101,67,40))
    mesh.box(right-.099,right-.061,y-.080,y-.044,1.22,1.263,(47,42,34))

    for x in (-1.44,-.36):
        mesh.box(x-.070,x+.070,.12,.28,SILL-.15,2.32,TRIM)
        inner = x+.24 if x < -.8 else x-.24
        mesh.beam((x,.145,1.81),(inner,.145,2.22),.079,.11,(119,84,54))
    mesh.beam((-1.67,.115,2.27),(1.57,.115,2.27),.16,.18,(114,78,52))

    def canopy(x,y,lift=0.):
        return x,y,2.32+.71*y+lift

    for row in range(4):
        near,far = .045+row*.134,.045+(row+1)*.136
        edges = np.linspace(-1.71,1.65,18)
        edges[1:-1] += (.058 if row%2 else 0.)
        for x0,x1 in zip(edges[:-1],edges[1:]):
            tone = mesh.tint((105,90,72),.20)
            points = (canopy(x0+.004,near,.029),canopy(x1-.004,near,.029),
                      canopy(x1-.004,far,.003),canopy(x0+.004,far,.003))
            mesh.quad(*points,tone)
            mesh.quad(points[1],points[0],canopy(x0+.004,near,-.014),canopy(x1-.004,near,-.014),tone*.71)

    _front_window(mesh,.54,1.405,2.19,.74,lit=True)
    _front_window(mesh,-.158,3.57,4.32,.47,lit=False)
    x = RIGHT+.050
    mesh.box(x-.033,x+.011,1.30,1.91,1.49,2.22,(78,58,44))
    mesh.box(x+.008,x+.033,1.38,1.83,1.59,2.13,(55,63,62))
    for y in (1.38,1.61,1.83):
        mesh.box(x+.025,x+.053,y-.021,y+.021,1.56,2.16,(110,81,57))
    for z in (1.58,1.84,2.14):
        mesh.box(x+.025,x+.053,1.35,1.87,z-.026,z+.026,(113,83,57))


def _masonry(mesh, rise):
    base = GRASS-max(rise,0.)-.11
    mesh.box(LEFT,RIGHT,FRONT-.009,BACK,base,SILL,(84,76,68))
    for x in (-1.44,-.36):
        mesh.box(x-.091,x+.091,.105,FRONT,base,SILL,(109,102,90))
    for column in range(5):
        z0 = GRASS-.01+column*.155
        z1 = z0+.145
        joint = (.15 if column%2 else .29)
        for left,right in ((LEFT,-1.28),(-.39,RIGHT)):
            cuts = np.arange(left+joint,right-.11,.39)
            cuts += mesh.rng.uniform(-.069,.069,len(cuts))
            edges = np.concatenate(([left],cuts,[right]))
            for x0,x1 in zip(edges[:-1],edges[1:]):
                lift = mesh.rng.uniform(-.012,.012)
                mesh.box(x0+.006,x1-.006,FRONT-.079,FRONT+.014,z0+lift,z1+lift,mesh.tint(STONE,.26))
        for x in (-1.44,-.36):
            mesh.box(x-.10,x+.10,.091,.19,z0,z1,mesh.tint(STONE,.25))
        for y0,y1 in zip(np.linspace(FRONT,BACK,8)[:-1],np.linspace(FRONT,BACK,8)[1:]):
            seam = (.065 if column%2 else 0.)*min(y0-FRONT,BACK-y1,1.)
            mesh.box(RIGHT-.021,RIGHT+.066,y0+seam+.007,y1+seam-.007,z0,z1,mesh.tint(STONE,.26))
    for i,z in enumerate((.378,.46,.548,.633)):
        near = -.55+i*.177
        mesh.box(-1.30+i*.026,-.21-i*.018,near,FRONT,base,z,mesh.tint(STONE,.18))


def _chimney(mesh):
    x0,x1 = -.22,.24
    y0,y1 = 2.03,2.42
    z0,z1 = 4.89,6.38
    mesh.box(x0,x1,y0,y1,z0,z1,(96,91,82))
    for row in range(10):
        lo = z0+.015+row*.147
        hi = lo+.131
        joint = .36 if row%2 else .63
        for first,last in ((0.,joint),(joint,1.)):
            color = mesh.tint((147,139,126),.24)
            mesh.box(x0+(x1-x0)*first+.008,x0+(x1-x0)*last-.008,y0-.027,y0+.006,lo,hi,color)
            mesh.box(x1-.006,x1+.023,y0+(y1-y0)*first+.005,y0+(y1-y0)*last-.005,lo,hi,color*.91)
    mesh.box(x0+.021,x1-.021,y0+.027,y1-.027,6.29,6.48,(54,52,47))
    mesh.box(x0-.070,x1+.068,y0-.065,y1+.064,6.47,6.545,(133,124,109))


def orchard_cottage(
    scene: Scene, *, offset: Vec3 = (0.,0.,0.)
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the Old Orchard cottage mesh in the scene's world coordinates."""
    mesh = _Mesh()
    _masonry(mesh,offset[2])
    _boarding(mesh)
    _entrance(mesh)
    _slate(mesh)
    _chimney(mesh)

    vertices = np.asarray(mesh.triangles)
    x,y,z = np.moveaxis(vertices.copy(),-1,0)
    peak = scene.camera.at_depth((888.,478.),20.45)
    scale = (peak[2]-GRASS)/(RIDGE-GRASS)
    vertices[...,0] = peak[0]+x+.677*y
    vertices[...,1] = peak[1]-.091*x+.112*y-.38*np.maximum(-y,0.)
    vertices[...,2] = GRASS+(z-GRASS)*scale
    vertices += offset
    return vertices,np.asarray(mesh.albedo),np.asarray(mesh.emission)
