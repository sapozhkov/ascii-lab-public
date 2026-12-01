"""Timber cottage behind the pond, using the scene's world coordinates."""

from __future__ import annotations

from math import cos, pi, sin

import numpy as np

from scenes.seasons.model import GRASS, Scene, Vec3

TIMBER = (118, 82, 53)
END_GRAIN = (150, 110, 73)
TRIM = (115, 80, 51)
STONE = (112, 107, 101)
SLATE = (69, 78, 91)

FRONT = .56
BACK = 3.27
HALF_WIDTH = 1.12
LEFT_WALL = -.79
LEFT_EAVE = -1.34
RIGHT_EAVE = 1.49
BACK_RAKE = 3.48
PORCH = .27
PORCH_POST = -.91
DOOR = (-.56, .095)


class _Mesh:
    def __init__(self):
        self.triangles = []
        self.albedo = []
        self.emission = []
        self.rng = np.random.default_rng(233)

    def tint(self, color, variation):
        return np.clip(np.asarray(color) * self.rng.uniform(1-variation, 1+variation), 0, 255)

    def triangle(self, a, b, c, color, emission=0.):
        self.triangles.append((a, b, c))
        self.albedo.append(color)
        self.emission.append(emission)

    def quad(self, a, b, c, d, color, emission=0.):
        self.triangle(a, b, c, color, emission)
        self.triangle(a, c, d, color, emission)

    def box(self, x0, x1, y0, y1, z0, z1, color, emission=0.):
        a, b, c, d = (x0,y0,z0), (x1,y0,z0), (x1,y1,z0), (x0,y1,z0)
        e, f, g, h = (x0,y0,z1), (x1,y0,z1), (x1,y1,z1), (x0,y1,z1)
        for face in ((d,c,b,a), (e,f,g,h), (a,b,f,e), (b,c,g,f), (c,d,h,g), (d,a,e,h)):
            self.quad(*face, color, emission)

    def beam(self, start, end, width, depth, color):
        """A rectangular timber with depth along the facade normal."""
        start, end = np.asarray(start), np.asarray(end)
        axis = end-start
        side = np.array((0., depth/2, 0.))
        face = np.cross(side, axis)
        face *= width / (2 * np.linalg.norm(face))
        offsets = (-side-face, -side+face, side+face, side-face)
        self.prism([start+offset for offset in offsets], [end+offset for offset in offsets], color)

    def prism(self, start, end, color, end_color=None):
        count = len(start)
        for i in range(count):
            following = (i+1) % count
            self.quad(start[i], start[following], end[following], end[i], color)
        end_color = color if end_color is None else end_color
        for i in range(1, count-1):
            self.triangle(start[0], start[i+1], start[i], end_color)
            self.triangle(end[0], end[i], end[i+1], end_color)

    def log(self, start, end, radius, color, *, along_y=False):
        def section(center, scale=1.):
            sign = -1 if along_y else 1
            points = []
            for step in range(8):
                angle = (step+.5) * pi/4
                cross = radius*scale*cos(angle)
                height = .91*radius*scale*sin(angle)
                x, y, z = center
                points.append((x+cross, y, z+sign*height) if along_y else (x, y+cross, z+height))
            return np.asarray(points)

        self.prism(section(start), section(end), color, self.tint(END_GRAIN, .14))
        # A dark sapwood ring on each exposed end catches the rounded shape.
        for center, direction in ((start, -1), (end, 1)):
            offset = np.array((0., direction*.002, 0.) if along_y else (direction*.002, 0., 0.))
            outside = section(center, .75)+offset
            inside = section(center, .62)+offset
            for i in range(8):
                j = (i+1) % 8
                a,b,c,d = outside[i], outside[j], inside[j], inside[i]
                face = (a,b,c,d) if direction > 0 else (d,c,b,a)
                self.quad(*face, (113, 75, 49))


def _roof_point(x, y):
    depth = y/BACK_RAKE
    ridge = 3.34-.344*depth
    eave = 1.584 + (x >= 0)*.204 - .130*depth
    fraction = x/RIGHT_EAVE if x >= 0 else x/LEFT_EAVE
    return ridge+(eave-ridge)*fraction


def _roof(mesh):
    def skin(x, y, lift=0.):
        return x, y, _roof_point(x, y)+lift

    roof_cuts = np.linspace(0., BACK_RAKE, 20)
    for left, right, sign in ((LEFT_EAVE, 0., -1), (0., RIGHT_EAVE, 1)):
        for y0, y1 in zip(roof_cuts[:-1], roof_cuts[1:]):
            mesh.quad(skin(left,y0), skin(right,y0), skin(right,y1), skin(left,y1), (54, 62, 72))
            mesh.quad(skin(left,y1,-.056), skin(right,y1,-.056),
                      skin(right,y0,-.056), skin(left,y0,-.056), (77, 58, 44))

        # Slate rows climb from the eave, and adjacent rows stagger their joints.
        edge = LEFT_EAVE if sign < 0 else RIGHT_EAVE
        rows = 24
        for row in range(rows):
            outside = edge*(1-row/rows)
            inside = edge*(1-(row+1.1)/rows)
            cuts = np.arange((row % 2)*.105, BACK_RAKE, .212)
            cuts = np.asarray([0., *cuts[cuts > 0], BACK_RAKE])
            cuts[1:-1] += mesh.rng.uniform(-.016,.016,len(cuts)-2)
            x0, x1 = sorted((outside, inside))
            for y0, y1 in zip(cuts, cuts[1:]):
                start, end = y0+.003, y1-.003
                tone = mesh.tint(SLATE, .15)
                low = mesh.rng.uniform(.007, .013)
                high = low+.023
                left_lift, right_lift = (low, high) if sign > 0 else (high, low)
                a, b = skin(x0,start,left_lift), skin(x1,start,right_lift)
                c, d = skin(x1,end,right_lift), skin(x0,end,left_lift)
                mesh.quad(a,b,c,d,tone)
                if sign > 0:
                    mesh.quad(b,skin(x1,start),skin(x1,end),c,tone*.62)
                else:
                    mesh.quad(d,skin(x0,end),skin(x0,start),a,tone*.62)

        fascia = (skin(edge,0,-.068), skin(edge,BACK_RAKE,-.068),
                  skin(edge,BACK_RAKE,.012), skin(edge,0,.012))
        mesh.quad(*(fascia if sign > 0 else fascia[::-1]), (61, 53, 47))

    ridge_cuts = np.linspace(-.006,BACK_RAKE,17)
    for y0, y1 in zip(ridge_cuts[:-1], ridge_cuts[1:]):
        tone = mesh.tint((94, 101, 112), .16)
        for left,right in ((-.061,0.), (0.,.061)):
            mesh.quad(skin(left,y0,.037), skin(right,y0,.044), skin(right,y1,.041),
                      skin(left,y1,.036), tone)

    for x in (LEFT_EAVE, RIGHT_EAVE):
        mesh.beam(skin(0,-.018,-.027), skin(x,-.018,-.029), .097, .071, (129, 105, 85))
        mesh.beam(skin(0,.028,-.113), skin(x,.028,-.116), .054, .079, (83, 62, 44))
        mesh.beam(skin(0,BACK_RAKE,-.053), skin(x,BACK_RAKE,-.053), .11, .072, (88, 69, 55))


def _walls(mesh):
    bottom, top = .55, 1.62
    mesh.box(LEFT_WALL,HALF_WIDTH,FRONT,BACK,bottom,top,(76, 52, 35))
    for i in range(9):
        z = .607+i*.118
        radius = mesh.rng.uniform(.071,.078)
        extension = .09 if i % 2 == 0 else .15
        for y in (FRONT,BACK):
            mesh.log((LEFT_WALL-extension, y, z), (HALF_WIDTH+extension,y,z),
                     radius, mesh.tint(TIMBER,.17))
        for x in (LEFT_WALL, HALF_WIDTH):
            mesh.log((x,FRONT-extension,z+.039), (x,BACK+extension,z+.039),
                     radius, mesh.tint(TIMBER,.19), along_y=True)

    # Cedar boarding fills the gable at the front and back of the enclosed room.
    for y, outward in ((FRONT,-1.), (BACK,1.)):
        edges = np.linspace(LEFT_WALL,HALF_WIDTH,23)
        for x0, x1 in zip(edges[:-1],edges[1:]):
            board_y = y+outward*.047
            top0, top1 = _roof_point(x0,y)-.075, _roof_point(x1,y)-.075
            face = ((x0,board_y,top-.05),(x1-.005,board_y,top-.05),
                    (x1-.005,board_y,top1),(x0,board_y,top0))
            mesh.quad(*(face if outward < 0 else face[::-1]), mesh.tint((86,56,35),.29))

    for x, outward in ((LEFT_WALL,-1.), (HALF_WIDTH,1.)):
        face = ((x,FRONT,top-.04), (x,BACK,top-.04),
                (x,BACK,_roof_point(x,BACK)-.07), (x,FRONT,_roof_point(x,FRONT)-.07))
        mesh.quad(*(face if outward > 0 else face[::-1]), (87,57,36))

    y = PORCH
    beam_z = 1.77
    mesh.box(-1.22,1.41,y-.06,y+.07,beam_z-.08,beam_z+.06,(104,72,47))
    mesh.beam((0., y, beam_z), (0., y, _roof_point(0,y)-.15), .104, .11, TRIM)
    for x in (-.51,.56):
        mesh.beam((0.,y,beam_z+.015),(x,y,_roof_point(x,y)-.28),.070,.093,(137,94,58))
    x = PORCH_POST
    mesh.box(x-.045,x+.045,y-.055,y+.055,.67,beam_z,mesh.tint(TRIM,.16))
    mesh.beam((x,y,1.43),(x*.76,y,beam_z-.04),.076,.083,(117,82,53))
    mesh.box(x-.073,x+.073,y-.057,y+.089,.605,.696,(132,123,111))
    mesh.box(1.17,1.28,y,FRONT+.17,beam_z-.075,beam_z+.047,(92,63,44))


def _openings(mesh):
    door_left, door_right = DOOR
    mesh.box(door_left-.052,door_right+.052,FRONT-.137,FRONT-.066,.458,1.59,(68,42,27))
    boards = np.linspace(door_left,door_right,8)
    for x0,x1 in zip(boards[:-1],boards[1:]):
        mesh.box(x0+.003,x1-.003,FRONT-.146,FRONT-.136,.478,1.51,mesh.tint((131,84,48),.18))
    for x in (door_left-.018,door_right+.018):
        mesh.box(x-.043,x+.043,FRONT-.18,FRONT-.138,.463,1.58,(142,92,56))
    mesh.box(door_left-.06,door_right+.06,FRONT-.18,FRONT-.13,1.51,1.60,(138,94,60))
    mesh.box(door_right-.106,door_right-.062,FRONT-.167,FRONT-.148,.98,1.019,(86,73,53))

    for face, center, width, sill, height in (
        ("front", .70, .59, .96, .66),
        ("side", 1.34, .28, .95, .58),
        ("side", 2.28, .35, .94, .59),
    ):
        lit = face == "front"
        left, right, head = center-width/2, center+width/2, sill+height

        def panel(u0,u1,z0,z1,layer,color,emission=0.):
            offset = .102+layer
            if lit:
                mesh.box(u0,u1,FRONT-offset-.009,FRONT-offset,z0,z1,color,emission)
            else:
                mesh.box(HALF_WIDTH+offset,HALF_WIDTH+offset+.009,u0,u1,z0,z1,color,emission)

        panel(left-.06,right+.06,sill-.054,head+.054,0.,(72,45,28))
        for pane in range(3):
            u0 = left+pane*width/3
            u1 = u0+width/3
            glow = (1., .93, .82)[pane] if lit else 0.
            color = ((255,183,65),(252,158,47),(245,126,31))[pane] if lit else (73,79,74)
            panel(u0,u1,sill,head,.013,color,glow)
        for u in np.linspace(left,right,4):
            thickness = .026 if u in (left,right) else .012
            panel(u-thickness,u+thickness,sill-.042,head+.041,.028,(141,91,50) if lit else (126,88,57))
        for z in (sill, sill+height*.49, head):
            thickness = .028 if z in (sill,head) else .012
            panel(left-.035,right+.035,z-thickness,z+thickness,.031,(132,84,49))
        panel(left-.071,right+.071,sill-.062,sill-.021,.072,(142,100,66))


def _stonework(mesh):
    mesh.box(LEFT_WALL-.07,1.21,FRONT-.10,BACK+.07,GRASS-.13,.57,(77,73,69))
    x, y = PORCH_POST, PORCH
    mesh.box(x-.089,x+.089,y-.094,y+.11,GRASS-.04,.66,mesh.tint(STONE,.16))
    for row in range(3):
        z = GRASS+.106*row
        gap = x+(.031 if row%2 else -.031)
        for left,right in ((x-.092,gap-.006),(gap+.006,x+.092)):
            mesh.box(left,right,y-.106,y-.089,z,z+.093,mesh.tint(STONE,.20))
    for row in range(3):
        low = GRASS-.014+row*.087
        high = low+.077
        for direction in ("front","side"):
            start, end = (LEFT_WALL-.07,1.21) if direction == "front" else (FRONT-.10,BACK+.07)
            edges = np.asarray([start, *np.arange(start+.11+(row%2)*.11,end-.10,.24), end])
            edges[1:-1] += mesh.rng.uniform(-.036,.036,len(edges)-2)
            for u0,u1 in zip(edges[:-1],edges[1:]):
                tone = mesh.tint(STONE,.28)
                z0,z1 = low+mesh.rng.uniform(-.009,.009), high+mesh.rng.uniform(-.009,.009)
                if direction == "front":
                    mesh.box(u0+.006,u1-.006,FRONT-.137,FRONT-.083,z0,z1,tone)
                else:
                    mesh.box(1.195,1.243,u0+.006,u1-.006,z0,z1,tone)
    for row in range(3):
        z = GRASS+(row+1)*.055
        front = -.15+row*.16
        mesh.box(-.55+row*.025,.36-row*.025,front,FRONT-.04,z-.093,z,mesh.tint(STONE,.12))


def _chimney(mesh):
    x0,x1,y0,y1 = -.97,-.61,.68,1.04
    z0,z1 = 2.60,3.61
    mesh.box(x0,x1,y0,y1,z0,z1,(91,91,89))
    for row in range(11):
        a = z0+.014+row*.089
        b = a+.08
        joint = .31 if row % 2 == 0 else .66
        for start, end in ((0.,joint), (joint,1.)):
            stain = mesh.tint((139,137,133),.25)
            mesh.box(x0+(x1-x0)*start+.007,x0+(x1-x0)*end-.007,y0-.018,y0+.004,a,b,stain)
            mesh.box(x1-.005,x1+.015,y0+(y1-y0)*start+.007,y0+(y1-y0)*end-.007,a,b,stain*.91)
    mesh.box(x0-.031,x1+.031,y0-.031,y1+.031,3.60,3.67,(117,114,107))
    mesh.box(x0+.029,x1-.029,y0+.029,y1-.029,3.67,3.738,(54,56,54))
    mesh.box(x0-.042,x1+.042,y0-.042,y1+.042,3.738,3.772,(75,79,80))


def _raised_footing(mesh, rise):
    bottom = GRASS-rise-.13
    mesh.box(LEFT_WALL-.07,1.21,FRONT-.10,BACK+.07,bottom,GRASS,(77,73,69))
    x, y = PORCH_POST, PORCH
    mesh.box(x-.091,x+.091,y-.103,y+.113,bottom,GRASS,(99,94,89))
    rows = int(np.ceil(rise/.14))
    courses = np.linspace(GRASS-rise, GRASS, rows+1)
    for i, (low, high) in enumerate(zip(courses, courses[1:])):
        for left, right in ((LEFT_WALL-.07,-.26),(-.26,.35),(.35,.79),(.79,1.21)):
            seam = .035*(i%2)
            mesh.box(left+seam+.008,right+seam-.012,FRONT-.13,FRONT-.08,
                     low+.004,high-.007,mesh.tint(STONE,.19))
        for start, end in zip((FRONT-.10,1.13,1.81,2.58),(1.13,1.81,2.58,BACK+.07)):
            mesh.box(1.193,1.243,start+.013,end-.013,low+.004,high-.007,mesh.tint(STONE,.19))
        tread = -.18-.21*(rows-i)
        mesh.box(-.55,.36,tread,FRONT-.09,bottom,high,mesh.tint(STONE,.12))


def cottage_mesh(scene: Scene, *, offset: Vec3 = (0.,0.,0.)) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return world triangles, sRGB albedo and per-face emission."""
    mesh = _Mesh()
    _walls(mesh)
    _openings(mesh)
    _stonework(mesh)
    _roof(mesh)
    _chimney(mesh)
    if offset[2] > 0.:
        _raised_footing(mesh, offset[2])
    vertices = np.asarray(mesh.triangles)
    # Fit the near gable and broad side to the reference camera.
    peak_x, peak_y = scene.camera.project(scene.cottage[2])
    peak = scene.camera.at_depth((peak_x+6.,peak_y-1.), 20.)
    x, y = vertices[...,0].copy(), vertices[...,1].copy()
    taper = .037*np.maximum(x,0.)*y/BACK_RAKE
    vertices[...,0] = peak[0]+x+.779*y-taper
    vertices[...,1] = peak[1]-.18*x+.09*y
    vertices[...,2] += peak[2]-3.34
    vertices += offset
    return vertices, np.asarray(mesh.albedo), np.asarray(mesh.emission)
