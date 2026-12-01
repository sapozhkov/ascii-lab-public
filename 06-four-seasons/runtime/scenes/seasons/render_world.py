"""Sampling grid and type atlas for the orchard's ASCII camera."""

import cv2
import numpy as np

from scenes._shared.glyph_atlas import glyph_atlas

from .fonts import mono_font


LUMA = np.array((.2126,.7152,.0722),dtype=np.float32)
COLUMNS, ROWS = 108, 81
CELL_W, CELL_H = 10, 16
WIDTH, SCENE_H = COLUMNS*CELL_W, ROWS*CELL_H
HEIGHT = WIDTH*16//9
FPS = 24


class AsciiCamera:
    def __init__(self, *, vivid=False, grade=None, cell=(CELL_W,CELL_H)):
        self.vivid = vivid
        self.grade = grade
        width,height = cell
        if width<1 or height<1 or WIDTH%width or SCENE_H%height:
            raise ValueError('Cells must tile the scene exactly.')
        self.grid = WIDTH//width,SCENE_H//height
        face = mono_font(round(1.6*width), bold=True)
        self.atlas = glyph_atlas(face,width,height)
        if grade is not None and grade.uses_compact_glyphs:
            small = mono_font(round(1.23*width))
            atlas = glyph_atlas(small,width,height)
            self.compact_atlas = np.roll(atlas,(2,1),axis=(1,2))
        rng = np.random.default_rng(892)
        self.positions = rng.integers(0,252,self.grid[::-1])
        shift = rng.choice([-2,-1,0,0,1,2],self.grid[0]).repeat(width)
        self.rows = np.clip(np.arange(SCENE_H)[:,None]+shift,0,SCENE_H-1)
        self.cols = np.arange(WIDTH)[None,:]

    def choose(self, alphabet):
        glyphs = np.frombuffer(alphabet.encode("ascii"),dtype=np.uint8)
        return glyphs[self.positions%len(glyphs)]

    def cells(self, image):
        return cv2.resize(image,self.grid,interpolation=cv2.INTER_AREA)

    def contours(self, light, cell_light):
        # A tensor of sub-cell gradients distinguishes a coherent beam or edge
        # from differently oriented marks within one cell.
        softened = cv2.GaussianBlur(light,(0,0),.85)
        dx = cv2.Sobel(softened,cv2.CV_32F,1,0,ksize=3,scale=.125)
        dy = cv2.Sobel(softened,cv2.CV_32F,0,1,ksize=3,scale=.125)
        xx,xy,yy = self.cells(dx*dx),self.cells(dx*dy),self.cells(dy*dy)
        energy = xx+yy
        spread = np.hypot(xx-yy,2*xy)
        coherent = spread > .33*energy
        angle = .5*np.arctan2(2*xy,xx-yy)
        cx,cy = np.cos(angle),np.sin(angle)
        glyph = np.where(cx*cy>0,ord("/"),ord("\\"))
        glyph = np.where(np.abs(cx)>1.67*np.abs(cy),ord("|"),glyph)
        glyph = np.where(np.abs(cy)>1.67*np.abs(cx),ord("_"),glyph)
        rim_y,rim_x = np.gradient(cell_light)
        edge = (energy>.000125) & coherent
        return glyph,edge,np.hypot(rim_x,rim_y)
