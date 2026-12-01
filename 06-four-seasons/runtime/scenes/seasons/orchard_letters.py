"""Print every surface and moving event with one size of coloured type."""

import cv2
import numpy as np
from PIL import Image

from .orchard_grade import LUMA, OrchardGrade
from .orchard_mountain_letters import ROCK_INK, ROCK_LIGHT
from .orchard_reference_colour import reference_inks
from .render_peninsula import WATER_TAGS
from .render_world import AsciiCamera, CELL_H, CELL_W, SCENE_H, WIDTH
from .world import BARK, DISTANCE, HOUSE, LAND, MATERIALS, ROOF, SKY, TREE, WATER, WINDOW, smooth, u8


class OrchardLetterCamera:
    def __init__(self, world, *, straight_rows=False, symbols=False, reference_colour=False, clarity=None):
        self.projection_camera = world.camera
        self.type = AsciiCamera()
        self.terminal_cells = False
        self.rock = self.type.cells(world.mountain_mask().astype(np.float32))>.5
        self.paper = np.array((32.,42.,54.),np.float32)
        self.clarity = None
        self.matte_mode = clarity if clarity in ('ink','ink-flat') else None
        self.clarity_strokes = clarity in ('strokes','spruce') or self.matte_mode is not None
        self.spruce = None
        if clarity=='spruce':
            from .orchard_spruce_ink import spruce_cells
            self.spruce = spruce_cells(world,self.type)
        if clarity is not None:
            from .orchard_clarity import OrchardClarity
            if clarity not in ('planes','strokes','ink','ink-flat','spruce') or symbols:
                raise ValueError('Unknown clarity mode or incompatible symbol selection.')
            straight_rows = reference_colour = True
            self.clarity = OrchardClarity(world,self.type)
        self.symbols = symbols
        self.reference_colour = reference_colour
        # Upright structural letters suit timber, while rounded letters break
        # up leaves and reflections. All come from the same 16 px bold face.
        alphabets = ('HNEKM','VNMRKH','MNHKEW','HILNT','BOMDRG',
                     'NSZEM','AVNXZ','HBE','YKHNM','NSEMW','EMWH')
        self.glyphs = np.stack([self.type.choose(letters) for letters in alphabets])
        rows,cols = np.indices(self.rock.shape)
        self.cells = rows,cols
        # Capital letters occupy twelve of the sixteen rows. Place their four
        # rows of leading independently so repeated seams do not cross the sky.
        rng = np.random.default_rng(2591)
        baseline = 0 if straight_rows else rng.integers(0,5,self.rock.shape)
        baseline = np.broadcast_to(baseline,self.rock.shape)
        self.glyph_rows = (np.arange(CELL_H)-baseline[...,None])%CELL_H
        self.leading = np.arange(CELL_H)<baseline[...,None]

    def event_ink(self, ink, tags, labels, motion, time, glyphs):
        project = self.projection_camera.project
        rows,cols = self.cells
        for ring in motion.ripples_at(time):
            # Project the circumference, then colour letters along its path.
            arc = np.linspace(0.,2*np.pi,64,endpoint=False)
            points = np.array([project((ring.position[0]+ring.radius*np.cos(a),
                                        ring.position[1]+ring.radius*np.sin(a),0.)) for a in arc])
            pulse = np.zeros(tags.shape,np.float32)
            c,r = points[:,0]/CELL_W-.5,points[:,1]/CELL_H-.5
            i,j = np.floor(c).astype(int),np.floor(r).astype(int)
            for dc,dr in ((0,0),(1,0),(0,1),(1,1)):
                cc,rr = i+dc,j+dr
                inside = (rr>=0)&(rr<pulse.shape[0])&(cc>=0)&(cc<pulse.shape[1])
                weight = (1.-np.abs(c-cc))*(1.-np.abs(r-rr))
                np.maximum.at(pulse,(rr[inside],cc[inside]),weight[inside])
            strength = pulse**.8*np.isin(tags,WATER_TAGS)*min(.95,ring.amplitude*68.)
            ink += (np.array((209.,238.,233.))-ink)*strength[...,None]
            if self.symbols:
                glyphs[(strength>.27)&(strength<.60)] = ord('~')
        for leaf in motion.at(time).leaves:
            if leaf.phase not in ('air','water'):
                continue
            x,y = map(round,project(leaf.position))
            if not (1<=x<WIDTH-1 and 1<=y<SCENE_H-1):
                continue
            visible = np.any(labels[y-1:y+2,x-1:x+2]==TREE)
            if visible or (leaf.phase=='water' and labels[y,x] in WATER_TAGS):
                distance = ((cols+.5-x/CELL_W)**2+(rows+.5-y/CELL_H)**2)
                glow = .94*np.exp(-distance/.48)
                ink += (np.array((255.,211.,97.))-ink)*glow[...,None]
                if self.symbols:
                    glyphs[glow>.32] = ord('*')

    def surface_symbols(self, glyphs, source, light, tags, coverage, red):
        """Trace coherent edges and keep the letters inside the coloured masses."""
        raw_light = (source*LUMA).sum(axis=-1)/255.
        contour,edge,rim = self.type.contours(raw_light,light/255.)
        timber = np.isin(tags,(HOUSE,ROOF,BARK))
        wet = coverage[list(WATER_TAGS)].sum(axis=0)
        bank = (wet>.16)&(coverage[LAND]>.16)
        ridge = self.rock&(tags==DISTANCE)&(rim>.036)
        pick = self.type.positions
        material_fill = np.take_along_axis(coverage,tags[None],axis=0)[0]
        # Trace silhouettes throughout. Inside a surface interrupt the strokes
        # with letters so the broad lit and shaded planes retain their mass.
        timber_edge = timber & edge & ((material_fill<.85)|(pick%5<2))
        strokes = timber_edge | (bank&edge) | (ridge&edge&(pick%3!=0))
        glyphs[strokes] = contour[strokes]
        # Leave a quiet texture between wind ripples and between canopy highlights.
        local = cv2.GaussianBlur(light,(0,0),1.2)
        glint = np.isin(tags,WATER_TAGS)&(light>local+4.)
        glyphs[glint] = ord('=')
        glyphs[(tags==TREE)&(light>local+7.)&(pick%3==0)] = ord('%')
        glyphs[red&(pick%2==0)] = ord('@')
        glyphs[(tags==SKY)&(pick%4==0)] = ord('.')

    def frame(self, rgb, labels, motion, time, *, finish=None, rock_mask=None):
        sample = self.type.cells
        source = rgb.astype(np.float32)
        mean = sample(source)
        # The second moment retains warm flecks of light smaller than a cell.
        colour = .50*mean+.50*np.sqrt(sample(source*source))
        coverage = np.stack([sample((labels==tag).astype(np.float32)) for tag in range(MATERIALS)])
        tags = coverage.argmax(axis=0)
        for tag,threshold in ((TREE,.35),(BARK,.26),(ROOF,.32),(WINDOW,.09)):
            tags[coverage[tag]>threshold] = tag
        panes = sample(source*(labels==WINDOW)[...,None])/np.maximum(coverage[WINDOW,...,None],1.e-5)
        colour[tags==WINDOW] = panes[tags==WINDOW]
        apple = OrchardGrade.fruit(source,labels)
        apple_fraction = sample(apple.astype(np.float32))
        red = (tags==TREE)&(apple_fraction>.17)
        apple_colour = sample(source*apple[...,None])/np.maximum(apple_fraction[...,None],1.e-5)
        colour[red] = .25*colour[red]+.75*apple_colour[red]
        light = (colour*LUMA).sum(axis=-1)
        mountain = self.rock if rock_mask is None else sample(rock_mask)>.5*coverage[DISTANCE]
        rock = mountain & (tags==DISTANCE)
        rows,cols = self.cells
        glyphs = self.glyphs[tags,rows,cols]
        if self.symbols:
            self.surface_symbols(glyphs,source,light,tags,coverage,red)
        if self.reference_colour:
            letter_area = self.type.atlas[glyphs-32].mean(axis=(2,3))
            paper,ink = reference_inks(colour,tags,rock,red,letter_area)
            if self.clarity is not None:
                if self.clarity_strokes:
                    self.clarity.strokes(glyphs,source,light,tags,coverage,rock)
                area = self.type.atlas[glyphs-32].mean(axis=(2,3)) if self.clarity_strokes else letter_area
                paper,ink = self.clarity.inks(paper,ink,letter_area,area,tags,rock)
                if self.spruce is not None:
                    # Use a single ink RGB per glyph. Other material boundaries
                    # and foliage passing through the cell retain their original ink.
                    selected = (coverage[DISTANCE]>.999) & ~rock
                    ink += (self.spruce*selected)[...,None]*(21.,37.,44.)
                if self.matte_mode:
                    paper,ink = self.clarity.matte_inks(paper,ink,area,tags,rock,self.matte_mode=='ink-flat')
        else:
            # One matte ground across the image. Hue and brightness belong to the letters.
            ink = np.clip((colour-14.)*1.55+8.,0.,255.)
            sky = tags==SKY
            haze = smooth((light[sky]-118.)/75.)[:,None]
            ink[sky] = (40,55,76)+haze*(28,31,34)
            water = tags==WATER
            ink[water] = self.paper+.66*(ink[water]-self.paper)
            ink[tags==LAND] *= (.92,.87,.92)
            structure = (tags==BARK)|(tags==HOUSE)|(tags==ROOF)
            ink[structure] = np.clip(colour[structure]*1.75+(14.,10.,6.),0.,255.)
            lit = ((tags==TREE)&~red)*smooth((light-60.)/75.)
            ink = np.minimum(255.,ink+lit[...,None]*(27.,38.,20.))
            ink[rock] = np.stack([np.interp(light[rock]/255.,ROCK_LIGHT,channel)
                                  for channel in ROCK_INK.T],axis=-1)
            # Deep shadow recedes continuously into the common ground colour.
            amount = (.3+.7*smooth((light-18.)/65.))[...,None]
            ink = self.paper+(ink-self.paper)*amount
            paper = self.paper
        self.event_ink(ink,tags,labels,motion,time,glyphs)
        if finish is not None:
            paper,ink = finish(paper,ink,glyphs,tags,coverage)
        if self.terminal_cells:
            return glyphs, ink, paper
        masks = self.type.atlas[glyphs-32]
        masks = np.take_along_axis(masks,self.glyph_rows[...,None],axis=2)
        if self.symbols:
            # Long symbols can descend below the capitals. Clip to the cell
            # instead of wrapping the bottom of a slash above its own top.
            punctuation = (glyphs<ord('A'))|(glyphs>ord('Z'))
            masks *= ~(self.leading & punctuation[...,None])[...,None]
        if self.matte_mode:
            # A fully covered pixel keeps the same ink in both paper studies.
            alpha = masks.transpose(0,2,1,3).reshape(SCENE_H,WIDTH,1)
            printed = masks[...,None]*ink[:,:,None,None,:]
            colour = printed.transpose(0,2,1,3,4).reshape(SCENE_H,WIDTH,3)
            if paper.ndim==3:
                paper = cv2.resize(paper,(WIDTH,SCENE_H),interpolation=cv2.INTER_LINEAR)
            return Image.fromarray(u8(colour+(1.-alpha)*paper))
        print_cells = masks[...,None]*(ink-paper)[:,:,None,None,:]
        page = print_cells.transpose(0,2,1,3,4).reshape(SCENE_H,WIDTH,3)
        if self.reference_colour:
            paper = cv2.resize(paper,(WIDTH,SCENE_H),interpolation=cv2.INTER_LINEAR)
        return Image.fromarray(u8(page+paper))
