"""The lived-in staging of the orchard, rendered on the original scene."""

import numpy as np

from .editorial_basket import AutumnBasket
from .editorial_leaf import BankLeaf
from .editorial_snowman import WinterSnowman
from .editorial_swing import OrchardSwing
from .editorial_timeline import EditorialYear, PETALS_RELEASE
from .spring_view import BLOSSOM, RUNOFF
from .winter_view import blend
from .world import HOUSE, LAND, TREE, falling_mesh, smooth
from .year_canopy import _PetalDrop
from .year_view import PETAL, YearView


BASKET, SNOWMAN, SWING, BANK_LEAF = 28,29,30,31


class EditorialView(YearView):
    def __init__(self, world):
        super().__init__(world)
        self.weather = EditorialYear(self.weather)
        self.basket = AutumnBasket(world.scene)
        self.snowman = WinterSnowman(world.scene)
        self.swing = OrchardSwing(world.scene,world.tree,self.motion)
        self.bank_leaf = BankLeaf(world.scene)
        self.petal_gust = _PetalDrop(world.tree,self.motion,world.scene,release_window=PETALS_RELEASE,
                                   breeze=(3.35,-.48),focus=(650.,656.),capture_time=1.12)

    def frame(self, time):
        state = self.weather.at(time)
        return self.weather_frame(state.time,state,source_time=state.source_time)

    def falling_objects(self, time):
        if time<=6.:
            return falling_mesh(self.motion,time,self.world.tree.leaves)
        return super().falling_objects(time)

    def seasonal_meshes(self, time, weather):
        edit = weather.edit_time
        tree_time = weather.wind_time if time>=25.1 else weather.source_time
        blooms = self.blossoms.mesh(tree_time,weather.flowering,retention=weather.petals_on_tree)
        petals = self.petal_gust.mesh(edit) if edit>=PETALS_RELEASE[0] else None
        return ((blooms,BLOSSOM,TREE),(self.runoff.mesh(weather.source_time),RUNOFF,LAND),
                (petals,PETAL,LAND),(self.basket.mesh(edit),BASKET,HOUSE),
                (self.snowman.mesh(edit,heat=weather.heat),SNOWMAN,LAND),
                (self.swing.mesh(edit,pose_time=tree_time,snow_depth=weather.snow_depth),SWING,LAND),
                (self.bank_leaf.mesh(edit),BANK_LEAF,TREE),*self.events.meshes(time))

    def seasonal_ink(self, time, state, rgb, surfaces, paper, ink, glyphs, tags, material):
        paper,ink = super().seasonal_ink(time,state,rgb,surfaces,paper,ink,glyphs,tags,material)
        cells = self.camera.type.cells
        detached = surfaces[PETAL]
        if detached.any():
            coverage = cells(detached.astype(np.float32))
            emphasis = smooth(coverage/.18)
            ink = blend(ink,np.array((255.,224.,214.)),.91*emphasis)
            selected = coverage>.063
            glyphs[selected] = self.camera.type.choose(".'*o+")[selected]
        for mark,edge,alphabet in ((BASKET,.28,'HhKMxYL'),(SNOWMAN,.30,'O0QCH'),
                                   (SWING,.11,'/\\|H_=i'),(BANK_LEAF,.20,'*v%')):
            mask = surfaces[mark]
            if not mask.any():
                continue
            area = mask.astype(np.float32)
            coverage = cells(area)
            sample = cells(rgb.astype(np.float32)*area[...,None])/np.maximum(coverage[...,None],1e-5)
            emphasis = smooth(coverage/edge)
            paper = blend(paper,sample*.63,.74*emphasis)
            ink = blend(ink,np.clip(1.18*sample+(12.,10.,8.),0.,255.),.97*emphasis)
            selected = coverage>edge*.45
            letters = self.camera.type.choose(alphabet)
            if mark==SWING:
                edges,coherent,_ = self.camera.type.contours(area,coverage)
                letters = np.where(coherent,edges,letters)
            glyphs[selected] = letters[selected]
        return paper,ink
