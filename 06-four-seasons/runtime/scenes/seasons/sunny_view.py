"""The selected moving-sun cut, with the summer porch and a wider ice turn."""

import numpy as np

from .editorial_snowman import CARROT_RELEASE_HEAT, WinterSnowman
from .editorial_swing import OrchardBench, OrchardSwing, RIDER_HOME
from .revised_view import RevisedView
from .revised_weather import long_sweep_direction
from .revised_winter_spring import VisitingRooks, WideSkater
from .spring_carrot import CarrotRook, ROOK_DESCENT, carrot_mesh
from .sunny_picnic import PorchPicnic
from .winter_view import blend
from .world import HOUSE, LAND, SKY, smooth
from .year_events import BIRDS, FISH, YearEvents


PICNIC, COOK_SMOKE, DOOR, BENCH, CARROT, FORAGING_ROOK = 37,38,39,40,41,42
BENCH_SNOW = 43
HOME_DOOR = ((RIDER_HOME[1]-.88,RIDER_HOME[1]-.49,RIDER_HOME[1]-.12,RIDER_HOME[1]+.28),)


class SunnyView(RevisedView):
    def __init__(self,world):
        super().__init__(world,sun_pass=True)
        self.skater = WideSkater(world.scene)
        self.snowman = WinterSnowman(world.scene,child=True,external_carrot=True)
        forage_pose = self.snowman.carrot_pose(ROOK_DESCENT,self.weather.at(ROOK_DESCENT).heat)
        self.rooks = VisitingRooks(world,self.motion,forager=CarrotRook(world.scene,forage_pose))
        self.picnic = PorchPicnic(world.scene)
        self.bench = OrchardBench(world.scene)
        self.events = YearEvents(world.scene,fishing_wait=.92)
        self.water_motion.events = self.events
        doorway = [self.basket._house_point(-.82,y,.32)[:2] for y in (-.58,.10,.89)]
        self.swing = OrchardSwing(world.scene,world.tree,self.motion,doorway=doorway,
                                  walk_height=self.basket._ground,permanent=True)

    def lighting_direction(self, weather):
        return long_sweep_direction(weather)

    def scene_tree(self, time, weather):
        if weather.time<22.25:
            return super().scene_tree(time,weather)
        pose = weather.wind_time if weather.time>=25.1 else weather.source_time
        growth = dict(leaf_out=weather.leaf_out,autumn_colour=weather.autumn_colour,
                      fruit_growth=weather.fruit_growth)
        tree,visible = self.growing.indexed_mesh(weather.time,**growth,wind_time=pose)
        if weather.loop_mix>0.:
            calm,_ = self.growing.indexed_mesh(weather.time,**growth,wind_time=0.)
            tree = (blend(tree[0],calm[0],weather.loop_mix),tree[1],tree[2])
        return tree,visible

    def canopy_light(self, weather):
        if weather.time<22.25:
            return 1.
        return float(smooth((weather.leaf_out-.70)/.25))

    def rook_meshes(self, time, pose_time):
        flock,foraging = self.rooks.meshes(time,pose_time)
        return ((flock,BIRDS,SKY),(foraging,FORAGING_ROOK,LAND))

    def seasonal_meshes(self,time,weather):
        edit = weather.edit_time
        picnic,smoke = self.picnic.meshes(edit)
        carrot = carrot_mesh(self.snowman.carrot_pose(edit,weather.heat),edit)
        return (*super().seasonal_meshes(time,weather),
                (picnic,PICNIC,LAND),(smoke,COOK_SMOKE,SKY),
                (self.picnic.door(edit,HOME_DOOR),DOOR,HOUSE),
                (self.bench.wood,BENCH,LAND),(self.bench.snow(weather.snow_depth),BENCH_SNOW,LAND),
                (carrot,CARROT,LAND))

    def seasonal_ink(self,time,state,rgb,surfaces,paper,ink,glyphs,tags,material):
        paper,ink = super().seasonal_ink(time,state,rgb,surfaces,paper,ink,glyphs,tags,material)
        cells = self.camera.type.cells
        for tag,threshold,letters in ((PICNIC,.28,'HXTkA|'),(COOK_SMOKE,.12,".'+o"),
                                      (FISH,.19,'<>f/O'),(DOOR,.46,'|HNT'),
                                      (BENCH,.24,'_=-H|'),(CARROT,.12,'>=oO'),
                                      (FORAGING_ROOK,.22,'vYk/>'),(BENCH_SNOW,.22,'-_=n')):
            mask = surfaces.get(tag)
            if mask is None or not mask.any():
                continue
            area = mask.astype(np.float32)
            cover = cells(area)
            strength = smooth(cover/threshold)
            actual = cells(rgb.astype(np.float32)*area[...,None])/np.maximum(cover[...,None],1e-5)
            glow = np.clip(actual*1.15+(10.,12.,13.),0.,255.)
            if tag==FISH:
                glow = .23*glow+.77*np.array((228.,241.,201.))
            if tag==CARROT:
                if state.heat<CARROT_RELEASE_HEAT:
                    self.nose_ink(paper,ink,glyphs,cover,actual,threshold)
                    continue
                glow = .47*glow+.53*np.array((255.,145.,58.))
            if tag==FORAGING_ROOK:
                glow = actual*1.31+(16.,21.,29.)
            if tag==BENCH_SNOW:
                glow = .45*glow+.55*np.array((202.,222.,234.))
            if tag!=COOK_SMOKE:
                paper = blend(paper,actual*.66,.73*strength)
            ink = blend(ink,glow,.98*strength)
            use = cover>.40*threshold
            glyphs[use] = self.camera.type.choose(letters)[use]
        return paper,ink

    @staticmethod
    def nose_ink(paper, ink, glyphs, cover, actual, threshold):
        # The attached carrot straddles cell boundaries as the camera moves.
        # Pool its visible coverage into one row so the nose reads as one stroke.
        row = cover.sum(axis=1).argmax()
        columns = cover.sum(axis=0)
        visible = np.flatnonzero(columns>.40*threshold)
        if not visible.size:
            return
        colour = (cover[...,None]*actual).sum(axis=0)/np.maximum(columns[:,None],1.e-5)
        strength = smooth(columns/threshold)
        glow = .47*np.clip(colour*1.15+(10.,12.,13.),0.,255.)+.53*np.array((255.,145.,58.))
        paper[row] = blend(paper[row],colour*.66,.73*strength)
        ink[row] = blend(ink[row],glow,.98*strength)
        glyphs[row,visible] = ord('-')
        glyphs[row,visible[-1]] = ord('>')
