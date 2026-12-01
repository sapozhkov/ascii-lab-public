"""Geometry and the autumn wind study for casting choice 5, Old Orchard."""

from dataclasses import replace

import numpy as np

from .backdrop import _spruce, _terrain_mesh
from .model import Camera, GRASS, LEAVES, Scene, simulate
from .peninsula_backdrop import _mountain, _wooded_ridge


CAMERA = Camera()

SHORE = (
    (38,1015),(56,989),(84,964),(126,943),(176,925),(242,913),(322,899),
    (410,887),(500,881),(596,876),(695,875),(800,875),(901,875),
    (1004,875),(1105,877),(1210,878),(1210,1276),(1088,1268),(995,1259),
    (903,1255),(817,1245),(737,1231),(658,1218),(569,1198),(491,1181),
    (414,1158),(343,1137),(270,1116),(207,1091),(151,1067),(100,1049),(66,1031),
)
CROWN = ((-64,503),(-18,424),(125,350),(247,385),(357,470),(489,497),
         (584,554),(690,605),(768,650),(729,707),(663,740),(540,731),
         (373,726),(202,724),(57,748),(-53,720))
MOUNTAIN = ((-125,562),(45,556),(221,531),(357,519),(445,494),(506,475),
            (574,453),(631,430),(682,409),(734,401),(772,390),(831,376),
            (861,377),(885,373),(911,368),(939,374),(970,386),(1003,396),
            (1030,406),(1068,403),(1112,392),(1210,404))
FOREST = ((-100,661),(11,666),(159,671),(238,645),(352,660),(467,638),
          (562,614),(640,595),(718,557),(779,542),(872,499),(984,464),
          (1051,439),(1165,430))


def orchard_scene():
    pond = []
    for a,b in zip(SHORE,SHORE[1:]+SHORE[:1]):
        pond.extend(CAMERA.on_plane(tuple((1-t)*u+t*v for u,v in zip(a,b)),0.) for t in (.14,.86))
    root = CAMERA.on_plane((159,849),GRASS)
    return Scene(
        camera=CAMERA,pond=tuple(pond),
        trunk=(root,CAMERA.at_depth((188,773),root[1]),CAMERA.at_depth((301,696),root[1])),
        crown=tuple(CAMERA.at_depth(point,root[1]) for point in CROWN),
        cottage=tuple(CAMERA.at_depth(point,20.) for point in (
            (792,813),(775,716),(888,477),(982,526),(1095,725),
            (1062,816),(989,815),(997,709),(888,477),
        )),
        forest=tuple(CAMERA.at_depth(point,42.) for point in FOREST),
        mountain=tuple(CAMERA.at_depth(point,440.) for point in MOUNTAIN),
        gust_depth=17.8,gust_velocity=(.54,-3.45,.20),
        water_roughness=(.065,.022),water_glint=57.,
    )


ORCHARD = orchard_scene()
LEAF_SPECS = tuple(replace(leaf,anchor=CAMERA.at_depth((x,y),depth))
                   for leaf,(x,y,depth) in zip(LEAVES,(
                       (716,659,17.7),(675,684,17.3),(628,698,17.65),(582,691,17.95),
                   )))


def orchard_motion(wind_scale=1.36, *, scene=ORCHARD):
    return simulate(scene=scene,leaf_specs=LEAF_SPECS,wind_scale=wind_scale)


def _forest_floor(scene):
    pixels = np.linspace(-130.,1210.,155)
    edge = ((-130,817),(0,820),(185,823),(360,825),(546,821),
            (695,814),(810,801),(927,794),(1080,797),(1210,796))
    rows = np.interp(pixels,*np.asarray(edge).T)+1.4*np.sin(pixels*.078)
    x,y,_ = np.asarray([scene.camera.on_plane((u,v),GRASS+.05) for u,v in zip(pixels,rows)]).T
    rear = np.linspace(0.,1.,18)[:,None]
    depth = y+34.*rear
    xx = depth*(x/y)
    z = GRASS+.05+.04*rear*np.sin(xx*.88-depth*.63)**2
    shade = 1. + .08*np.sin(xx*.57+depth*2.1)+.05*np.cos(xx*1.86)
    albedo = np.array((30.,49.,42.))*shade[:-1,:-1,None]
    return _terrain_mesh(np.stack((xx,depth,z),axis=-1),albedo)


BACKDROP_SEED = 6923
SPRUCE_ROWS = ((86,(45,67),0,6),(94,(34,48),25,6),
               (93,(26,39),47,7),(74,(20.05,31),73,7))


def spruce_stands(scene, rng, tree_profile, *, rows=SPRUCE_ROWS):
    crest_x,crest_y = np.asarray(FOREST).T
    trees, colors = [], []
    for count,depths,lower,whorls in rows:
        for x in np.linspace(-90,1190,count)+rng.uniform(-8,8,count):
            row = np.interp(x,crest_x,crest_y)+lower+rng.normal(0,12)
            depth = rng.uniform(*depths)+2.4*np.clip((x-750)/220,0,1)
            radius = rng.uniform(.137,.214)
            if tree_profile is not None:
                row,radius = tree_profile(x,row,radius,lower)
            wx,_,z = scene.camera.at_depth((x,row),depth)
            height = np.clip(z-GRASS,1.4,16.)
            _spruce(np.array((wx,depth,GRASS)),height,radius,whorls,rng,trees,colors)
    return np.asarray(trees),np.asarray(colors)


def orchard_backdrop(scene, *, mountain_factory=_mountain, outline=MOUNTAIN,
                     tree_profile=None):
    rng = np.random.default_rng(BACKDROP_SEED)
    spruces = spruce_stands(scene,rng,tree_profile)
    horizon = ((-140,789),(38,791),(180,803),(375,805),(526,801),(675,813),
               (780,803),(890,792),(1050,776),(1210,776))
    foothills = ((-140,676),(109,659),(288,652),(446,612),(575,583),(751,549),
                 (893,495),(1004,463),(1105,449),(1210,445))
    shapes = (mountain_factory(scene,rng,outline),
              _wooded_ridge(scene,foothills,62.,156.,(48.,71.,90.),rng),
              _wooded_ridge(scene,horizon,21.,38.,(31.,49.,43.),rng),
              _forest_floor(scene),spruces)
    triangles = np.concatenate([mesh for mesh,_ in shapes]).astype(np.float32)
    albedo = np.clip(np.concatenate([material for _,material in shapes]),0,255).astype(np.float32)
    return triangles, albedo, np.zeros(len(triangles),np.float32)


def orchard_world(width, height, *, scene=ORCHARD, world_factory=None,
                  backdrop_factory=orchard_backdrop):
    from .orchard_cottage import orchard_cottage
    from .orchard_tree import OrchardTree
    from .world import World

    return (world_factory or World)(width,height,scene=scene,tree=OrchardTree(scene,LEAF_SPECS),
                                    backdrop_factory=backdrop_factory,cottage_factory=orchard_cottage)
