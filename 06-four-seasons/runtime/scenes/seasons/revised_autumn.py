"""A staggered series of gusts and actual leaf contacts on water and land."""

from math import exp

import numpy as np

from .model import Leaf, simulate


WIND_BEATS = ((.52,.28,.94),(1.33,.40,1.12),(2.36,.40,.87),(3.42,.38,.76))


def orchard_wind(time, point, strength, scene):
    x,y,_ = point
    arrival = .06*(x-scene.trunk[-1][0])
    pulse = sum(height*exp(-.5*((time-peak-arrival)/spread)**2)
                for peak,spread,height in WIND_BEATS)
    pulse *= exp(-.013*(y-scene.gust_depth)**2)
    return (strength*(.18+.8*pulse),strength*(-.20-2.9*pulse),strength*.18*pulse)


def leaf_fall(world):
    rng = np.random.default_rng(42658)
    twigs = np.unique(world.tree.leaf_ends)
    tips = world.tree.points[twigs]
    if world.camera is world.scene.camera:
        points,_ = world.projection(tips)
        x,y = points[:,:2].T
    else:
        # The release zones were staged in the original orchard camera.
        x,y = world.scene.camera.project(tips.T)
    zones = ((445,580,605,738),(548,685,620,739),(280,516,567,711),(520,722,636,745))
    specs,wait = [],[]
    for (left,right,top,low),(peak,_,_) in zip(zones,WIND_BEATS):
        candidates = np.flatnonzero((x>left)&(x<right)&(y>top)&(y<low))
        chosen = rng.choice(candidates,size=5,replace=False)
        for index in chosen:
            anchor = tuple(tips[index])
            specs.append(Leaf(anchor,float(rng.uniform(.00056,.00086)),float(rng.uniform(.003,.006)),
                              float(rng.uniform(.011,.024)),float(rng.uniform(-.7,.7)),
                              float(rng.uniform(-1.,1.))))
            wait.append(peak+rng.uniform(-.22,.24))
    leaves = tuple(specs)
    return leaves,simulate(scene=world.scene,leaf_specs=leaves,wind_scale=1.28,
                           wind_field=orchard_wind,release_after=wait)
