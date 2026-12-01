"""Select the back spruce stand through the gap between the apple tree and house."""

import numpy as np

from .orchard import BACKDROP_SEED, SPRUCE_ROWS, spruce_stands
from .orchard_environment import forest_profile
from .world import DISTANCE, smooth


def spruce_cells(world, camera):
    rng = np.random.default_rng(BACKDROP_SEED)
    back,_ = spruce_stands(world.scene,rng,forest_profile,rows=SPRUCE_ROWS[:2])
    front,_ = spruce_stands(world.scene,rng,forest_profile,rows=SPRUCE_ROWS[2:])
    group = np.repeat(np.array([1,2],np.uint8),(len(back),len(front)))
    project,_ = world.projection(np.concatenate((back,front)).astype(np.float32))
    # Tag the actual spruce triangles independently. Equal front depth in
    # the full backdrop excludes the wooded ridges, house and forest floor.
    image,depth,owner = world.blank(np.zeros_like(world.base[0]))
    world.raster(project,np.zeros((len(project),3),np.uint8),group,
                 len(project),world.width,world.height,depth,image,owner)
    seen = (owner!=0) & (depth==world.base[1]) & (world.base[2]==DISTANCE)
    far = seen & (owner==1)
    near = seen & (owner==2)
    y = np.divide(world.ray_y,depth,out=np.zeros_like(depth),where=far)
    px = (world.cols+.5)/world.res_x
    opening = smooth((px-641.)/29.)*smooth((876.-px)/30.)
    sample = camera.cells
    coverage = sample(far.astype(np.float32))
    front_fill = sample(near.astype(np.float32))
    mean = sample(far*(.66+.34*smooth((y-34.)/18.))*opening)/np.maximum(coverage,.001)
    # A continuous weight lets a narrow treetop tint a letter faintly. A
    # foreground-dominated cell still belongs to the nearer silhouette.
    return mean*smooth((coverage-.10)/.62)*smooth((coverage-front_fill)/.42)
