"""An off-axis winter plume attached to the cabin's actual chimney cap."""

import numpy as np

from .orchard_cottage import orchard_cottage
from .world import smooth


class ChimneyPlume:
    def __init__(self, scene):
        geometry, colour, _ = orchard_cottage(scene)
        cap = geometry[np.all(colour==(133,124,109),axis=1)].reshape(-1,3)
        cap = cap[cap[:,2]>=cap[:,2].max()-1e-6]
        self.origin = .5*(cap.min(axis=0)+cap.max(axis=0))
        self.born = np.arange(13.9,17.8,.107)
        rng = np.random.default_rng(32625)
        self.eddy = rng.uniform(-1.,1.,(len(self.born),3))

    def at(self, time):
        age = time-self.born
        active = (age>=0.)&(age<2.15)
        age,eddy = age[active],self.eddy[active]
        centres = self.origin+age[:,None]*(-.58,.04,.14)
        # Warm parcels rise faster at the pipe, then entrainment cools them.
        centres[:,2] += 1.63*(1.-np.exp(-age/.66))
        centres += (.026+.094*age[:,None])*eddy
        width = .103+.152*age
        opacity = (.78-.47*age/2.15)*smooth(age/.21)*smooth((2.15-age)/.54)
        return centres,width,opacity
