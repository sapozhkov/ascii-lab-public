"""Re-time the annual model around the entrance of the boat."""

from dataclasses import dataclass

import numpy as np

from .year_model import DURATION, YearState, transition


OPENING = 29.125
PETALS_RELEASE = (36.85,37.38)
SNOWMAN_HEAD = 24.15

# The second passage uses the unwrapped old clock. Slopes are continuous
# across the transition anchors and match at the edit's summer seam.
EDIT_SECONDS = np.array((0.,4.875,6.,9.,12.3,16.,20.75,22.5,27.,29.2,32.25,34.5,36.4,38.3,39.6,42.))
MODEL_SECONDS = np.array((OPENING,34.,35.35,42.,45.55,49.,53.25,56.,60.,61.3,63.04,64.78,
                          66.90,68.45,69.9,OPENING+DURATION))
_INTERVALS = np.diff(EDIT_SECONDS)
_RATES = np.diff(MODEL_SECONDS)/_INTERVALS
_SLOPES = np.r_[1.,2./(1./_RATES[:-1]+1./_RATES[1:]),1.]


def model_clock(time):
    time = float(np.clip(time,0.,DURATION))
    i = min(len(_RATES)-1,np.searchsorted(EDIT_SECONDS,time,side='right')-1)
    h = _INTERVALS[i]
    u = (time-EDIT_SECONDS[i])/h
    u2,u3 = u*u,u*u*u
    phase = ((2*u3-3*u2+1)*MODEL_SECONDS[i]+(u3-2*u2+u)*h*_SLOPES[i]
             +(-2*u3+3*u2)*MODEL_SECONDS[i+1]+(u3-u2)*h*_SLOPES[i+1])
    return float(phase%DURATION)


@dataclass(frozen=True)
class EditorialState(YearState):
    edit_time: float
    petals_on_tree: float


class EditorialYear:
    def __init__(self, original):
        self.original = original

    def at(self, time):
        state = self.original.at(model_clock(time))
        # The viewer first sees the bank open, then the crown reach full bloom.
        flowering = transition(time,29.6,33.65)
        petals = 1.-transition(time,PETALS_RELEASE[0]-.10,39.20)
        return EditorialState(**{**vars(state),'flowering': flowering},edit_time=float(time),
                              petals_on_tree=petals)
