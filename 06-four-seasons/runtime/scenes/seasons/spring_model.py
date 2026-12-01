"""Temperature, accumulated melt and bud development on the orchard timeline."""

from dataclasses import dataclass

import numpy as np

from .winter_model import END as WINTER_END, Weather, WinterWeather
from .world import smooth


START = WINTER_END
THAW_START = 14.
END = 19.5
SNOW_MELT_RATE = .0137
RUNOFF_MELT_DEPTH = .208


@dataclass(frozen=True)
class ThawWeather(Weather):
    heat: float
    flowering: float


class SpringWeather:
    def __init__(self):
        self.last_winter = WinterWeather().at(START)
        self.times = np.arange(0, round((END-THAW_START)*240)+1)/240+THAW_START
        cold = self.last_winter.air_celsius
        self.air = cold+(9.2-cold)*smooth((self.times-THAW_START)/2.05)
        self.heat = np.cumsum(np.maximum(self.air,0.))/240.
        self.bud_heat = np.cumsum(np.maximum(self.air-2.6,0.))/240.

    @property
    def runoff_release(self):
        return float(np.interp(RUNOFF_MELT_DEPTH/SNOW_MELT_RATE,self.heat,self.times))

    def at(self, time):
        air, heat, bud_heat = (float(np.interp(time,self.times,values))
                              for values in (self.air,self.heat,self.bud_heat))
        snow = max(0.,self.last_winter.snow_depth-SNOW_MELT_RATE*heat)
        flowering = float(smooth((bud_heat-.14)/9.15))
        return ThawWeather(air,0.,snow,self.last_winter.freezing,heat,flowering)


def thaw_ice(initial, heat, shore_distance, thermal_exposure):
    """Remove ice by positive-temperature dose, with extra flux at the lake edge."""
    melt_rate = .0021+.0025*np.exp(-shore_distance/.88)+.0014*thermal_exposure
    return np.maximum(0.,initial-heat*melt_rate)
