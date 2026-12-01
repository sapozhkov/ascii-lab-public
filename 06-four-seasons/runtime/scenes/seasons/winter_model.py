"""Cooling, snowfall and shoreline ice on the Old Orchard's rehearsal timeline."""

from dataclasses import dataclass

import numpy as np

from .world import smooth


START = 6.
END = 11.5


@dataclass(frozen=True)
class Weather:
    air_celsius: float
    flurry: float
    snow_depth: float
    freezing: float

    @property
    def roof_load(self):
        return min(self.snow_depth/.149,1.)


class WinterWeather:
    def __init__(self):
        self.times = np.arange(round((END-START)*240)+1,dtype=float)/240+START
        self.air = 3.3-10.1*smooth((self.times-6.12)/2.82)
        cold_air = smooth((1.1-self.air)/4.6)
        storm = smooth((self.times-6.54)/.80)*(1-smooth((self.times-9.76)/1.18))
        self.flurry = cold_air*storm
        self.snow = np.cumsum(self.flurry)*.081/240
        self.cold = np.cumsum(np.maximum(-self.air,0.))/240

    def at(self, time):
        values = (self.air,self.flurry,self.snow,self.cold)
        return Weather(*(float(np.interp(time,self.times,state)) for state in values))


def ice_thickness(freezing, shore_distance, exposure):
    """Approximate deeper water by distance to the bank, then grow ice as sqrt of cold dose."""
    cooling_lag = .52+1.74*shore_distance**1.45*(.69+.62*exposure)
    return .021*np.sqrt(np.maximum(0.,freezing-cooling_lag))


class Snowflakes:
    def __init__(self, camera, count=200):
        rng = np.random.default_rng(27631)
        n = count
        self.birth = rng.uniform(6.87,10.46,n)
        self.lifetime = rng.uniform(.83,2.60,n)
        self.rate = rng.uniform(.52,1.18,n)
        self.lateral = rng.uniform(.10,.34,n)
        self.phase = rng.uniform(0.,2*np.pi,n)
        x = rng.uniform(-25,camera.width+42,n)
        y = rng.uniform(-33,camera.height*.75,n)
        depth = rng.uniform(5.4,25.5,n)
        self.origins = np.asarray([camera.at_depth((u,v),d) for u,v,d in zip(x,y,depth)])

    def at(self, time, flurry):
        elapsed = time-self.birth
        active = (elapsed>0.) & (elapsed<self.lifetime)
        age = elapsed[active]
        phase = self.phase[active]
        drift = .19*(np.sin(phase+2.1*age)-np.sin(phase))
        positions = self.origins[active].copy()
        positions[:,0] += age*self.lateral[active]+drift
        positions[:,1] -= .094*age
        positions[:,2] -= self.rate[active]*age
        alpha = smooth(age/.24)*smooth((self.lifetime[active]-age)/.32)
        alpha *= .53*(.34+.66*flurry)
        return positions,alpha
