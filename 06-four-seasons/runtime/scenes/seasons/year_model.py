"""One timeline for the orchard's annual cycle and all export sizes."""

from dataclasses import dataclass
from math import exp

import numpy as np

from .spring_model import SpringWeather, ThawWeather
from .winter_model import WinterWeather


DURATION = 42.
TIMES = (0., 7., 14., 18., 23., DURATION)
SOURCE_TIMES = (0., 6., 11.5, 14., 19.5)


def ease(value):
    x = min(1.,max(0.,value))
    return x*x*(3.-2.*x)


def transition(time, first, last):
    return ease((time-first)/(last-first))


@dataclass(frozen=True)
class YearState(ThawWeather):
    time: float
    source_time: float
    autumn: float
    winter: float
    spring: float
    summer: float
    hour_angle: float
    leaf_out: float
    autumn_colour: float
    fruit_growth: float
    wind_time: float
    breeze: float
    lake_phase: float
    loop_phase: float
    loop_mix: float
    lamp: float

    @property
    def season(self):
        return max(('autumn', 'winter', 'spring', 'summer'), key=lambda name: getattr(self, name))


class OrchardYear:
    def __init__(self):
        self.cold = WinterWeather()
        self.thaw = SpringWeather()
        self.runoff_time = self.global_time(self.thaw.runoff_release)

    @staticmethod
    def global_time(source_time):
        return float(np.interp(source_time,SOURCE_TIMES,TIMES[:-1]))

    @staticmethod
    def source_time(time):
        if time>23.:
            return 19.5+time-23.
        return float(np.interp(time,TIMES[:-1],SOURCE_TIMES))

    def at(self, time):
        time = min(DURATION,max(0.,time))
        source = self.source_time(time)
        snowy = self.cold.at(source) if time<14. else self.thaw.at(source)
        ice_to_spring = transition(time,18.7,23.4)
        winter = transition(time,7.,12.2)*(1.-ice_to_spring)
        spring_to_summer = transition(time,23.6,28.)
        summer_to_autumn = transition(time,34.,41.85)
        spring = ice_to_spring*(1.-spring_to_summer)
        summer = spring_to_summer*(1.-summer_to_autumn)
        autumn = max(0.,1.-winter-spring-summer)

        # The compressed passes show only a few hours of daylight in each season.
        hour_angle = (winter*.32*(2.*transition(time,11.5,17.8)-1.)
                      +spring*.29*(2.*transition(time,19.,25.2)-1.)
                      +summer*.30*(2.*transition(time,25.5,34.8)-1.))
        leaf_out = transition(time,22.25,27.70)
        growth = .78*transition(time,24.3,31.) + .22*summer_to_autumn
        flowering = getattr(snowy,'flowering',0.)

        # The same strong patch of wind reaches the tree before the reflected light.
        wind_time = max(0.,time-25.1)
        lake_age = time-27.15
        breeze = 0. if lake_age<=0. else (1.-exp(-lake_age/.29))*exp(-lake_age/1.35)
        loop_mix = transition(time,36.25,DURATION)
        summer_air = 22.*summer+13.1*autumn+9.2*spring
        air = snowy.air_celsius if time<23. else summer_air
        if time<7.:
            air = 3.3+9.8*(1.-transition(time,4.9,7.))
        lamp = 1.-.86*summer-.38*spring
        return YearState(air,snowy.flurry,snowy.snow_depth,snowy.freezing,
                         getattr(snowy,'heat',0.),flowering,time,source,autumn,winter,spring,summer,
                         hour_angle,leaf_out,summer_to_autumn,growth,wind_time,breeze,source,
                         time-DURATION,loop_mix,lamp)
