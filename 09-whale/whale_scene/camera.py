"""Playback clock and camera trajectory for the animated breach."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .model import BreachMotion

SIZE = (540, 960)
START, ANCHOR = 2.1, 6.4
SOURCE_FPS = 60
CROP = (SIZE[1] - 648) // 2


@dataclass(frozen=True)
class Calibration:
    bearing: float = 72.
    tilt: float = 42.
    pixels_per_metre: float = 29.
    x: float = 260.
    y: float = 475.
    flow_gain: float = .9
    drift_x: float = 0.
    drift_y: float = 0.
    roll: float = 0.
    zoom_rate: float = 0.
    initial_time: float = .40
    playback_rate: float = .35
    emergence_ramp: float = .0

    @staticmethod
    def emergence_phase(time):
        return .5 * (np.tanh((time-3.48)/.36) - np.tanh((START-3.48)/.36))

    def time(self, time):
        # A single smooth speed change covers the fast emergence and the
        # slower turn. This is a fitted playback clock, not drone metadata.
        return (self.initial_time + (time - START)*self.playback_rate
                + self.emergence_ramp*self.emergence_phase(time))


class Camera:
    def __init__(self, calibration, flow, time):
        bearing, tilt = np.radians([calibration.bearing, calibration.tilt])
        self.eye = np.array([np.cos(bearing)*np.cos(tilt), np.sin(bearing)*np.cos(tilt),
                             np.sin(tilt)])
        right = np.array([-np.sin(bearing), np.cos(bearing), 0.])
        up = np.cross(self.eye, right)
        dx, dy, scale, angle = [np.interp(time, flow[:, 0], column) for column in flow[:, 1:5].T]
        angle += np.radians(calibration.roll)
        self.right = np.cos(angle)*right + np.sin(angle)*up
        self.up = np.cos(angle)*up - np.sin(angle)*right
        elapsed = time - ANCHOR
        self.scale = calibration.pixels_per_metre * scale * np.exp(calibration.zoom_rate * elapsed)
        self.center = (np.array([calibration.x, calibration.y])
                       + calibration.flow_gain*np.array([dx, dy])
                       + elapsed*np.array([calibration.drift_x, calibration.drift_y]))

    def pixels(self, points):
        axes = np.stack((self.right, -self.up))
        return self.center + self.scale * np.einsum("ij,kj->ik", points, axes)


def camera_load():
    path = Path(__file__).with_name("camera.json")
    data = json.loads(path.read_text())
    motion = BreachMotion(**data["motion"]) if data["motion"] is not None else None
    return Calibration(**data["camera"]), np.asarray(data["background_flow"]), motion
