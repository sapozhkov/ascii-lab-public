"""ASCII camera passes using inverse depth from the orchard renderer."""

from math import cos, sin, tau

import cv2
import numpy as np

from .orchard_light import relief_world
from .render_world import CELL_H, CELL_W, SCENE_H, WIDTH
from .sunny_view import SunnyView
from .year_model import DURATION


START, HOLD, RELEASE, RETURN = 22.50, 24.50, 25.25, 26.625
ELLIPSE_LATERAL, ELLIPSE_FORWARD = .64, 1.40


def move_amount(time):
    progress = min((time-START)/(HOLD-START),(RETURN-time)/(RETURN-RELEASE),1.)
    u = max(0.,progress)
    return u**3*(10.+u*(-15.+6.*u))


def ellipse_position(time):
    phase = tau*(time%DURATION)/DURATION
    return ELLIPSE_LATERAL*sin(phase), .5*ELLIPSE_FORWARD*(1.-cos(phase))


class CameraStudy(SunnyView):
    def __init__(self, world, move, *, ridge=None, clean_ridge=False):
        super().__init__(world)
        self.move = move
        self.track_rock = ridge is not None or clean_ridge
        if clean_ridge:
            cell_margin = np.ones((2*CELL_H+1,2*CELL_W+1),np.uint8)
            self.ridge_underlay = cv2.dilate(self.rock.astype(np.uint8),cell_margin).astype(bool)
        if ridge is not None:
            self.rooks.ridge_clearance = 2.05
        if ridge == 'twin-close':
            self.rooks.departure_clearance = (0.,.45,1.40)

    def projection_maps(self, weather, depth):
        time = weather.edit_time
        if self.move=='ellipse':
            truck,push = ellipse_position(time)
            center_x,center_y = 285.,900.
            aiming_depth = 25.
            framing = 1.+.06*push/ELLIPSE_FORWARD
        else:
            amount = move_amount(time)
            truck = .215*amount if self.move=='truck' else 0.
            push = .426*amount if self.move=='push' else 0.
            center_x,center_y = 536.,815.
            aiming_depth = np.inf
            framing = 1.
        if truck==push==0.:
            return None
        world = self.world
        water = world.pond & (depth<world.water_depth)
        # A reflection moves with its visible point on the water surface.
        source = np.where(water,world.water_depth,depth)
        source = cv2.medianBlur(source,3)
        horizontal = world.width*.5+(world.cols-world.width*.5)*framing
        vertical = center_y+(world.rows-center_y)*framing
        inverse = source
        for _ in range(3):
            scale = 1.-push*inverse
            parallax = world.camera.focal*truck*(inverse-1./aiming_depth)
            x = center_x+(horizontal-center_x)*scale+parallax
            y = center_y+(vertical-center_y)*scale
            inverse = cv2.remap(source,x,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        return x,y


def make_view(move='ellipse', *, ridge=None, clean_ridge=False):
    cv2.setNumThreads(1)
    world = relief_world(WIDTH,SCENE_H,'lettered-scene',ridge=ridge)
    return CameraStudy(world,move,ridge=ridge,clean_ridge=clean_ridge)
