"""Advance the whale and water on the cut's continuous simulation clock."""
import numpy as np

from .camera import CROP, SIZE, SOURCE_FPS, START, Camera, camera_load
from .model import Model
from .panel import compose
from .render import CH, ROWS, SH, SW, View
from .timing import FPS
from .water import WaterResponse

DURATION = 13
FRAME_COUNT = FPS * DURATION
FIRST_SAMPLE = round(START * SOURCE_FPS)
CANVAS_HEIGHT = ROWS * CH // 2

WATER_RESPONSE = WaterResponse(
    film_seconds=.83, ascent_spray=2.9, surface_aeration=4.8, sheet_fraction=.24,
    jet_fraction=.46, mist_volume=.95, sheet_speed=2.65, jet_speed=4.65,
    jet_lift=1.70, elliptic_sections=True, bow_curtain=True, skim_retention=.95,
    rear_runoff=.83, side_squeeze=1.25, flank_outflow=14., curtain_lift=3.8,
    curtain_drag=.12, curtain_breakup=.36, hull_carry=.27, fin_runoff=5.2,
    bow_fan=.86, spray_samples=2, whitewater=.95, exit_contact=.55,
    break_shallow_jets=True, connected_impact=True,
)


def aim_camera(view, camera):
    view.orient(camera.eye, camera.right, camera.up)
    view.camera_width = SIZE[0] / camera.scale
    view.aim = (camera.right * (SIZE[0] / 2 - camera.center[0])
                + camera.up * (camera.center[1] - CROP - .51 * CANVAS_HEIGHT)) / camera.scale
    probe = np.eye(3)
    projected = view.project(probe)[:, :2] * [SIZE[0] / SW, CANVAS_HEIGHT / SH] + [0, CROP]
    np.testing.assert_allclose(projected, camera.pixels(probe), atol=1e-9, rtol=0)


def frames(indices, *, terminal=False):
    calibration, flow, motion = camera_load()
    model = Model(calibration.time(START + DURATION) + .04, motion=motion)
    view = View(model=model, water_response=WATER_RESPONSE)
    dt = calibration.playback_rate / SOURCE_FPS
    for t in np.arange(0., calibration.initial_time - .000001, dt):
        view.advance_water(t, model.state(t), None, dt)

    samples = {round(FIRST_SAMPLE + index * SOURCE_FPS / FPS) for index in indices}
    for sample in range(FIRST_SAMPLE, max(samples) + 1):
        time = sample / SOURCE_FPS
        t = calibration.time(time)
        state = model.state(t)
        view.advance_water(t, state, None, t - view.water.t)
        if sample not in samples:
            continue
        aim_camera(view, Camera(calibration, flow, min(time, flow[-1, 0])))
        scene = view.frame((state,), terminal=terminal)
        yield scene if terminal else compose(scene, state, t, len(view.water.spray()[0]))
