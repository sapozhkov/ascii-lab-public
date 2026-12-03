"""Build the encounter and camera from the bundled measurements."""
from .articulation_fit import fit_articulations, fit_release_bank
from .camera_fit import refine_camera, track_crossing
from .model import simulate
from .registration import fit_shot, integrate_swimmer
from .shoal_fit import fit_shoal
from .skin_fit import fit_skin

FPS = 24


def reconstruct():
    frames, events = simulate(fps=FPS)
    frames, cameras = fit_shot(frames, events)
    cameras = refine_camera(frames,cameras)
    frames = fit_articulations(frames,cameras)
    frames = fit_release_bank(frames, cameras, events["release"])
    frames = fit_skin(frames,cameras)
    frames,cameras = integrate_swimmer(frames,cameras)
    frames = fit_shoal(frames, cameras, events)
    return frames, events, track_crossing(frames, cameras)
