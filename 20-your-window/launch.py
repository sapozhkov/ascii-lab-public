"""Render the selected 9.5-second cut with its original window sequence."""
from PIL import Image
from scenes.your_window import window


class Scene:
    fps = window.FPS
    frames = window.N

    def __init__(self, work):
        window.TRACK = None

    def frame(self, index):
        if window.TRACK is None:
            window.TRACK = window.snowfall()
        return Image.fromarray(window.render(index))

    def glyphs(self, index):
        return window.facade(window.PWR[index], terminal=True)
