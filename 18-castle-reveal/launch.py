"""Print the accepted castle reveal with its opening code panel."""
from PIL import Image
import numpy as np

from scenes.castle_lake.night_print import typeset
from scenes.castle_lake.second.framing import WATER
from scenes.castle_lake.second.panel import opening, SIZE
from scenes.castle_lake.second.veil import COUNT, FPS, setup


class Scene:
    fps = FPS
    frames = COUNT

    def frame(self, index):
        return Image.frombytes("RGB", SIZE, opening(index))

    def glyphs(self, index):
        image, _, _, _ = setup().frame(index / self.fps)
        wet = np.indices(image.shape[:2])[0] >= WATER
        return typeset(image, wet, plates=True, terminal=True)
