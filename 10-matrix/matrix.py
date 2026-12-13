"""Render the procedural corridor from ASCII Lab's Matrix reel."""

import argparse
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from scenes._shared.terminal_player import play_terminal
from scenes.matrix import performance, render, staged_reveal
from scenes.matrix.render import hash_cells


WIDTH, SCENE_HEIGHT = 540, 648
FPS = 24
DURATION = 12
PREVIEW_TIME = 9.5


def surface_glyphs(view, atlas):
    col = view.column_key * 149
    col = col + view.column
    ids = hash_cells(col, view.row, 1786)
    y, x = view.atlas_y, view.atlas_x
    return atlas[ids % len(atlas), y, x]


class FineType:
    """Print the optical corridor with the original 5 by 8 pixel glyph cells."""

    def __init__(self):
        font = ImageFont.truetype(str(render.FONT_MONO), 31)
        masks = []
        for letter in "iltrcovaxenshmw":
            tile = Image.new("L", (20, 32))
            ImageDraw.Draw(tile).text((10, 16), letter, anchor="mm", font=font, fill=255)
            masks.append(np.asarray(tile.resize((5, 8), Image.Resampling.LANCZOS)))
        self.masks = np.stack(sorted(masks, key=np.mean)).astype(np.float32) / 255

    def print(self, tone):
        samples = Image.fromarray(tone.astype(np.float32)).resize(
            (WIDTH // 5, SCENE_HEIGHT // 8), Image.Resampling.BOX
        )
        light = np.clip(np.asarray(samples), 0, 1)
        index = np.rint(light * (len(self.masks) - 1)).astype(int)
        strokes = self.masks[index] * (265 * light ** 0.73)[..., None, None]
        ink = strokes.transpose(0, 2, 1, 3).reshape(SCENE_HEIGHT, WIDTH)
        return ink[..., None] * np.array((0.95, 1, 0.97), dtype=np.float32)


class Corridor(performance.QuietReel):
    def __init__(self):
        super().__init__(WIDTH)
        self.type = FineType()

    def scene_at(self, t):
        # The corridor starts one second before the green-code transition.
        return self.render_view(self.view(t - 1), t - 1)

    def render_view(self, view, t):
        if t < 0.08:
            return render.finish_image(self.optical(view))

        stages, exposure, ink = self.plan(view)
        glyph = surface_glyphs(view, self.atlas)
        code = self.code(view, t, glyph, exposure, ink)
        if t >= staged_reveal.COMPLETE:
            return render.finish_image(code)
        return staged_reveal.stage_image(view, t, self.optical(view), code, stages, glyph)

    def optical(self, view):
        ordinary = render.ordinary(view, True)[..., 1]
        nx, ny, nz = np.moveaxis(view.normal, -1, 0)
        side_light = np.maximum(0, -0.78 * nx + 0.23 * ny - 0.58 * nz)
        shoulder = np.clip((view.material_point[..., 1] - 0.91) / 0.48, 0, 1)
        actor_tone = (ordinary - 21) / 102 + (0.08 + 0.51 * shoulder) * side_light
        tone = np.where(view.figure > 0, actor_tone, (ordinary - 9) / 180)
        return self.type.print(np.clip(tone, 0, 1))

    def frame(self, t):
        progress = t - 1
        status = "OPTICAL" if progress < 0.08 else "SHIFT"
        if progress >= staged_reveal.COMPLETE:
            status = "CODE"
        return self.decorate(self.scene_at(t), status, "staged_reveal.py", self.staged_listing)


def terminal_frame(reel, t, columns, lines):
    scene = reel.scene_at(t)
    width = max(1, min(columns, round(lines * scene.width / scene.height * 2)))
    height = max(1, min(lines, round(width * scene.height / scene.width / 2)))
    rgb = np.asarray(scene.resize((width, height), Image.Resampling.BOX), dtype=float)
    tone = np.clip(rgb.max(axis=2) / 180, 0, 1)
    ramp = np.fromiter((ord(c) - 32 for c in " .:ilvxo#@"), dtype=np.uint8)
    return ramp[np.rint(tone * (len(ramp) - 1)).astype(int)], np.clip(rgb / 215, 0, 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("terminal", "png", "mp4"))
    parser.add_argument("--at", type=float, default=PREVIEW_TIME, help="PNG time in seconds")
    parser.add_argument("--start", type=float, default=0, help="Playback or MP4 start in seconds")
    parser.add_argument("--duration", type=float, help="Playback or MP4 length in seconds")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--kana-font", type=Path, default=render.FONT_KANA)
    parser.add_argument("--mono-font", type=Path, default=render.FONT_MONO)
    args = parser.parse_args()
    for path in (args.kana_font, args.mono_font):
        if not path.is_file():
            parser.error(f"Font not found: {path}. Set --kana-font and --mono-font if needed.")
    render.FONT_KANA, render.FONT_MONO = args.kana_font, args.mono_font
    reel = Corridor()
    if args.mode == "png":
        if not 0 <= args.at < DURATION:
            parser.error("--at must be in the corridor's 12-second timeline")
        reel.frame(args.at).save(args.output or "matrix.png")
        return
    if not 0 <= args.start < DURATION:
        parser.error("--start must be in the corridor's 12-second timeline")
    duration = args.duration if args.duration is not None else DURATION - args.start
    if not 0 < duration <= DURATION - args.start:
        parser.error("--duration must be positive and end within the corridor timeline")
    if args.mode == "terminal":
        play_terminal(
            lambda t, cols, rows: terminal_frame(reel, args.start + t, cols, rows),
            fps=8,
            duration=duration,
            responsive=True,
        )
        return
    frames = (reel.frame(args.start + i / FPS) for i in range(math.ceil(duration * FPS)))
    render.encode(args.output or "matrix.mp4", reel.width, reel.height, FPS, frames)


if __name__ == "__main__":
    main()
