"""Draw the agents and the corridor in separate passes over the same 3D surfaces."""

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from scenes.matrix import model, render

DURATION = 9
COMPLETE = 8.35
SAMPLES = (0.0, 0.9, 2.4, 3.6, 5.0, 6.6, 7.4, 8.5)


@dataclass
class Stages:
    fill: np.ndarray
    trace: np.ndarray
    strength: np.ndarray
    optical_exposure: np.ndarray


def unit(value):
    return np.clip(value, 0.0, 1.0)


def smooth(value):
    a = unit(value)
    return a * a * (3 - 2 * a)


def outline(view):
    mask = Image.fromarray((view.figure > 0).astype(np.uint8) * 255)
    radius = max(1, view.figure.shape[1] // 150)
    inner = np.asarray(mask.filter(ImageFilter.MinFilter(2 * radius + 1))) > 0
    deep = np.asarray(mask.filter(ImageFilter.MinFilter(4 * radius + 1))) > 0
    return (view.figure > 0).astype(np.float32) - 0.56 * inner - 0.44 * deep


def room_details(view):
    x, y, z = np.moveaxis(view.point, -1, 0)
    room = view.figure == 0
    floor = view.material == model.FLOOR
    ceiling = view.material == model.CEILING
    left_wall = room & (x < -1.43) & (view.normal[..., 0] > 0.63)
    right_wall = room & (x > 1.43) & (view.normal[..., 0] < -0.63)

    # The two threads bend around the left jamb at different heights.
    twist = 0.087 * np.sin(7.9 * y + 0.2) + 0.030 * np.sin(21 * y + 0.4)
    thread_a = np.exp(-(((z - (4.32 + twist)) / 0.056) ** 2))
    thread_b = np.exp(-(((z - (4.41 - twist)) / 0.044) ** 2))
    ribbon = left_wall * unit((y - 0.43) / 0.80) * (0.83 * thread_a + 0.53 * thread_b)
    curtain = right_wall * (
        0.56 * np.exp(-(((z - 4.51) / 0.058) ** 2))
        + 0.43 * np.exp(-(((z - 4.73) / 0.107) ** 2))
    )

    support = (
        floor * np.exp(-(((z - 5.27) / 0.106) ** 2)) * unit((1.19 - abs(x)) / 0.17)
    )
    # Fixed rows on the floor. Irregular widths break up the pattern in depth.
    row_x = x + 0.017 * np.sin(5.8 * z + 4.1 * x)
    lane_centres = np.array([-0.83, -0.49, -0.114, 0.25, 0.60, 0.89])
    lanes = np.exp(-(((row_x[..., None] - lane_centres) / 0.057) ** 2)).max(axis=-1)
    lanes *= floor * unit((5.90 - z) / 0.86)
    returns = floor * np.maximum(
        np.exp(-(((z - 4.34) / 0.12) ** 2)), np.exp(-(((z - 3.59) / 0.09) ** 2))
    )
    portal_shadow = room & (z > 6.58) & (abs(x) < 1.35) & (y > 0.13)
    face_light = (~room) * (
        0.15 + 0.54 * view.rim + 0.23 * unit(view.normal[..., 0] + 0.26) * (y > 1.18)
    )
    gain = (
        1
        - 0.33 * ceiling
        - 0.32 * portal_shadow
        + ribbon
        + curtain
        + 1.27 * support
        + 0.49 * lanes
        + 0.17 * returns
        + face_light
    )
    stationary_ink = 111 * ribbon + 55 * curtain + 112 * support + 28 * lanes
    return ribbon, curtain, support, lanes, gain, stationary_ink


def build_room(view, ribbon, curtain, support, lanes):
    x, y, z = np.moveaxis(view.point, -1, 0)
    material = view.material
    right = x > 0
    depth = unit((z - 2.0) / 7.5)
    height = unit(y / 2.90)
    trim = material == model.TRIM
    floor = material == model.FLOOR
    ceiling = material == model.CEILING
    fill = 4.86 + 0.76 * depth + 0.44 * right + 0.73 * height
    fill += 0.46 * np.sin(6.3 * z + 1.9 * y) + 0.24 * np.sin(11.8 * z - x)
    floor_between_lanes = 4.66 + 1.13 * (1 - depth) + 0.56 * abs(x)
    floor_between_lanes += 0.36 * np.sin(9.1 * x + 1.55 * z)
    fill = np.where(floor, floor_between_lanes, fill)
    # The ceiling's bays have separate clocks and stay broken up behind the figures.
    ceiling_bands = 0.5 + 0.5 * np.sin(7.8 * x + 1.1 * np.sin(1.34 * z))
    ceiling_time = 4.86 + 1.18 * (1 - depth) + 0.93 * ceiling_bands
    fill = np.where(ceiling, ceiling_time, fill)
    fill = np.where(
        material == model.PANEL,
        4.52 + 0.79 * depth + 0.69 * height + 0.27 * right,
        fill,
    )
    fill = np.where(
        material == model.LAMP, 4.55 + 0.64 * (1 - depth) + 0.37 * right, fill
    )

    jamb = trim & (y > 0.11) & (y < 2.74) & (abs(view.normal[..., 1]) < 0.44)
    trim_time = 2.29 + 1.29 * depth + 0.58 * right + 0.60 * height
    fill = np.where(jamb, trim_time, fill)
    portal_header = trim & (abs(z - 6.42) < 0.31) & (y > 2.3)
    fill = np.where(portal_header, 4.49 + 0.53 * unit((x + 1.34) / 2.68), fill)
    fill = np.where(
        lanes > 0.42, 2.89 + 2.64 * unit((5.43 - z) / 4.85) + 0.31 * right, fill
    )
    fill = np.where(support > 0.41, 2.27 + 0.58 * unit(abs(x - 0.04) / 1.20), fill)
    fill = np.where(ribbon > 0.18, 2.57 + 0.54 * (1 - height), fill)
    fill = np.where(
        curtain > 0.14, 3.73 + 0.84 * height + 0.66 * unit((z - 4.4) / 0.45), fill
    )
    recess = (z > 7.0) & (abs(x) < 1.35) & (y > 0.2) & ~floor & ~ceiling
    fill = np.where(recess, 4.38 + 0.84 * height + 0.43 * abs(x), fill)

    strength = np.clip(
        0.52 * jamb + 0.73 * ribbon + 0.46 * curtain + 0.64 * support + 0.57 * lanes,
        0,
        1,
    )
    trace = np.where(strength > 0, fill - 0.30 - 0.24 * ribbon, np.inf)
    return fill, trace, strength


def build_plan(view, edge, details):
    x, y, _ = np.moveaxis(view.material_point, -1, 0)
    ribbon, curtain, support, lanes, _, _ = details
    fill, trace, strength = build_room(view, ribbon, curtain, support, lanes)
    for number, centre, _, scale, _ in model.POSES:
        actor = view.figure == number
        height = y / scale
        inward = unit((x - centre + 0.26) / 0.52)
        down = unit((1.87 - height) / 1.87)
        delay = (0, 0.65, 0.94)[number - 1]
        # Trace the crown and one shoulder, then follow the outline downward.
        outline_time = 0.13 + delay + 3.22 * down + 0.39 * inward
        near_head = unit((height - 1.53) / 0.105)
        face_time = 0.23 + delay + 1.31 * down + 0.70 * inward
        figure_fill = (outline_time + 0.51 + 0.33 * inward) * (1 - near_head)
        figure_fill += face_time * near_head
        if number == 1:
            shoulder = unit((height - 1.37) / 0.14) * unit((0.05 - (x - centre)) / 0.16)
            shoulder_time = 0.35 + 0.42 * down + 0.28 * inward
            figure_fill -= shoulder * np.maximum(figure_fill - shoulder_time, 0)
            # Keep a connected patch under the chin. Its edges close onto the lapel.
            lateral = x - (centre + 0.034 + 0.029 * (height - 1.25))
            pocket = np.exp(-((lateral / 0.187) ** 6 + ((height - 1.27) / 0.228) ** 6))
            figure_fill += 5.39 * pocket
        fill[actor] = figure_fill[actor]
        trace[actor] = outline_time[actor]
        strength[actor] = 0.97 * unit(1.42 * edge[actor])

    ordinary_exposure = np.where(view.figure > 0, 0.48, 0.39)
    uncovered_lapel = (view.figure == 1) & (y > 1.13) & (y < 1.53)
    ordinary_exposure = np.where(uncovered_lapel, 0.72, ordinary_exposure)
    ordinary_exposure = np.where(
        view.material == model.CEILING, 0.29, ordinary_exposure
    )
    ordinary_exposure = np.where(view.material == model.LAMP, 0.20, ordinary_exposure)
    return Stages(np.clip(fill, 0.08, 7.81), trace, strength, ordinary_exposure)


def stage_image(view, t, plain, code, stages, glyph):
    amount = smooth((t - stages.fill) / 0.23)
    trace_age = t - stages.trace
    mark = smooth(trace_age / 0.18) * (1 - amount) * stages.strength
    pen_tip = np.maximum(1 - abs(trace_age - 0.12) / 0.18, 0)
    mark *= 1 + 0.8 * pen_tip * (view.figure == 1)
    lead = np.maximum(1 - np.maximum(t - stages.fill, 0) / 0.34, 0) * amount
    closing_lapel = (view.figure == 1) & (stages.fill >= 6.25)
    mark += 1.15 * lead * closing_lapel
    if 7.78 <= t < 8.25:
        x, y, _ = np.moveaxis(view.point, -1, 0)
        lapel_distance = abs(x - 0.064) + 0.81 * abs(y - 1.29)
        pulse_age = t - (7.85 + 0.85 * lapel_distance)
        pulse = unit(1 - abs(pulse_age - 0.105) / 0.106)
        mark += 0.95 * pulse * amount * closing_lapel
    emission = (mark + 0.30 * lead) * glyph * np.where(view.figure > 0, 222, 60)
    rgb = np.where(
        amount[..., None] == 1, code, plain + amount[..., None] * (code - plain)
    )
    return render.finish_image(rgb + emission[..., None] * (0.32, 1, 0.56))


class StagedReel(render.Reel):
    def __init__(self, width):
        super().__init__(width, render.FONT_KANA, render.FONT_MONO)
        source = Path(__file__).read_text().splitlines()
        start = next(
            i for i, line in enumerate(source) if line.startswith("def build_plan(")
        )
        self.staged_listing = start, source[start : start + 10]
        self.cached = None

    def plan(self, view):
        details = room_details(view)
        return build_plan(view, outline(view), details), details[-2], details[-1]

    def code(self, view, t, glyph, exposure, ink_gain, stream_sample=None):
        raw = render.code_vision(view, t, self.atlas, stream_sample)
        return raw * exposure[..., None] + (glyph * ink_gain)[..., None] * (
            0.24,
            1,
            0.51,
        )

    def scene(self, t, angle=0):
        view = self.view(t, angle)
        if self.cached is None or self.cached[0] is not view:
            stages, exposure, ink_gain = self.plan(view)
            glyph_id = render.hash_cells(
                view.column + view.column_key * 149, view.row, 1786
            )
            glyph = self.atlas[glyph_id % len(self.atlas), view.atlas_y, view.atlas_x]
            plain = render.ordinary(view) * stages.optical_exposure[..., None]
            self.cached = view, stages, glyph, exposure, ink_gain, plain
        _, stages, glyph, exposure, ink_gain, plain = self.cached
        if t < 0.08:
            return render.finish_image(plain)
        code = self.code(view, t, glyph, exposure, ink_gain)
        if t >= COMPLETE:
            return render.finish_image(code)
        return stage_image(view, t, plain, code, stages, glyph)

    def frame(self, t):
        status = "OPTICAL" if t < 0.08 else "CODE" if t >= COMPLETE else "SHIFT"
        return self.decorate(
            self.scene(t), status, "staged_reveal.py", self.staged_listing
        )


def sheet(reel, output):
    w, h = 330, 396
    result = Image.new("RGB", (4 * w, 2 * (h + 28)), "#09130f")
    draw = ImageDraw.Draw(result)
    font = ImageFont.truetype(str(render.FONT_MONO), 16)
    for i, t in enumerate(SAMPLES):
        scene = reel.scene(t)
        scene.save(output / f"frame-{t:04.1f}.png")
        x, y = i % 4 * w, i // 4 * (h + 28)
        result.paste(scene.resize((w, h), Image.Resampling.LANCZOS), (x, y + 28))
        draw.text((x + 10, y + 6), f"{t:.1f} с", font=font, fill="#b4dfce")
    result.save(output / "storyboard.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=int, default=540, choices=(360, 540, 720))
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument(
        "--output",
        type=Path,
        default=render.ROOT / "artifacts" / "matrix" / "staged-arena" / "synthesis",
    )
    parser.add_argument("--stills-only", action="store_true")
    args = parser.parse_args()
    if args.fps <= 0:
        parser.error("--fps must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    reel = StagedReel(args.width)
    sheet(reel, args.output)
    if not args.stills_only:
        render.encode(
            args.output / "staged-reveal.mp4",
            reel.width,
            reel.height,
            args.fps,
            (reel.frame(i / args.fps) for i in range(args.fps * DURATION)),
        )


if __name__ == "__main__":
    main()
