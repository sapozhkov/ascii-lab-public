"""Frame a whale study with its live telemetry and the active source excerpt."""

from functools import lru_cache
from pathlib import Path
from textwrap import dedent, wrap

import numpy as np
from PIL import Image, ImageDraw

from .channel import HANDLE
from .glyphs import mono_font


HERE = Path(__file__).resolve().parent
# Bound each excerpt by lines from the source rather than copying its text.
THRUST = ("model.py", "u = np.einsum(", "forces = pressure")
FLIGHT = ("model.py", "water_force =", "acc[2] +=")
ENTRY = ("water.py", "dvolume = volume", "slam = self._emerged")
SPRAY = ("water.py", "p[live] += v[live]", "v[..., :2][live] *=")
SWELL = ("water.py", "angle = kx * x", "dy += ky * cosine")


@lru_cache(maxsize=20)
def _sheet(section, width, height):
    filename, first, last = section
    lines = (HERE / filename).read_text(encoding="utf-8").splitlines()
    begin = next(i for i, line in enumerate(lines) if line.strip().startswith(first))
    end = next(i for i in range(begin, len(lines)) if lines[i].strip().startswith(last))
    excerpt = dedent("\n".join(lines[begin : end + 1])).splitlines()

    scale = width / 1080
    font = mono_font(round(23 * scale))
    label = mono_font(round(20 * scale))
    pane = Image.new("RGB", (width, height), (5, 14, 22))
    draw = ImageDraw.Draw(pane)
    draw.line((0, 0, width, 0), fill=(40, 66, 74))
    left, code_x, right = (round(n * scale) for n in (88, 148, 960))
    # A single source path identifies the displayed file.
    draw.text(
        (left, round(34 * scale)),
        "whale/" + filename,
        font=label,
        fill=(115, 150, 154),
        anchor="lt",
    )
    cols = int((right - code_x) / font.getlength("M"))
    top = round(85 * scale)
    for offset, line in enumerate(excerpt):
        # Continuations have no repeated line number; blocks retain indentation.
        row = wrap(
            line,
            width=cols,
            subsequent_indent="    ",
            break_long_words=False,
            break_on_hyphens=False,
            replace_whitespace=False,
        ) or [""]
        draw.text(
            (left, top),
            str(begin + offset + 1),
            font=label,
            fill=(77, 109, 119),
            anchor="lt",
        )
        for part in row:
            draw.text((code_x, top), part, font=font, fill=(146, 170, 174), anchor="lt")
            top += round(35 * scale)
    return pane


def compose(pixels, state, physical_time, spray_count):
    """Composite RGB pixels, accepting a PIL RGB image or uint8 numpy array."""
    image = Image.fromarray(np.asarray(pixels, dtype=np.uint8)).convert("RGB")
    width, height = image.size
    scale = width / 1080
    if state.vel[2] > 0:
        section = THRUST if state.effort > 0.18 else FLIGHT
    elif state.wet < 0.20:
        section = FLIGHT
    elif state.wet < 0.99:
        section = ENTRY
    elif spray_count:
        section = SPRAY
    else:
        section = SWELL
    scene_bottom = round(height * 0.675 / 2) * 2
    image.paste(_sheet(section, width, height - scene_bottom), (0, scene_bottom))

    draw = ImageDraw.Draw(image)
    hud = mono_font(round(23 * scale))
    left, right, middle = (round(n * scale) for n in (96, 984, 151))
    # A narrow dark stroke keeps the telemetry legible against white foam.
    style = dict(
        font=hud, stroke_width=max(1, round(2 * scale)), stroke_fill=(7, 20, 28)
    )
    speed = np.linalg.norm(state.vel)
    text = f"t {physical_time:4.2f} s   v {speed:3.1f} m/s   roll {np.degrees(state.roll):3.0f}°"
    draw.text((left, middle), text, fill=(169, 193, 191), anchor="lm", **style)
    draw.text((right, middle), HANDLE, fill=(150, 173, 177), anchor="rm", **style)
    return np.asarray(image)
