"""The 720 × 1280 release layout."""

from functools import lru_cache
from pathlib import Path
import textwrap

from PIL import Image, ImageDraw

from . import silt
from .fonts import mono_font

from .render import COLS, HEIGHT, ROWS, STATES, WIDTH, raster


SCENE_TOP = 160
SCENE_HEIGHT = 864
PANE_HEIGHT = HEIGHT - SCENE_HEIGHT
STRIP_TOP = 86
STRIP_HEIGHT = 30
FADE_START = 370
FADE_END = 468

LIGHT_CUTS = (
    (0, "render.py", "glass = ids", "surface[use] +="),
    (204, "render.py", "valid = (delta", "use = np.flatnonzero((spot"),
)
HANDLE = "@ascii.lab"

PANE_BACKGROUND = (8, 10, 14, 255)
DIVIDER = (40, 48, 60, 255)
FILENAME = (127, 158, 157, 255)
GUTTER = (92, 105, 121, 255)
OPENING = (150, 220, 170, 255)
COMMENT = (110, 150, 120, 255)
BODY = (176, 186, 204, 255)


def find_line(lines, marker, start=0):
    return next(
        index for index in range(start, len(lines))
        if lines[index].lstrip().startswith(marker)
    )


def code_rows(path, start, end, columns):
    lines = path.read_text(encoding="utf-8").splitlines()
    first = find_line(lines, start)
    last = find_line(lines, end, first) + 1
    excerpt = textwrap.dedent("\n".join(lines[first:last])).splitlines()
    for number, text in enumerate(excerpt, first + 1):
        tone = COMMENT if text.lstrip().startswith(("#", '"""')) else BODY
        if number == first + 1:
            tone = OPENING
        parts = textwrap.wrap(text, columns, drop_whitespace=False,
                              break_on_hyphens=False, subsequent_indent="  ") or [""]
        for part, piece in enumerate(parts):
            yield number, part, piece, tone


@lru_cache(maxsize=2)
def pane(path, start, end):
    image = Image.new("RGBA", (WIDTH, PANE_HEIGHT), PANE_BACKGROUND)
    draw = ImageDraw.Draw(image)
    detail = mono_font(15)
    body = mono_font(17)
    code_x, right = 59, 640
    first_y, leading = 30, 20
    printable = "".join(chr(code) for code in range(32, 127))
    cell_width = body.getlength(printable) / len(printable)
    columns = max(1, int((right - code_x) / cell_width))
    rows = list(code_rows(path, start, end, columns))
    while columns > 1 and any(body.getlength(text) > right - code_x for _, _, text, _ in rows):
        columns -= 1
        rows = list(code_rows(path, start, end, columns))

    draw.line((0, 0, WIDTH, 0), fill=DIVIDER)
    draw.text((code_x, 9), path.name, font=detail, fill=FILENAME, anchor="lt")
    for row, (number, part, text, tone) in enumerate(rows):
        y = first_y + row * leading
        if y + leading > PANE_HEIGHT or code_x + body.getlength(text) > right:
            raise ValueError(f"{path.name}:{number} exceeds the code panel")
        if text and not part:
            draw.text((45, y + 1), str(number), font=detail, fill=GUTTER, anchor="rt")
        draw.text((code_x, y), text, font=body, fill=tone, anchor="lt")
    return image


def status(index, font):
    image = Image.new("RGBA", (WIDTH, STRIP_HEIGHT))
    draw = ImageDraw.Draw(image)
    depth = STATES[0, 2] - STATES[index, 2]
    params = f"{COLS}×{ROWS}  ·  Δz {depth:.1f} m"
    style = dict(font=font, fill=(177, 209, 204, 255), stroke_width=1,
                 stroke_fill=(7, 18, 27, 225))
    draw.text((64, STRIP_HEIGHT / 2), params, anchor="lm", **style)
    draw.text((656, STRIP_HEIGHT / 2), HANDLE, anchor="rm", **style)
    return image




def exposure(index):
    return min(1., max(0., (FADE_END - index) / (FADE_END - FADE_START)))


def image_at(index):
    """Compose the crop, status, live source excerpt, fade and early silt."""
    light = exposure(index)
    if light == 0:
        return Image.new("RGB", (WIDTH, HEIGHT))
    view = raster(index).crop((0, SCENE_TOP, WIDTH, SCENE_TOP + SCENE_HEIGHT))
    scene = Image.new("RGB", (WIDTH, HEIGHT))
    scene.paste(view)
    strip = status(index, mono_font(21))
    scene.paste(strip, (0, STRIP_TOP), strip)
    _, source, first, last = LIGHT_CUTS[index >= LIGHT_CUTS[1][0]]
    scene.paste(pane(Path(__file__).with_name(source), first, last), (0, SCENE_HEIGHT))
    if light < 1:
        scene = Image.blend(Image.new("RGB", scene.size), scene, light)
    return silt.apply(scene, index)
