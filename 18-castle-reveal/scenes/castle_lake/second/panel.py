"""Print the source excerpt in the sky as the castle appears."""

import inspect
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pygments import lex
from pygments.lexers import PythonLexer
from pygments.token import Keyword, Name, String, Number

from scenes._shared.channel import HANDLE
from .motion import print_frame
from .reveal import FONT, mark
from .veil import FPS, smooth

SIZE = (1080, 1920)
FONT25 = ImageFont.truetype(FONT, 25)
FADE = 1.5


def tint(kind, row):
    if kind in String:
        return "#ecbd7d"
    if kind in Keyword:
        return "#b4a4ca" if row == 1 else "#9c98b2"
    if kind in Name.Function:
        return "#96c4c3"
    if kind in Number:
        return "#ac9b86"
    return "#bdcbd4" if row == 1 else "#94a7b8"


@lru_cache(None)
def listing():
    fg = Image.new("RGBA", SIZE)
    draw = ImageDraw.Draw(fg)
    # Protect the opening even in a centered 4:5 crop.
    y0, step = 300, 35
    source, start = inspect.getsourcelines(mark)
    face = FONT25
    for j, line in enumerate(source[:3]):
        y = y0 + step * j
        draw.text((122, y), str(start + j), font=face, anchor="rm", fill="#677e93")
        col = 0
        for kind, word in lex(line.rstrip(), PythonLexer(ensurenl=False)):
            x = 147 + round(col * face.getlength("0"))
            draw.text((x, y), word, font=face, anchor="lm", fill=tint(kind, j))
            col += len(word)
        assert col == len(line.rstrip()) and 147 + face.getlength(line.rstrip()) < 976
    draw.text(
        (975, 300), "135 × 160   " + HANDLE,
        font=face, fill="#94a8b7", anchor="rm",
        stroke_width=1, stroke_fill="#09111c",
    )
    y = np.arange(1920, dtype="f")
    alpha = 0.76 * smooth((y - 241) / 48) * smooth((407 - y) / 29)
    bg = Image.new("RGBA", SIZE, "#050b14")
    bg.putalpha(Image.fromarray(np.uint8(255 * alpha[:, None])).resize(SIZE))
    return Image.alpha_composite(bg, fg)


def opening(i):
    page = print_frame(i)
    if i < FADE * FPS:
        opacity = float(smooth((FADE - i / FPS) / 0.4))
        layer = listing()
        target = page.copy()
        target.paste(layer, mask=layer.getchannel("A"))
        page = Image.blend(page, target, opacity)
    return page.tobytes()
