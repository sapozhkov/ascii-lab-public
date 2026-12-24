"""Print the actual steering source, model speed and opening-shot grade."""

from functools import lru_cache
from pathlib import Path

import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFilter
from pygments import lex
from pygments.lexers import PythonLexer
from pygments.styles import get_style_by_name

from .channel import HANDLE
from .camera import pose, tick
from .ink import font


@lru_cache(None)
def page(src, fn):
    out = Image.new("RGB", (720, 416), "#080e16")
    sty = get_style_by_name("monokai")
    d = ImageDraw.Draw(out)
    f = font(15)
    lines = Path(src).read_text().splitlines()
    start = next(i for i, s in enumerate(lines) if s.lstrip().startswith("def " + fn + "("))
    offset = len(lines[start]) - len(lines[start].lstrip())
    used = 0
    for i, line in enumerate(lines[start : start + 14], start + 1):
        text = line[offset:].expandtabs()
        colors = []
        for tok, t in lex(text, PythonLexer(stripnl=False, ensurenl=False)):
            rgb = sty.style_for_token(tok)["color"] or "c5d1db"
            colors.extend(
                [tuple(int(int(rgb[j : j + 2], 16) * 0.69) for j in (0, 2, 4))] * len(t)
            )
        assert len(text) == len(colors)
        cursor = 0
        rows = []
        while True:
            prefix = 0 if cursor == 0 else min(12, len(text) - len(text.lstrip()) + 3)
            end = min(len(text), cursor + 68 - prefix)
            if end < len(text):
                points = [a + 1 for a in range(cursor + 31, end) if text[a] in " ,)(+-*/"]
                if points:
                    end = max(points)
            rows.append((cursor, end, prefix))
            cursor = end
            if end == len(text):
                break
        if used + len(rows) > 14:
            break
        for a, b, prefix in rows:
            y = 17 + 25 * used
            used += 1
            if a == 0:
                d.text((22, y), str(i), fill="#45566c", font=f)
            else:
                d.text((43, y), "·", fill="#45566c", font=f)
            x = 72 + f.getlength(" " * prefix)
            for j in range(a, b):
                d.text((x, y), text[j], fill=colors[j], font=f)
                x += f.getlength(text[j])
            if x > 716:
                raise ValueError("Choose a narrower monospace font for DRIFT_FONT.")
    return out


@lru_cache(None)
def label(value):
    layer = Image.new("RGBA", (202, 62))
    text = font(19)
    digits = font(21, True)
    draw = ImageDraw.Draw(layer)
    shift = round(7 * text.getlength("0"))
    baseline = 17 + text.getmetrics()[0]
    units = 14 + shift + round(digits.getlength("00") + text.getlength("0"))
    for x, s, face, col in (
        (14, "RX-7", text, "#dae6f2"),
        (14 + shift, f"{value:02d}", digits, "#f3f8ff"),
        (units, "km/h", text, "#dae6f2"),
    ):
        draw.text(
            (x, baseline),
            s,
            font=face,
            anchor="ls",
            fill=col,
            stroke_width=2,
            stroke_fill="#0a1520",
        )
    opacity = (
        layer.getchannel("A")
        .filter(ImageFilter.MaxFilter(5))
        .filter(ImageFilter.GaussianBlur(3.6))
    )
    shadow = Image.new("RGBA", layer.size, "#03070d")
    shadow.putalpha(opacity.point(lambda v: round(v * 0.73)))
    return Image.alpha_composite(shadow, layer)


@lru_cache(None)
def curve(g):
    v = np.arange(256) / 255.0
    # Smooth excess above the ink floor. Max gain in the midrange.
    w = np.clip((v - 0.06) / 0.15, 0, 1)
    y = v + g * w * w * (3 - 2 * w) * v * (1 - v) ** 2
    return np.rint(255 * np.clip(y, 0, 1)).astype("uint8")


def compose(i, rgb):
    image = cv2.LUT(rgb, curve(0.52))
    out = Image.new("RGB", (720, 1280))
    out.paste(Image.fromarray(image))
    out.paste(page(Path(__file__).with_name("controller.py"), "steer_target"), (0, 864))
    speed = round(3.6 * pose(tick(i))["speed"])
    block = label(speed)
    out.paste(block, (50, 70), block)
    ImageDraw.Draw(out).text(
        (656, 87),
        HANDLE,
        font=font(19),
        fill="#dae6f2",
        anchor="ra",
        stroke_width=2,
        stroke_fill="#0a1520",
    )
    return out
