"""Build the source-code panel displayed below the orchard."""

from inspect import getsourcelines
from pathlib import Path

from PIL import Image, ImageDraw

from .fonts import mono_font
from .render_world import HEIGHT, SCENE_H as SCENE_HEIGHT, WIDTH


class Renderer:
    @staticmethod
    def code_card(function, highlight, *, rows=16, title=None, first_line=None):
        panel = Image.new("RGB", (WIDTH, HEIGHT-SCENE_HEIGHT), (9, 15, 20))
        draw = ImageDraw.Draw(panel)
        draw.line((0, 0, WIDTH, 0), fill=(41, 58, 67), width=2)
        code = mono_font(20)
        name = Path(function.__code__.co_filename).name
        if title:
            heading = mono_font(28, bold=True)
            draw.text((89, 34), title, font=heading, fill=(181, 209, 204))
            x = 89 + draw.textlength(title, font=heading) + 22
            draw.text((x, 42), name, font=code, fill=(130, 165, 174))
        else:
            draw.text((89, 42), name, font=code, fill=(130, 165, 174))
        lines, start = getsourcelines(function)
        if first_line:
            offset = next(i for i, line in enumerate(lines) if line.lstrip().startswith(first_line))
            lines, start = lines[offset:], start+offset
        for offset, raw in enumerate(lines[:rows]):
            y = 84 + offset*29
            line = raw.rstrip()
            if len(line) > 69:
                line = line[:68] + "…"
            color = (174, 211, 216) if highlight in raw else (118, 144, 156)
            draw.text((89, y), str(start+offset), font=code, fill=(66, 89, 104))
            draw.text((149, y), line, font=code, fill=color)
        return panel
