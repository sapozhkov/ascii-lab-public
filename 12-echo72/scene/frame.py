"""Portrait and corridor share a 1080 by 1920 layout."""
from pathlib import Path
import textwrap
from PIL import Image, ImageDraw, ImageFont
from channel import HANDLE
from codepanel import highlight

FONT_MONO = Path('/System/Library/Fonts/Menlo.ttc')
if not FONT_MONO.exists():
    FONT_MONO = Path('/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf')


class Reel:
    def __init__(self):
        self.width, self.height, self.scene_height = 1080, 1920, 1296
        self.hud_font = ImageFont.truetype(str(FONT_MONO), 25)
        self.code_font = ImageFont.truetype(str(FONT_MONO), 24)

    def decorate(self, scene, status, filename, listing):
        canvas = Image.new("RGB", (self.width, self.height), "#080e0c")
        canvas.paste(scene)
        draw = ImageDraw.Draw(canvas)
        ratio = self.width / 1080
        y = round(145 * ratio)
        draw.text(
            (round(96 * ratio), y),
            f"POV  /  {status}",
            fill="#a4cdba",
            font=self.hud_font,
            stroke_fill="#09130f",
            stroke_width=1,
        )
        draw.text(
            (round(984 * ratio), y),
            HANDLE,
            fill="#c8e6d6",
            font=self.hud_font,
            anchor="rt",
            stroke_fill="#09130f",
            stroke_width=1,
        )
        draw.line((0, self.scene_height, self.width, self.scene_height), fill="#284237")
        start, lines = listing
        draw.text(
            (round(88 * ratio), self.scene_height + round(39 * ratio)),
            filename,
            fill="#77988a",
            font=self.hud_font,
        )
        wrapped = []
        for number, line in enumerate(lines, start + 1):
            segments = textwrap.wrap(
                line,
                width=54,
                subsequent_indent="        ",
                replace_whitespace=False,
                break_long_words=False,
            ) or [""]
            wrapped.append((str(number).rjust(3), segments[0]))
            wrapped.extend(("", segment) for segment in segments[1:])
        for index, (number, line) in enumerate(wrapped[:12]):
            yy = self.scene_height + round((94 + 36 * index) * ratio)
            draw.text(
                (round(88 * ratio), yy), number, fill="#416359", font=self.code_font
            )
            xx = round(158 * ratio)
            for chunk, color in highlight(line):
                tone = tuple(
                    round(((color >> shift) & 255) * 0.70) for shift in (16, 8, 0)
                )
                draw.text((xx, yy), chunk, fill=tone, font=self.code_font)
                xx += self.code_font.getlength(chunk)
        return canvas
