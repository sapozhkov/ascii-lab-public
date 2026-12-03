"""A timeline of numbered excerpts from the running encounter model."""
from functools import lru_cache
import inspect
import keyword
import re
import textwrap

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .departure import continue_departure
from .model import Encounter


# Each excerpt is located within its owning method, so numbers follow edits.
PAGES = {
    "entry": [
        (Encounter.step, "gap = norm(target-tip)", "self.events['lunge']"),
        (Encounter.step, "self.sweep =", "slope ="),
        (Encounter.step, "reaction = tail_reaction", "self.thrust +="),
    ],
    "bill": [
        (Encounter.step, "hit,i = np.unravel_index", "self.free[i] = False"),
        (Encounter.step, "self.events['contact']", "self.events['contact']"),
        (Encounter.step, "self.events['flick']", "self.prey_spin ="),
    ],
    "mouth": [
        (Encounter.step, "if self.slip >", "self.events['release']"),
        (Encounter.update_mouth, "if self.jaw_open >", "self.events['bite']"),
        (Encounter.transport_prey, "if self.remaining ==", "self.events['swallow']"),
    ],
    "retreat": [
        (continue_departure, "course = unit", "pitch ="),
        (continue_departure, "lift = 1.2", "center += substep"),
        (continue_departure, "coast =", "look ="),
    ],
}
STAGES = {
    "approach": ("Closing in on the school", "entry", "gap ="),
    "lunge": ("Lunging at a sardine", "entry", "self.events['lunge']"),
    "contact": ("Bill makes contact", "bill", "self.events['contact']"),
    "flick": ("Head flick", "bill", "self.prey_spin ="),
    "release": ("Sardine slips free", "mouth", "self.events['release']"),
    "bite": ("Jaw closes on the sardine", "mouth", "self.events['bite']"),
    "swallow": ("Sardine swallowed", "mouth", "self.events['swallow']"),
    "retreat": ("Marlin swims into deeper water", "retreat", "course ="),
}
TOKENS = re.compile(r"""'[^']*'|\b(?:\d+(?:\.\d*)?|\.\d+)\b|[\w]+|[^\w'\s]+|\s+""")


def _excerpt(method, start, end):
    lines, origin = inspect.getsourcelines(method)
    first = next(i for i, line in enumerate(lines) if line.lstrip().startswith(start))
    last = next(i for i in range(first, len(lines)) if lines[i].lstrip().startswith(end))
    for number, line in enumerate(textwrap.dedent("".join(lines[first:last+1])).splitlines(), origin+first):
        yield number, line


def panel_font(size):
    for name in ("Menlo.ttc", "DejaVuSansMono.ttf", "LiberationMono-Regular.ttf", "consola.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


@lru_cache(maxsize=len(STAGES))
def _paint(stage):
    title, page, active = STAGES[stage]
    image = Image.new("RGB", (1080, 624), "#080e17")
    draw = ImageDraw.Draw(image)
    font = panel_font(24)
    heading = panel_font(25)
    cell = font.getlength("M")
    if cell != font.getlength(" "):
        cell = 14.5
    left, right, leading = 88, 960, 33
    draw.line((0, 0, 1080, 0), fill="#344351")
    draw.text((left, 15), title, fill="#a6bfbb", font=heading)
    draw.text((right, 18), "departure.py" if page == "retreat" else "model.py",
              fill="#667b88", anchor="ra", font=font)
    y = 62
    for method, start, end in PAGES[page]:
        for number, line in _excerpt(method, start, end):
            pieces = textwrap.wrap(line, int((right-left)/cell), drop_whitespace=False,
                                   break_on_hyphens=False, subsequent_indent="    ")
            draw.text((68, y), str(number), fill="#586b7c", font=font, anchor="ra")
            selected = line.lstrip().startswith(active)
            for piece in pieces:
                if selected:
                    draw.rectangle((left-9, y+5, left-7, y+24), fill="#b3976e")
                x = left
                for token in TOKENS.findall(piece):
                    color = "#b4c6ca" if selected else "#91a2b0"
                    if keyword.iskeyword(token):
                        color = "#a098b4"
                    elif token.startswith("'"):
                        color = "#9bb9a8" if selected else "#80a394"
                    elif token[0].isdigit():
                        color = "#b3a68c"
                    draw.text((x, y), token, fill=color, font=font)
                    x += len(token)*cell
                y += leading
        y += 9
    if y > image.height:
        raise ValueError(f"Excerpt overflows the {page} panel")
    return np.asarray(image)


def panel(pose, events):
    """Return a cached 1080 × 624 RGB panel for this simulation sample."""
    for event in reversed(STAGES):
        if event in events and pose.t + 1e-8 >= events[event]:
            return _paint(event)
    return _paint("approach")
