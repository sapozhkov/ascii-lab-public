"""One cell, one character. Light is scattered after combining all emitters."""

from functools import lru_cache
from pathlib import Path
import re
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HANDLE = "@ascii.lab"

cv2.setNumThreads(1)
H, W = 66, 90
Y, X = np.mgrid[:H, :W].astype("f")
rng = np.random.default_rng(70)
noise = rng.random(X.shape).astype("f")
phase = rng.uniform(0, 76, (3, 1, W)).astype("f")
speed = rng.uniform(9, 26, phase.shape).astype("f")
bank = np.frombuffer(b"aeiouyZTXRVKQHNY0317589|!:vxfw", np.uint8)
seed = rng.integers(0, len(bank), X.shape)
bold = np.frombuffer(b"W0M8@#B%QR", np.uint8)


def rain(t):
    # Gravity balanced by drag. Different columns have different terminal speeds.
    trail = (phase + speed * t - Y) % 76
    head = trail.min(0)
    energy = np.exp(-head / 7.1) * (0.36 + 0.64 * noise)
    hit = np.exp(-head * 2.2)
    rgb = energy[..., None] * [11, 172, 97] + hit[..., None] * [128, 136, 144]
    glyph = bank[(seed + (t * (1 + noise * 3)).astype(int)) % len(bank)]
    return rgb.astype("f"), glyph


@lru_cache(None)
def font(size, heavy=False):
    return ImageFont.truetype("/System/Library/Fonts/Menlo.ttc", size, index=int(heavy))


@lru_cache(None)
def atlas():
    tiles = []
    for i in range(128):
        im = Image.new("L", (12, 19))
        ImageDraw.Draw(im).text(
            (6, 9), chr(max(i, 32)), font=font(19, True), anchor="mm", fill=255
        )
        tiles.append(np.asarray(im))
    return np.array(tiles)


def raster(rgb, glyph):
    a = atlas()[glyph].transpose(0, 2, 1, 3).reshape(1254, 1080)
    c = np.clip(rgb, 0, 255).astype("uint8")
    ink = cv2.resize(c, (1080, 1254), interpolation=cv2.INTER_NEAREST)
    ink = cv2.multiply(ink, cv2.cvtColor(a, cv2.COLOR_GRAY2RGB), scale=1 / 255)
    halo = 0.29 * cv2.GaussianBlur(rgb, (5, 5), 0.72) + 0.15 * cv2.GaussianBlur(
        rgb, (15, 15), 3.0
    )
    glow = cv2.resize(np.clip(halo + [1, 4, 7], 0, 255).astype("uint8"), (1080, 1254))
    return cv2.add(ink, glow)


def syntax(d, xy, line, size, gain=1):
    x, y = xy
    for token in re.findall(r"""#.*|"[^"]*"|'[^']*'|\w+|\s+|.""", line):
        color = (195, 215, 230)
        if token.startswith("#"):
            color = (101, 156, 136)
        elif token[0] in "'\"":
            color = (255, 166, 141)
        elif (
            token in "def if for return in from import else class and or while".split()
        ):
            color = (211, 139, 251)
        elif token.isnumeric():
            color = (255, 209, 123)
        elif token.isidentifier():
            color = (108, 208, 239)
        d.text((x, y), token, fill=tuple(int(i * gain) for i in color), font=font(size))
        x += font(size).getlength(token)


@lru_cache(None)
def editor(m, block):
    name = m.__name__
    src = Path(m.__file__).read_text(encoding="utf-8").splitlines()
    first = next(i for i, x in enumerate(src) if x.strip().startswith(m.CUES[block]))
    im = Image.new("RGB", (1080, 624), (10, 15, 22))
    d = ImageDraw.Draw(im)
    d.rectangle((0, 0, 1080, 64), fill=(17, 26, 34))
    d.rectangle((0, 0, 310, 3), fill=(44, 209, 144))
    d.text((46, 15), name + ".py", font=font(28), fill=(166, 199, 201))
    d.text((958, 15), "RUN", font=font(26, True), fill=(89, 224, 165), anchor="ra")
    d.polygon([(980, 19), (980, 41), (998, 30)], fill=(89, 224, 165))
    for k, line in enumerate(src[first : first + 12]):
        y = 81 + k * 44
        if k == 0:
            d.rectangle((0, y - 4, 1080, y + 36), fill=(20, 39, 45))
        d.text(
            (87, y), str(first + k + 1), anchor="ra", font=font(28), fill=(66, 91, 114)
        )
        syntax(
            d,
            (130, y),
            line.rstrip(),
            min(27, int(1490 / max(1, len(line)))),
            0.86 if k == 0 else 0.69,
        )
    return np.asarray(im)


@lru_cache(None)
def opening(m, message):
    name = m.__name__
    im = Image.new("RGB", (1080, 1920), (10, 15, 22))
    d = ImageDraw.Draw(im)
    for i in range(3):
        im.paste(Image.fromarray(editor(m, i)[65:]), (0, 154 + i * 554))
    im = Image.fromarray((np.asarray(im) * 0.59).astype("uint8"))
    d = ImageDraw.Draw(im)
    left, right, header_y = (102, 926, 132)
    d.text(
        (max(90, left), header_y),
        "PYTHON   /   " + name + ".py",
        font=font(30, True),
        fill="#92adc1",
    )
    d.text((right, header_y), HANDLE, font=font(30), fill="#8fa3b4", anchor="ra")
    d.rectangle((0, 582, 1080, 1150), fill=(12, 22, 30))
    d.rectangle((0, 582, 8, 1150), fill=(61, 240, 160))
    d.text(
        (left, 634),
        "# " + message,
        font=font(53, True),
        fill="#74ffc0",
    )
    for j, line in enumerate(m.INTRO):
        syntax(d, (left, 755 + 78 * j), line, 45)
    d.text((max(86, left), 1048), "▶  Run", font=font(44, True), fill="#8affb2")
    return np.asarray(im)


def frame(m, t, intro, message, blocks):
    if t < intro:
        im = opening(m, message).copy()
        p = t
        x = int(280 + 560 * max(0, p / intro))
        cv2.rectangle(im, (280, 1076), (840, 1082), (37, 65, 65), -1)
        cv2.rectangle(im, (280, 1076), (x, 1082), (91, 239, 164), -1)
        if p > 0:
            cv2.circle(im, (x, 1079), 9, (228, 255, 243), -1)
            j = min(2, int(p * 3 / intro))
            cv2.rectangle(
                im, (38, 760 + j * 78), (50, 805 + j * 78), (120, 255, 191), -1
            )
            # Each executed line follows the moving head of the run bar.
            y = 746 + j * 78
            left = 102
            width = 824
            right = left + int(width * ((3 * p / intro) % 1))
            row = im[y : y + 69, left:right]
            if row.size:
                cv2.add(row, (6, 34, 26, 0), dst=row)
            top = 199
            im[top:581] = np.roll(im[top:581], -int(105 * p), axis=0)
            im[1152:] = np.roll(im[1152:], -int(60 * p), axis=0)
        return im
    rgb, chars, hud = m.grid(t)
    im = np.zeros((1920, 1080, 3), np.uint8)
    im[:42] = (1, 4, 7)
    im[42:1296] = raster(rgb, chars)
    im[1296:] = editor(m, sum(t >= step for step in blocks))
    band_top = 138
    band_rows = slice(band_top, band_top + 69)
    band = Image.fromarray((im[band_rows] * 0.23).astype("uint8"))
    d = ImageDraw.Draw(band)
    d.text((96, 14), hud, font=font(32, True), fill="#abebcc")
    d.text((926, 14), HANDLE, font=font(32, True), fill="#b2c9cd", anchor="ra")
    im[band_rows] = np.asarray(band)
    if t < intro + 0.36:
        # The output window opens over the same editor.
        scale = 0.66 + 0.34 * min(1, (t - intro) / 0.36)
        w, h = round(1080 * scale), round(1296 * scale)
        x, y = (1080 - w) // 2, (1296 - h) // 2
        paper = opening(m, message).copy()
        paper[1296:] = im[1296:]
        paper[y : y + h, x : x + w] = cv2.resize(
            im[:1296], (w, h), interpolation=cv2.INTER_AREA
        )
        return paper
    return im
