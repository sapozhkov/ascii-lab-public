"""Print Castle Lake from the 135 by 160 cell states of the night pass."""

import argparse
import lzma
from pathlib import Path
import shutil
import subprocess
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from crossing_motion import simulate
from panel import with_panel, visibility, FONT_PATH

HERE = Path(__file__).resolve().parent
COUNT, FPS = 276, 24
WIDTH, HEIGHT = 1080, 1920


def expose(y, ink, halo):
    level = y / .765
    base = 1 - level**2
    fog = base.clip(0)**2 * halo
    k = fog * (1 - .4*ink)
    return np.exp2(-1.8*k)


LUMA = np.float32([0.2126, 0.7152, 0.0722])


def unpack():
    raw = lzma.decompress((HERE / "lake.xz").read_bytes())
    palette = np.frombuffer(raw[:1536], np.uint8).reshape(256, 6)
    glyphs, colors = np.frombuffer(raw[1536:], np.uint8).reshape(2, COUNT, 160, 135)
    return glyphs, colors, np.float32(palette) ** 2 / 19000


def atlas():
    face = ImageFont.truetype(
        FONT_PATH, 13, index=1 if FONT_PATH.endswith(".ttc") else 0
    )
    masks = []
    for i in range(32, 127):
        tile = Image.new("L", (8, 12))
        ImageDraw.Draw(tile).text((4, 10), chr(i), anchor="ms", font=face, fill=255)
        masks.append(np.asarray(tile))
    return np.float32(masks) / 255


def paint(i, data, masks, rolls):
    glyph, color, palette = data
    # Compute the shoulder only once per distinct paint and ink coverage.
    bg, fg = np.split(palette, 2, axis=1)
    levels = np.arange(256, dtype=np.float32) / 255
    table = bg[:, None] + levels[None, :, None] * fg[:, None]
    table = np.minimum(table, 0.73) + 0.27 * (
        1 - np.exp(-np.maximum(table - 0.73, 0) / 0.32)
    )
    tiles = masks[glyph[i] - 32]
    ink = tiles.transpose(0, 2, 1, 3).reshape(HEIGHT, WIDTH)
    paint_ids = color[i].repeat(12, 0).repeat(8, 1)
    rgb = table[paint_ids, np.rint(255 * ink).astype("uint8")]
    hot = np.clip((rgb @ LUMA - 0.50) * 3, 0, 1)
    halo = 1 - 0.94 * np.minimum(1, cv2.GaussianBlur(hot, (0, 0), 13) * 3.2)
    peak = rgb.max(2)
    y = np.maximum(0.77 * (rgb @ LUMA) + 0.23 * peak, 0.635 * peak)
    rgb *= expose(y, ink, halo)[:, :, None]
    image = Image.fromarray((rgb * 255 + 0.5).astype("uint8"))
    t = i / FPS
    if visibility(t):
        small = image.resize((720, 1280), Image.Resampling.LANCZOS)
        pane = with_panel(small, t, rolls[i]).resize(
            image.size, Image.Resampling.LANCZOS
        )
        for box in [(0, 1296, 1080, 1920), (60, 114, 1020, 183)]:
            image.paste(pane.crop(box), box)
    return image


def terminal(data):
    glyph, color, palette = data
    cols, lines = shutil.get_terminal_size((100, 60))
    rows = max(1, min(160, lines - 1, int((cols - 1) * 160 / 135)))
    width = max(1, round(rows * 135 / 160))
    # Pick the brightest actual glyph in each terminal bin.
    bins = (
        (np.arange(160) * rows // 160)[:, None] * width
        + (np.arange(135) * width // 135)
    ).ravel()
    bright = palette[:, 3:].max(1)
    rgb = np.uint8(255 * np.clip(palette[:, :3] + palette[:, 3:], 0, 1) ** 0.65)
    ansi = [f"\033[38;2;{r};{g};{b}m" for r, g, b in rgb]
    start = time.monotonic()
    try:
        print("\033[?25l\033[2J", end="")
        for i in range(COUNT):
            keys = color[i].ravel()
            score = (bright[keys] * 10000).astype(np.int64) * keys.size + np.arange(
                keys.size
            )
            pick = np.zeros(width * rows, np.int64)
            np.maximum.at(pick, bins, score)
            ix = (pick % keys.size).reshape(rows, width)
            letters = glyph[i].ravel()
            lines = [
                "".join(ansi[keys[j]] + chr(letters[j]) for j in row) for row in ix
            ]
            print("\033[H" + "\n".join(lines), end="", flush=True)
            time.sleep(max(0, start + (i + 1) / FPS - time.monotonic()))
    finally:
        print("\033[0m\033[?25h")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_mutually_exclusive_group(required=True)
    modes.add_argument("--terminal", action="store_true")
    modes.add_argument("--png", type=Path)
    modes.add_argument("--mp4", type=Path)
    cli.add_argument("--time", type=float, default=6.25)
    cli.add_argument("--width", type=int, choices=[360, 540, 1080], default=540)
    args = cli.parse_args()
    if not 0 <= args.time < COUNT / FPS:
        cli.error("Choose a time from 0 up to but excluding 11.5 seconds")
    data = unpack()
    if args.terminal:
        return terminal(data)
    cv2.setNumThreads(1)
    masks = atlas()
    fleet = simulate()
    rolls = [fleet.pose(i / FPS)[0, 4] for i in range(COUNT)]
    if args.png:
        paint(int(args.time * FPS), data, masks, rolls).save(args.png)
        return
    command = [
        "ffmpeg",
        "-v",
        "error",
        "-n",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1080x1920",
        "-r",
        "24",
        "-i",
        "pipe:0",
        "-an",
        "-vf",
        f"scale={args.width}:-2",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "17",
        "-movflags",
        "+faststart",
        str(args.mp4),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as ff:
        for i in range(COUNT):
            ff.stdin.write(paint(i, data, masks, rolls).tobytes())
        ff.stdin.close()
        if ff.wait():
            raise SystemExit("FFmpeg export failed")


if __name__ == "__main__":
    main()
