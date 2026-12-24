"""Two shots from Motorcycle Ride. Times are local to the 4.8 second extract."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

import numpy as np
from PIL import Image, ImageDraw

import front
import rear
from printout import typography, g

ROOT = Path(__file__).resolve().parent
HANDLE = "@ascii.lab"
FPS, COUNT = 60, 288


def prepare(folder):
    lib = folder / "wheel.so"
    compiler = os.getenv("CXX", "c++")
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-shared",
            "-fPIC",
            "-O3",
            "-ffast-math",
            str(ROOT / "wheel.cpp"),
            "-o",
            str(lib),
        ],
        check=True,
    )
    front.load(lib)


def render(frame):
    i = 438 + frame
    if frame < 144:
        rgb, marks, _ = typography(*front.draw(i))
    else:
        rgb, marks = rear.spray(i)
        for k, ch in enumerate("TORQUE"):
            x, y = (15 + k) * 15, 71 * 24
            marks[71, 15 + k] = ord(ch)
            cell = rgb[y : y + 24, x : x + 15]
            glyph = g.atlas[ord(ch) - 32].astype("f")[:, :, None] / 255
            mean = cell.mean((0, 1))
            contrast = np.clip(4.3 * cell.std((0, 1)), 78, 177)
            if mean.mean() > 149:
                contrast = -contrast
            cell[:] = np.clip(mean + (glyph - glyph.mean()) * contrast, 0, 255).round()
    return rgb, marks


def picture(frame):
    image = Image.fromarray(render(frame)[0])
    tag = Image.new("RGBA", (1080, 60))
    ImageDraw.Draw(tag).text(
        (988, 30),
        HANDLE,
        fill=(243, 235, 218, 217),
        font=g.font(25, False),
        anchor="rm",
        stroke_width=4,
        stroke_fill=(15, 10, 8, 217),
    )
    image.paste(tag, (0, 121), tag)
    return image


def terminal():
    # Prepare a subset before playback so render cost cannot change the tempo.
    cols, rows = shutil.get_terminal_size((73, 41))
    width, height = min(72, max(1, cols - 1)), min(80, max(1, rows - 1))
    xs = np.linspace(0, 71, width).round().astype(int)
    ys = np.linspace(0, 79, height).round().astype(int)
    frames = []
    for frame in range(0, COUNT, 4):
        marks = render(frame)[1][np.ix_(ys, xs)]
        frames.append(
            "\n".join(bytes(row.astype("B")).decode("ascii") for row in marks)
        )
    try:
        print("\033[2J\033[?25l", end="")
        start = time.monotonic()
        for i, grid in enumerate(frames):
            print("\033[H" + grid, end="", flush=True)
            time.sleep(max(0, start + (i + 1) * 4 / FPS - time.monotonic()))
    finally:
        print("\033[?25h")


def movie(path):
    args = [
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
        "60",
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "15",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        path,
    ]
    with subprocess.Popen(args, stdin=subprocess.PIPE) as enc:
        for frame in range(COUNT):
            enc.stdin.write(picture(frame).tobytes())
    if enc.returncode:
        raise SystemExit(enc.returncode)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--terminal", action="store_true")
    mode.add_argument("--png", type=Path)
    mode.add_argument("--mp4", type=Path)
    parser.add_argument("--time", type=float, default=1.1, help="PNG time in seconds")
    args = parser.parse_args()
    if not 0 <= args.time < COUNT / FPS:
        parser.error("Time must be in [0, 4.8)")
    if (args.mp4 or args.png) and (args.mp4 or args.png).exists():
        parser.error("Choose a new output path")
    with tempfile.TemporaryDirectory() as folder:
        prepare(Path(folder))
        if args.png:
            picture(int(args.time * FPS + 1e-9)).save(args.png)
        elif args.mp4:
            movie(args.mp4)
        else:
            terminal()


if __name__ == "__main__":
    main()
