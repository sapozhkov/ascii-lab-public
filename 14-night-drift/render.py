#!/usr/bin/env python3
"""Night Drift · 00:00.000–00:02.700 of the short. All outputs are silent."""

import argparse
import math
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np

from scene import layout, picture
from scene.camera import COUNT, FPS


def time_index(seconds):
    if not 0 <= seconds < COUNT / FPS:
        raise argparse.ArgumentTypeError("choose a time from 0 up to, but excluding, 2.70 s")
    return math.floor(seconds * FPS + 1e-8)


def frame(i):
    return layout.compose(i, picture.draw(i))


def rgb_bytes(i):
    return frame(i).tobytes()


def glyphs(i):
    return picture.draw(i, terminal=True)


def ordered(fn, jobs):
    if jobs == 1:
        yield from map(fn, range(COUNT))
    else:
        with ProcessPoolExecutor(max_workers=jobs) as workers:
            yield from workers.map(fn, range(COUNT))


def terminal_grid(data, width, height):
    """Keep one actual character from each footprint. Prefer the most legible mark."""
    codes, ink, bg = data
    if (width, height) == (72, 54):
        return codes, ink, bg
    y, x = np.indices(codes.shape)
    k = (y * height // 54 * width + x * width // 72).ravel()
    strength = ((codes != 32) * ink.max(axis=2)).ravel()
    best = np.full(width * height, -1.0)
    np.maximum.at(best, k, strength)
    idx = np.zeros(width * height, "i")
    np.maximum.at(idx, k, np.where(strength == best[k], np.arange(k.size), -1))
    selected = np.unravel_index(idx.reshape(height, width), codes.shape)
    return codes[selected], ink[selected], bg[selected]


def terminal_text(data, width, height, color):
    codes, ink, bg = terminal_grid(data, width, height)
    if not color:
        return "\r\n".join(bytes(row).decode("ascii") for row in codes.astype("u1"))
    # Quantize ANSI colours to avoid excessive control sequences at night.
    palette = np.clip(np.concatenate([ink, bg], axis=2) * 15.0, 0, 15).round().astype("i") * 17
    rows = []
    for marks, colors in zip(codes.tolist(), palette.tolist()):
        line = []
        prev = None
        for code, rgb in zip(marks, colors):
            if prev != rgb:
                line.append("\033[38;2;%d;%d;%d;48;2;%d;%d;%dm" % tuple(rgb))
                prev = rgb
            line.append(chr(code))
        rows.append("".join(line) + "\033[0m")
    return "\r\n".join(rows)


def terminal(jobs, loop, color):
    interactive = sys.stdout.isatty()
    if loop and not interactive:
        raise SystemExit("--loop requires an interactive terminal")
    size = shutil.get_terminal_size(fallback=(73, 55))
    scale = min(1, (size.columns - 1) / 72, (size.lines - 1) / 54) if interactive else 1
    w, h = int(72 * scale), int(54 * scale)
    if w < 20 or h < 12:
        raise SystemExit("Enlarge the terminal to at least 24 columns and 18 lines.")
    # Load once so playback keeps its 30 Hz clock even on a slower renderer.
    pages = []
    for i, data in enumerate(ordered(glyphs, jobs)):
        pages.append(terminal_text(data, w, h, color and interactive))
        if sys.stderr.isatty():
            print(
                f"\rDrawing the chase {i + 1:02d}/{COUNT}", end="", file=sys.stderr, flush=True
            )
    if sys.stderr.isatty():
        print(file=sys.stderr)
    if not interactive:
        # One form-feed between frames. No terminal escape codes in redirected files.
        sys.stdout.write("\f".join(pages) + "\n")
        return
    try:
        sys.stdout.write("\033[?1049h\033[?25l\033[2J")
        while True:
            start = time.perf_counter()
            for i, page in enumerate(pages, 1):
                sys.stdout.write("\033[H" + page)
                sys.stdout.flush()
                time.sleep(max(0.0, start + i / FPS - time.perf_counter()))
            if not loop:
                break
    finally:
        sys.stdout.write("\033[0m\033[?25h\033[?1049l")
        sys.stdout.flush()


def movie(path, jobs):
    if not shutil.which("ffmpeg"):
        raise SystemExit("MP4 export needs ffmpeg with libx264 on PATH.")
    args = [
        "ffmpeg",
        "-v",
        "error",
        "-nostdin",
        "-n",
        "-f",
        "rawvideo",
        "-s",
        "720x1280",
        "-pix_fmt",
        "rgb24",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-an",
        "-vf",
        "scale=out_color_matrix=bt709:in_range=pc:out_range=tv,format=yuv420p",
        "-c:v",
        "libx264",
        "-crf",
        "13",
        "-preset",
        "medium",
        "-threads",
        "2",
        "-colorspace",
        "bt709",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-movflags",
        "+faststart",
        str(path.resolve()),
    ]
    with subprocess.Popen(args, stdin=subprocess.PIPE) as writer:
        for i, pixels in enumerate(ordered(rgb_bytes, jobs), 1):
            writer.stdin.write(pixels)
            if sys.stderr.isatty():
                print(f"\rRendering {i:02d}/{COUNT}", end="", file=sys.stderr, flush=True)
    if writer.returncode:
        raise subprocess.CalledProcessError(writer.returncode, args)
    if sys.stderr.isatty():
        print(file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--terminal", action="store_true", help="play the character grid")
    modes.add_argument("--png", type=Path, metavar="FILE", help="save a vertical still")
    modes.add_argument("--mp4", type=Path, metavar="FILE", help="render all 81 frames")
    parser.add_argument(
        "--time", type=float, help="Reel time in seconds for --png (default 1.27)"
    )
    parser.add_argument(
        "--jobs", type=int, default=min(3, os.cpu_count() or 1), help="render workers"
    )
    parser.add_argument(
        "--loop", action="store_true", help="repeat in the terminal until Ctrl+C"
    )
    parser.add_argument(
        "--no-color", action="store_true", help="print plain text in the terminal"
    )
    args = parser.parse_args()
    if not 1 <= args.jobs <= 16:
        parser.error("use 1 to 16 workers")
    if args.time is not None and not args.png:
        parser.error("--time is for --png")
    if (args.loop or args.no_color) and not args.terminal:
        parser.error("use --loop and --no-color with --terminal")
    path = args.mp4 or args.png
    if path:
        if path.exists():
            parser.error(f"{path} already exists. Choose a new output path.")
        if path.suffix.lower() != (".png" if args.png else ".mp4"):
            parser.error("choose a filename matching the output format")
    if args.png:
        try:
            index = time_index(1.27 if args.time is None else args.time)
        except argparse.ArgumentTypeError as exc:
            parser.error(str(exc))
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as out:
            frame(index).save(out, format="PNG")
    elif args.mp4:
        path.parent.mkdir(parents=True, exist_ok=True)
        movie(path, args.jobs)
    else:
        terminal(args.jobs, args.loop, not args.no_color and "NO_COLOR" not in os.environ)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
