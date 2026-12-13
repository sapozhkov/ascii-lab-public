"""Play Heart Matrix in a terminal or render a portrait still or silent movie."""

import argparse
from pathlib import Path
import shutil
import subprocess
import time

import cv2
import numpy as np
from PIL import Image

import sparks
import stage
import story

FPS = 30


def terminal_frame(t):
    columns, lines = shutil.get_terminal_size((stage.W, stage.H + 1))
    scale = min(1, columns / stage.W, (lines - 1) / stage.H)
    size = max(1, round(stage.W * scale)), max(1, round(stage.H * scale))
    if t < story.SHOT.packets[0] or t >= sparks.CLOSE_END:
        message = [story.MESSAGE, "", *story.INTRO, "", "> Run"]
        return "\x1b[H\x1b[2J\x1b[38;2;116;255;192m" + "\r\n".join(
            line[:columns] for line in message[:lines]
        )
    rgb, chars, hud = sparks.grid(t)
    if scale < 1:
        rgb = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
        chars = cv2.resize(chars, size, interpolation=cv2.INTER_NEAREST)
    ink = np.clip(rgb, 0, 255).astype(np.uint8).tolist()
    rows = ["\x1b[H\x1b[38;2;171;235;204m" + hud[:columns] + "\x1b[K"]
    for colors, codes in zip(ink, chars.tolist()):
        rows.append(
            "".join(f"\x1b[38;2;{r};{g};{b}m{chr(code)}" for (r, g, b), code in zip(colors, codes))
            + "\x1b[K"
        )
    return "\r\n".join(rows)


def play(start, count):
    print("\x1b[?1049h\x1b[?25l\x1b[48;2;1;4;7m\x1b[2J", end="", flush=True)
    try:
        clock = time.monotonic()
        i = 0
        while i < count:
            print(terminal_frame(start + i / FPS), end="", flush=True)
            i = max(i + 1, int((time.monotonic() - clock) * FPS))
            time.sleep(max(0, clock + i / FPS - time.monotonic()))
    except KeyboardInterrupt:
        pass
    finally:
        print("\x1b[0m\x1b[?25h\x1b[?1049l", end="", flush=True)


def movie(path, start, count):
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1080x1920",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "5",
        "-preset",
        "fast",
        "-crf",
        "16",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(path),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as pipe:
        for i in range(count):
            pipe.stdin.write(sparks.frame(start + i / FPS).tobytes())
    if pipe.returncode:
        raise SystemExit(f"FFmpeg failed with exit code {pipe.returncode}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    output = parser.add_mutually_exclusive_group(required=True)
    output.add_argument("--terminal", action="store_true", help="play the colored character grid")
    output.add_argument("--png", type=Path, help="save one frame")
    output.add_argument("--mp4", type=Path, help="write a silent H.264 movie")
    parser.add_argument("--time", type=float, default=0, help="start time in seconds")
    parser.add_argument("--duration", type=float, help="limit playback or movie length in seconds")
    args = parser.parse_args()
    if not 0 <= args.time < sparks.DURATION:
        parser.error(f"--time must be in [0, {sparks.DURATION})")
    if args.png:
        if args.duration is not None:
            parser.error("--duration requires --terminal or --mp4")
        Image.fromarray(sparks.frame(args.time)).save(args.png, format="PNG")
        return
    length = sparks.DURATION - args.time
    if args.duration is not None:
        if not args.duration > 0:
            parser.error("--duration must be positive")
        length = min(length, args.duration)
    count = max(1, round(length * FPS))
    if args.terminal:
        play(args.time, count)
    else:
        if not shutil.which("ffmpeg"):
            parser.error("install FFmpeg with libx264 and add it to PATH")
        movie(args.mp4, args.time, count)


if __name__ == "__main__":
    main()
