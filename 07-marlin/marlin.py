"""Play or render the Marlin encounter."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic, sleep

# The camera fit solves many small linear systems.
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import cv2
import numpy as np
from PIL import Image

from marlin_scene.departure import continue_departure
from marlin_scene.model import swim_past
from marlin_scene.print_view import COLS, OUTPUT_SIZE, ROWS, Printer, render_frame, scene_cells
from marlin_scene.reconstruct import FPS, reconstruct


def encounter():
    poses, events, cameras = reconstruct()
    poses, events, cameras = continue_departure(poses, cameras, events, FPS)
    passers = swim_past(pose.t for pose in poses)
    return list(zip(poses, cameras, passers)), events


def terminal_frame(cells, keep):
    codes, ink, paper, _ = cells
    colors = np.clip(np.concatenate((ink[keep], paper[keep]), axis=-1), 0, 255)
    colors = colors.astype(np.uint8).tolist()
    lines = []
    for row, glyphs in zip(colors, codes[keep]):
        line = [
            f"\x1b[38;2;{r};{g};{b};48;2;{pr};{pg};{pb}m{chr(code + 32)}"
            for (r, g, b, pr, pg, pb), code in zip(row, glyphs)
        ]
        lines.append("".join(line) + "\x1b[0m")
    return "\x1b[H" + "\n".join(lines)


def play(exposures, events, printer):
    size = shutil.get_terminal_size((COLS + 1, ROWS + 1))
    y = np.linspace(0, ROWS - 1, max(1, min(ROWS, size.lines - 1))).round().astype(int)
    x = np.linspace(0, COLS - 1, max(1, min(COLS, size.columns - 1))).round().astype(int)
    keep = np.ix_(y, x)
    step = 2
    print("Preparing terminal playback…", file=sys.stderr, flush=True)
    frames = [
        terminal_frame(scene_cells(*exposure, events, printer), keep)
        for exposure in exposures[::step]
    ]

    output = sys.stdout
    output.write("\x1b[2J\x1b[?25l")
    start = monotonic()
    try:
        for index, frame in enumerate(frames, start=1):
            output.write(frame)
            output.flush()
            sleep(max(0, start + index * step / FPS - monotonic()))
    finally:
        output.write("\x1b[0m\x1b[?25h\n")
        output.flush()


def export_video(exposures, events, printer, output):
    with TemporaryDirectory(prefix=".marlin-", dir=output.parent) as work:
        movie = Path(work) / "marlin.mp4"
        width, height = OUTPUT_SIZE
        command = [
            "ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{width}x{height}", "-r", str(FPS), "-i", "-", "-an", "-c:v",
            "libx264", "-preset", "fast", "-crf", "16", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", str(movie),
        ]
        process = subprocess.Popen(command, stdin=subprocess.PIPE)
        try:
            with process.stdin as pipe:
                for exposure in exposures:
                    pipe.write(render_frame(*exposure, events, printer).tobytes())
        except BrokenPipeError:
            process.wait()
            raise RuntimeError("FFmpeg stopped accepting frames") from None
        except BaseException:
            process.terminate()
            process.wait()
            raise
        if process.wait():
            raise RuntimeError("FFmpeg could not encode the video")
        movie.replace(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    modes.add_parser("play", help="play the scene in an ANSI true-color terminal")
    frame = modes.add_parser("frame", help="export a PNG at the given time")
    frame.add_argument("--at", type=float, required=True, metavar="SECONDS")
    frame.add_argument("--output", type=Path, default=Path("marlin-frame.png"))
    video = modes.add_parser("render", help="render the full scene to MP4")
    video.add_argument("--output", type=Path, default=Path("marlin.mp4"))
    args = parser.parse_args()
    if args.mode == "frame" and not 0 <= args.at < 9.75:
        frame.error("--at must be in [0, 9.75) seconds")
    if args.mode == "render" and shutil.which("ffmpeg") is None:
        video.error("install FFmpeg with libx264 and add it to PATH")

    cv2.setNumThreads(1)
    print("Reconstructing the encounter…", file=sys.stderr, flush=True)
    exposures, events = encounter()
    printer = Printer()
    if args.mode == "play":
        play(exposures, events, printer)
        return

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.mode == "frame":
        index = min(round(args.at * FPS), len(exposures) - 1)
        image = render_frame(*exposures[index], events, printer)
        Image.fromarray(image).save(args.output, format="PNG")
    else:
        print("Encoding the full scene…", file=sys.stderr, flush=True)
        export_video(exposures, events, printer, args.output)
    print(args.output)


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as error:
        raise SystemExit(str(error)) from None
    except KeyboardInterrupt:
        raise SystemExit(130) from None
