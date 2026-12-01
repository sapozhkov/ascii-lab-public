#!/usr/bin/env python3
"""Play Four Seasons in the terminal or render a PNG or MP4 from its model."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from math import isfinite
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().with_name("runtime")))

from scenes._shared.terminal_player import play_terminal
from scenes.seasons.camera_study import make_view
from scenes.seasons.render_sunny import seasonal_panels
from scenes.seasons.render_winter import master
from scenes.seasons.render_world import FPS
from scenes.seasons.render_year import render_chunk
from scenes.seasons.year_model import DURATION


def create_view():
    return make_view(clean_ridge=True)


def render_frame(view, panel, seconds):
    return master(view, view.frame(seconds), seconds, panel)


def save_png(output, seconds):
    output.parent.mkdir(parents=True, exist_ok=True)
    render_frame(create_view(), seasonal_panels(), seconds).save(output, format="PNG")


def play(duration):
    if not sys.stdout.isatty():
        raise SystemExit("Run terminal playback directly in a terminal.")
    view = create_view()
    view.camera.terminal_cells = True

    def frame_at(seconds):
        glyphs, ink, paper = view.frame(seconds)
        return glyphs - 32, ink / 255, np.broadcast_to(paper / 255, ink.shape)

    play_terminal(frame_at, fps=FPS, duration=duration)


def save_mp4(output, duration, jobs):
    if shutil.which("ffmpeg") is None:
        raise SystemExit("Install FFmpeg with libx264 to export MP4.")
    output.parent.mkdir(parents=True, exist_ok=True)
    total_frames = round(duration * FPS)
    jobs = min(jobs, total_frames)
    with TemporaryDirectory(dir=output.parent) as folder:
        work = Path(folder)
        parts = [
            (work / f"part-{i}.mp4", i * total_frames // jobs, (i + 1) * total_frames // jobs)
            for i in range(jobs)
        ]
        if jobs == 1:
            render_chunk(*parts[0], create_view, seasonal_panels)
        else:
            with ProcessPoolExecutor(max_workers=jobs) as pool:
                renders = [pool.submit(render_chunk, *part, create_view, seasonal_panels) for part in parts]
                for render in renders:
                    render.result()
        listing = work / "parts.txt"
        listing.write_text("".join(f"file '{part.name}'\n" for part, _, _ in parts), encoding="ascii")
        movie = work / "complete.mp4"
        subprocess.run(
            ["ffmpeg", "-loglevel", "error", "-nostdin", "-f", "concat", "-safe", "0",
             "-i", str(listing), "-c", "copy", "-movflags", "+faststart", str(movie)],
            check=True,
        )
        movie.replace(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    terminal = modes.add_parser("terminal", help="Play the color ASCII scene in an ANSI terminal")
    terminal.add_argument("--duration", type=float, default=DURATION, help="Playback seconds (default: 42)")
    png = modes.add_parser("png", help="Export a vertical 1080 × 1920 frame")
    png.add_argument("output", type=Path)
    png.add_argument("--time", type=float, default=0, help="Frame time in seconds (0–42)")
    mp4 = modes.add_parser("mp4", help="Render the vertical 24 fps silent master")
    mp4.add_argument("output", type=Path)
    mp4.add_argument("--duration", type=float, default=DURATION, help="Render seconds (default: 42)")
    mp4.add_argument("--jobs", type=int, choices=range(1, 9), default=1, help="Parallel render workers")
    args = parser.parse_args()

    if args.mode == "png":
        if not isfinite(args.time) or not 0 <= args.time <= DURATION:
            png.error(f"--time must be between 0 and {DURATION:g} seconds.")
        save_png(args.output, args.time)
    elif args.mode == "terminal":
        if not isfinite(args.duration) or not 0 < args.duration <= DURATION:
            terminal.error(f"--duration must be positive and at most {DURATION:g} seconds.")
        play(args.duration)
    else:
        if not isfinite(args.duration) or not 1 / FPS <= args.duration <= DURATION:
            mp4.error(f"--duration must cover at least one frame and at most {DURATION:g} seconds.")
        save_mp4(args.output, args.duration, args.jobs)


if __name__ == "__main__":
    main()
