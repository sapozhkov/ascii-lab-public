"""Play or render the 13-second ASCII whale breach."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic, sleep

import cv2
import numpy as np
from PIL import Image

from whale_scene.render import COLS, CW, FRAME_H, ROWS
from whale_scene.sequence import DURATION, FRAME_COUNT, frames
from whale_scene.timing import FPS


def terminal_frame(cells, keep):
    codes, ink, paper = cells
    colors = np.clip(np.concatenate((ink[keep], paper[keep]), axis=-1), 0, 255)
    lines = []
    for row, glyphs in zip(colors.astype(np.uint8).tolist(), codes[keep]):
        line = [
            f"\x1b[38;2;{r};{g};{b};48;2;{pr};{pg};{pb}m{chr(code)}"
            for (r, g, b, pr, pg, pb), code in zip(row, glyphs)
        ]
        lines.append("".join(line) + "\x1b[0m")
    return "\x1b[H" + "\n".join(lines)


def play():
    size = shutil.get_terminal_size((COLS + 1, ROWS + 1))
    y = np.linspace(0, ROWS - 1, max(1, min(ROWS, size.lines - 1))).round().astype(int)
    x = np.linspace(0, COLS - 1, max(1, min(COLS, size.columns - 1))).round().astype(int)
    keep = np.ix_(y, x)
    step = 2
    print("Preparing terminal playback…", file=sys.stderr, flush=True)
    playback = [terminal_frame(cells, keep)
                for cells in frames(range(0, FRAME_COUNT, step), terminal=True)]

    output = sys.stdout
    output.write("\x1b[2J\x1b[?25l")
    start = monotonic()
    try:
        for index, frame in enumerate(playback, start=1):
            output.write(frame)
            output.flush()
            sleep(max(0, start + index * step / FPS - monotonic()))
    finally:
        output.write("\x1b[0m\x1b[?25h\n")
        output.flush()


def render(output):
    audio = Path(__file__).resolve().parent / "whale_scene" / "impact.wav"
    with TemporaryDirectory(prefix=".whale-", dir=output.parent) as folder:
        scratch = Path(folder)
        silent = scratch / "silent.mp4"
        mixed = scratch / "mixed.mp4"
        finished = scratch / "whale.mp4"
        encode = [
            "ffmpeg", "-v", "error", "-n", "-f", "rawvideo", "-pixel_format", "bgr24",
            "-video_size", f"{COLS * CW}x{FRAME_H}", "-framerate", str(FPS), "-i", "-",
            "-an", "-c:v", "libx264", "-threads", "3", "-preset", "veryfast", "-crf", "18",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(silent),
        ]
        with subprocess.Popen(encode, stdin=subprocess.PIPE) as process:
            try:
                with process.stdin as pipe:
                    for frame in frames(range(FRAME_COUNT)):
                        pipe.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR).tobytes())
            except BrokenPipeError:
                raise RuntimeError("FFmpeg stopped accepting frames") from None
            except BaseException:
                process.terminate()
                raise
            if process.wait():
                raise RuntimeError("FFmpeg could not encode the video")
        sound = (
            f"[1:a]adelay=6650,apad=whole_dur={DURATION},atrim=duration={DURATION},"
            "pan=stereo|c0=c0|c1=c0[sound]"
        )
        subprocess.run([
            "ffmpeg", "-v", "error", "-n", "-i", str(silent), "-i", str(audio),
            "-filter_complex", sound, "-map", "0:v:0", "-map", "[sound]", "-c:v", "copy",
            "-c:a", "aac", "-b:a", "256k", "-movflags", "+faststart", str(mixed),
        ], check=True)
        subprocess.run([
            "ffmpeg", "-v", "error", "-n", "-i", str(mixed), "-map", "0:v:0", "-map", "0:a:0",
            "-c", "copy", "-movflags", "+faststart", str(finished),
        ], check=True)
        finished.replace(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    modes.add_parser("terminal", aliases=["play"], help="play in an ANSI true-color terminal")
    frame = modes.add_parser("frame", help="export a PNG at the given time")
    frame.add_argument("--at", type=float, required=True, metavar="SECONDS")
    frame.add_argument("--output", type=Path, default=Path("whale-frame.png"))
    video = modes.add_parser("render", help="render the full scene to MP4")
    video.add_argument("--output", type=Path, default=Path("whale.mp4"))
    args = parser.parse_args()
    if args.mode == "frame" and not 0 <= args.at < DURATION:
        frame.error(f"--at must be in [0, {DURATION}) seconds")
    if args.mode == "render" and shutil.which("ffmpeg") is None:
        video.error("install FFmpeg with libx264 and add it to PATH")
    if shutil.which("cc") is None:
        parser.error("install a C compiler available as cc")

    if args.mode in ("terminal", "play"):
        play()
        return

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.mode == "frame":
        index = min(round(args.at * FPS), FRAME_COUNT - 1)
        image = next(frames((index,)))
        Image.fromarray(image).save(args.output, format="PNG")
    else:
        print("Rendering the breach…", file=sys.stderr, flush=True)
        render(args.output)
    print(args.output)


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError) as error:
        raise SystemExit(str(error)) from None
    except KeyboardInterrupt:
        raise SystemExit(130) from None
