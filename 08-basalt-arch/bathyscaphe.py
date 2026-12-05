"""Play or render Basalt Arch, a procedural underwater ASCII scene."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory


def frame_bytes(index):
    from basalt_scene.composition import image_at

    return image_at(index).tobytes()


def encode(output, workers):
    from basalt_scene.render import DURATION, FPS, HEIGHT, WIDTH

    count = DURATION * FPS
    with TemporaryDirectory(prefix=".basalt-", dir=output.parent) as directory:
        staged = Path(directory) / "video.mp4"
        command = [
            "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{WIDTH}x{HEIGHT}",
            "-framerate", str(FPS), "-i", "pipe:0", "-an", "-c:v", "libx264",
            "-threads", "4", "-preset", "fast", "-crf", "16",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(staged),
        ]
        with ProcessPoolExecutor(max_workers=workers) as pool, subprocess.Popen(
            command, stdin=subprocess.PIPE
        ) as encoder:
            try:
                with encoder.stdin as stream:
                    batch_size = workers * 3
                    for start in range(0, count, batch_size):
                        batch = range(start, min(start + batch_size, count))
                        for index, pixels in zip(batch, pool.map(frame_bytes, batch)):
                            stream.write(pixels)
                            if index % (FPS * 4) == 0:
                                print(f"{index // FPS} / {DURATION} s", file=sys.stderr, flush=True)
            except BrokenPipeError:
                encoder.wait()
                raise RuntimeError("FFmpeg stopped accepting frames.") from None
            except BaseException:
                encoder.kill()
                encoder.wait()
                raise
            if encoder.wait():
                raise RuntimeError("FFmpeg could not encode the video.")
        staged.replace(output)


def terminal_cells(index):
    import numpy as np

    from basalt_scene.composition import SCENE_HEIGHT, SCENE_TOP, exposure
    from basalt_scene.render import CHARS, HEIGHT, ROWS, glyph_cells

    glyphs, ink, paper, vignette = glyph_cells(index)
    codes = np.fromiter((ord(char) - 32 for char in CHARS), dtype=np.uint8)
    expected_rows = slice(
        round(SCENE_TOP * ROWS / HEIGHT),
        round((SCENE_TOP + SCENE_HEIGHT) * ROWS / HEIGHT),
    )
    fade = vignette[expected_rows, :, None] * exposure(index) / 255
    return codes[glyphs[expected_rows]], ink[expected_rows] * fade, paper[expected_rows] * fade


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    modes.add_parser("play", help="play once in an ANSI true-color terminal")
    frame = modes.add_parser("frame", help="export a PNG at the given time")
    frame.add_argument("--at", type=float, required=True, metavar="SECONDS")
    frame.add_argument("--output", type=Path, default=Path("frame.png"))
    video = modes.add_parser("render", help="encode the full scene to MP4")
    video.add_argument("--output", type=Path, default=Path("reel.mp4"))
    video.add_argument("--workers", type=int, default=min(6, os.cpu_count() or 1),
                       help="parallel rendering processes (default: up to six)")
    args = parser.parse_args()
    if args.mode == "render":
        if args.workers < 1:
            video.error("--workers must be positive")
        if shutil.which("ffmpeg") is None:
            video.error("install FFmpeg with libx264 and add it to PATH")

    from basalt_scene.render import DURATION, FPS

    if args.mode == "play":
        from basalt_scene.terminal import play_terminal

        play_terminal(terminal_cells, fps=FPS, duration=DURATION)
        return
    if args.mode == "frame":
        if not 0 <= args.at < DURATION:
            frame.error(f"--at must be in [0, {DURATION}) seconds")
        from basalt_scene.composition import image_at

        index = min(round(args.at * FPS), DURATION * FPS - 1)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        image_at(index).save(args.output, format="PNG")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        encode(args.output, args.workers)
    print(args.output)


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError) as error:
        raise SystemExit(str(error)) from None
    except KeyboardInterrupt:
        raise SystemExit(130) from None
