"""Play the released scene in a terminal or export an image or silent MP4."""
import argparse
import math
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from launch import Scene
from scenes._shared.terminal_player import play_terminal


def encode(scene, path, frames):
    command = [
        "ffmpeg", "-v", "error", "-n", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-video_size", "1080x1920", "-framerate", str(scene.fps), "-i", "-",
        "-vf", "scale=out_color_matrix=bt709", "-an", "-c:v", "libx264",
        "-preset", "fast", "-crf", "16", "-pix_fmt", "yuv420p",
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
        "-movflags", "+faststart", str(path),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as ffmpeg:
        try:
            for index in frames:
                ffmpeg.stdin.write(scene.frame(index).tobytes())
        finally:
            ffmpeg.stdin.close()
        if ffmpeg.wait():
            raise RuntimeError("FFmpeg could not write the video")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--terminal", action="store_true")
    mode.add_argument("--png", type=Path)
    mode.add_argument("--mp4", type=Path)
    parser.add_argument("--time", type=float, default=0, help="Start time in seconds")
    parser.add_argument("--duration", type=float, help="Terminal or MP4 length in seconds")
    args = parser.parse_args()
    length = Scene.frames / Scene.fps
    if not 0 <= args.time < length:
        parser.error(f"Choose a start time from 0 to {length}, excluding the endpoint.")
    if args.duration is not None and (args.png or not 0 < args.duration <= length - args.time + 1e-9):
        parser.error("Set a positive duration within the scene for terminal playback or MP4.")
    path = (args.png or args.mp4).resolve() if not args.terminal else None
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
    first = min(Scene.frames - 1, round(args.time * Scene.fps))
    end = min(Scene.frames, first + math.ceil((args.duration or length) * Scene.fps))

    with TemporaryDirectory(prefix="ascii-lab-render-") as work:
        scene = Scene(Path(work))
        if args.png:
            scene.frame(first).save(path)
        elif args.mp4:
            encode(scene, path, range(first, end))
        else:
            play_terminal(
                lambda elapsed: scene.glyphs(min(end - 1, first + int(elapsed * scene.fps))),
                fps=12, duration=(end - first) / scene.fps,
            )


if __name__ == "__main__":
    main()
