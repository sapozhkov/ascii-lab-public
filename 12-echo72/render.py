"""Echo Chase. Play a character grid or render the full vertical layout."""
import argparse
from functools import lru_cache, partial
from unittest.mock import patch
import inspect
from pathlib import Path
import shutil
import subprocess
import sys
import time

import cv2
import numpy as np
from numpy import clip, exp
from PIL import Image

LIB = Path(__file__).resolve().with_name('scene')
sys.path.insert(0, str(LIB))
import hall25
from hand21 import Runner
import hearing
import reflections
import study
import tiles

FPS = 30
COUNT = 600
ESCAPE = 396


def step_spread(t, d, floor):
    gain = 1 / (1 + (d/3.25)**2)
    near = exp(-.5*(d/1.15)**2)
    gain *= 1 + .75*floor*near
    k = clip((t-13.2)/.16,0,1)
    return 1 + k*(gain - 1)


def escape_corridor(camera):
    echo, delay, depth, x, y, z, gain = hall25.corridor(camera)
    angle = np.arctan((hearing.X - 68) / camera[3])
    beam = .10 + .90 * np.exp(-.5 * (angle / .105)**2)
    return echo * beam, delay, depth, x, y, z, gain


@lru_cache(None)
def opening():
    with np.load(LIB / 'opening.npz') as data:
        return np.cumsum(data['delta'], axis=0, dtype=np.uint8).astype('f') / 220


def portrait(t):
    rgb = opening()[round(t * FPS)]
    luma = rgb @ [.27, .64, .09]
    relief = luma - study.blur(luma, 1.30)
    tone = np.clip(1.40*luma + .78*relief, 0, 1)
    key = .15 + .86*study.box(44, 57, 23, 17)
    u = min(1., t/.73)
    exposure = key + (1-key)*u*u*(3-2*u)
    tint = .22*study.white + .78*rgb/(.034+luma[..., None])
    glyphs = study.shark_fill(tone)
    return tone**.69*exposure, glyphs, tint


@lru_cache(None)
def performance():
    return Runner()


@lru_cache(None)
def overlay():
    hud, mask = hearing.frame_mask()
    canvas = cv2.resize(np.asarray(hud), (720, 1280), interpolation=cv2.INTER_LANCZOS4)
    top = cv2.resize(mask.astype('f'), (720, 864), interpolation=cv2.INTER_AREA) > 0
    return canvas, top


def sample(n):
    if n < 63:
        return portrait(n/FPS)
    # Silence between the cut to the corridor and the first click.
    n = max(n, 72)
    corridor = escape_corridor if n >= ESCAPE else hall25.corridor
    weight = step_spread if n >= ESCAPE else None
    bounce = partial(reflections.response, path_weight=weight)
    with patch.object(hearing, 'corridor', corridor), patch.object(reflections, 'response', bounce):
        if 360 <= n <= 441:
            light, glyph = performance().field(n)
        else:
            light, glyph = tiles.view(n, performance())
    return light, glyph, study.white


def frame(n):
    light, glyph, tint = sample(n)
    if n < 63:
        lines, first = inspect.getsourcelines(portrait)
        image = study.cut(light, glyph, tint, .54)
        status = 'SLEEP' if n < 42 else 'AWAKE'
        canvas = study.frame.decorate(image, status, 'render.py', (first-1, lines))
        return cv2.resize(np.asarray(canvas), (720, 1280), interpolation=cv2.INTER_LANCZOS4)
    layout, mask = overlay()
    out = layout.copy()
    if 360 <= n <= 441:
        image = study.cut(light, glyph, halo=1.03)
        scene = cv2.resize(np.asarray(image), (720, 864), interpolation=cv2.INTER_LANCZOS4)
    else:
        top = 8 * tiles.TOP
        scene = tiles.print_ascii(max(72, n), light, glyph)[top:top+864]
    out[:864][~mask] = scene[~mask]
    return out


def terminal(indices):
    cols, rows = shutil.get_terminal_size((90, 44))
    scale = min(1., (cols-1)/135, (rows-1)/108)
    w, h = max(1, int(135*scale)), max(1, int(108*scale))
    xs = np.linspace(0, 134, w).round().astype(int)
    ys = np.linspace(0, 107, h).round().astype(int)
    sys.stdout.write('\033[?1049h\033[?25l\033[40m')
    try:
        start = None
        for n in indices:
            light, glyph, tint = sample(n)
            if len(light) > 108:
                light, glyph = light[20:128], glyph[20:128]
            colors = np.clip(light[..., None]*tint*360, 0, 255).astype(np.uint8)
            pixels = colors[ys[:, None], xs] // 16 * 16
            chars = glyph[ys[:, None], xs]
            parts = ['\033[H']
            old = None
            for row, rgb in zip(chars, pixels):
                for ch, color in zip(row, rgb):
                    tone = tuple(color)
                    if max(tone) < 16:
                        parts.append(' ')
                        continue
                    if tone != old:
                        parts.append('\033[38;2;%d;%d;%dm' % tone)
                        old = tone
                    parts.append(chr(ch))
                parts.append('\r\n')
            if start is None:
                start = time.monotonic()
            time.sleep(max(0., start+(n-indices.start)/FPS-time.monotonic()))
            sys.stdout.write(''.join(parts))
            sys.stdout.flush()
        time.sleep(1/FPS)
    finally:
        sys.stdout.write('\033[0m\033[?25h\033[?1049l')
        sys.stdout.flush()


def movie(path, indices):
    cmd = ['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
           '-s', '720x1280', '-r', str(FPS), '-i', '-', '-c:v', 'libx264',
           '-crf', '17', '-preset', 'fast', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', path]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        with proc.stdin:
            for n in indices:
                proc.stdin.write(frame(n).tobytes())
        if proc.wait():
            raise RuntimeError('FFmpeg could not finish the movie')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--terminal', action='store_true')
    mode.add_argument('--png', type=Path)
    mode.add_argument('--mp4', type=Path)
    parser.add_argument('--time', type=float, default=0., help='Start in seconds')
    parser.add_argument('--duration', type=float, default=20., help='Playback or export length in seconds')
    args = parser.parse_args()
    if not 0 <= args.time < COUNT/FPS or not 0 < args.duration <= 20:
        parser.error('Use a start in [0,20) and a duration in (0,20].')
    first = min(COUNT-1, round(args.time*FPS))
    indices = range(first, min(COUNT, first+max(1, round(args.duration*FPS))))
    if args.png:
        Image.fromarray(frame(first)).save(args.png)
    elif args.mp4:
        movie(args.mp4, indices)
    else:
        terminal(indices)


if __name__ == '__main__':
    main()
