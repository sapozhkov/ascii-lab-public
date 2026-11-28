"""Render Bird in the Canopy from its simulated flight, trees and shadows."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes
from dataclasses import replace
from math import hypot
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import textwrap
from time import monotonic, sleep

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import flight as motion
from flight import COLS, ROWS, CW, CH, WIDTH, HEIGHT, SUN, VERTICAL_TANGENT, packed, screen, smooth
import forest

HERE = Path(__file__).resolve().parent
FONT = ""
HANDLE = '@ascii.lab'


LUMA = np.array([.2126, .7152, .0722])


class Tracer:
    def __init__(self, library, mesh, low_mist=False, a2_profile=False, *, wing_shadow=False):
        self.lib = ctypes.CDLL(str(library))
        fp = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
        pointer, integer, decimal = ctypes.c_void_p, ctypes.c_int, ctypes.c_float
        self.lib.canopy_create.argtypes = [fp, integer, fp, integer]
        self.lib.canopy_create.restype = pointer
        self.lib.canopy_destroy.argtypes = [pointer]
        self.lib.canopy_destroy.restype = None
        self.lib.canopy_probe.argtypes = [pointer, fp, integer, fp, fp]
        self.lib.canopy_probe.restype = None
        self.lib.canopy_render.argtypes = [pointer, fp, integer, fp, integer, integer, decimal, integer, fp, fp]
        self.lib.canopy_render.restype = None
        profile = 3 if wing_shadow else 2 if a2_profile else int(low_mist)
        self.world = self.lib.canopy_create(packed(mesh),len(mesh),packed(SUN),profile)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.lib.canopy_destroy(self.world)

    def probe(self, bird, eye):
        metrics = np.empty(3, dtype=np.float32)
        self.lib.canopy_probe(self.world, bird, len(bird), packed(eye), metrics)
        return metrics

    def render(self, bird, camera, samples, steps):
        width, height = COLS*samples, ROWS*samples
        field = np.empty((height, width, 6), dtype=np.float32)
        metrics = np.empty(3, dtype=np.float32)
        self.lib.canopy_render(self.world, bird, len(bird), packed(camera), width, height,
                               VERTICAL_TANGENT, steps, field, metrics)
        return field, metrics


def compile_tracer(out):
    suffix = ".dylib" if sys.platform == "darwin" else ".so"
    shared = ["-dynamiclib"] if suffix == ".dylib" else ["-shared", "-fPIC"]
    target = out / ("canopy-light"+suffix)
    subprocess.run(["c++", "-std=c++17", "-O3", "-Wall", "-Wextra", "-Werror",
                    *shared, str(HERE/"light.cpp"), "-o", str(target)], check=True)
    return target


class AsciiView:
    def __init__(self, a2_profile=False):
        self.a2_profile = a2_profile
        self.atlas = glyph_atlas(ImageFont.truetype(FONT,11), CW, CH)
        ramp = " .,:;r*+tivcoxXJ$B#@%"
        self.signs = np.array(sorted((ord(c)-32 for c in set(ramp)),
                                    key=lambda code: (self.atlas[code].sum(),code)))
        self.density = np.mean(self.atlas[self.signs],axis=(1,2))
        rng = np.random.default_rng(24)
        self.dither = rng.gumbel(size=(ROWS,COLS,len(self.signs)))
        self.bias = rng.uniform(-.008,.008,size=(ROWS,COLS))
        row,col = np.indices((ROWS,COLS))
        self.centres = np.stack((col+.5,row+.5),axis=-1)

    def cell_colors(self, field):
        cells = cv2.resize(field, (COLS,ROWS), interpolation=cv2.INTER_AREA)
        linear, coverage = cells[:,:,:3],cells[:,:,4]
        if self.a2_profile:
            direct = cells[:,:,3]
            luma = linear @ LUMA
            shadows = .84 + .16*smooth((direct-.20)/.55)
            shafts = .39*smooth((direct-.47)/1.38)*(1.-smooth((luma-.71)/.71))
            ridge = direct-cv2.GaussianBlur(direct,(0,0),3.3)
            contrast = .17*np.clip(ridge/.42,-1.,1.)*smooth((direct-.61)/.87)
            linear = linear*(shadows+shafts+contrast)[...,None]
        # An exposure curve preserves the cold haze and the pale solar opening.
        rgb = 255 * np.clip(-np.expm1(-2.6*np.maximum(linear,0)),0,1)**.75
        luminance = (rgb @ LUMA)/255
        dy,dx = np.gradient(luminance)
        edge = np.hypot(dx,dy)
        target = .285*luminance**.83 + self.bias
        cost = abs(self.density-target[...,None]) - .0038*self.dither
        codes = self.signs[np.argmin(cost,axis=-1)]
        direction = np.where(dx*dy>0,ord("/"),ord(chr(92)))
        contours = (edge>.12)&(luminance>.13)&(abs(dx)<2*abs(dy))&(abs(dy)<2*abs(dx))
        codes[contours] = direction[contours]-32
        paper = np.array((2.,4.,5.))+.43*rgb
        ink = np.minimum(255, rgb*1.18+11.)
        if self.a2_profile:
            # Expose the paper only where the path tracer sees bright direct light.
            light = linear @ LUMA
            shafts = .18*smooth((direct-.65)/1.05)*(1.-smooth((light-.66)/.40))
            paper += shafts[...,None]*(ink-paper)
            highlights = .94*smooth((light-1.04)/1.10)*smooth((direct-1.22)/2.12)
            fringe = .53*smooth((ridge-.13)/.34)*smooth((direct-1.14)/1.45)
            fringe *= 1.-smooth((direct-3.06)/2.)
            highlights = np.maximum(highlights,fringe)
            white = np.array((252.,255.,253.))
            paper += highlights[...,None]*(white-paper)
            ink += .40*highlights[...,None]*(white-ink)
        return paper, ink, codes, coverage, luminance

    def image(self, field, surfaces, camera):
        paper, ink, codes, coverage, luminance = self.cell_colors(field)
        pixels = paper[:,:,None,None,:]+self.atlas[codes][...,None]*(ink-paper)[:,:,None,None,:]
        pixels = self.print_wings(pixels,surfaces,camera,coverage,luminance)
        image = pixels.transpose(0,2,1,3,4).reshape(HEIGHT,WIDTH,3)
        return Image.fromarray(np.uint8(np.clip(image,0,255)))

    def print_wings(self,pixels,surfaces,camera,coverage,luminance):
        if not np.any(coverage>.08):
            return pixels
        strengths = np.zeros_like(coverage)
        signs = np.zeros(coverage.shape,dtype=np.intp)
        ink_px = np.zeros((*coverage.shape,3),dtype=np.float32)
        for _, axis, reflectance, side in surfaces:
            if reflectance in (.16,.40):
                continue
            a,b = screen(axis,camera)/(CW,CH)
            v=b-a
            along = (self.centres-a)@v / (v@v)
            across = np.linalg.norm(self.centres-a-along[...,None]*v,axis=-1)
            response = reflectance*smooth((.67-across)/.45)
            response *= smooth((along-.08)/.22)*smooth((1.02-along)/.19)
            wins = response>strengths
            strengths[wins] = response[wins]
            dx,dy = v
            code = "-" if abs(dx)>2*abs(dy) else "|" if abs(dy)>2*abs(dx) else "/" if dx*dy<0 else chr(92)
            signs[wins] = ord(code)-32
            ink_px[wins] = (201,174,120) if side>0 else (153,170,143)
        light_response = .42+.68*smooth(luminance/.54)
        stroke = self.atlas[signs]*(strengths*light_response)[...,None,None]
        bird = np.array((4.,6.,7.)) + stroke[...,None]*ink_px[:,:,None,None,:]
        matte = smooth((coverage-.12)/.73)[:,:,None,None,None]
        return pixels*(1.-matte) + bird*matte


def glyph_atlas(font, cell_width, cell_height):
    out = np.zeros((96, cell_height, cell_width), np.float32)
    for code in range(32, 127):
        tile = Image.new("L", (cell_width, cell_height))
        lift = 5 if code == ord("_") else 3
        ImageDraw.Draw(tile).text((0, -lift), chr(code), font=font, fill=255)
        out[code - 32] = np.asarray(tile, np.float32) / 255
    return out


START_SECONDS = 2


DEPARTURE_START = 3.


DEPARTURE_GAIN = .75


DEPARTURE_REJOIN = 13.5


def departure_time(time):
    # Integrate eased playback of the simulated flight on a separate clock.
    # The advance is given back after the bird leaves the visible scene.
    elapsed = time - DEPARTURE_START
    if elapsed <= 0. or time >= DEPARTURE_REJOIN:
        return time
    if elapsed < 1.:
        return time + DEPARTURE_GAIN * (elapsed**3 - .5*elapsed**4)
    if elapsed < 2.7:
        return time + DEPARTURE_GAIN * (elapsed - .5)
    if elapsed < 3.7:
        taper = elapsed - 2.7
        return time + DEPARTURE_GAIN * (2.2 + taper - taper**3 + .5*taper**4)
    progress = (time - 6.7) / (DEPARTURE_REJOIN - 6.7)
    return time + DEPARTURE_GAIN * 2.7 * (1. - motion.smooth(progress))


def scene():
    setup = motion.A2_FLIGHT
    cameras = np.array(motion.camera_path(motion.flight(setup), "a2"))
    flight = motion.flight(replace(
        setup, frames=150 * motion.SUBFRAMES, time_scale=setup.time_scale / motion.SUBFRAMES,
    ))
    count = motion.SHORT_DURATION * motion.FPS
    states = [motion.short_loop_motion(cameras, flight, index) for index in range(count)]
    trees = forest.reference_forest(
        cameras[motion.A2_FRAME], motion.VERTICAL_TANGENT, 47, a2_opening=True, organic_opening=True,
        shorten_upper_left=True,
    )
    branch = forest.entry_branch(*states[0], natural=True)
    trees = forest.extend_grove(np.concatenate((trees, branch)), [camera for _, camera in states])
    trees = motion.packed(trees)
    angled = motion.angled_loop_states(states)
    lighting_camera = angled[round(2.5 * motion.FPS)][1]
    start = round(START_SECONDS * motion.FPS)
    frames = angled[start:] + angled[:start]

    for index, (_, camera) in enumerate(frames):
        time = index / motion.FPS
        if DEPARTURE_START < time < DEPARTURE_REJOIN:
            actual_time = departure_time(time) + START_SECONDS
            sample = motion.CROSS + 7.4 * (actual_time - motion.LOOP_CROSSING_SECONDS)
            sample -= .251 * max(actual_time - 6., 0.)**2
            frames[index] = (motion.sample_pose(flight, sample), camera)
    return trees, lighting_camera, frames


def shadow_weight(core, trail, light):
    rise = smooth((trail - .008) / .05)
    fall = 1 - smooth((trail - .15) / .35)
    lit = smooth((light - .13) / .65)
    soft_edge = .18 * (rise * fall) * lit
    return .85 * core + soft_edge


def grade(field, intact):
    extra = np.maximum(field[:, :, 3] - intact[:, :, 3], 0.)
    added = np.minimum(extra, 1.7) * cv2.GaussianBlur(motion.smooth((extra-.025)/.20), (0, 0), .65) * .8
    color = field[:, :, :3]
    color += added[:, :, None] * np.array((.17, .28, .30))
    field[:, :, 3] += added * .9

    # Expose the weaker end of the wing shadow without crushing the dense core.
    loss = field[:, :, 5]
    core = cv2.GaussianBlur(loss, (0, 0), .55)
    trail = cv2.GaussianBlur(loss, (0, 0), 1.15)
    subtract = shadow_weight(core, trail, field[:, :, 3]+loss) * (1.-field[:, :, 4])
    color -= np.minimum(subtract[:, :, None] * np.array((.174, .293, .314)), .50 * color)
    field[:, :, 3] = np.maximum(field[:, :, 3] - subtract, 0.)
    return field


SCENE_SHARE = 72 * 18 / 1920  # Layout used by reels 01–03.


CROP_TOP_ROWS = 4


def header_caption(frame, speed, width, left, top, height, font):
    right = width - left
    image = Image.new("RGBA", (width, top + height))
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((left - 8, top, right + 8, top + height - 1),
                           radius=3, fill=(7, 17, 23, 193))
    sunlight = round(frame["lens"] * 100)
    text = f"sun disk {sunlight:3d}%   glide {speed:.1f} m/s"
    style = dict(font=font, fill=(164, 185, 196, 255))
    draw.text((left, top + height / 2), text, anchor="lm", **style)
    draw.text((right, top + height / 2), HANDLE, anchor="rm", **style)
    return image.tobytes()


def source_panel(section, width, height):
    path, marker = section
    lines = path.read_text(encoding='utf-8').splitlines()
    start = next(i for i, line in enumerate(lines) if line.lstrip().startswith(marker))
    # Match the reference's subdued gutter, divider and green section opening.
    scale = width / 1080
    font = ImageFont.truetype(FONT, round(25 * scale))
    line_height = round(34 * scale)
    margin = round(13 * scale)
    code_x = round(86 * scale)
    count = (height - margin) // line_height
    excerpt = textwrap.dedent('\n'.join(lines[start : start + count])).splitlines()
    pane = Image.new('RGB', (width, height), (8, 10, 14))
    draw = ImageDraw.Draw(pane)
    draw.line((0, 0, width, 0), fill=(40, 48, 60))
    for row, line in enumerate(excerpt):
        y = margin + row * line_height
        draw.text((margin, y), f'{start + row + 1:4d}', font=font, fill=(70, 80, 96))
        color = (110, 150, 120) if line.lstrip().startswith('#') else (176, 186, 204)
        draw.text((code_x, y), line, font=font, fill=(150, 220, 170) if row == 0 else color)
    return pane


def find_font(user_path):
    if user_path:
        return user_path
    for path in (Path("/System/Library/Fonts/Menlo.ttc"),
                 Path("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf")):
        if path.is_file():
            return str(path)
    ImageFont.truetype("DejaVuSansMono.ttf", 11)
    return "DejaVuSansMono.ttf"


class Renderer:
    def __init__(self, intact, tracer, frames):
        self.intact, self.tracer, self.frames = intact, tracer, frames
        self.view = AsciiView(True)
        self.start = START_SECONDS * motion.FPS
        self.scene_height = 2 * round(HEIGHT * SCENE_SHARE / 2)
        self.crop_top = CROP_TOP_ROWS * CH
        self.header = tuple(round(size * WIDTH / 1080) for size in (96, 130, 42))
        self.header_font = ImageFont.truetype(FONT, round(25 * WIDTH / 1080))

    def prepare_panels(self):
        self.birds = [motion.wings(pose) for pose, _ in self.frames]
        self.light = [self.tracer.probe(bird, camera[0])
                      for (bird, _, _), (_, camera) in zip(self.birds, self.frames)]
        direct = [(i+self.start) % len(self.frames)
                  for i, (trees, lens, _) in enumerate(self.light) if trees > .99 and lens < .01]
        camera = (HERE / "flight.py", "def orbit_camera(")
        cpp = HERE / "light.cpp"
        self.return_start = len(self.frames) - 2 * motion.FPS
        switches = (
            (0, camera),
            (min(direct)-motion.FPS, (cpp, "std::array<float,3> direct_at_lens(")),
            (max(direct)+1+motion.FPS, (cpp, "float visibility(")),
            (len(self.frames)//2, (cpp, "float fog_density(")),
            (self.return_start, camera),
        )
        self.panes = [(i, source_panel(source, WIDTH, HEIGHT-self.scene_height)) for i, source in switches]

    def trace(self, camera, bird, samples, steps):
        original, _ = self.intact.render(bird, camera, samples, steps)
        field, _ = self.tracer.render(bird, camera, samples, steps)
        return grade(field, original)

    def image(self, index):
        pose, camera = self.frames[index]
        bird, surfaces, _ = self.birds[index]
        field = self.trace(camera, bird, 2, 38)
        view = self.view.image(field, surfaces, camera)
        scene = view.crop((0, self.crop_top, WIDTH, self.crop_top+self.scene_height))
        source_index = (index + self.start) % len(self.frames)
        speed = hypot(*pose.velocity)
        if source_index >= self.return_start:
            speed = hypot(*self.frames[len(self.frames)-self.start][0].velocity)
        left, top, size = self.header
        caption = Image.frombytes("RGBA", (WIDTH, top+size), header_caption(
            {"lens": self.light[index][1]}, speed, WIDTH, left, top, size, self.header_font,
        ))
        scene.paste(caption, (0, 0), caption)
        canvas = Image.new("RGB", (WIDTH, HEIGHT))
        canvas.paste(scene, (0, 0))
        code = next(pane for start, pane in reversed(self.panes) if source_index >= start)
        canvas.paste(code, (0, self.scene_height))
        return canvas

    def play(self):
        geometry = shutil.get_terminal_size((120, 56))
        step_x = max(1, (COLS + max(1, geometry.columns-1) - 1) // max(1, geometry.columns-1))
        step_y = max(1, (ROWS + max(1, geometry.lines-1) - 1) // max(1, geometry.lines-1))
        rate = motion.FPS // 2
        stdout = sys.stdout
        stdout.write("\033[2J\033[?25l")
        start = monotonic()
        try:
            for n, (pose, camera) in enumerate(self.frames[::2]):
                bird, _, _ = motion.wings(pose)
                field = self.trace(camera, bird, 1, 14)
                paper, ink, codes, coverage, _ = self.view.cell_colors(field)
                visible = coverage > .24
                paper[visible] *= .24
                ink[visible] *= .22
                colors = np.clip(np.concatenate((ink, paper),axis=2),0,255).astype(int)
                lines = []
                for row, chars in zip(colors[::step_y,::step_x],codes[::step_y,::step_x]):
                    text = [f"\033[38;2;{r};{g};{b};48;2;{pr};{pg};{pb}m{chr(char+32)}"
                            for (r,g,b,pr,pg,pb),char in zip(row,chars)]
                    lines.append("".join(text)+"\033[0m")
                stdout.write("\033[H"+"\n".join(lines))
                stdout.flush()
                sleep(max(0., start+(n+1)/rate-monotonic()))
        finally:
            stdout.write("\033[0m\033[?25h\n")

    def movie(self, output, tmp):
        with ThreadPoolExecutor(max_workers=2) as workers:
            def save(index):
                self.image(index).save(tmp / f"{index:04d}.png", compress_level=1)
            for _ in workers.map(save, range(len(self.frames))):
                pass
        subprocess.run([
            "ffmpeg","-v","error","-y","-framerate",str(motion.FPS),"-i",str(tmp/"%04d.png"),
            "-c:v","libx264","-preset","fast","-crf","15","-pix_fmt","yuv420p",
            "-movflags","+faststart",str(output),
        ], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--terminal", action="store_true", help="play one color ASCII loop")
    modes.add_argument("--png", type=float, metavar="SECONDS", help="export a frame at the given time")
    modes.add_argument("--mp4", action="store_true", help="render the full loop, including both overlays")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--font", help="path to a monospaced TrueType font; defaults to Menlo or DejaVu Sans Mono")
    args = parser.parse_args()
    if args.png is not None and not 0. <= args.png < motion.SHORT_DURATION:
        parser.error("--png requires a time from 0 up to 16 seconds")
    global FONT
    FONT = find_font(args.font)
    cv2.setNumThreads(1)
    trees, camera, frames = scene()
    closed, opened = forest.light_forest(trees, camera)
    upper = forest.upper_trees(frames[11*motion.FPS][1])
    with TemporaryDirectory(prefix="ascii-canopy-") as folder:
        tmp = Path(folder)
        library = compile_tracer(tmp)
        with Tracer(library, np.concatenate((closed, upper)), wing_shadow=True) as intact, \
             Tracer(library, np.concatenate((opened, upper)), wing_shadow=True) as tracer:
            renderer = Renderer(intact, tracer, frames)
            if args.terminal:
                renderer.play()
                return
            renderer.prepare_panels()
            output = args.output or Path("bird-canopy.mp4" if args.mp4 else "bird-canopy.png")
            if args.mp4:
                renderer.movie(output,tmp)
            else:
                frame = min(len(frames)-1, int(args.png * motion.FPS + 1e-8))
                renderer.image(frame).save(output)


if __name__ == "__main__":
    main()
