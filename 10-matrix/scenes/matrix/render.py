"""Render world-space glyph rain on the geometry in model.py."""

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import subprocess
import sys
import textwrap

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "python")]

from codepanel import highlight
from scenes._shared.channel import HANDLE
from scenes.matrix import model

GLYPHS = "アイウエオカキクケコサシスセソタチツテトナニヌネノハヒフヘホマミムメモヤユヨラリルレロワヲン"
MARKS = "0123456789:+-・=<>"
FONT_KANA = Path("/System/Library/Fonts/ヒラギノ角ゴシック W5.ttc")
FONT_MONO = Path("/System/Library/Fonts/Menlo.ttc")
CELL = 32
REVEAL = 5 / 6
RENDER_SECONDS = 20
ACTOR = np.array([solid.figure for solid in model.SOLIDS], dtype=np.uint8)
MATERIAL = np.array([solid.material for solid in model.SOLIDS], dtype=np.uint8)


def hash_cells(x, y, salt):
    x, y = np.asarray(x, dtype=np.uint32), np.asarray(y, dtype=np.uint32)
    unsigned = (x * 0x27D4EB2D ^ y * 0x165667B1 ^ np.uint32(salt)) * 0x85EBCA77
    return (unsigned ^ (unsigned >> 13)) * 0xC2B2AE3D


@lru_cache(maxsize=4)
def glyph_atlas(kana_path, mono_path):
    kana = ImageFont.truetype(str(kana_path), 28)
    mono = ImageFont.truetype(str(mono_path), 28)
    masks = []
    for char in GLYPHS + MARKS:
        sample = Image.new("L", (64, 64))
        ImageDraw.Draw(sample).text(
            (32, 32),
            char,
            font=kana if char in GLYPHS + "・" else mono,
            fill=255,
            anchor="mm",
        )
        crop = sample.getbbox()
        if crop is None:
            raise ValueError(f"Empty glyph {char}")
        symbol = sample.crop(crop)
        symbol.thumbnail((25, 28), Image.Resampling.LANCZOS)
        mask = Image.new("L", (CELL, CELL))
        mask.paste(
            ImageOps.mirror(symbol),
            ((CELL - symbol.width) // 2, (CELL - symbol.height) // 2),
        )
        masks.append(np.asarray(mask, dtype=np.float32) / 255)
    return np.stack(masks)


@dataclass
class View:
    figure: np.ndarray
    material: np.ndarray
    depth: np.ndarray
    normal: np.ndarray
    point: np.ndarray
    surface: np.ndarray
    material_point: np.ndarray
    shade: np.ndarray
    rim: np.ndarray
    exposure: np.ndarray
    column: np.ndarray
    row: np.ndarray
    atlas_x: np.ndarray
    atlas_y: np.ndarray
    column_key: np.ndarray
    speed: np.ndarray
    phase: np.ndarray
    period: np.ndarray
    tail: np.ndarray
    sticky: np.ndarray


def make_view(
    t,
    width,
    height,
    angle=0,
    meshes=None,
    material_coordinates=None,
    rest_meshes=None,
    focal_ratio=1.0,
):
    eye, target, fov = model.camera(t)
    fov /= focal_ratio
    eye[0] += angle
    rest_attributes = {}
    if rest_meshes:
        rest_point = np.zeros((height, width, 3), dtype=np.float32)
        rest_normal = np.zeros_like(rest_point)
        rest_attributes = {m.number: (m, rest_point, rest_normal) for m in rest_meshes}
    depth, normal, surface, point = model.visibility(
        eye, target, fov, width, height, meshes, rest_attributes
    )
    material, figure = MATERIAL[surface], ACTOR[surface]
    x, y, z = point.transpose(2, 0, 1)
    nx, ny, nz = normal.transpose(2, 0, 1)
    material_point, texture_normal = (point, normal)
    if rest_attributes:
        actor_mask = np.isin(figure, list(rest_attributes))[:, :, None]
        material_point = np.where(actor_mask, rest_point, point)
        texture_normal = np.where(actor_mask, rest_normal, normal)
    if material_coordinates is not None:
        material_point, texture_normal = material_coordinates(point, normal, figure)
    tx, ty, tz = material_point.transpose(2, 0, 1)
    tnx, tny, tnz = texture_normal.transpose(2, 0, 1)
    cable = surface == model.CABLE_SURFACE
    horizontal = (
        (material == model.FLOOR)
        | (material == model.CEILING)
        | ((abs(ny) > 0.70) & (figure == 0))
    ) & ~cable
    side = (abs(tnx) > abs(tnz)) & ~horizontal & ~cable
    u = np.where(side, np.where(tnx > 0, tz, -tz), tx)
    v = np.where(horizontal, np.where(tny > 0, -tz, tz), -ty)
    left_wall = side & (nx > 0) & (figure == 0)
    strand = np.exp(-(((z - 2.95 - 0.091 * np.sin(5.5 * y)) / 0.092) ** 2)) * left_wall
    u += strand * 0.051 * np.sin(9.3 * y + z)
    # Both coordinate origins lie in the model, so motion survives camera changes.
    u /= np.where(figure > 0, 0.037, 0.059)
    v /= np.where(figure > 0, 0.056, 0.100)
    column = np.floor(u).astype(np.int32)
    row = np.floor(v).astype(np.int32)
    atlas_x = np.clip(((u - column) * CELL).astype(np.int32), 0, CELL - 1)
    atlas_y = np.clip(((v - row) * CELL).astype(np.int32), 0, CELL - 1)
    plane = np.where(
        horizontal, np.where(tny > 0, 4, 5), np.where(side, np.where(tnx > 0, 2, 3), 1)
    )
    column_key = plane + figure * 8
    rng = hash_cells(column, column_key, 665)
    speed = 4.0 + (rng & 255).astype(np.float32) / 255 * 10.2
    phase = ((rng >> 8) & 127).astype(np.float32) * 0.45
    period = (20 + ((rng >> 16) & 15)).astype(np.float32)
    tail = (10 + ((rng >> 20) & 15)).astype(np.float32)
    sticky = hash_cells(column, row, 99) % 19 == 0
    local_light = 0.44 + 0.48 * np.exp(
        -(((np.mod(z + 1.07, 2.95) - 1.475) / 0.82) ** 2)
    )
    bevel = np.maximum(0, 0.14 * nx - 0.55 * ny - 0.82 * nz)
    shade = (0.38 + 0.62 * bevel) * local_light
    mask = Image.fromarray((figure > 0).astype(np.uint8) * 255)
    erosion = mask.filter(ImageFilter.MinFilter(2 * max(1, width // 144) + 1))
    rim = ((figure > 0) & (np.asarray(erosion) == 0)).astype(np.float32)
    floor_light = np.where(
        material == model.FLOOR,
        0.34 * np.exp(-(((z - 5.42) / 1.14) ** 2)) + 0.17 * (abs(x) < 0.76),
        0,
    )
    floor_light += (
        0.22 * np.exp(-(((z - 5.43) / 0.17) ** 2)) * (material == model.FLOOR)
    )
    portal = np.where((material == model.TRIM) & (abs(z - 6.38) < 0.3), 0.35, 0)
    shade_behind = np.where((z > 6.6) & (abs(x) < 1.29) & (y < 2.32), 0.46, 1)
    exposure = (
        (0.63 + shade + floor_light + portal + 1.32 * strand) * shade_behind
    ).astype(np.float32)
    return View(
        figure,
        material,
        depth,
        normal,
        point,
        surface,
        material_point,
        shade,
        rim,
        exposure,
        column,
        row,
        atlas_x,
        atlas_y,
        column_key,
        speed,
        phase,
        period,
        tail,
        sticky,
    )


@lru_cache(maxsize=3)
def resting_view(width, height, angle):
    return make_view(2, width, height, angle)


def stream(view, t, atlas):
    head = np.floor(view.phase + t * view.speed).astype(np.int32)
    age = np.mod(head - view.row, view.period)
    lead = np.maximum(0, 1 - age / view.tail) ** 1.18
    lead += (age == 0) * 0.36
    cycle = np.floor((head - view.row) / view.period).astype(np.int32)
    cell = hash_cells(view.column + view.column_key * 149, view.row + cycle * 43, 5914)
    pinned = hash_cells(view.column + view.column_key * 149, view.row, 5914)
    cell = np.where(view.sticky, pinned, cell)
    glyph = atlas[cell % len(atlas), view.atlas_y, view.atlas_x]
    other = atlas[(cell >> 8) % len(atlas), view.atlas_y, view.atlas_x]
    glyph = np.where(
        (cell % 23 == 0) & (age < 4), np.maximum(glyph, other * 0.36), glyph
    )
    return glyph, lead


def ordinary(view, model_pass=False):
    shades = np.array([24, 43, 53, 29, 23, 113, 20, 75, 96, 10], dtype=np.float32)
    luminance = shades[view.material] * (0.26 + view.shade * 1.08)
    luminance += (view.material == model.LAMP) * 68
    x, y, z = view.point.transpose(2, 0, 1)
    grain = np.sin(144 * x + 395 * y + 77 * z) * np.cos(31 * x + 243 * y - 223 * z)
    floor_runner = (view.material == model.FLOOR) & (abs(x) < 0.91)
    luminance += floor_runner * (3 + 2 * np.sin(65 * x) * np.sin(50 * z))
    luminance += grain * 1.8 + 2
    if model_pass:
        luminance += (view.figure > 0) * 21
        rgb = luminance[:, :, None] * np.array((0.76, 1.03, 1.11)) + np.array((4, 6, 7))
    else:
        rgb = luminance[:, :, None] * np.array((0.82, 0.97, 0.79)) + np.array((3, 5, 4))
    return rgb


def code_vision(view, t, atlas, stream_sample=None):
    glyph, lead = stream(view, t, atlas) if stream_sample is None else stream_sample
    figure = view.figure > 0
    material = view.material
    surface_power = np.array(
        [0.83, 0.33, 0.54, 0.32, 0.94, 0.64, 1.39, 1.83, 1.36, 0.82]
    )
    power = surface_power[material]
    far = 1 / (1 + (view.depth / 13) ** 2)
    facing = abs(view.normal[:, :, 2])
    exposure = np.where(figure, 1.12, view.exposure)
    brightness = (
        glyph * power * far * exposure * (0.25 + lead * 0.86) * (0.80 + facing * 0.20)
    )
    brightness += glyph * view.rim * (0.69 + lead * 0.35)
    black_level = np.where(figure, 9 + view.shade * 27 + 20 * view.rim, 2 + power * 6)
    green = black_level + brightness * 230
    head_white = np.clip((brightness - 0.32) ** 2 * (brightness > 0.32), 0, 0.85)
    rgb = np.stack(
        (green * 0.16 + 158 * head_white, green, green * 0.34 + 122 * head_white),
        axis=2,
    )
    return rgb


def image_of(view, t, atlas, mode):
    if mode == "model":
        rgb = ordinary(view, True)
    elif mode == "code" or (mode == "cut" and t >= REVEAL):
        rgb = code_vision(view, t, atlas)
    else:
        rgb = ordinary(view)
    return finish_image(rgb, glow_enabled=mode != "model")


def finish_image(rgb, glow_enabled=True):
    height, width = rgb.shape[:2]
    x = np.linspace(-1, 1, width)
    y = np.linspace(-1, 1, height)
    vignette = np.maximum(0.61, 1 - 0.17 * x[None, :] ** 2 - 0.17 * y[:, None] ** 2)
    image = Image.fromarray(
        np.clip(rgb * vignette[:, :, None], 0, 255).astype(np.uint8)
    )
    if glow_enabled:
        glow = image.filter(ImageFilter.GaussianBlur(width / 133))
        image = Image.blend(
            image,
            Image.fromarray(
                np.minimum(
                    255,
                    np.asarray(image, dtype=np.uint16)
                    + np.asarray(glow, dtype=np.uint16) * 2,
                ).astype(np.uint8)
            ),
            0.46,
        )
    return image


def model_labels(image, view, t, font, angle):
    draw = ImageDraw.Draw(image)
    w, h = image.size
    for number in (1, 2, 3):
        ys, xs = np.where(view.figure == number)
        if not len(xs):
            continue
        center = (int((xs.min() + xs.max()) / 2), int(ys.min()))
        draw.line([(center[0], center[1] - 22), center], fill="#93d2c6")
        draw.text(
            (center[0], center[1] - 30),
            str(number),
            font=font,
            anchor="mm",
            fill="#ddfff5",
        )
        draw.line((xs.min(), ys.max() + 4, xs.max(), ys.max() + 4), fill="#579e91")
    eye, target, fov = model.camera(t)
    eye[0] += angle
    for direction in (-1, 1):
        corners = np.array(
            [(direction * 1.685, y, z) for y in (0, 2.89) for z in (2.3, 11.7)]
        )
        coordinates = (corners - eye) @ model.camera_basis(eye, target)
        pixels = coordinates[:, :2] / coordinates[:, 2, None] * w / (2 * fov)
        pixels = pixels * np.array((1, -1)) + np.array((w / 2, h / 2))
        for near, far in ((0, 1), (2, 3)):
            draw.line([tuple(pixels[near]), tuple(pixels[far])], fill="#5a7d77")
    draw.text(
        (w * 0.04, h * 0.95), f"GEOMETRY  /  {t:05.2f}s", font=font, fill="#9ed8c9"
    )


class Reel:
    def __init__(self, width, kana_path, mono_path):
        self.width = width
        self.height = width * 16 // 9
        self.scene_height = round(self.height * 0.675 / 2) * 2
        self.atlas = glyph_atlas(kana_path, mono_path)
        self.hud_font = ImageFont.truetype(str(mono_path), round(width * 25 / 1080))
        self.code_font = ImageFont.truetype(str(mono_path), round(width * 24 / 1080))
        self.source = Path(__file__).read_text().splitlines()
        self.camera_source = (
            (Path(__file__).parent / "model.py").read_text().splitlines()
        )
        self.blocks = {}
        for name, source in (
            ("camera", self.camera_source),
            ("stream", self.source),
            ("code_vision", self.source),
        ):
            start = next(
                i for i, line in enumerate(source) if line.startswith(f"def {name}(")
            )
            self.blocks[name] = start, source[start : start + 10]

    def view(self, t, angle=0):
        if t >= 1.85:
            return resting_view(self.width, self.scene_height, angle)
        return make_view(t, self.width, self.scene_height, angle)

    def picture(self, t, mode="cut", angle=0):
        view = self.view(t, angle)
        scene = image_of(view, t, self.atlas, mode)
        if mode == "model":
            model_labels(scene, view, t, self.hud_font, angle)
        return scene

    def frame(self, t):
        block = "camera" if t < REVEAL else "stream" if t < 10 else "code_vision"
        filename = "model.py" if block == "camera" else "render.py"
        status = "CODE" if t >= REVEAL else "OPTICAL"
        return self.decorate(self.picture(t), status, filename, self.blocks[block])

    def decorate(self, scene, status, filename, listing):
        canvas = Image.new("RGB", (self.width, self.height), "#080e0c")
        canvas.paste(scene)
        draw = ImageDraw.Draw(canvas)
        ratio = self.width / 1080
        y = round(145 * ratio)
        draw.text(
            (round(96 * ratio), y),
            f"POV  /  {status}",
            fill="#a4cdba",
            font=self.hud_font,
            stroke_fill="#09130f",
            stroke_width=1,
        )
        draw.text(
            (round(984 * ratio), y),
            HANDLE,
            fill="#c8e6d6",
            font=self.hud_font,
            anchor="rt",
            stroke_fill="#09130f",
            stroke_width=1,
        )
        draw.line((0, self.scene_height, self.width, self.scene_height), fill="#284237")
        start, lines = listing
        draw.text(
            (round(88 * ratio), self.scene_height + round(39 * ratio)),
            filename,
            fill="#77988a",
            font=self.hud_font,
        )
        wrapped = []
        for number, line in enumerate(lines, start + 1):
            segments = textwrap.wrap(
                line,
                width=54,
                subsequent_indent="        ",
                replace_whitespace=False,
                break_long_words=False,
            ) or [""]
            wrapped.append((str(number).rjust(3), segments[0]))
            wrapped.extend(("", segment) for segment in segments[1:])
        for index, (number, line) in enumerate(wrapped[:12]):
            yy = self.scene_height + round((94 + 36 * index) * ratio)
            draw.text(
                (round(88 * ratio), yy), number, fill="#416359", font=self.code_font
            )
            xx = round(158 * ratio)
            for chunk, color in highlight(line):
                tone = tuple(
                    round(((color >> shift) & 255) * 0.70) for shift in (16, 8, 0)
                )
                draw.text((xx, yy), chunk, fill=tone, font=self.code_font)
                xx += self.code_font.getlength(chunk)
        return canvas


@contextmanager
def video_writer(path, width, height, fps):
    command = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "17",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(path),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        try:
            yield encoder.stdin
        finally:
            encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError(f"ffmpeg failed for {path}")


def encode(path, width, height, fps, frames):
    with video_writer(path, width, height, fps) as output:
        for frame in frames:
            output.write(frame.tobytes())


def comparison(reel, t):
    plain = reel.picture(t, "model")
    code = reel.picture(t, "code")
    pair = Image.new("RGB", (2 * reel.width, reel.scene_height), "#0a1210")
    pair.paste(plain)
    pair.paste(code, (reel.width, 0))
    ImageDraw.Draw(pair).text(
        (reel.width * 1.04, reel.scene_height * 0.95),
        f"CODE  /  {t:05.2f}s",
        font=reel.hud_font,
        fill="#b5ebce",
    )
    return pair


def glyph_sheet(atlas, mono_path):
    label = ImageFont.truetype(str(mono_path), 14)
    width, spacing = 640, 52
    sheet = Image.new("RGB", (width, 342), "#080e0b")
    draw = ImageDraw.Draw(sheet)
    draw.text(
        (19, 14), "MIRRORED KATAKANA  /  NUMERALS  /  MARKS", font=label, fill="#b9e3cb"
    )
    for index, mask in enumerate(atlas):
        x = 22 + index % 12 * spacing
        y = 47 + index // 12 * spacing
        ink = Image.fromarray((mask * 255).astype(np.uint8))
        sheet.paste("#64d898", (x, y, x + CELL, y + CELL), ink)
    return sheet


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts" / "matrix")
    parser.add_argument("--width", type=int, default=720, choices=(360, 540, 720, 1080))
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--kana-font", type=Path, default=FONT_KANA)
    parser.add_argument("--mono-font", type=Path, default=FONT_MONO)
    parser.add_argument("--stills-only", action="store_true")
    args = parser.parse_args()
    if args.fps <= 0:
        parser.error("--fps must be positive")
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    reel = Reel(args.width, args.kana_font, args.mono_font)
    model.export_geometry(output / "corridor.obj")
    glyph_sheet(reel.atlas, args.mono_font).save(output / "glyphs.png")
    comparison(reel, 2).save(output / "comparison.png")
    reel.picture(2, "model", 0.48).save(output / "off-axis.png")
    for name, second in (
        ("optical", 0.50),
        ("cut", 0.84),
        ("code", 2.0),
        ("hold", 8.0),
        ("end", 19.5),
    ):
        reel.frame(second).save(output / f"frame-{name}.png")
    if args.stills_only:
        return
    encode(
        output / "matrix.mp4",
        reel.width,
        reel.height,
        args.fps,
        (reel.frame(i / args.fps) for i in range(args.fps * RENDER_SECONDS)),
    )
    proof = Reel(360, args.kana_font, args.mono_font)
    encode(
        output / "geometry-and-code.mp4",
        2 * proof.width,
        proof.scene_height,
        args.fps,
        (comparison(proof, i / args.fps) for i in range(args.fps * 4)),
    )


if __name__ == "__main__":
    main()
