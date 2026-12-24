import cv2 as cv
import numpy as np
import glyphs as g

atlas = np.stack([cv.resize(a, (5, 8), interpolation=cv.INTER_AREA) for a in g.atlas])


def whiten(m):
    q = m.astype("f").reshape(-1, 40)
    q = q - q.mean(1)[:, None]
    return q / (np.linalg.norm(q, axis=1, keepdims=True) + 0.00001)


library = whiten(atlas)
thin = np.zeros_like(atlas)
for k in "/\\|-_~=();:'.,!$+":
    thin[ord(k) - 32] = atlas[ord(k) - 32]
alphabet = np.frombuffer(b"  ..,:;!irxoahO8B%#@", "B")


def tile(a):
    return a.reshape(80, 8, 72, 5, *a.shape[2:]).swapaxes(1, 2)


def typography(rgb, ids):
    road = ids == 0
    blur = cv.GaussianBlur(rgb, (5, 17), 1.0, sigmaY=3.6)
    mask = road & (np.arange(768)[:, None] > 56)
    rgb = np.where(mask[..., None], blur, rgb)
    raw = cv.resize(rgb, (360, 640), interpolation=cv.INTER_AREA).astype("f") / 255
    key = cv.resize(ids, (72, 80), interpolation=cv.INTER_NEAREST)
    avg = cv.resize(raw, (72, 80), interpolation=cv.INTER_AREA)
    glow = raw.max(2) * 0.59 + raw.mean(2) * 0.41
    soft = cv.GaussianBlur(glow, (3, 3), 0.63)
    tiles = tile(soft)
    span = tiles.max((2, 3)) - tiles.min((2, 3))
    norm = whiten(tiles)
    corr = np.einsum("ij,kj->ik", norm, library)
    details = (corr.argmax(1) + 32).reshape(80, 72)
    tone = avg.max(2) * 0.6 + avg.mean(2) * 0.4
    line = cv.morphologyEx(
        glow, cv.MORPH_TOPHAT, cv.getStructuringElement(cv.MORPH_ELLIPSE, (7, 7))
    )
    line = np.clip((line - 0.055) * 2.75, 0, 1)
    native = g.pixel_choose(
        cv.dilate(line, np.ones((3, 3), "B")) > 0.025,
        np.maximum(line, cv.GaussianBlur(line, (5, 5), 0.76) * 0.95),
        thin,
        optical=False,
    )
    stripe = cv.resize(line, (72, 80), interpolation=cv.INTER_AREA)
    lines = (stripe > 0.043) & (stripe < 0.35) & (native > 32) & (native != 36)
    mark = alphabet[(np.clip(tone**0.77 * 21, 0, len(alphabet) - 1)).astype("i")]
    edges = span > np.maximum(0.101, tone * 0.39)
    mark = np.where(edges, details, mark)
    mark = np.where(lines, native, mark)
    # Sample direction of long, thin reflections using the structure tensor.
    dx = cv.Sobel(soft, cv.CV_32F, 1, 0)
    dy = cv.Sobel(soft, cv.CV_32F, 0, 1)

    def reduce(v):
        return cv.resize(v, (72, 80), interpolation=cv.INTER_AREA)

    nx = reduce(dx * dx)
    ny = reduce(dy * dy)
    prod = reduce(dx * dy)
    quality = np.hypot(nx - ny, 2 * prod) / (nx + ny + 1e-6)
    k = np.rint(np.arctan2(-2 * prod, ny - nx) * 2 / np.pi).astype(int) % 4
    stroke = np.array([45, 92, 124, 47])[k]
    reflection = (
        (key == 1)
        & (avg[:, :, 1] > 0.125)
        & (avg[:, :, 0] > avg[:, :, 2] * 1.33)
        & (quality > 0.44)
    )
    mark = np.where(reflection, stroke, mark)
    # Keep the asphalt quiet. Let lane paint and the joint make the moving strokes.
    mark = np.where((key == 0) & (span < 0.12), np.where(tone > 0.28, 58, 46), mark)
    yy, xx = np.indices(key.shape)
    asphalt = (
        (key == 0) & (yy > 6) & (span < 0.22) & (avg[:, :, 0] - avg[:, :, 2] < 0.208)
    )
    mark = np.where(asphalt, np.where(tone > 0.308, 58, 46), mark)
    bright = raw * glow[..., None] ** 3
    high = reduce(bright) / (reduce(glow**3)[..., None] + 1e-6)
    color = (avg + 0.46 * (avg - cv.GaussianBlur(avg, (5, 5), 0.89))).clip(0, 1)
    ink = np.clip((0.4 * color + 0.60 * high) ** 0.75 * 1.76 + 0.02, 0, 1)
    bg = (color * 0.89 + high * 0.11) ** 0.97 * 0.78 + np.array(
        [0.004, 0.005, 0.012], dtype="f"
    )
    ink = np.where(
        (lines | reflection)[..., None], np.maximum(ink, (high**0.79) * 1.7), ink
    ).clip(0, 1)
    ink = np.where(asphalt[..., None], ink * 0.76, ink)
    stamp = g.atlas[mark - 32][..., None].astype("f") / 255
    grid = np.uint8(255 * (bg[:, :, None, None] + (ink - bg)[:, :, None, None] * stamp))
    assert mark.min() >= 32 and mark.max() <= 126
    return g.unfold(grid), mark, None
