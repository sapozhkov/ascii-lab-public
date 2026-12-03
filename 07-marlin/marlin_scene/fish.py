"""Paint a sardine before matching it to ASCII cells."""
import numpy as np

FISH_SCALE = 12


def draw_fish(plate, xy, heading, length, light, phase):
    center = xy * FISH_SCALE
    radius = (length * .66 + .5) * FISH_SCALE
    bounds = np.array(plate.shape[1::-1])
    lo = np.maximum(0, np.floor(center - radius).astype(int))
    hi = np.minimum(bounds, np.ceil(center + radius).astype(int))
    if (hi <= lo).any():
        return
    x, y = lo
    w, h = hi - lo
    yy, xx = np.ogrid[y:y+h, x:x+w]
    dx = (xx + .5 - center[0]) / FISH_SCALE
    dy = (yy + .5 - center[1]) / FISH_SCALE
    a, b = heading
    along = (dx*a + dy*b) / length
    side = (-dx*b + dy*a) / length
    girth = max(.38 / length, .128)
    half_width = girth * np.sqrt(np.maximum(0., 1 - ((along - .06) / .46)**2))
    body = (np.abs(side) <= half_width) & (np.abs(along - .06) < .46)
    tail_width = np.maximum(0., -along - .24) * .72
    tail_side = np.abs(side - np.sin(phase)*.30*tail_width)
    tail = ((along >= -.57) & (along < -.24) & (tail_side < tail_width)
            & (tail_side >= np.maximum(0., -along - .39)*.68))
    support = body | tail
    if not support.any():
        return

    # A blue-green back and a narrow silver flank catch light as the fish turns.
    cross = side / girth
    flank = np.exp(-((cross + .10) / .53)**2)
    belly = np.clip((cross + .8) / 1.8, 0, 1)
    rgb = (np.array([48, 131, 151]) + belly[..., None] * [102, 48, 24]
           + flank[..., None] * light * [145, 93, 74])
    rgb[tail & ~body] *= .78
    patch = plate[y:y+h, x:x+w]
    patch[support, :3] = np.clip(rgb[support], 0, 255)
    patch[support, 3] = 255
