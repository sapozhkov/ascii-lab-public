#!/usr/bin/env python3
"""Procedural bathyscaphe shot. Coordinates are metres, z points up."""
# The ray marcher emits a color and material result for each cell.
# Both terminal playback and raster export use this cell grid.



import numpy as np
from PIL import Image, ImageDraw

from . import burrow, cavern_eye
from .fonts import mono_font

# Exhibition dimensions and timing.
WIDTH, HEIGHT, FPS, DURATION = 720, 1280, 24, 20
COLS, ROWS = 90, 120
LENS = 1.07
TIMES = np.array([0, .75, 2.5, 4.5, 6.2, 8.6, 10.2, 13.8, 16.5, 20.])
# Steering commands: x, y, z, heading in degrees, pitch in degrees.
COMMANDS = np.array([
    [-3.2, .1, 5.4, -24, -21], [-3.08, .6, 5.20, -18, -4],
    [-2.85, 1.85, 4.72, -13, 8], [-2.55, 3.55, 4.31, -1, 2],
    [-1.85, 5.1, 3.67, 15, -9], [-.55, 8.05, 2.24, 7, -3],
    [.16, 10.15, 1.47, 4, -2], [.59, 13.65, .72, -3, 1],
    [.48, 15.8, .51, -9, 3], [.1, 18.55, .39, -11, 5],
])
SLOPES = np.gradient(COMMANDS, TIMES, axis=0)
LAMP_OFFSETS = np.array([[-1.055, .78, -.13], [1.055, .78, -.13]], dtype=np.float32)
LAMP_EDGE = (.89, .923)
LAMP_POWER = (1.0, .67)
LAMP_FEATHER = (1.8, 2.4)
ABSORB = np.array([.103, .052, .035], dtype=np.float32)
SCATTER = np.array([.035, .061, .077], dtype=np.float32)
X_GRID, Z_GRID = np.meshgrid(np.arange(COLS), np.arange(ROWS))
SCREEN = np.column_stack(((X_GRID.ravel() + .5 - COLS / 2) / COLS,
                          (.5 - (Z_GRID.ravel() + .5) / ROWS) * HEIGHT / WIDTH))
SCREEN = SCREEN.astype(np.float32)


def norm(v):
    return np.sqrt(np.sum(v * v, axis=-1))


def unit(v):
    return v / np.maximum(norm(v)[..., None], 1e-6)


def dot(v, w):
    return np.einsum("...i,i->...", v, w)


def smooth(a, b, x):
    q = np.clip((x - a) / (b - a), 0, 1)
    return q * q * (3 - 2 * q)


def command(t):
    i = np.clip(np.searchsorted(TIMES, t) - 1, 0, len(TIMES) - 2)
    dt = TIMES[i + 1] - TIMES[i]
    q = (t - TIMES[i]) / dt
    a, b = COMMANDS[i:i + 2]
    da, db = SLOPES[i:i + 2]
    return ((2*q**3 - 3*q*q + 1)*a + (q**3 - 2*q*q + q)*dt*da
            + (-2*q**3 + 3*q*q)*b + (q**3 - q*q)*dt*db)


def simulate():
    """Integrate thrust, buoyancy imbalance and quadratic drag at 120 Hz."""
    pos = COMMANDS[0].copy()
    vel = SLOPES[0].copy()
    states = []
    for i in range(120 * DURATION + 1):
        t = i / 120
        if i % (120 // FPS) == 0:
            states.append(pos.copy())
        target = command(t)
        target_velocity = (command(t + .01) - command(t - .01)) / .02
        drag = .48 * vel[:3] * np.abs(vel[:3])
        thrust = 4.8 * (target[:3] - pos[:3]) + 3.45 * (target_velocity[:3] - vel[:3])
        lift = np.array([0., 0., -.16])
        vel[:3] += (np.clip(thrust, -2.8, 2.8) + lift - drag) / 120
        vel[3:] += (9.4 * (target[3:] - pos[3:]) - 5.1 * vel[3:]) / 120
        pos += vel / 120
    return np.array(states, dtype=np.float32)


STATES = simulate()


def pose(frame):
    position = STATES[frame, :3]
    yaw, pitch = np.radians(STATES[frame, 3:])
    roll = .10 * np.sin(.72 * frame/FPS) * smooth(2., 5., frame/FPS)
    right = np.array([np.cos(yaw), -np.sin(yaw), 0], dtype=np.float32)
    forward = np.array([np.sin(yaw)*np.cos(pitch), np.cos(yaw)*np.cos(pitch),
                        np.sin(pitch)], dtype=np.float32)
    up = np.cross(right, forward)
    rotation = np.stack((right*np.cos(roll) + up*np.sin(roll),
                         forward, up*np.cos(roll) - right*np.sin(roll)), axis=1)
    lights = position + LAMP_OFFSETS @ rotation.T
    axes = unit(np.array([[.015, 1., -.022], [-.018, 1., .018]], dtype=np.float32) @ rotation.T)
    # Once across the arch, train the starboard lamp along the rear wall.
    t = frame/FPS
    pan = smooth(9.15, 10.85, t)
    sweep = smooth(10.6, 14.2, t)
    target = np.array([-.65 + 3.15*sweep, 26., 2.45])
    shore = unit(target - lights[1])
    axes[1] = unit((1-pan)*axes[1] + pan*shore)
    return position, rotation, lights, axes


def terrain(p):
    x, y, z = p.T
    # The tunnel opening takes its shape from curved lava ribs around a void.
    middle = .18 + .13*(y-10.) + .20*np.sin(z*.62)
    lateral = np.abs(x - middle)
    cap = np.maximum(z - 1.12, 0)
    radius = np.sqrt((lateral / 4.8)**2 + (cap / 6.25)**2)
    arch = (radius - 1) * 4.8
    folds = (.21*np.cos(x*4.9 + .72*np.sin(z*.73))
             + .08*np.cos(x*11.2 + z*1.7) + .15*np.sin(z*2.1 + y*1.19))
    crown = 10.0 + .55*np.cos(x*.55) + .4*np.sin(y*1.1+x*.72)
    shelves = .30*np.sin(z*1.26+x*.41) + .17*np.cos(z*3.66 + x*1.21)
    buttress = 1.05*np.exp(-((x+5.3)/1.23)**2)
    face = 8.9 + .71*np.sin(x*.61) + .32*np.cos(z*.76+x*.5) + folds + shelves - buttress
    back = 12.65 + .70*np.sin(x*.4+y*.22)
    stone = np.maximum(np.maximum(face-y, y-back),
                       np.maximum(z-crown, np.abs(x)-13.5))
    arch = np.maximum(stone, -arch + .68*folds + .12*np.sin(y*3.2+z*1.6))

    left = x + 8.0 + 1.02*np.sin(y*.41) + .52*np.sin(z*.34+y*.25)
    left += .39*np.cos(y*3.2 + .34*np.sin(z*.55)) + folds*.67
    right = 8.75 - x + .95*np.cos(y*.42-.5) + .51*np.cos(z*.68+y*.18)
    right += .40*np.cos(y*3.4+.65*np.sin(z*.69)) + folds*.63
    floor = z + 5.85 - .54*np.cos(x*.79+y*.38) - .30*np.sin(y*1.48-x*.46) - folds
    floor += .65*np.exp(-((x-.2)/3.3)**2 - ((y-11.4)/5.3)**2)
    rear = 25.4 - y + 1.8*np.sin(x*.51) + .68*np.cos(z*.72+x*.31)
    rear += .70*np.cos(x*2.19 + .55*np.sin(z*.56)) + folds
    rubble = np.minimum(
        boulder(p, (-3.7, 4.3, -4.6), (2.55, 2.35, 1.8)),
        boulder(p, (3.65, 15.0, -4.5), (2.1, 3.1, 1.55)),
    ) + .32*folds
    rubble = np.minimum(rubble, boulder(p, (4.0, 4.9, -5.0), (1.42, 2.3, 1.37)))
    return np.minimum(np.minimum(np.minimum(arch, rear), np.minimum(left, right)),
                      np.minimum(floor, rubble))


def boulder(p, center, radii):
    x, y, z = ((p-center)/radii).T
    roof = np.maximum(z + .35*x - .13*y, .63*z - .20*x + .52*y)
    flanks = (np.abs(x+.28*y) + np.abs(.40*x-.72*y))*.94
    return (np.maximum(np.maximum(roof, flanks), -z) - .84) * min(radii) * .82


def ellipsoid(p, center, radii):
    q = (p - np.asarray(center, dtype=np.float32)) / np.asarray(radii, dtype=np.float32)
    a = norm(q)
    return (a - 1) * min(radii)


# The order also defines the material IDs. The window sits on the starboard flank.
PARTS = (
    ((0, .04, .035), (.91, 1.10, .78), 1),
    ((0, -.65, -.01), (.76, .69, .65), 2),
    ((.735, -.37, .155), (.245, .43, .424), 3),
    ((.878, -.425, .155), (.143, .332, .325), 4),
    ((.96, -.45, .18), (.087, .24, .24), 5),
    ((0, -.07, .75), (.44, .46, .115), 2),
    ((0, -.13, .90), (.093, .095, .18), 3),
    ((0, -.13, 1.065), (.102, .10, .063), 8),
    ((0, -.40, -.66), (.59, .76, .34), 2),
    ((0, -1.13, .09), (.4, .28, .34), 3),
    ((0, -1.32, .09), (.24, .16, .22), 2),
) + tuple(
    part
    for s in (-1, 1)
    for part in (
        ((s*.77, -.26, -.35), (.38, .90, .32), 2),
        ((s*.84, -.66, -.35), (.38, .61, .30), 3),
        ((s*.97, .62, -.17), (.27, .30, .24), 3),
        ((s*1.055, .67, -.13), (.211, .24, .175), 6),
        ((s*.57, -.04, -.84), (.11, .93, .099), 3),
        ((s*.60, -.11, -.70), (.098, .42, .19), 2),
        ((s*.86, -.84, -.07), (.12, .16, .074), 8),
    )
)


def machine(p, state):
    position, rotation = state[:2]
    local = np.einsum('ij,jk->ik', p-position, rotation)
    ds = np.full(len(p), 30., dtype=np.float32)
    ids = np.zeros(len(p), dtype=np.int8)
    for center, radii, material in PARTS:
        radius = norm(np.array(radii, dtype=np.float32))
        near = np.flatnonzero(np.all(np.abs(local - center) < radius + .45, axis=1))
        d = ellipsoid(local[near], center, radii)
        change = d < ds[near]
        ds[near[change]] = d[change]
        ids[near[change]] = material
    return ds, ids


def scene(p, state):
    d = terrain(p)
    position = state[0]
    bound = norm(p - position) - 1.7
    ids = np.zeros(len(p), dtype=np.int8)
    near = np.flatnonzero(bound < .28)
    d = np.minimum(d, np.maximum(bound, .22))
    if len(near):
        shape, material = machine(p[near], state)
        rock = terrain(p[near])
        d[near] = np.minimum(rock, shape)
        ids[near] = np.where(shape < rock, material, 0)
    return d, ids


def trace(origin, ray, state):
    distance = np.full(len(ray), .19, dtype=np.float32)
    ids = np.full(len(ray), -1, dtype=np.int8)
    active = np.arange(len(ray))
    for _ in range(112):
        d, kinds = scene(origin + ray[active]*distance[active, None], state)
        hit = d < .013 + .00065*distance[active]
        ids[active[hit]] = kinds[hit]
        active = active[~hit]
        if not len(active):
            break
        distance[active] += np.maximum(.025, .69*d[~hit])
        active = active[distance[active] < 37]
        if not len(active):
            break
    return np.minimum(distance, 37), ids


def surface_normal(p, state, on_machine):
    derivatives = []
    for v in np.eye(3, dtype=np.float32)*.034:
        d = terrain(p+v) - terrain(p-v)
        q = p[on_machine]
        if len(q):
            d[on_machine] = machine(q+v, state)[0] - machine(q-v, state)[0]
        derivatives.append(d)
    return unit(np.column_stack(derivatives))


def camera(frame, position):
    t = frame/FPS
    retreat = smooth(8.6, 16.6, t)
    start_close = smooth(0, 2.6, t)
    tight = position + np.array([4.53 - .44*start_close,
                               -3.88 + .73*start_close - .24*smooth(5., 8.6, t),
                               1.55 - .77*smooth(5., 8.6, t)])
    wide = np.array([1.10 + .35*smooth(16, 20, t), -.08 + .20*(t-16), 3.82])
    eye = tight*(1-retreat) + wide*retreat
    focus_tight = position + np.array([-1.10, 1.45, -1.18])
    focus_wide = np.array([.20, 11.4, 1.3])
    focus = focus_tight*(1-retreat) + focus_wide*retreat
    forward = unit(focus-eye)
    right = unit(np.cross(forward, [0., 0., 1.]))
    up = np.cross(right, forward)
    return (eye.astype(np.float32), forward.astype(np.float32),
            right.astype(np.float32), up.astype(np.float32))


def lamp_gain(position, lamp):
    # Increase the wall-search lamp output after the near passage.
    return 1. + 7.2*lamp*smooth(8.95, 12.45, position[1])


def phase_term(axis, offset, lamp=0):
    separation = norm(offset)
    angle = np.sum(unit(offset)*axis, axis=-1)
    profile = smooth(LAMP_EDGE[lamp], .995, angle)**LAMP_FEATHER[lamp]
    return LAMP_POWER[lamp]*profile, separation


def rock_contact(source, axis):
    """Return the first basalt hit of a lamp's centre ray."""
    distance = .22
    while distance < 37:
        p = source + axis * distance
        step = float(terrain(p[None, :])[0])
        if step < .02:
            return p
        distance += max(.025, .69 * step)
    return source + axis * 37


def shadows(source, points):
    """Soft visibility along each lamp ray through the same basalt field."""
    delta = points-source
    length = norm(delta)
    heading = unit(delta)
    travel = np.full(len(points), .22, dtype=np.float32)
    clear = np.ones(len(points), dtype=np.float32)
    active = np.arange(len(points))
    for _ in range(60):
        if not len(active):
            break
        d = terrain(source + heading[active]*travel[active, None])
        clear[active] = np.minimum(clear[active], np.clip(d*12/travel[active], 0, 1))
        travel[active] += np.maximum(.045, d*.73)
        active = active[(travel[active] < length[active]-.14) & (clear[active] > .025)]
    return clear


PALETTE = np.array([
    [.18, .32, .41], [.77, .42, .15], [.39, .23, .10],
    [.22, .31, .37], [.008, .061, .083], [.023, .31, .40],
    [.78, .92, 1.], [0., 0., 0.], [.85, .22, .078],
], dtype=np.float32)


def light_surface(p, n, ids, distance, state):
    x, y, z = p.T
    rock = ids == 0
    base = PALETTE[ids].copy()
    column = .5 + .5*np.sin(x*5.8 + .80*np.sin(z*1.17 + y*.35) + y*3.5)
    bedding = np.cos(z*3.9 + x*.61 + y*.43)
    rib = (.63 + .32*column + .22*bedding)
    grain = 1. + .12*np.sin(18*x + 15*y + 9*z)*np.cos(13*z-8*y)
    base[rock] *= (rib*grain)[rock,None]
    key = np.maximum(dot(n, np.array([.37, -.50, .78], dtype=np.float32)), 0)
    fade = .23 + .77*smooth(-5., 8.6, z)
    forms = (.63 + .37*np.sin(.48*x + .65*y + .19*z)**2)
    band = np.exp(-((x+.45*z+2.75)/4.1)**2)
    down = (.29 + 1.32*band) * forms * (key**1.7)
    surface = base*(.024 + 1.65*down*fade)[:,None]
    inner_rim = np.exp(-((y-10.3)/2.0)**2 - ((x+.6)/6.5)**2 - ((z-5.6)/4.5)**2)
    surface += base*(.23*inner_rim*np.maximum(-n[:,2], 0)**1.6)[:,None]
    # The far escarpment catches a broad pool of downwelling light.
    pool = np.exp(-((x+.85)/5.4)**2 - ((z-2.6)/5.8)**2)
    pool *= smooth(18., 22.5, y)*(1.05 + .47*np.cos(x*1.55 + z*.44))
    surface += base*(3.6*pool)[:,None]*np.array([.92,1.08,1.01])
    skin = ~rock
    local = np.einsum('ij,jk->ik', p[skin]-state[0], state[1])
    weld = np.exp(-((local[:,1]+.43)/.043)**2)*.48
    plated = .88 + .12*np.sin(local[:,0]*20 + local[:,1]*9)
    surface[skin] = base[skin]*(.25 + 1.75*key[skin]**1.2)[:,None]
    surface[skin] *= (plated-weld*(ids[skin] <= 2))[:,None]
    bounce = .39*smooth(12., 17., state[0][1])
    surface[skin] += base[skin]*bounce*np.array([1., 1.08, 1.28])
    rim = np.maximum(n[:, 2]*.87+n[:, 0]*.42, 0)**5
    surface[skin] += rim[skin,None]*np.array([.18,.16,.123])
    surface[ids == 4] += np.array([.014, .047, .055])
    glass = ids == 5
    sheen = smooth(.50, .94, n[glass, 2]*.65 + n[glass,0]*.72)
    surface[glass] = base[glass]*(.15 + 1.35*sheen[:,None])
    surface[ids == 6] += np.array([2.5, 3.2, 3.4])
    surface[ids == 8] += np.array([.74, .09, .018])
    for lamp, (source, axis) in enumerate(zip(*state[2:])):
        spot, length = phase_term(axis, p-source, lamp)
        spot *= lamp_gain(state[0], lamp)
        diffuse = np.maximum(np.sum(n*unit(source-p), axis=-1), 0)
        use = rock & (spot*diffuse > .009)
        cone = spot[use]*diffuse[use]*shadows(source, p[use])
        transmission = np.exp(-length[use,None]*ABSORB)
        falloff = 88*cone/(1.7 + length[use]**2)
        surface[use] += (base[use]*1.9+.14)*falloff[:,None]*transmission
    return surface*np.exp(-distance[:,None]*ABSORB)


def volume(eye, rays, depth, state):
    water = (1-np.exp(-depth[:,None]*SCATTER))*np.array([.012,.038,.054])
    water += .012*(rays[:,2]+.54).clip(0, 1)[:,None]*np.array([.33,.82,1.])
    for lamp, (light, axis) in enumerate(zip(*state[2:])):
        # Integrate along the part of the view ray visible to the camera.
        # Use analytic intersection with the outer spot cone to bound sampling.
        o = eye-light
        c = LAMP_EDGE[lamp]
        gain = lamp_gain(state[0], lamp)
        u = dot(rays, axis)
        v = dot(o, axis)
        a = u*u-c*c
        b = 2*(u*v - c*c*dot(rays, o))
        k = v*v - c*c*dot(o, o)
        delta = b*b-4*a*k
        valid = (delta > 0) & (np.abs(a) > 1e-6)
        idx = np.flatnonzero(valid)
        a, b, delta = a[idx], b[idx], delta[idx]
        d1 = (-b-np.sqrt(delta))/(2*a)
        d2 = (-b+np.sqrt(delta))/(2*a)
        entry = np.maximum(np.minimum(d1,d2), .15)
        end = np.minimum(np.maximum(d1,d2), depth[idx])
        mid = (entry+end)*.5
        keep = (end > entry) & (v+u[idx]*mid > 0)
        idx, entry, end = idx[keep], entry[keep], end[keep]
        ray = rays[idx]
        step = (end-entry)/9
        for j in range(9):
            travel = entry + (j+.5)*step
            p = eye + ray*travel[:,None]
            spot, length = phase_term(axis, p-light, lamp)
            spot *= gain
            use = np.flatnonzero((spot > .012) & (length > .29))
            if len(use):
                visible = shadows(light, p[use])
                amp = visible*spot[use]*step[use]*2.55/(.61 + length[use]**2)
                amp *= np.exp(-travel[use]*.054 - length[use]*.069)
                water[idx[use]] += amp[:,None]*np.array([.265, .75, .92])
    return water


def frame_field(frame):
    state = pose(frame)
    eye, forward, right, up = camera(frame, state[0])
    rays = unit(forward + SCREEN[:,:1]*right*LENS + SCREEN[:,1:]*up*LENS)
    depth, ids = trace(eye, rays, state)
    local_neck = burrow.burrow_hits(eye, rays, depth, ids, frame, terrain)
    normals = np.zeros((len(depth), 3), dtype=np.float32)
    baseline = ids >= 0
    p = eye + depth[baseline, None]*rays[baseline]
    normals[baseline] = surface_normal(p, state, ids[baseline] > 0)
    mouth = np.zeros(len(depth), dtype=bool)
    if local_neck is not None:
        neck_idx, travel, materials, neck_normals = local_neck
        depth[neck_idx], ids[neck_idx], normals[neck_idx] = travel, materials, neck_normals
        mouth[neck_idx] = materials == 0

    socket = cavern_eye.eye_hits(eye, rays, depth, ids, frame, smooth, unit)
    if socket is not None:
        eye_idx, travel, eye_normals, exposed, skin, edge = socket
        depth[eye_idx], normals[eye_idx] = travel, eye_normals
        ids[eye_idx] = np.where(exposed, 12, 11)
    points = eye + depth[:, None]*rays
    rgb = volume(eye, rays, np.where(ids >= 0, depth, 34.), state)
    standard = (ids >= 0) & (ids <= 8)
    surface = light_surface(points[standard], normals[standard], ids[standard],
                            depth[standard], state)
    recess = mouth[standard]
    surface[recess] = burrow.burrow_bounce(points[standard][recess], surface[recess])
    rgb[standard] += surface
    neck = ids == 9
    if neck.any():
        rgb[neck] += burrow.axial_color(points[neck], normals[neck], depth[neck],
                                       state, frame, phase_term, shadows, ABSORB)
    if socket is not None:
        q = points[eye_idx]
        organic = cavern_eye.eye_light(q, eye_normals, depth[eye_idx], state, frame,
                                       skin, edge, exposed, smooth, unit, ABSORB)
        lid = ~exposed
        basalt = light_surface(q[lid], eye_normals[lid], np.zeros(lid.sum(), dtype=np.int8),
                               depth[eye_idx][lid], state)
        mix = smooth(.02, .62, np.maximum(skin[lid], edge[lid]))
        opening = cavern_eye.aperture(frame, smooth)
        mix *= smooth(.035, .81, opening)
        basalt *= 1 - (.38*edge[lid]*(1-opening))[:, None]
        organic[lid] = basalt*(1-mix[:, None])+organic[lid]*mix[:, None]
        rgb[eye_idx] += organic
    return (rgb.reshape(ROWS,COLS,3), ids.reshape(ROWS,COLS), depth.reshape(ROWS,COLS),
            normals.reshape(ROWS,COLS,3))



def glyphs():
    font = mono_font(13)
    chars = " .`',:;-~_+=!|/\\()ilIjtfr1czvuxnYJL7?]C*#%$8&@MNBW"
    masks = []
    xsize, ysize = 8, 10
    for char in chars:
        image = Image.new('L', (xsize, ysize))
        draw = ImageDraw.Draw(image)
        draw.text((xsize/2, 6.5), char, font=font, fill=255, anchor='mm')
        mask = np.asarray(image, dtype=np.float32)/255
        masks.append(mask)
    return chars, np.array(masks)


CHARS, MASKS = glyphs()
DENSITY = MASKS.mean(axis=(1,2))
RAMP = np.argsort(DENSITY)
INK_VARIATION = np.random.default_rng(51).random((ROWS,COLS))
GRAIN = np.random.default_rng(16).random((ROWS,COLS))
rng = np.random.default_rng(5109)
DUST = rng.uniform([-8, -6, -3.6], [8, 25, 9], size=(1430,3)).astype(np.float32)
DUST_SIZE = rng.uniform(.35, 1.8, len(DUST)).astype(np.float32)


def suspended_particles(rgb, depth, frame):
    state = pose(frame)
    eye, forward, right, up = camera(frame, state[0])
    t = frame/FPS
    points = DUST + np.array([.085*t, .04*t, -.036*t])
    vec = points-eye
    z = dot(vec, forward)
    front = z > .28
    points, vec, z, size = points[front], vec[front], z[front], DUST_SIZE[front]
    x = np.floor(dot(vec, right)/(z*LENS)*COLS+COLS/2).astype(int)
    y = np.floor(-dot(vec, up)/(z*LENS)*COLS+ROWS/2).astype(int)
    inside = (x >= 0) & (x < COLS) & (y >= 0) & (y < ROWS)
    x, y, z, size, points = x[inside], y[inside], z[inside], size[inside], points[inside]
    clip = norm(points-eye) < depth[y,x]-.12
    x, y, z, size, points = x[clip], y[clip], z[clip], size[clip], points[clip]
    shimmer = np.zeros(len(x))
    for lamp, (source, axis) in enumerate(zip(*state[2:])):
        spot, distance = phase_term(axis, points-source, lamp)
        spot *= lamp_gain(state[0], lamp)
        lit = spot > .012
        shimmer[lit] += (shadows(source, points[lit])*spot[lit]*size[lit]
                         *.78/(1 + .31*distance[lit]**2))
    shimmer *= np.exp(-z*.065)
    rgb[y,x] += (.021*size*np.exp(-z*.098) + shimmer)[:,None]*np.array([.26,.67,.81])


def glyph_cells(frame):
    """Return glyph indices, ink and paper colors for the scene grid."""
    rgb, ids, depth, normal = frame_field(frame)
    suspended_particles(rgb, depth, frame)
    rgb = np.clip(rgb, 0., 5.)
    lum = rgb @ np.array([.20,.66,.14],dtype=np.float32)
    rock = (ids == 0) | (ids == 11)
    metal = (ids > 0) & (ids <= 8)
    contrast = .68 + .32*(1-np.clip(depth/38, 0, 1))
    target = np.clip(lum**.79 * .58 * contrast + (GRAIN-.5)*.036, .006, DENSITY.max())
    ramp_pos = np.searchsorted(DENSITY[RAMP], target).clip(1,len(RAMP)-1)
    lower, upper = RAMP[ramp_pos-1], RAMP[ramp_pos]
    prob = (target-DENSITY[lower])/np.maximum(DENSITY[upper]-DENSITY[lower], .001)
    index = np.where(INK_VARIATION < prob, upper, lower)
    step = np.abs(normal[:,:,0]) > np.abs(normal[:,:,2])*.82
    fracture = rock & (lum > .047) & (lum < .37) & (GRAIN < .36)
    edging = rock & (np.abs(depth-np.roll(depth, -1, axis=1)) > .47) & (lum > .052)
    index[fracture & step] = CHARS.index('|')
    positive = normal[:,:,0]*normal[:,:,2] > 0
    index[fracture & ~step & positive] = CHARS.index('/')
    index[fracture & ~step & ~positive] = CHARS.index('\\')
    index[edging & (GRAIN < .58)] = CHARS.index(']')
    index[(ids == -1) & (lum < .13) & (GRAIN > np.minimum(.995,.42+5.2*lum))] = 0
    index[(ids == -1) & (lum < .045) & (GRAIN < .965)] = 0
    index[(ids == 6)] = CHARS.index('@')
    print_color = 255*(1-np.exp(-2.5*rgb))**.63
    backdrop = 255*(1-np.exp(-.76*rgb))**.74
    backdrop[rock] *= .49
    backdrop[metal] *= .75
    xnorm = (X_GRID-COLS/2)/(COLS/2)
    ynorm = (Z_GRID-ROWS*.46)/(ROWS*.57)
    vignette = (1 - .19*xnorm**2 - .14*ynorm**2).clip(.59,1.)
    return index, print_color, backdrop, vignette


def raster(frame):
    index, ink, paper, vignette = glyph_cells(frame)
    masks = MASKS[index]
    pixels = (paper[:, :, None, None, :] + masks[:, :, :, :, None] *
              (ink - paper)[:, :, None, None, :])
    pixels *= vignette[:, :, None, None, None]
    pixels = pixels.transpose(0,2,1,3,4).reshape(ROWS*10,COLS*8,3)
    result = Image.fromarray(pixels.clip(0,255).astype(np.uint8))
    return result.resize((WIDTH,HEIGHT), Image.Resampling.LANCZOS)
