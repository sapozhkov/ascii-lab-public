"""The second beat throws seven showers of type into the air."""
import sys
from functools import lru_cache

import cv2
import numpy as np

import jet
import stage
import story
from material import clamp, line
from spark_type import Shape, dimensions, stamps

INTRO = story.INTRO
CUES = ["def launch", "def gather", "def flight"]
# Each target specifies the first cell of a letter and its size on the grid.
SLOTS = (("U", 63, 53, Shape(10, 8)), ("O", 51, 53, Shape(10, 8)),
         ("Y", 39, 53, Shape(10, 8)), ("E", 71, 44, Shape(5, 6)), ("V", 63, 44, Shape(7, 6)),
         ("O", 55, 44, Shape(7, 6)), ("L", 49, 44, Shape(5, 6)))
DURATION = 16.1
PULSE_START, CLOSE_START, CLOSE_END = 14.17, 14.93, 15.87
STEP = 1/180
GOLD = np.array([255, 174, 46])
HOT = np.array([255, 246, 172])


def launch(ch, left, top, shape=None):
    # Aim at the centre of the receiver.
    width, height = dimensions(ch, shape)
    x = left + (width-1)/2
    y = top + (height-1)/2
    vy = -np.sqrt(2 * jet.G * 13)
    duration = jet.arrival(vy, y, story.SHOT.y0)
    vx = (x - jet.X0) / duration
    return vx, vy, duration


def gather(points, velocity, shape, dt):
    # Attraction to the strokes, with damping.
    force = 28**2 * (shape - points)
    drag = 47 * velocity
    velocity += (force - drag) * dt
    points += velocity * dt


@lru_cache(None)
def shower(k, ch, face=None):
    shape, glyph, tone = stamps(ch, face)
    rng = np.random.default_rng(700+k)
    pos = rng.normal(0, [.54,.3], shape.shape)
    velocity = rng.normal(0, [24,17], shape.shape)
    velocity -= velocity.mean(axis=0)
    history = []
    for tick in range(100):
        history.append(pos.copy())
        if tick < 26:
            pos += velocity * STEP
        else:
            gather(pos, velocity, shape, STEP)
    history.append(shape)
    return np.array(history), glyph, tone


def flight(k, age, slots=SLOTS):
    # All sparks share a ballistic centre.
    vx, vy, duration = launch(*slots[k])
    elapsed = min(age / TIME, 1.) * duration
    x, y = jet.flight(vx, vy, elapsed, story.SHOT.y0)
    return x, y


TIME = 1.04
BEATS = (0., .36, .72, 1.22, 1.58, 1.94, 2.31)


LAND = story.SHOT.launch + BEATS[-1] + TIME


def tip_light(t, age, x, y, rgb, chars, *, first, width=6, height=6):
    """Keep the same lit point on the toe of both Ls."""
    fade = clamp((age - 0.34) / 0.13)
    if not first:
        fade *= clamp((LAND + 0.31 - t) / 0.27)
    if fade <= 0:
        return

    # Match the phase used to draw the glyph.
    toe = int(np.floor(x - (width-1)/2 + 0.50001)) + width - 1
    base = int(np.floor(y - (height-1)/2 + 0.50001)) + height - 1
    catch = LAND if not first else story.HIT
    glint = np.exp(-((t - catch + 0.03) / 0.11)**2)
    radius = ((stage.X - toe - 0.9) / 1.75)**2 + ((stage.Y - base) / 1.15)**2
    rgb += np.exp(-radius)[..., None] * (fade * (0.64 + 0.36 * glint)) * [144, 176, 135]
    rgb[base, toe] += fade * np.array([0, 33, 100])
    chars[base, toe + 1] = ord("+")
    rgb[base, toe + 1] = fade * np.array([320, 303, 234])


@lru_cache(None)
def embers(k):
    rng = np.random.default_rng(42+k)
    # Successive small jets see slight variations in outlet angle.
    lag = np.linspace(.01,.34,90)
    spread = rng.normal(size=(len(lag),2)) * [.047,.037]
    glyph = rng.choice(np.frombuffer(b".:o+*'x*",np.uint8),len(lag))
    return lag, spread, glyph


def trail(k, age, rgb, chars, slots=SLOTS, bottom=58):
    lag, spread, glyph = embers(k)
    elapsed = age - lag
    if k == 7:
        vx, vy = jet.release(story.LOAD * story.PEAK,4.25)
        dt = elapsed*story.SLOW
        air = (elapsed >= 0) & (elapsed < story.HIT-story.FIRST)
    else:
        vx, vy, duration = launch(*slots[k])
        dt = elapsed * duration / TIME
        air = (elapsed >= 0) & (elapsed < TIME)
    x,y = jet.flight(vx*(1+spread[:,0]),vy*(1+spread[:,1]),dt,story.SHOT.y0)
    valid = air & (y < (story.SURFACE if k==7 else bottom)) & (x<86) & (y>=9)
    u,v = x[valid].round().astype(int), y[valid].round().astype(int)
    heat = np.exp(-5.8*lag[valid])
    rgb[v,u] = (heat[:,None]**.7) * [415,232,52]
    chars[v,u] = glyph[valid]
    # A bright centre in each short trail makes the separate bursts legible.
    core = lag[valid] < .245
    sx,sy = jet.flight(vx,vy,dt[valid][core],story.SHOT.y0)
    j,i = sy.round().astype(int),sx.round().astype(int)
    rgb[j,i] = heat[core,None]*[510,330,93]
    chars[j,i] = ord('*')


def draw(k, ch, age, pos, rgb, chars, landed=False, shape=None):
    x, y = pos
    history, glyphs, tones = shower(k, ch, shape)
    delta = history[min(len(history)-1, round(age/STEP))]
    bound = clamp((age-.14)/.18)
    # Snap the whole type to one cell phase, avoiding shimmer on half-cells.
    width, height = dimensions(ch, shape)
    hw, hh = (width-1)/2, (height-1)/2
    origin = np.floor(np.array(pos) - [hw,hh] + .50001)
    settled = origin + [hw,hh]
    centre = (1-bound)*np.array(pos) + bound*settled
    u, v = np.floor(centre + delta + .50001).astype(int).T
    if not landed:
        r = ((stage.X-x)/(hw+2.4))**2 + ((stage.Y-y)/4.1)**2
        rgb *= 1 - ((.65+.33*bound) * np.exp(-.75*r*r))[...,None]
        rgb += np.exp(-2*r[...,None]) * [86,36,2]
    sparks = np.frombuffer(b"*+*.:x*", np.uint8)[np.arange(len(u)) % 7]
    joined = (age > .175 + .12*(np.arange(len(u))*7 % 13)/12)
    chars[v,u] = np.where(joined, glyphs, sparks)
    glint = np.exp(-10*abs(age-TIME)) if k < 7 else 0.
    shade = np.clip(tones*.6 + glint*.6,0,1)
    color = GOLD + shade[:,None]*(HOT-GOLD)
    rgb[v,u] = color * np.where(joined,.94+.43*tones,1.38)[:,None]


def first_letter(t, rgb, chars):
    age = t - story.FIRST
    x, y = story.first_beat(t)
    trail(7,age,rgb,chars)
    if t < story.HIT:
        draw(7, 'L', age, (x, y-.5), rgb, chars)
        tip_light(t, age, x, y-.5, rgb, chars, first=True)


def warm_pulse(t, rgb, solid):
    age = t - PULSE_START
    if not 0.0 < age < 0.76:
        return
    # A wave of light passes from the valve down into the glass.
    rim_distance = cv2.distanceTransform(solid.astype(np.uint8), cv2.DIST_L2, 5)
    distance = np.hypot((stage.X - jet.X0)*jet.ASPECT, stage.Y - story.SHOT.y0)
    front = 47*age
    wave = np.exp(-((distance-front)/3.7)**2) * np.exp(-rim_distance/3.1)
    wave *= solid * clamp(age*20) * clamp((0.76-age)*16)
    spill = cv2.GaussianBlur(wave, (13, 13), 2.7)
    rgb += wave[..., None]*[252, 151, 64] + spill[..., None]*[135, 48, 5]



def receiver(t, rgb, chars, solid):
    shelf = clamp((t - story.SHOT.seal + .48)*4)
    if not shelf:
        return
    x0, y0, radius_x, radius_y = 56, 52, 24, 14
    recess = clamp(radius_x-abs(stage.X-x0)) * clamp(radius_y-abs(stage.Y-y0)) * ~solid
    rgb *= 1 - .96 * shelf * recess[...,None]
    ink = shelf * np.array([74,170,134])
    left, right, row = 38, 73, 62
    line(rgb, chars, left, row, right, row, ink, "=")
    for x in (left, right):
        line(rgb, chars, x, row-1, x, row, ink, "|")
    for k, (ch, _, _, shape) in enumerate(SLOTS):
        age = t - story.SHOT.launch - BEATS[k]
        if age < -1e-8:
            break
        age = max(0.,age)
        x, y = flight(k, age)
        if age < TIME + .34:
            trail(k, age, rgb, chars, SLOTS, row-1)
        draw(k, ch, age, (x, y), rgb, chars, age >= TIME, shape)
        if ch == "L":
            width, height = dimensions(ch, shape)
            tip_light(t, age, x, y, rgb, chars, first=False, width=width, height=height)
    warm_pulse(t, rgb, solid)



def grid(t):
    rgb, chars = stage.rain(t)
    hud = story.paint(t, rgb, chars, receiver, first_letter)
    return rgb, chars, hud


def scene_frame(t):
    return stage.frame(sys.modules[__name__], t, story.SHOT.packets[0],
                       story.MESSAGE, (story.FIRST, story.SHOT.ramp))


def frame(t):
    if t < CLOSE_START:
        return scene_frame(t)
    paper = scene_frame(0)
    if t >= CLOSE_END:
        return paper

    # Return the output window to the Run button. The editor underneath
    # is already the first frame of the next play.
    scene = scene_frame(t)
    progress = (t-CLOSE_START)/(CLOSE_END-CLOSE_START)
    ease = progress*progress*(3-2*progress)
    scale = 1-0.94*ease
    width, height = round(1080*scale), round(1296*scale)
    x = round(540-371*ease-width/2)
    y = round(648+411*ease-height/2)
    window = cv2.resize(scene[:1296], (width, height), interpolation=cv2.INTER_AREA)
    opacity = 1-clamp((ease-.58)/.41)
    region = paper[y:y+height, x:x+width]
    region[:] = cv2.addWeighted(window, opacity, region, 1-opacity, 0)
    # Replace the lower listing in the same movement, even at full scale.
    paper[1296:] = cv2.addWeighted(scene[1296:], 1-ease, paper[1296:], ease, 0)
    return paper
