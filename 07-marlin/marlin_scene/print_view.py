"""Render refracted light and the fish as colored ASCII."""
import cv2
import numpy as np

from .body import JAW_HINGE, LANDMARKS, UPPER_LIP, _lower_jaw, paint_body
from .fish import FISH_SCALE, draw_fish
from .glyphs import contour_grid, vga_font
from .model import PASSER_LENGTH, norm, unit
from .panel import panel
from .prey_flutter import draw_flutter, struggle
from .registration import HEIGHT, SCENE_HEIGHT, WIDTH
from .surface import METRES_PER_LENGTH, SURFACE_Z, _measured_edge, _waves


COLS, ROWS = 72, 54
CELL_W, CELL_H = WIDTH // COLS, SCENE_HEIGHT // ROWS
ATLAS_W, ATLAS_H = 8, 16
TILE_SIZE = (COLS * ATLAS_W, ROWS * ATLAS_H)
OUTPUT_SIZE = (720, 1280)
LUMA = np.array([.2126, .7152, .0722], dtype=np.float32)
SUN = unit(np.array([-.42, .84, .34]))
EPS = 1e-5


def smooth(x):
    s = np.clip(x, 0., 1.)
    return s*s*(3.-2.*s)


def normalize(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), EPS)


def facet(xy, time, footprint):
    dx, dy = _waves(xy[..., 0]*METRES_PER_LENGTH, xy[..., 1]*METRES_PER_LENGTH,
                    time, footprint=footprint)
    return normalize(np.stack((-dx, -dy, np.ones_like(dx)), axis=-1))


def elevation(xy, time, footprint):
    return _waves(xy[..., 0]*METRES_PER_LENGTH, xy[..., 1]*METRES_PER_LENGTH,
                  time, footprint=footprint, elevation=True)/METRES_PER_LENGTH


def refract(facet_normal):
    cosine = np.einsum("...i,i->...", facet_normal, SUN)
    tangent = (SUN-cosine[..., None]*facet_normal)/1.333
    angle = np.sqrt(1.-np.sum(tangent*tangent, axis=-1))
    return tangent + angle[..., None]*facet_normal, cosine


def rays(cam, height, width):
    y, x = np.mgrid[:height, :width].astype(np.float32)
    x = ((x+.5)*WIDTH/width-WIDTH/2)/cam.focal
    y = (cam.principal_y-(y+.5)*SCENE_HEIGHT/height)/cam.focal
    return normalize(cam.look + x[..., None]*cam.right + y[..., None]*cam.up).astype(np.float32)


class RefractedLight:
    """Finite wave facets feed soft shafts, and all materials sample those shafts."""

    def __init__(self, time):
        x = np.arange(-5.3, 3.9, .43)
        serial = np.arange(len(x))
        # Both strips are fixed in world space. Each short wave front sends
        # a fan of unresolved parallel sub-rays that widens with depth.
        x = np.concatenate((x, x + .19))
        y = np.concatenate((2.31 + .28*np.sin(serial*1.13) + .13*x[:len(serial)],
                            5.58 + .29*np.sin(serial*.77) + .48*x[len(serial):]))
        nominal = np.column_stack((x, y))
        phase = 2.05*time + 2.8*x + 1.2*y
        xy = nominal + np.column_stack((.06*np.sin(phase), .07*np.cos(.75*phase)))
        depth = SURFACE_Z + elevation(xy, time, .14)
        self.position = np.column_stack((xy, depth)).astype(np.float32)
        direction, incidence = refract(facet(xy, time, .18))
        self.direction = direction.astype(np.float32)
        self.tangent = (direction[:, :2]/direction[:, 2:]).astype(np.float32)
        emphasis = .56 + .68*(.5 + .5*np.cos(serial*2.12 + .65))**1.48
        strength = np.r_[emphasis, .82*emphasis[::-1]]
        self.flux = (strength * (.32+.68*smooth((incidence+.025)/.49))).astype(np.float32)
        self.width = (.057 + .043*(.5+.5*np.cos(1.7*x))).astype(np.float32)

    def kernel(self, points, indices):
        position = self.position[indices]
        tangent = self.tangent[indices]
        depth = position[:, 2] - points[..., None, 2]
        center = position[:, :2] - depth[..., None]*tangent
        offset = points[..., None, :2] - center
        # Mild twice-wide halo models unresolved neighbouring wavelets.
        sx = .70*self.width[indices] + .011*np.maximum(depth, 0.)
        # Longer crest segments show as ribbons across neighboring view rays.
        sy = .245 + .040*np.maximum(depth, 0.)
        square_distance = (offset[..., 0]/sx)**2 + (offset[..., 1]/sy)**2
        envelope = .82*np.exp(-.5*square_distance) + .18*np.exp(-.145*square_distance)
        falloff = smooth((depth+.05)/.15)*np.exp(-.24*np.maximum(depth, 0.))
        return self.flux[indices]*envelope*falloff

    def material(self, centers, normals, rest, albedo, hull_count, pose, cam, size=1.):
        local_z = rest[:, 2]
        local_x = rest[:, 0]
        world = pose.center + size*np.einsum("ij,jk->ik", centers, pose.axes)
        normal = np.einsum("ij,jk->ik", normals, pose.axes)
        view = normalize(cam.location - world)
        direction, incidence = refract(facet(
            world[:, :2] + (SURFACE_Z-world[:, 2:])*SUN[:2]/.77, pose.t, .30))
        alignment = np.clip(np.sum(normal*normalize(view+direction), axis=1), 0., 1.)
        lamps = self.kernel(world, np.arange(len(self.position)))
        half_vectors = normalize(view[:, None]+self.direction)
        mirror = np.clip(np.sum(normal[:, None]*half_vectors, axis=-1), 0., 1.)
        lit_facet = np.clip(np.sum(normal[:, None]*self.direction, axis=-1), 0., 1.)
        # One broad lobe describes iridescence on rounded, wet scales; the
        # sharper lobe belongs to the brightest aligned facets in the fan.
        mantle = .86*alignment**2.8*(.67+.33*smooth(incidence/.45))
        reflection = (lamps*(.57*mirror**7+.30*mirror**25 + .13*lit_facet)).sum(axis=1)
        warm = np.clip(mantle + 1.65*reflection, 0., 1.27)
        sky = normalize(np.array([-.21, .22, .95]))
        top = np.clip(np.einsum("ij,j->i", normal, sky), 0., 1.)
        horizon = np.clip(np.sum(normal*normalize(view+sky), axis=1), 0., 1.)
        outline = (1-np.clip((normal*view).sum(axis=1), 0., 1.))**2
        belly = smooth((.021-local_z)/.074)
        trunk = np.arange(len(rest)) < hull_count
        base = np.array([34., 32., 68.]) + belly[:, None]*[57., 64., 66.]
        base += top[:, None]*[12., 17., 35.] + horizon[:, None]**3*[11., 17., 33.]
        stripe_phase = (local_x+.20*local_z-.99*local_z**2) * 15.8
        stripe = np.exp(-((stripe_phase-np.rint(stripe_phase))/.137)**2)
        flank = .62 + .38*smooth((.055-np.abs(local_z))/.032)
        stripe *= flank*smooth((local_x+.328)/.115)*smooth((.219-local_x)/.095)
        base += stripe[:, None]*[65., 77., 147.]
        base += outline[:, None]*[4., 15., 37.]
        base += warm[:, None]*[184., 111., 123.]
        # Pelagic fin membranes scatter both the blue water and the incident
        # beam even when seen from their far side.
        membrane = .67*albedo + np.array([25., 41., 65.])
        membrane += (.46*top + .54*horizon)[:, None]*[35., 50., 56.]
        membrane += .57*warm[:, None]*[120., 92., 93.]
        membrane += outline[:, None]*[14., 24., 32.]
        bill = trunk & (local_x > .351)
        base[bill] = .65*base[bill]+.35*np.array([62., 77., 117.])
        result = np.where(trunk[:, None], base, membrane)
        path = np.linalg.norm(world - cam.location, axis=1)
        transmission = np.exp(-np.maximum(path-2.8, 0.)[:, None]*[.12, .075, .035])
        return result*transmission + (1-transmission)*[13., 53., 123.]

    def scatter(self, cam):
        ray = rays(cam, 162, 216)
        distances = np.linspace(.45, 10., 37, dtype=np.float32)
        pos = cam.location.astype(np.float32) + ray[..., None, :] * distances[:, None]
        # Spatial tiles cull facets whose axes cannot enter the sampled cone.
        volume = np.zeros(pos.shape[:-1], dtype=np.float32)
        for i, position in enumerate(self.position):
            depth = position[2]-pos[..., 2]
            if abs(position[0]-cam.location[0]) > 8:
                continue
            dx = pos[..., 0]-position[0]+depth*self.tangent[i, 0]
            dy = pos[..., 1]-position[1]+depth*self.tangent[i, 1]
            inside = (depth > -.04) & (abs(dx) < .7) & (abs(dy) < 2.1)
            if inside.any():
                volume[inside] += self.kernel(pos[inside], [i])[:, 0]
        path = np.exp(-.135*distances)
        # The wide and narrow components see the same refracted radiance.
        # The scattering phase term is approximately constant in this small FOV.
        return np.sum(volume * path, axis=-1) * (distances[1]-distances[0])


class Printer:
    def __init__(self):
        self.atlas = vga_font()
        stamps = self.atlas.astype(np.float32)/255
        self.drawing = np.stack([cv2.resize(s, (CELL_W, CELL_H), interpolation=cv2.INTER_NEAREST)
                                 for s in stamps])
        self.density = stamps.mean(axis=(1, 2))
        self.blur = np.stack([cv2.GaussianBlur(s, (5, 5), 1.14) for s in stamps]).reshape(95, -1)
        self.energy = (self.blur*self.blur).mean(axis=1)
        self.strokes = stamps.reshape(95, -1)
        rng = np.random.default_rng(49)
        self.tie = rng.uniform(0., 1., (ROWS, COLS, 95)).astype(np.float32)
        self.tie[..., 0] = 0.

    def tiles(self, img):
        channels = img.shape[2:]
        axes = (0, 2, 1, 3, 4) if channels else (0, 2, 1, 3)
        return img.reshape((ROWS, ATLAS_H, COLS, ATLAS_W)+channels).transpose(axes)

    def choose(self, target, *, support=None):
        patches = self.tiles(target).reshape(ROWS, COLS, -1)
        wanted_density = patches.mean(axis=-1, keepdims=True)
        shaped = cv2.GaussianBlur(target, (5, 5), 1.05)
        flat = self.tiles(shaped).reshape(ROWS, COLS, -1)
        geom = support is not None
        density_weight = 4.2 if geom else 5.2
        density_error = (wanted_density-self.density)**2
        shape = self.energy - (2/flat.shape[-1])*cv2.gemm(flat.reshape(-1, 128).copy(), self.blur.T.copy(), 1., None, 0.).reshape(ROWS, COLS, 95)
        score = density_weight*density_error + shape + .019*self.tie
        if geom:
            patches = self.tiles(support).reshape(ROWS, COLS, -1)
            coverage = patches.mean(axis=-1)
            score += .036*smooth((coverage-.55)/.36)[..., None]*self.tie
            # Preserve thin rostrum, fins and partial outlines. Penalize
            # protruding strokes but prioritize a geometrical intersection.
            overlap = cv2.gemm(patches.reshape(-1, 128).copy(), self.strokes.T.copy(),
                               1./patches.shape[-1], None, 0.).reshape(ROWS, COLS, 95)
            spill = np.maximum(self.density - overlap, 0)
            score += .39*spill
            score[..., 0] += 1.7*np.minimum(wanted_density[..., 0], .12)
            score[(overlap < .0022) & (self.density > 0.)] += 9.
            score[..., 0] += .08*(coverage > .09)
        return np.argmin(score, axis=-1).astype(np.uint8)

    def mean(self, img):
        return self.tiles(img).mean(axis=(2, 3))

    def layer(self, plate, codes, ink, paper, *, contrast=1., jaw=None):
        if not plate[..., 3].any():
            return
        tex = cv2.resize(plate.astype(np.float32)/255., TILE_SIZE, interpolation=cv2.INTER_AREA)
        alpha = tex[..., 3].copy()
        rgb = tex[..., :3]/np.maximum(alpha[..., None], EPS)
        value = rgb @ LUMA
        target = alpha*(.16+.275*value**.75)
        indices = self.choose(target, support=alpha)
        if jaw is not None:
            row, col = jaw
            crop = plate[row.start*CELL_H:row.stop*CELL_H, col.start*CELL_W:col.stop*CELL_W]
            # In the narrow gape, prefer the contour fit used by the earlier shot.
            indices[jaw] = contour_grid(crop, self.atlas, col.stop-col.start, row.stop-row.start,
                                        dollar_percent=40) - 32
        coverage = self.mean(alpha)
        active = indices > 0
        dye = self.mean(tex[..., :3])/np.maximum(coverage[..., None], EPS)*255
        view_value = (dye @ LUMA)/255
        backing = dye*(.51+.24*view_value[..., None]) + [7., 8., 18.]
        stroke = dye*1.23 + np.array([24., 20., 32.]) + view_value[..., None]*[12., 5., 4.]
        backdrop = paper.copy()
        strength = contrast*smooth(coverage/.55)
        if jaw is not None:
            strength[jaw] = contrast*.72*coverage[jaw]
        paper += strength[..., None]*(backing - paper)
        inks = backdrop + contrast*(stroke - backdrop)
        ink[active] = inks[active]
        codes[active] = indices[active]

    def school(self, plate, codes, ink, paper):
        """Print the sardine contours with the silver finish from the retreat shot."""
        x, y, width, height = cv2.boundingRect(plate[..., 3])
        if not width:
            return
        left, top = x // CELL_W, y // CELL_H
        right = (x+width+CELL_W-1) // CELL_W
        bottom = (y+height+CELL_H-1) // CELL_H
        region = np.s_[top:bottom, left:right]
        crop = plate[top*CELL_H:bottom*CELL_H, left*CELL_W:right*CELL_W]
        cols, rows = right-left, bottom-top
        glyphs = contour_grid(crop, self.atlas, cols, rows, dollar_percent=40)
        visible = glyphs != 32
        rgba = crop.astype(np.float32)
        rgba[..., :3] *= rgba[..., 3:] / 255.
        mean = cv2.resize(rgba, (cols, rows), interpolation=cv2.INTER_AREA)[visible]
        coverage = mean[:, 3:] / 255.
        dye = mean[:, :3] / np.maximum(coverage, .001)
        flash = np.clip((dye @ LUMA-138.)/83., 0., 1.)[:, None]
        metal = dye*[.86, 1.03, 1.10] + flash*[35., 18., 4.]
        codes[region][visible] = glyphs[visible]-32
        ink[region][visible] = np.clip(metal*1.16 + flash*[27., 20., 10.], 0., 255.)
        background = paper[region][visible]
        paper[region][visible] += .61*coverage*(metal-background)

    def draw(self, codes, ink, paper):
        opacity = self.drawing[codes].transpose(0, 2, 1, 3).reshape(SCENE_HEIGHT, WIDTH)
        background = cv2.resize(np.clip(paper, 0., 255.).astype(np.uint8),
                                (WIDTH, SCENE_HEIGHT), interpolation=cv2.INTER_LINEAR)
        foreground = cv2.resize(np.clip(ink, 0., 255.).astype(np.uint8),
                                (WIDTH, SCENE_HEIGHT), interpolation=cv2.INTER_NEAREST)
        return np.where((opacity > 0.)[..., None], foreground, background)


def water(field, cam, time, printer):
    w, h = 288, 324
    direction = rays(cam, h, w)
    y, x = np.mgrid[:h, :w].astype(np.float32)
    sy, sx = (y+.5)/h, (x+.5)/w
    distance = (SURFACE_Z-cam.location[2])/np.maximum(direction[..., 2], .07)
    xy = cam.location[:2] + distance[..., None]*direction[..., :2]
    distance += elevation(xy, time, .13)/np.maximum(direction[..., 2], .12)
    xy = cam.location[:2] + distance[..., None]*direction[..., :2]
    wave_normal = facet(xy, time, .105)
    cos_view = np.sum(wave_normal*direction, axis=-1)
    reflect = direction - 2.*cos_view[..., None]*wave_normal
    ray_up, facing = refract(wave_normal)
    sparkle = np.clip(np.sum(ray_up*direction, axis=-1), 0., 1.)**31 * smooth(facing/.26)
    deep = np.exp(-3.2*sy)
    falloff = np.exp(-((sx-.56-.11*sy)/.88)**2)
    base = np.array([6., 26., 100.]) + deep[..., None]*[5., 48., 72.]
    base += (falloff*np.exp(-((sy-.29)/.48)**2))[..., None]*[5., 38., 63.]
    base += (1-sx)[..., None]*np.array([3., 0., 11.])
    raw_edge = (_measured_edge(time, sx)*HEIGHT-(HEIGHT-SCENE_HEIGHT)/2)/SCENE_HEIGHT
    edge = np.logaddexp(0., raw_edge/.025)*.025
    edge -= .45*elevation(xy, time, .18)*np.exp(-((sy-edge)/.10)**2)
    under = (sy-edge)
    surface = smooth(.56-under/.093) * smooth((direction[..., 2]-.075)/.069)
    wash = np.exp(-((under-.041)/.14)**2)*.55
    base += wash[..., None]*[1., 19., 21.]
    beam = cv2.resize(field.scatter(cam), (w, h), interpolation=cv2.INTER_LINEAR)
    airlight = cv2.GaussianBlur(beam, (0, 0), 11., 1.2)
    fine = beam-airlight
    beam = np.clip(.70*airlight + 3.12*np.maximum(fine, 0.) + 1.86*np.minimum(fine, 0.), 0., 1.45)
    beam *= (.20 + .80*smooth((under+.035)/.17))*(.96-.30*sy)
    crest = np.exp(-((reflect[..., 2]+.22)/.090)**2)
    lip = np.exp(-((reflect[..., 2]+.155)/.029)**2)
    ripple = np.clip(.35 + 2.5*(wave_normal[..., 0]-.7*wave_normal[..., 1]), 0., 1.)
    clarity = np.exp(-.083*distance)
    glass = np.array([10., 39., 115.])+ripple[..., None]*[9., 40., 82.]
    glass += (crest*clarity)[..., None]*[16., 38., 56.]
    glass += (lip*clarity)[..., None]*[30., 64., 75.]
    bent = np.exp(-((reflect[..., 2]+.21)/.066)**2)
    warm_ripple = bent * smooth((wave_normal[..., 0]-.10)/.17) * clarity
    glass += warm_ripple[..., None]*[81., 39., 21.]
    glass += (sparkle*np.exp(-.038*distance))[..., None]*[170., 112., 69.]
    shaft = beam[..., None] * [46., 105., 122.]
    rgb = (base+shaft)*(1-surface[..., None])+glass*surface[..., None]
    micro = .5+.5*np.sin(24.8*sx + 31.5*sy + 1.9*np.sin(9.3*sx-28.5*sy))
    grain = .5+.5*np.cos(273.*sx - 313.*sy + 3.5*np.sin(18.*sy+29.*sx))
    # Volumetric strokes carry the same caustic field as the paper. Surface
    # strokes get an oriented higher-frequency target from the wave facets.
    tone = .004 + .046*micro**3*grain**2 + .082*beam + .016*(1-sy)
    tone = (1-surface)*tone + surface*(.014+.16*crest+.20*lip+.25*sparkle+.08*ripple)
    sample = lambda im: cv2.resize(im.astype(np.float32), TILE_SIZE, interpolation=cv2.INTER_LINEAR)
    paper = printer.mean(sample(rgb))
    codes = printer.choose(sample(tone))
    scatter_ink = np.stack((18+38*beam, 39+51*beam, 73+35*beam), axis=-1)
    glint_ink = (np.array([40., 57., 76.]) + sparkle[..., None]*[122., 83., 41.]
                  + (crest+lip)[..., None]*[23., 31., 32.])
    ink = paper + printer.mean(sample((1-surface[..., None])*scatter_ink+surface[..., None]*glint_ink))
    return codes, ink, paper


def jaw_cells(pose, cam):
    if pose.jaw_open <= .04:
        return None
    upper, lower = pose.spine.deform(np.stack((UPPER_LIP, LANDMARKS['jaw'])))
    vertices = np.stack((JAW_HINGE, upper, _lower_jaw(lower, pose.jaw_open)))
    corners = cam.body_projection(pose)(vertices) / [CELL_W, CELL_H]
    left, top = np.maximum(np.floor(corners.min(axis=0)).astype(int), 0)
    right, bottom = np.minimum(np.floor(corners.max(axis=0)).astype(int)+1, [COLS, ROWS])
    if left >= right or top >= bottom:
        return None
    return np.s_[top:bottom,left:right]


def scene_cells(pose, cam, passing, events, printer):
    field = RefractedLight(pose.t)
    codes, ink, paper = water(field, cam, pose.t, printer)
    layers = []
    plate = np.zeros((SCENE_HEIGHT, WIDTH, 4), np.uint8)
    material = lambda *args: field.material(*args, pose, cam)
    paint_body(plate, phase=pose.phase, amplitude=pose.amplitude, turn_bend=pose.bend,
               jaw_open=pose.jaw_open, spine=pose.spine, pectoral=pose.pectoral,
               depth_axes=pose.axes @ unit(cam.location-pose.center),
               project=cam.body_projection(pose), material=material)
    main_depth = (pose.center-cam.location) @ cam.look
    layers.append((main_depth, plate, 1.))
    if passing is not None:
        ray = passing.center-cam.location
        depth = ray @ cam.look
        contrast = .77*smooth((6.72-np.linalg.norm(ray)*METRES_PER_LENGTH)/2.05)
        if depth > PASSER_LENGTH and contrast > .008:
            xy = cam.project(passing.center)
            margin = .72*PASSER_LENGTH*cam.focal/(depth-.55*PASSER_LENGTH)
            if np.all(xy >= -margin) and np.all(xy <= np.array([WIDTH, SCENE_HEIGHT])+margin):
                plate = np.zeros_like(plate)
                projection = lambda local: cam.project(passing.center+PASSER_LENGTH*(local @ passing.axes))
                paint_body(plate, spine=passing.spine, pectoral=(.18, .13, .12, .03),
                           depth_axes=passing.axes @ unit(cam.location-passing.center), project=projection)
                plate[..., :3] = plate[..., :3]*np.array([.37, .55, .86])
                layers.append((depth, plate, contrast))

    direction = unit(pose.velocity)
    lengths = pose.lengths.copy()
    if pose.prey >= 0:
        direction[pose.prey] = pose.prey_axis
        lengths[pose.prey] *= pose.remaining
    xy = cam.project(pose.school)
    spanned = cam.project(pose.school+direction*lengths[:, None]/2) - cam.project(pose.school-direction*lengths[:, None]/2)
    lengths = norm(spanned)[:, 0]
    direction_2d = unit(spanned)
    eye = unit(cam.location-pose.school)
    lighting = normalize(eye + [-.24, .10, .96])
    side = unit(np.cross(direction, [0., 0., 1.]))
    glint = np.abs(np.sum(lighting*side, axis=1))**4
    light = .46+.54*glint
    if pose.prey >= 0 and pose.remaining > 0.:
        light[pose.prey] = .86+.14*glint[pose.prey]
    if pose.caught >= 0:
        light[pose.caught] = 1.
    reflection = 1.7*np.clip((light-.32)/.68, 0., 1.)**1.15
    depths = (pose.school-cam.location) @ cam.look
    flutter = struggle(pose, events)

    def shoal(front, back):
        ids = np.flatnonzero((depths < back) & (depths >= front) & (lengths > 0))
        ids = ids[np.argsort(-depths[ids], kind="stable")]
        plate = np.zeros((SCENE_HEIGHT, WIDTH, 4), np.uint8)
        for i in ids:
            if flutter is not None and i == pose.caught:
                draw_flutter(plate, flutter, cam)
            else:
                draw_fish(plate, xy[i]/FISH_SCALE, direction_2d[i], lengths[i]/FISH_SCALE,
                          reflection[i], pose.fish_phase[i])
        printer.school(plate, codes, ink, paper)

    main_plate = layers[0][1]
    back = np.inf
    for depth, plate, contrast in sorted(layers, key=lambda l: l[0], reverse=True):
        shoal(depth, back)
        jaw = jaw_cells(pose, cam) if plate is main_plate else None
        printer.layer(plate, codes, ink, paper, contrast=contrast, jaw=jaw)
        back = depth
    shoal(-np.inf, back)
    return codes, ink, paper, main_plate


def render_frame(pose, cam, passing, events, printer):
    codes, ink, paper, main_plate = scene_cells(pose, cam, passing, events, printer)
    print_rgb = printer.draw(codes, ink, paper)
    # A low-opacity backing keeps the subcell bill continuous in difficult
    # edge cells. Its luminance stays under the lit typographic strokes.
    thin = (main_plate[..., 3] > 0) & (np.max(print_rgb[..., :2], axis=-1) < 114)
    print_rgb[thin] = np.clip(.82*print_rgb[thin] + .18*main_plate[..., :3][thin], 0, 255)
    image = np.concatenate((print_rgb, panel(pose, events)), axis=0)
    return cv2.resize(image, OUTPUT_SIZE, interpolation=cv2.INTER_AREA)
