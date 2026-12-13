"""Render a single camera view of the breach as a grid of inked ASCII cells."""

import cv2
import numpy as np

from .glyphs import glyph_atlas, mono_font, shark_fill
from .raster import rasterizer
from .model import DEPTH, LOCAL_STATIONS, WIDTH as HULL_WIDTH, Model, State
from .water import Water

from .timing import FPS, PLAYBACK_RATE, VIDEO_DURATION

COLS, ROWS = 90, 72
CW, CH = 12, 18
SUB = 3
SW, SH = COLS * SUB, ROWS * SUB
FRAME_H = 1920
EYE = np.array([0.28, 0.83, 0.49])
EYE /= np.linalg.norm(EYE)
RIGHT = np.cross([0.0, 0.0, 1.0], EYE)
RIGHT /= np.linalg.norm(RIGHT)
UP = np.cross(EYE, RIGHT)
LIGHT = np.array([-0.31, -0.65, 0.69])
LIGHT /= np.linalg.norm(LIGHT)
WIDTH = 14.4
ASPECT = ROWS * CH / (COLS * CW)


def companion(t):
    # A neutrally buoyant whale coasts horizontally. Quadratic drag gives
    # v = v0/(1+k*v0*t). Only the end of this pass is in the camera frame.
    v0, k = 1.4, 0.01
    speed = v0 / (1 + k * v0 * t)
    x = -7.2 + np.log1p(k * v0 * t) / k
    return State(
        np.array([x, 15.2, -2.1]),
        np.array([speed, 0, 0]),
        0.0,
        0.08,
        0.4,
        1.0,
        0.0,
        0.0,
    )


def dot(vectors, direction):
    return np.einsum("...i,i->...", vectors, direction)


def unit(vectors):
    return vectors / np.maximum(np.linalg.norm(vectors, axis=-1, keepdims=True), 1.0e-8)


def chars(ramp, value):
    codes = np.frombuffer(ramp.encode("ascii"), np.uint8)
    return codes[np.clip((value * len(codes)).astype(int), 0, len(codes) - 1)]


class View:
    def __init__(self, printing="contour", *, model=None, water_response=None):
        self.printing = printing
        self.whale = model if model is not None else Model(duration=VIDEO_DURATION * PLAYBACK_RATE)
        self.water, self.first_water = Water(response=water_response), Water(seed=19)
        self.articulated = water_response is not None
        self.raster = rasterizer()
        rows, cols = np.indices((SH, SW))
        u = (cols + 0.5) / SW - 0.5
        v = (0.51 - (rows + 0.5) / SH) * ASPECT
        self.u, self.v = u[..., None], v[..., None]
        self.orient(EYE, RIGHT, UP)
        # Reference grade, sampled away from the whale and foam.
        bands = np.array([[119.0, 130, 144], [34, 69, 94], [5, 15, 30]])
        screen_y = (rows + 0.5) / SH
        self.sea_color = np.stack(
            [np.interp(screen_y, [0.06, 0.50, 0.95], c) for c in bands.T], axis=-1
        )
        self.sea_y = screen_y
        self.coverage = None
        font = mono_font(18, bold=True)
        self.atlas = glyph_atlas(font, CW, CH)
        self.codes = np.flatnonzero(self.atlas[:95].any(axis=(1, 2)))
        self.codes = np.r_[0, self.codes]
        self.glyphs = np.stack(
            [
                cv2.resize(
                    self.atlas[i], (SUB, SUB), interpolation=cv2.INTER_AREA
                ).ravel()
                for i in self.codes
            ]
        )
        self.density = self.glyphs.mean(axis=1)
        self.strength = np.square(self.glyphs).sum(axis=1)
        self.ink_codes = np.isin(
            self.codes + 32, np.frombuffer(b" .,:;/\\|ilI-_=+oxcsOS%#@$", "uint8")
        )
        rng = np.random.default_rng(48)
        self.fit_bias = rng.uniform(0, 0.010, (ROWS * COLS, len(self.codes))).astype(
            np.float32
        )
        self.camera_width = WIDTH
        self.camera_speed = 0.0
        self.impact_focus = None
        self.aim = np.array([-5.0, 6.65, 0.30])
        self.aim_speed = np.zeros(3)
        self.skin_water = np.ones(len(self.whale.local))
        first = self.whale.faces.min(axis=1)
        last = self.whale.faces.max(axis=1)
        self.body_faces = last < min(strip.start for strip in self.whale.fin_strips.values())
        if self.water.response.hull_carry:
            centers = LOCAL_STATIONS
            local = self.whale.local[:last[self.body_faces].max()+1]
            x, y, z = local.T
            self.skin_station = np.interp(x, centers[:, 0], np.arange(len(centers)))
            w = np.interp(x, centers[:, 0], HULL_WIDTH)
            d = np.interp(x, centers[:, 0], DEPTH)
            origin = np.interp(x, centers[:, 0], centers[:, 2])
            self.skin_azimuth = np.mod(np.arctan2((z-origin)/d, y/w), 2*np.pi)
        self.hero_surface = np.ones(len(first), np.uint8)
        for label, strip in enumerate(self.whale.fin_strips.values(), 3):
            self.hero_surface[(first >= strip.start) & (last < strip.stop)] = label
        self.pectoral_faces = self.hero_surface > 2
        self.fluke_faces = np.zeros(len(first), dtype=bool)
        if self.whale.entry_tail_recoil:
            for strip in self.whale.fluke_strips:
                self.fluke_faces |= (first >= strip.start) & (last < strip.stop)

    def orient(self, eye, right, up):
        self.eye, self.right, self.up = eye, right, up
        self.half = unit(LIGHT + eye)
        self.grid = self.u * right + self.v * up

    def advance_water(self, t, st, fst, dt):
        body_span = None
        if self.articulated:
            right, left = self.whale.shoulder_roots(st)
            body_span = left - right
        self.water.advance(
            t, *self.whale.sections(st), flipper_edges=self.whale.flipper_edges(st),
            fluke=(self.whale.fluke_centers(st), self.whale.thrust_vector(st)),
            body_span=body_span,
            section_axes=(self.whale.section_axes(st) if self.water.response.elliptic_sections else None),
        )
        skin, _, _ = self.whale.mesh(st)
        if fst is not None:
            points, rad = self.whale.sections(fst)
            self.first_water.advance(t, points, rad)
        sea = self.water.height(skin[:, 0], skin[:, 1])
        # Skin carries an aerated film as it rises. Film drains in air.
        self.skin_water *= np.exp(-dt / 0.25)
        self.skin_water[skin[:, 2] < sea] = 1
        return skin

    def step(self, i):
        t = i * PLAYBACK_RATE / FPS
        st = self.whale.state(t)
        fst = companion(t)
        skin = self.advance_water(t, st, fst, PLAYBACK_RATE / FPS)
        # The drone operator retargets the leading shoulder. The camera then
        # follows at surface level and holds the landing as the animal dives.
        target = np.array([min(st.pos[0] + 0.35, 7.7), 0.50, 0.65])
        if i:
            dt = PLAYBACK_RATE / FPS
            # The operator follows the material front into the impact.
            # Use the actual sheet as it grows and hold on the last wake.
            drops, _ = self.water.spray(include_film=False)
            vertices, faces, _ = self.water.splash_mesh()
            material = vertices[np.unique(faces)] if len(faces) else drops
            paths, velocity, widths, _ = self.water.jets()
            visible_jets = widths > 0.09
            jets = paths[visible_jets]
            lead = jets + 0.16 * velocity[visible_jets]
            if len(jets):
                material = np.concatenate((material, jets))
            descending = st.vel[2] < 0
            exposed = skin[skin[:, 2] >= -0.50] if descending else skin[:0]
            bounds = np.concatenate((material, exposed[::9], lead))
            if len(faces) > 80 or len(jets) > 30:
                center = np.median(material, axis=0)
                self.impact_focus = np.array([center[0], center[1], 0.8])
            if self.impact_focus is not None:
                target = self.impact_focus.copy()
            elif descending:
                target[0] = st.pos[0] + 0.20 * st.vel[0] + 0.42
            span = 0.0
            if len(bounds):
                left, right = np.percentile(dot(bounds - target, RIGHT), [0.30, 98.85])
                target += 0.50 * (left + right) * RIGHT
                span = right - left
            stiffness = 60 if descending else 46
            self.aim_speed += (
                stiffness * (target - self.aim)
                - 2 * np.sqrt(stiffness) * self.aim_speed
            ) * dt
            self.aim += self.aim_speed * dt
            # Give the breaking edge room as the flank approaches contact.
            retreat = 2.3 * np.clip(-st.vel[2] / 2.0, 0, 1) * (1 - st.wet)
            width = max(WIDTH + retreat, min(27.5, 1.32 * span))
            self.camera_speed += (
                30 * (width - self.camera_width) - 10.95 * self.camera_speed
            ) * dt
            self.camera_width += self.camera_speed * dt
        return st, fst

    def project(self, points):
        p = points - self.aim
        return np.stack(
            (
                (0.5 + dot(p, self.right) / self.camera_width) * SW,
                (0.51 - dot(p, self.up) / (ASPECT * self.camera_width)) * SH,
                64 + dot(p, self.eye),
            ),
            axis=-1,
        )

    def animals(self, states):
        depth = np.zeros((SH, SW), np.float32)
        color = np.zeros((SH, SW, 3), np.uint8)
        labels = np.zeros((SH, SW), np.uint8)
        coat = None
        for index, state in enumerate(states, 1):
            vertices, faces, pigment = self.whale.mesh(state)
            tri = vertices[faces]
            n = unit(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]))
            diffuse = np.maximum(dot(n, LIGHT), 0)
            glint = np.maximum(dot(n, self.half), 0) ** 16
            rim = (1 - np.abs(dot(n, self.eye)).clip(0, 1)) ** 2
            light = 0.66 + 0.69 * diffuse
            if index == 1:
                face_center = tri.mean(axis=1)
                above = face_center[:, 2] - self.water.height(*face_center[:, :2].T)
                luma = dot(pigment, [0.2126, 0.7152, 0.0722])
                dark_skin = self.body_faces * np.clip((180 - luma) / 55, 0, 1)
                # Keep enough light on the small fluke for the same glyph ramp
                # that prints the flank to resolve its surface.
                dark_skin[self.fluke_faces] = .40
                airborne = np.clip(above / 0.32, 0, 1) * dark_skin
                pigment = pigment * (1 - airborne[:, None] * [0.88, 0.87, 0.85])
                glint = glint * (1 - 0.28 * airborne)
                rim = rim * (1 - 0.86 * airborne * (1 - rim**3))
            rgb = (
                pigment * light[:, None]
                + glint[:, None] * [111, 95, 69]
                + rim[:, None] * [61, 75, 81]
            )
            if index == 1:
                # The sea gives the underside of the black flank a faint fill.
                reflected = airborne * np.maximum(-n[:, 2], 0)
                rgb += reflected[:, None] * [14, 23, 30]
                film = self.skin_water[faces].mean(axis=1)
                local = self.whale.local[faces].mean(axis=1)
                runnels = np.sin(15 * local[:, 1] + 6 * local[:, 2]) ** 2
                wet_light = (1 - airborne) * (0.52 + 0.48 * runnels) + airborne * 0.43 * runnels**4
                # The narrow blade carries a thinner coating than the hull.
                wet_light[self.pectoral_faces] *= 0.38
                wet_light[self.fluke_faces] *= 0.24
                film *= np.clip(above / 0.35, 0, 1) * wet_light
                rgb += 0.96 * film[:, None] * ([239, 240, 239] - rgb)
                if self.water.response.hull_carry:
                    opacity = self.water.hull_film(self.skin_station, self.skin_azimuth)
                    indices = faces[self.body_faces]
                    wet_faces = opacity[indices].mean(axis=1)
                    active = wet_faces > .016
                    coat = vertices, indices[active], wet_faces[active]
            xyz = np.ascontiguousarray(self.project(vertices)[faces], np.float32)
            self.raster(
                xyz,
                np.clip(rgb, 0, 255).astype(np.uint8),
                self.hero_surface if index == 1 else np.full(len(faces), index, np.uint8),
                len(faces),
                SW,
                SH,
                depth,
                color,
                labels,
            )
        # Cast the exposed sections of the breaching whale onto the water.
        vertices, faces, _ = self.whale.mesh(states[0])
        exposed = faces[np.min(vertices[faces, 2], axis=1) > 0]
        shadow_img = np.zeros_like(color)
        shadow_mask = np.zeros_like(labels)
        if len(exposed):
            foot = vertices - vertices[:, 2:3] / LIGHT[2] * LIGHT
            screen = np.ascontiguousarray(self.project(foot)[exposed], np.float32)
            self.raster(
                screen,
                np.ones((len(exposed), 3), np.uint8),
                np.ones(len(exposed), np.uint8),
                len(exposed),
                SW,
                SH,
                np.zeros_like(depth),
                shadow_img,
                shadow_mask,
            )
        return (
            depth,
            color,
            labels,
            cv2.GaussianBlur(shadow_mask.astype(float), (0, 0), 2.1),
            coat,
        )

    def frame(self, states, *, capture=False, terminal=False):
        grid = self.grid * self.camera_width
        rays = grid + self.aim
        eye = self.eye
        surface = rays - rays[..., 2:3] / eye[2] * eye
        x, y = surface[..., 0], surface[..., 1]
        h = self.water.height(x, y) + self.first_water.disturbance(x, y)
        x = x + h * eye[0] / eye[2]
        y = y + h * eye[1] / eye[2]
        h, n, foam = self.water.sample(x, y)
        old_h, old_grad, old_foam = self.first_water.wake(x, y)
        h += old_h
        n = unit(n / n[..., 2:3] - old_grad)
        foam = 1 - (1 - foam) * (1 - old_foam)
        surface_d = 64 + (h - rays[..., 2]) / eye[2]
        dense_water = self.water.response.whitewater
        # Ocean glints come from patches whose slope reflects the sky.
        to_camera = unit(52 * eye - grid)
        reflected = 2 * np.sum(n * to_camera, axis=-1)[..., None] * n - to_camera
        sky = np.clip((0.95 - reflected[..., 2]) * 1.12, 0, 1)
        halfway = unit(to_camera + LIGHT)
        gloss = np.maximum(np.sum(n * halfway, axis=-1), 0) ** 38
        shimmer = 0.92 * sky + 0.41 * gloss - 0.26
        ambient = np.clip(self.sea_color + shimmer[..., None] * [54, 65, 76], 0, 255)
        froth = np.clip(foam**0.65 * (0.89 + 0.16 * gloss), 0, 1)
        foam_color = np.array([220, 223, 228]) + dense_water * np.array([18, 16, 14])
        sea = ambient * (1 - froth[..., None]) + froth[..., None] * foam_color
        depth, skin, body_id, shadow, coat = self.animals(states)
        sea *= 1 - 0.34 * shadow[..., None] * (1 - froth[..., None])
        body = body_id != 0
        hero = body & (body_id != 2)
        gap = (depth - surface_d) * eye[2]
        path = np.maximum(-gap, 0)
        clarity = (
            np.exp(-0.31 * path - 0.42 * np.maximum(path - 1.15, 0)) * (1 - froth) ** 2
        )
        clarity = np.where(gap >= 0, 1.0, clarity)
        vis = body & (clarity > 0.055)
        clarity = clarity[..., None]
        # Blue-green transmission saturates the pale flippers just underwater.
        wet = np.clip(-gap * 1.25, 0, 1)[..., None]
        tint = skin * (1 - wet * np.array([0.78, 0.13, 0.20])) + wet * [0, 29, 23]
        ink = np.where(vis[..., None], sea * (1 - clarity) + tint * clarity, sea)
        wake = self.project_fluke_wake(surface_d, depth)
        ink += wake[..., None] * ([44, 125, 133] - ink)
        waterline = np.exp(-((gap / 0.17) ** 2)) * body * np.maximum(froth, 0.12)
        ink += waterline[..., None] * ([225, 242, 233] - ink)
        film = self.water.veil_mesh()
        sheet = self.water.splash_mesh()
        runoff = self.water.runoff_mesh()
        fan = self.water.bow_fan_mesh()
        haze = np.zeros_like(froth)
        rim = np.zeros_like(froth)
        impact = haze
        exit_water = haze
        for mesh, color, extinction, edge_reflection in (
            (coat, [225, 235, 235], 1.65, .25),
            (runoff, [235, 240, 240], 1.18, .60),
            (film, [205, 223, 229], .88, .83) if runoff is not None
            else (film, [205, 223, 229], .31, .58),
            (sheet, [242, 243, 245], 1.55, 1.0),
            (fan, [233, 238, 241], 1.18, .78),
        ):
            if mesh is None:
                continue
            alpha = self.project_water(mesh, surface_d, depth - .015 if mesh is coat else depth)
            alpha = -np.expm1(-alpha * extinction * 2.6)
            if mesh is sheet or mesh is fan:
                impact = 1 - (1 - impact) * (1 - alpha)
            else:
                exit_water = 1 - (1 - exit_water) * (1 - alpha)
            dy, dx = np.gradient(alpha)
            lip = np.clip(2.0 * np.hypot(dx, dy), 0, 0.72) * (alpha > 0.075) * edge_reflection
            rim = np.maximum(rim, lip)
            ink += alpha[..., None] * (color - ink)
            haze = 1 - (1 - haze) * (1 - alpha)
        # Depth-tested spray: many sub-cell droplets form a dense falling sheet.
        accum = np.zeros((SH, SW))
        for water in (self.first_water, self.water):
            pts, radius = water.spray(include_film=False)
            p = self.project(pts)
            col, row = np.floor(p[:, :2]).astype(int).T
            ok = (col >= 0) & (col < SW) & (row >= 0) & (row < SH)
            col, row = col[ok], row[ok]
            front = p[ok, 2] >= np.maximum(surface_d[row, col] - 0.08, depth[row, col])
            np.add.at(accum, (row[front], col[front]), radius[ok][front] * 12)
        # Each marker represents a small cluster. Its projected scattering
        # footprint softens isolated droplets and joins the dense basal plume.
        cloud = cv2.GaussianBlur(accum, (0, 0), 0.94)
        spray = -np.expm1(-(0.70 * accum + 1.15 * cloud))
        ink += spray[..., None] * (np.array([218, 239, 250]) - ink)
        ink += rim[..., None] * ([249, 253, 255] - ink)
        # Aerated patches catch broad light where the falling sheet meets
        # the displaced surface. Flow and surface normals break up the white.
        backlight = np.clip(0.38 + 1.4 * dot(n - [0.0, 0.0, 1.0], LIGHT), 0.06, 0.86)
        bubbles = froth**1.4 * np.clip(1.1 * haze + 0.82 * spray, 0, 1) * backlight
        ink += bubbles[..., None] * ([252, 252, 252] - ink)
        haze = np.maximum(np.clip(haze * 0.84 + 1.75 * bubbles, 0, 1), rim)
        surf = np.maximum(spray, haze)
        scattering = np.clip(0.52 * surf + 1.65 * bubbles + 0.30 * rim, 0, 0.9)
        ink += scattering[..., None] * ([244, 246, 248] - ink)
        front_water = np.maximum(depth, surface_d)
        tau = self.project_mist(front_water)
        mist = -np.expm1(-((0.092 + .042*dense_water) * tau + 0.0028 * tau * tau))
        volume = np.log1p(tau).astype(np.float32)
        dy, dx = np.gradient(cv2.GaussianBlur(volume, (0, 0), 1.7))
        lobes = np.tanh((3.5 + 1.1*dense_water) * dy + (2.25 + .60*dense_water) * dx)
        upper_tau = np.roll(volume, 11, axis=0)
        upper_tau[:11] = 0
        shade = np.clip(
            (.29 + .11*dense_water)*lobes - .12*np.maximum(upper_tau - volume, 0) - .021*volume,
            -0.46,
            0.22,
        )
        cloud_base = np.array([209, 212, 216]) + dense_water * np.array([28, 26, 22])
        cloud = np.clip(cloud_base + shade[..., None] * [161, 162, 165], 0, 249)
        # Light entering the dense spray is attenuated before it reaches
        # the core. The coherent foreground tongues stay lit by the sky.
        extinction = -np.expm1(-0.12 * tau)
        cloud -= extinction[..., None] * (np.array([56, 48, 38]) - dense_water * np.array([31, 25, 17]))
        cloud += (haze > 0.38)[..., None] * [6, 6, 5]
        # Beer's law makes the cloud replace the light from the whale where
        # a large amount of water crosses the ray. Thin edges stay transparent.
        ink += mist[..., None] * (cloud - ink)
        jet_alpha, flow_axis = self.project_jets(front_water)
        if dense_water:
            jet_alpha *= np.exp(-.18*dense_water*tau)
        # The lit shoulder and shadowed flank of a water tongue should still
        # differ when the opaque run-up behind it is already bright.
        jet_dy, jet_dx = np.gradient(jet_alpha)
        stream_light = np.clip(0.72 + 2.05 * jet_dy + 0.65 * jet_dx, 0, 1)
        jet_color = np.array([117.0, 139, 159]) + stream_light[..., None] * [137, 113, 94]
        ink += jet_alpha[..., None] * (jet_color - ink)
        airborne = 1 - (1 - haze) * (1 - mist) * (1 - spray) * (1 - jet_alpha)
        coverage = 1 - (1 - airborne) * (1 - froth * np.clip(0.5 - gap / 0.24, 0, 1))
        subject = hero & (gap > -0.12)
        self.coverage = (
            int(subject.sum()),
            float(coverage[subject].mean()) if subject.any() else 0.0,
            int(np.sum(subject & (coverage > 0.8))),
        )
        white_water = np.maximum(mist, froth)
        image = self.print_grid(
            ink,
            ambient,
            froth,
            clarity[..., 0] * body * (1 - airborne),
            airborne,
            gloss,
            (jet_alpha, flow_axis),
            skin,
            hero * np.clip(gap / 0.25, 0, 1) * (1 - coverage),
            dense_water * white_water,
            terminal=terminal,
        )
        if capture:
            impact = 1 - (1 - impact) * (1 - mist) * (1 - jet_alpha)
            return image, dict(labels=body_id, gap=gap, coverage=coverage, spray=airborne,
                               jets=jet_alpha, skin=skin, foam=froth, impact=impact,
                               runoff=exit_water,
                               water_light=dot(ink, [0.2126, 0.7152, 0.0722])/255)
        return image

    def project_fluke_wake(self, surface, depth):
        points, velocity, strength = self.water.fluke_wake()
        # Samples along each parcel's motion leave a short refracted trace.
        offsets = np.linspace(0, 0.16, 5)
        trail = points[:, None] - offsets[None, :, None] * velocity[:, None]
        screen = self.project(trail.reshape(-1, 3))
        x, y = np.floor(screen[:, :2]).astype(int).T
        inside = (x >= 0) & (x < SW) & (y >= 0) & (y < SH)
        x, y = x[inside], y[inside]
        z = screen[inside, 2]
        path = (surface[y, x] - z) * self.eye[2]
        visible = (path > 0) & (z > depth[y, x])
        amount = np.repeat(strength, len(offsets))[inside] * np.exp(-0.44 * np.maximum(path, 0))
        wake = np.zeros_like(surface)
        np.add.at(wake, (y[visible], x[visible]), amount[visible])
        return -np.expm1(-0.9 * cv2.GaussianBlur(wake, (0, 0), 1.1))

    def project_mist(self, depth):
        optical_depth = np.zeros((SH, SW))
        xyz, radius, opacity = self.water.mist()
        for (cx, cy, z), sigma_depth, peak in zip(self.project(xyz), radius, opacity):
            sx = sigma_depth * SW / self.camera_width
            sy = sigma_depth * SH / (self.camera_width * ASPECT)
            lo = np.maximum(
                (0, 0), np.floor([cx - 2.6 * sx, cy - 2.6 * sy]).astype(int)
            )
            hi = np.minimum(
                (SW, SH), np.ceil([cx + 2.6 * sx, cy + 2.6 * sy]).astype(int)
            )
            x0, y0 = lo
            x1, y1 = hi
            if x1 <= x0 or y1 <= y0:
                continue
            y, x = np.ogrid[y0:y1, x0:x1]
            profile = np.exp(
                -0.5
                * (
                    (x + 0.5 - cx) ** 2 / max(0.05, sx * sx)
                    + (y + 0.5 - cy) ** 2 / max(0.05, sy * sy)
                )
            )
            front = 0.5 + 0.5 * np.tanh(0.83 * (z - depth[y0:y1, x0:x1]) / sigma_depth)
            optical_depth[y0:y1, x0:x1] += peak * profile * front
        return optical_depth

    def project_jets(self, depth):
        positions, velocities, radii, tau = self.water.jets()
        layer = np.zeros((SH, SW, 3), np.uint8)
        j, k = radii.shape
        if j == 0 or k < 2:
            return layer[..., 0] / 255, layer[..., 1]
        points = self.project(positions.reshape(-1, 3)).reshape(j, k, 3)
        projected_velocity = np.stack(
            (dot(velocities, self.right), -dot(velocities, self.up)), axis=-1
        )
        chord = np.diff(points[..., :2], axis=1)
        tangent = np.gradient(points[..., :2], axis=1)
        tangent = np.where(
            (np.linalg.norm(tangent, axis=-1) < 0.15)[..., None],
            projected_velocity,
            tangent,
        )
        norm = np.linalg.norm(tangent, axis=-1, keepdims=True)
        perpendicular = np.stack(
            (-tangent[..., 1], tangent[..., 0]), axis=-1
        ) / np.maximum(norm, 0.04)
        offsets = (
            radii[..., None]
            * perpendicular
            * [SW / self.camera_width, SH / (ASPECT * self.camera_width)]
        )
        strip = np.repeat(points[..., None, :], 4, axis=2)
        strip[..., :2] += (
            offsets[..., None, :] * np.array([-1.1, -0.45, 0.45, 1.1])[:, None]
        )
        strip[..., 2] += radii[..., None] * [0.0, 0.88, 0.88, 0.0]
        a = np.arange(j * k * 4).reshape(j, k, 4)[:, :-1, :-1]
        faces = np.stack((a, a + 1, a + 4, a + 1, a + 5, a + 4), axis=-1).reshape(
            j, k - 1, 3, 2, 3
        )
        live = (
            (radii[:, :-1] > 0)
            & (radii[:, 1:] > 0)
            & (np.linalg.norm(chord, axis=-1) < SW / self.camera_width * 2.7)
        )
        triangles = np.ascontiguousarray(
            strip.reshape(-1, 3)[faces[live].reshape(-1, 3)], np.float32
        )
        opacity = -np.expm1(-0.82 * np.minimum(tau[:, :-1], tau[:, 1:])[live])
        dx, dy = chord[live].T
        axis = np.where(
            abs(dx) > 2.4 * abs(dy),
            ord("-"),
            np.where(
                abs(dy) > 2.4 * abs(dx), ord("|"), np.where(dx * dy < 0, ord("/"), 92)
            ),
        )
        rgb = np.dstack(
            (
                255 * opacity[:, None] * [0.42, 1.0, 0.42],
                np.broadcast_to(axis[:, None], (len(axis), 3)),
                np.zeros((len(axis), 3)),
            )
        )
        colors = np.repeat(rgb.reshape(-1, 3), 2, axis=0).astype(np.uint8)
        self.raster(
            triangles,
            colors,
            np.ones(len(colors), np.uint8),
            len(colors),
            SW,
            SH,
            depth.astype(np.float32).copy(),
            layer,
            np.zeros((SH, SW), np.uint8),
        )
        return layer[..., 0] / 255, layer[..., 1]

    def project_water(self, mesh, surface_d, depth):
        verts, faces, opacity = mesh
        if not len(faces):
            return np.zeros((SH, SW))
        triangles = verts[faces]
        normal = unit(
            np.cross(
                triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
            )
        )
        grazing = 1 - np.abs(dot(normal, self.eye)).clip(0, 1)
        opacity = np.clip(
            opacity * (0.42 + 0.78 * grazing**2 + 0.29 * abs(dot(normal, LIGHT))),
            0,
            0.9,
        )
        veil_depth = np.maximum(surface_d, depth).astype(np.float32)
        veil = np.zeros((SH, SW, 3), np.uint8)
        self.raster(
            np.ascontiguousarray(self.project(verts)[faces], np.float32),
            np.repeat((opacity * 255).astype(np.uint8)[:, None], 3, axis=1),
            np.ones(len(faces), np.uint8),
            len(faces),
            SW,
            SH,
            veil_depth,
            veil,
            np.zeros((SH, SW), np.uint8),
        )
        return veil[..., 0] / 255

    def print_grid(self, ink, sea, froth, animal, spray, gloss, jets, skin, exposed, white_water,
                   *, terminal=False):
        # Each glyph sees nine geometry samples. The base ocean is sparse.
        # Only a glyph can carry a solid highlight.
        lum = dot(ink, [0.20, 0.72, 0.08]) / 255
        sea_lum = dot(sea, [0.20, 0.72, 0.08]) / 255
        local_base = dot(self.sea_color, [0.20, 0.72, 0.08]) / 255
        water = np.clip(
            0.23 - 0.13 * self.sea_y + (sea_lum - local_base) * 2.95 + 0.27 * gloss,
            0,
            0.66,
        )
        whales = np.clip(lum * 1.35 + 0.08, 0, 1)
        tone = water * (1 - animal) + whales * animal
        spray_tone = spray * (0.37 + 0.80 * lum)
        tone = np.maximum(tone, np.maximum(froth * 0.84, spray_tone))
        tone = np.clip(tone, 0, 1).astype(np.float32)
        feature = (np.maximum(np.maximum(animal, froth), spray) > 0.085).astype(
            np.float32
        )
        active = cv2.resize(feature, (COLS, ROWS), interpolation=cv2.INTER_AREA) > 0.01
        patches = (
            tone.reshape(ROWS, SUB, COLS, SUB)
            .transpose(0, 2, 1, 3)
            .reshape(-1, SUB * SUB)
        )
        mean = patches.mean(axis=1)
        if self.printing == "ramp":
            codes = chars(" .,:;ilt/oxsO8#%@M", mean.reshape(ROWS, COLS))
        else:
            # Compare the pattern within each cell. Darkness outside a fin
            # or a thin sheet penalises spilling ink across its silhouette.
            overlap = np.einsum("ij,kj->ik", patches, self.glyphs, optimize=False)
            fit = (self.strength - 2 * overlap) / patches.shape[1]
            goal = mean[:, None] * 0.315
            density = 7.5 * (self.density - goal) ** 2
            loss = fit + density + self.fit_bias
            if self.printing == "contour":
                interior = (patches.max(axis=1) - patches.min(axis=1)) < 0.13
                loss[interior] = density[interior] * 1.65 + self.fit_bias[interior]
                loss[:, ~self.ink_codes] += 0.075
            codes = (self.codes[np.argmin(loss, axis=1)] + 32).reshape(ROWS, COLS)
        if self.printing != "ramp":
            field = mean.reshape(ROWS, COLS)
            codes[~active] = chars("   ..,:~-=+", (field * 1.64)[~active])
            gy, gx = np.gradient(field)
            crest = (~active) & (field > 0.245) & (np.hypot(gx, gy) > 0.09)
            stroke = np.where(
                abs(gy) > 2.1 * abs(gx), ord("~"), np.where(gx * gy > 0, ord("/"), 92)
            )
            codes[crest] = stroke[crest]
        if self.printing == "contour":
            # Use the shark's tone ramp only inside the clear silhouette.
            # Mixed cells retain their contour and water strokes.
            clear_body = cv2.resize(exposed, (COLS, ROWS), interpolation=cv2.INTER_AREA) > 0.94
            skin_light = cv2.cvtColor(skin, cv2.COLOR_RGB2GRAY).astype(np.float32)
            cell_light = cv2.resize(skin_light, (COLS, ROWS), interpolation=cv2.INTER_AREA)
            codes[clear_body] = shark_fill(np.clip((cell_light[clear_body] - 15) / 195, 0, 1)**0.63)
            strength, strokes = jets
            flow = (
                strength.reshape(ROWS, SUB, COLS, SUB)
                .transpose(0, 2, 1, 3)
                .reshape(ROWS, COLS, -1)
            )
            signs = (
                strokes.reshape(ROWS, SUB, COLS, SUB)
                .transpose(0, 2, 1, 3)
                .reshape(ROWS, COLS, -1)
            )
            stroke = np.take_along_axis(
                signs, np.argmax(flow, axis=2)[..., None], axis=2
            )[..., 0]
            # Directional strokes trace the visible rims, leaving dense jet
            # cores to the optical fit.
            light = flow.mean(axis=2)
            edge = (
                (light > 0.09)
                & (light < 0.48)
                & (flow.max(axis=2) > 0.40)
                & (stroke != 0)
            )
            codes[edge] = stroke[edge]
        mask = self.atlas[codes - 32]
        weight = 0.12 + tone**2
        color = cv2.resize(
            (ink * weight[..., None]).astype(np.float32),
            (COLS, ROWS),
            interpolation=cv2.INTER_AREA,
        )
        color /= cv2.resize(weight, (COLS, ROWS), interpolation=cv2.INTER_AREA)[
            ..., None
        ]
        texture = cv2.resize(tone, (COLS, ROWS), interpolation=cv2.INTER_AREA)
        color = np.clip(color * 1.13 + texture[..., None] * [35, 51, 50], 0, 255)
        color[~active] *= 0.980
        backing = sea.astype(np.float32) * 0.69 + [1, 3, 5]
        support = np.maximum(animal * 0.88, np.maximum(spray * 0.87, froth * 0.56))
        backing += (ink - sea * 0.67) * (0.53 * support[..., None])
        # The same foam and spray light the paper under the glyphs where
        # successive droplets overlap and the background is no longer visible.
        backing += (ink - backing) * (.25 * white_water[..., None]**1.45)
        # As in the shark print, the body has its own paper. The weak light
        # between glyphs carries the silhouette without leaking the sea in.
        skin_luma = dot(skin, [0.23, 0.65, 0.12])
        strength = np.clip((skin_luma - 17) / 206, 0, 1)
        skin_paper = skin * (0.09 + 0.37 * strength[..., None]**2)
        skin_paper += (1 - strength[..., None])**2 * [2, 4, 6]
        backing += (skin_paper - backing) * exposed[..., None]
        if terminal:
            base = cv2.resize(backing, (COLS, ROWS), interpolation=cv2.INTER_AREA)
            return codes, np.maximum(color, base), base
        paper = cv2.resize(
            backing,
            (COLS * CW, ROWS * CH),
            interpolation=cv2.INTER_LINEAR,
        )
        base = cv2.resize(paper, (COLS, ROWS), interpolation=cv2.INTER_AREA)
        stroke = mask[..., None] * np.maximum(color - base, 0.0)[:, :, None, None, :]
        stroke = stroke.transpose(0, 2, 1, 3, 4).reshape(ROWS * CH, COLS * CW, 3)
        image = np.zeros((FRAME_H, COLS * CW, 3), np.uint8)
        image[: ROWS * CH] = np.clip(paper + stroke, 0, 255).astype(np.uint8)
        return image
