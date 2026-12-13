"""Gravity waves, hull displacement and spray for the breaching-whale study.

All positions and radii are metres. The interaction patch uses linear deep-water
dispersion. A section skin crossing the local background wave ejects droplets.
The sheet and entrained foam are approximations; see Moalemi et al., JFM (2023),
"Cylinder water entry on a perturbed water surface", figures 12 and 15.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


G = 9.81
# Directional swells and short wind waves. Each component obeys omega² = g*k.
# Surface slopes, rather than a painted noise map, carry the light.
WAVELENGTH = np.array([15.4, 10.8, 6.6, 4.0, 2.75, 1.52, 0.97, 0.71])
AMPLITUDE = np.array([0.22, 0.12, 0.10, 0.055, 0.038, 0.024, 0.013, 0.007])
DIRECTION = np.deg2rad([74, 101, 56, 82, 124, 67, 98, 37])
PHASE = np.array([0.26, 1.51, 4.91, 3.47, 2.27, 5.41, 1.15, 2.78])
WAVENUMBER = 2 * np.pi / WAVELENGTH
KX = WAVENUMBER * np.cos(DIRECTION)
KY = WAVENUMBER * np.sin(DIRECTION)
OMEGA = np.sqrt(G * WAVENUMBER)


@dataclass(frozen=True)
class WaterResponse:
    """Fractions of displaced water and effective speeds for the impact study."""

    film_seconds: float = .45
    ascent_spray: float = 1.
    surface_aeration: float = 1.
    sheet_fraction: float = .16
    jet_fraction: float = .264
    mist_volume: float = 1.
    sheet_speed: float = 1.
    jet_speed: float = 1.
    jet_lift: float = 1.
    elliptic_sections: bool = False
    bow_curtain: bool = False
    skim_retention: float = .35
    rear_runoff: float = 0.
    side_squeeze: float = 0.
    curtain_lift: float = 0.
    flank_outflow: float = 0.
    curtain_drag: float = 0.
    curtain_breakup: float = 0.
    hull_carry: float = 0.
    fin_runoff: float = 0.
    bow_fan: float = 0.
    spray_samples: int = 1
    whitewater: float = 0.
    exit_contact: float = 0.
    break_shallow_jets: bool = False
    connected_impact: bool = False


def section_waterline(centers, axes, level):
    """Intersect oriented ellipse sections with the local horizontal plane."""
    vertical = axes[..., 2]
    extent = np.maximum(np.linalg.norm(vertical, axis=1), 1e-9)
    unit = vertical / extent[:, None]
    ratio = np.clip((level - centers[:, 2]) / extent, -1., 1.)
    transverse = np.stack((-unit[:, 1], unit[:, 0]), axis=1)
    chord = np.sqrt(1. - ratio[:, None]**2) * transverse
    center = ratio[:, None] * unit
    endpoints = np.stack((center - chord, center + chord))
    return ratio, centers + np.einsum("sni,nij->snj", endpoints, axes)


def _contact_discharge(centers, ratio, incoming):
    """Route submerged displacement along the hull to a real opening."""
    wet = np.abs(ratio) < 1.
    if not np.any(wet):
        return np.zeros_like(incoming)
    discharge = np.where(wet, incoming, 0.)
    covered = (ratio >= 1.) & (incoming > 0.)
    if np.any(covered):
        distance = np.linalg.norm(centers[covered, None] - centers[None, wet], axis=2)
        nearest = distance.min(axis=1, keepdims=True)
        weight = np.exp(-(distance-nearest)/.46)
        weight /= weight.sum(axis=1, keepdims=True)
        discharge[wet] += (incoming[covered, None] * weight).sum(axis=0)
    return discharge


def _swell(x, y, t, slopes=False):
    x, y = np.broadcast_arrays(x, y)
    height = np.zeros(x.shape)
    if slopes:
        dx = np.zeros(x.shape)
        dy = np.zeros(x.shape)
    for a, kx, ky, omega, phase in zip(AMPLITUDE, KX, KY, OMEGA, PHASE):
        angle = kx * x + ky * y - omega * t + phase
        height += a * np.sin(angle)
        if slopes:
            cosine = a * np.cos(angle)
            dx += kx * cosine
            dy += ky * cosine
    return (height, dx, dy) if slopes else height


def swell_velocity(points, t):
    """Orbital water velocity about the mean level, decaying with depth."""
    x, y, z = np.moveaxis(np.asarray(points), -1, 0)
    angle = x[..., None] * KX + y[..., None] * KY - OMEGA * t + PHASE
    speed = AMPLITUDE * OMEGA * np.exp(np.minimum(z[..., None], 0) * WAVENUMBER)
    horizontal = speed * np.sin(angle)
    return np.stack(
        (np.sum(horizontal * np.cos(DIRECTION), axis=-1),
         np.sum(horizontal * np.sin(DIRECTION), axis=-1),
         -(speed * np.cos(angle)).sum(axis=-1)), axis=-1,
    )


class _FlukeWake:
    """Advect parcels seeded with the momentum the foil transfers to water."""

    interval = 1 / 30
    mass_flow = 11000.0  # kg/s represented by the three wake parcels
    shares = np.array([.46, .27, .27])

    def __init__(self):
        self.xyz = np.empty((0, 3, 3))
        self.momentum = self.xyz.copy()
        self.age = np.empty(0)
        self.mass = np.empty(0)
        self.pending = np.zeros(3)
        self.elapsed = 0.0
        self.last = None

    def advance(self, t, dt, fluke):
        # Entrain surrounding water. Equal momentum spreads over a growing mass.
        self.age += dt
        keep = self.age < 1.5
        self.age = self.age[keep]
        self.mass = self.mass[keep]
        self.xyz, self.momentum = self.xyz[keep], self.momentum[keep]
        self.xyz += dt * (self.velocity() + swell_velocity(self.xyz, t))
        if fluke is None:
            self.last = None
            return
        points, force_on_whale = fluke
        if self.last is None:
            self.last = force_on_whale
        self.pending -= (self.last + force_on_whale) * (0.5 * dt)
        self.last = force_on_whale
        self.elapsed += dt
        if self.elapsed >= self.interval:
            if np.linalg.norm(self.pending) > 1.0:
                # Spanwise samples share the same net impulse. No spray or
                # foam is created by a fully submerged foil.
                self.xyz = np.concatenate((self.xyz, points[None]))
                self.momentum = np.concatenate(
                    (self.momentum, (self.shares[:, None] * self.pending)[None])
                )
                self.age = np.append(self.age, 0.0)
                self.mass = np.append(self.mass, self.mass_flow * self.elapsed)
            self.pending.fill(0)
            self.elapsed = 0.0

    def velocity(self):
        mass = self.mass * (1 + 3.0 * self.age)
        return self.momentum / (mass[:, None, None] * self.shares[None, :, None])

    def streaks(self):
        velocity = self.velocity()
        speed = np.linalg.norm(velocity, axis=-1)
        strength = np.clip(speed / 3, 0, 1) * np.exp(-2.1 * self.age[:, None])
        return self.xyz.reshape(-1, 3), velocity.reshape(-1, 3), strength.ravel()


class _FlipperFilm:
    """Thin water attached to a submerged edge drains after emergence.

    Each row is one simultaneous line of parcels along both actual leading
    edges. Neighbouring rows still form a film while adjoining parcels remain
    aloft and their spacing has not stretched past the rupture threshold.
    """

    def __init__(self, retention=.45, runoff=0.):
        self.edges = None
        self.retention = retention
        self.runoff = runoff
        self.load = None
        self.age_since_release = 0.0
        self.pos = np.empty((0, 2, 0, 3))
        self.vel = self.pos.copy()
        self.wet = np.empty((0, 2, 0))

    def step(self, edges, sea, dt, height, deposit):
        if edges is None:
            return
        edges = np.asarray(edges, float)
        submerged = edges[..., 2] < sea
        if self.edges is None:
            self.edges = edges.copy()
            self.load = submerged.astype(float)
            self.pos = np.empty((0, *edges.shape))
            self.vel = self.pos.copy()
            self.wet = np.empty((0, *edges.shape[:2]))
            return
        if len(self.wet):
            self.pos += self.vel * dt
            self.pos[..., 2] -= 0.5 * G * dt**2
            self.vel[..., 2] -= G * dt
            self.vel[..., :2] *= np.exp(-0.18 * dt)
            z = self.pos[..., 2]
            surface = height(self.pos[..., 0], self.pos[..., 1])
            hit = (z <= surface) & (self.vel[..., 2] < 0) & (self.wet > 0)
            if np.any(hit):
                deposit(self.pos[hit], self.wet[hit] * 0.16)
            self.wet[hit] = 0.0
            self.wet *= np.exp(-0.85 * dt)
            keep = np.any(self.wet > 0.025, axis=(1, 2))
            self.pos, self.vel, self.wet = (
                self.pos[keep],
                self.vel[keep],
                self.wet[keep],
            )
        # Film forms during immersion and drains from the exposed edge. The
        # initial vertical velocity comes from the moving fin. Gravity then
        # stretches the sheet between water released at different instants.
        decay = 1.0 if self.runoff else np.exp(-dt / self.retention)
        self.load = np.where(submerged, 1.0, self.load * decay)
        self.age_since_release += dt
        exposed = (~submerged) & (self.load > 0.06)
        if self.age_since_release + 1e-8 >= 1 / 32 and np.any(exposed):
            elapsed = min(self.age_since_release, 1 / 32)
            self.age_since_release = 0.0
            motion = (edges - self.edges) / dt
            tangent = np.gradient(edges, axis=1)
            tangent /= np.maximum(np.linalg.norm(tangent, axis=-1, keepdims=True), 1e-8)
            runoff = -1.1 * tangent * tangent[..., 2:3]
            velocity = 0.70 * motion + runoff
            wet = self.load * exposed
            if self.runoff:
                span = np.linspace(0., 1., edges.shape[1])
                # The thin blade slips across the lifted water. Surface
                # pressure sweeps it toward the free end while the rising
                # edge pulls it up. Use the blade span, which keeps the
                # turned-down tip from pushing the entire sheet into the sea.
                chord = edges[:, -1:] - edges[:, :1]
                chord /= np.maximum(np.linalg.norm(chord, axis=-1, keepdims=True), 1e-8)
                lift = np.maximum(0., motion[..., 2])
                sweep = self.runoff * span**2 * np.minimum(1., .31*lift)
                carried = motion * [0.18, .18, .60] + chord * sweep[..., None]
                mix = span**2
                velocity += mix[None, :, None] * (carried - velocity)
                drained = wet * -np.expm1(-elapsed / self.retention)
                self.load -= drained
            # A small slip back from the leading edge separates the falling
            # film from the opaque skin as the flipper travels forward.
            start = edges - (motion - velocity) * elapsed
            self.pos = np.concatenate((self.pos, start[None]), axis=0)
            self.vel = np.concatenate((self.vel, velocity[None]), axis=0)
            self.wet = np.concatenate((self.wet, wet[None]), axis=0)
        self.edges = edges.copy()

    def points(self):
        good = self.wet > 0.04
        return self.pos[good], 0.032 + 0.035 * self.wet[good]

    def mesh(self):
        if len(self.wet) < 2:
            return np.empty((0, 3)), np.empty((0, 3), int), np.empty(0)
        index = np.arange(self.wet.size).reshape(self.wet.shape)
        a, b = index[:-1, :, :-1], index[1:, :, :-1]
        c, d = index[1:, :, 1:], index[:-1, :, 1:]
        tris = np.stack((a, b, c, a, c, d), axis=-1).reshape(-1, 3)
        wet = np.min(self.wet.ravel()[tris], axis=1)
        pos = self.pos.reshape(-1, 3)
        # Disconnect dry, broken and landed parts; no joining across fins.
        distance = np.linalg.norm(pos[tris[:, 0]] - pos[tris[:, 2]], axis=1)
        valid = (wet > 0.055) & (distance < (2.1 if self.runoff else .70))
        opacity = 0.58 * np.sqrt(wet[valid]) * np.exp(-0.6 * distance[valid])
        if self.runoff:
            stations = self.wet.shape[-1]
            span = (tris[valid] % stations).mean(axis=1)/(stations - 1)
            # Flow converges toward the free end. Its thick edge is visible
            # against the sky and the stretched interior stays transparent.
            travel = (len(self.wet) - 1 - (tris[valid] // (2*stations)).mean(axis=1)) / 32
            opacity *= .10 + 1.72*span**7 + .48*np.exp(-travel/.21)
        return pos, tris[valid], opacity


class _Mist:
    """Lagrangian bundles of fine drops, each with a finite liquid volume.

    The centre follows the jet and settles through the air. The Gaussian width
    grows as the bundle entrains air. The integral of projected extinction
    over the whole bundle is proportional to its remaining liquid volume.
    """

    parcel_volume = 0.00025  # m³ of liquid water represented by a bundle
    extinction = 3600.0  # effective extinction cross-section per m³ of spray

    def __init__(self, *, carry=(.30, .93), drag_time=.60, expansion=1.,
                 samples=1, settling=2.10):
        self.p = np.empty((0, 3))
        self.v = self.p.copy()
        self.radius = np.empty(0)
        self.spread = np.empty(0)
        self.volume = np.empty(0)
        self.pending = 0.0
        self.returned = 0.0
        self.emitted = 0.0
        self.rng = np.random.default_rng(9048)
        self.carry = carry
        self.drag_time = drag_time
        self.expansion = expansion
        self.settling = settling
        self.parcel_volume = type(self).parcel_volume / samples

    def emit(self, pos, velocity, liquid):
        # Stratified sampling preserves distinct source regions along the two
        # flanks. Every emitted bundle represents the same volume of liquid.
        mass = np.asarray(liquid).ravel()
        total = mass.sum()
        if total <= 0:
            return
        self.pending += total
        count = int(self.pending / self.parcel_volume)
        if not count:
            return
        self.pending -= count * self.parcel_volume
        intervals = (np.arange(count) + self.rng.random(count)) * total / count
        pick = np.searchsorted(np.cumsum(mass), intervals)
        source = np.asarray(pos).reshape(-1, 3)[pick]
        jet = np.asarray(velocity).reshape(-1, 3)[pick]
        speed = np.linalg.norm(jet, axis=1)
        # Fine droplets entrained at the same contact have correlated forward
        # motion but leave the sheet with a range of speeds and directions.
        carry = self.rng.uniform(*self.carry, (count, 1))
        noise = self.rng.normal(0.0, 1.0, (count, 3))
        noise[:, 2] *= 0.50
        v = jet * carry + noise * (0.19 + 0.12 * speed)[:, None]
        sigma = self.rng.uniform(0.095, 0.18, count) * self.expansion
        offset = self.rng.normal(0.0, 0.85, (count, 3)) * sigma[:, None]
        offset[:, 2] = np.abs(offset[:, 2]) + 0.04
        self.p = np.concatenate((self.p, source + offset))
        self.v = np.concatenate((self.v, v))
        self.radius = np.concatenate((self.radius, sigma))
        self.spread = np.concatenate((self.spread, self.expansion*(0.27 + 0.065 * speed)))
        self.volume = np.r_[self.volume, np.full(count, self.parcel_volume)]
        self.emitted += count * self.parcel_volume

    def _move(self, dt):
        # The unresolved rising air/water mixture brakes the initial jet. Its
        # fine drops settle more slowly than the separated large ligaments.
        terminal = np.array([0.0, 0.0, -self.settling])
        drag_time = self.drag_time
        retention = np.exp(-dt / drag_time)
        self.p += terminal * dt + (self.v - terminal) * drag_time * (1 - retention)
        self.v = terminal + (self.v - terminal) * retention

    def advance(self, dt, height, deposit):
        if not len(self.volume):
            return
        self._move(dt)
        self.radius += self.spread * dt
        self.spread *= np.exp(-dt / 1.25)
        # The lower tail of a bundle can land before its centre reaches the
        # local waves. This drains it gradually into the aerated surface.
        sea = height(self.p[:, 0], self.p[:, 1])
        penetration = np.clip((sea - self.p[:, 2]) / self.radius + 1.2, 0.0, 3.0)
        removal = -np.expm1(-dt * 6.0 * penetration * np.maximum(0.0, -self.v[:, 2]))
        landed = self.volume * removal
        remaining = self.volume - landed
        spent = remaining < 0.018 * self.parcel_volume
        landed[spent] += remaining[spent]
        wet = landed > 0
        if np.any(wet):
            self.returned += landed[wet].sum()
            deposit(self.p[wet], self.v[wet], landed[wet])
        keep = ~spent
        self.p, self.v = self.p[keep], self.v[keep]
        self.radius, self.spread = self.radius[keep], self.spread[keep]
        self.volume = remaining[keep]

    def optical(self):
        tau = self.extinction * self.volume / (2 * np.pi * self.radius**2)
        return self.p, self.radius, tau


class _BallisticSpray(_Mist):
    """Independent parcels of coarse droplets from the shoulder opening."""

    def __init__(self, samples):
        drag_time = 1.04
        super().__init__(carry=(.72, 1.12), drag_time=drag_time, expansion=.89,
                         samples=samples, settling=G*drag_time)

    def advance(self, dt, height, deposit):
        if not len(self.volume):
            return
        start = self.p.copy()
        self._move(dt)
        self.radius += np.minimum(self.spread, .48) * dt
        sea = height(*self.p[:, :2].T)
        hit = (self.p[:, 2] <= sea) & (self.v[:, 2] < 0.)
        if not np.any(hit):
            return
        before = start[hit, 2] - height(*start[hit, :2].T)
        after = self.p[hit, 2] - sea[hit]
        fraction = np.clip(before / np.maximum(before - after, 1e-8), 0., 1.)
        point = start[hit] + fraction[:, None] * (self.p[hit] - start[hit])
        point[:, 2] = height(*point[:, :2].T)
        liquid = self.volume[hit]
        deposit(point, self.v[hit], liquid)
        self.returned += liquid.sum()
        keep = ~hit
        self.p, self.v = self.p[keep], self.v[keep]
        self.radius, self.spread = self.radius[keep], self.spread[keep]
        self.volume = self.volume[keep]


class _ImpactJets:
    """Material streaklines from finite bands along the hull contact line.

    Columns identify sources on a specific side and axial part of the body.
    Rows hold successive parcels born at those moving sources. The direction
    of a streak is therefore determined by its history and the launch impulse.
    """

    interval = 1 / 48

    def __init__(self, stations, skim_retention=.35, *, break_shallow=False):
        self.skim_retention = skim_retention
        # Adjacent sections feed one run-up band. Each band splits its free
        # edge into two ligaments, both fed by the same dense collar below.
        bands = min(12, max(2, 3 * stations // 8))
        self.source = (np.arange(stations) * bands // stations)[None, :] + np.arange(2)[
            :, None
        ] * bands
        self.bands = 2 * bands
        self.count = 3 * self.bands
        self.fast = np.arange(self.count) < 2 * self.bands
        self.rng = np.random.default_rng(1248)
        # Fixed differences between neighbouring outlets represent gaps and
        # folds at the breaking edge. A ligament keeps its direction as it
        # receives successive parcels of water.
        opening = np.array([-0.31, 0.31])[:, None]
        angles = opening + self.rng.uniform(-0.20, 0.20, (2, self.bands))
        self.sine = np.sin(angles[:, self.source])
        self.cosine = np.cos(angles[:, self.source])
        split = self.rng.uniform(0.28, 0.72, self.bands)
        self.split = np.stack((split, 1 - split))[:, self.source]
        lateral_gain = self.rng.uniform(0.62, 1.14, (2, self.bands))
        self.cosine *= lateral_gain[:, self.source]
        self.sine *= lateral_gain[:, self.source]
        self.lift = self.rng.uniform(0.76, 1.15, (2, self.bands))[:, self.source]
        self.p = np.empty((0, self.count, 3))
        self.v = self.p.copy()
        self.mass = np.empty((0, self.count))
        self.initial_mass = self.mass.copy()
        self.apex = self.mass.copy()
        self.skim = np.empty((0, self.count), bool)
        self.detached = self.skim.copy()
        self.age = np.empty(0)
        self.feed = np.zeros(self.count)
        self.origin = np.zeros((self.count, 3))
        self.momentum = np.zeros((self.count, 3))
        self.runup = np.zeros(self.count)
        self.runup_pos = np.zeros((self.count, 3))
        self.runup_momentum = np.zeros((self.count, 3))
        self.elapsed = 0.0
        self.launched = 0.0
        self.returned = 0.0
        self.atomized = 0.0
        self.connected_impact = False
        self.breakup_mist = (_Mist(carry=(.50, .87), drag_time=.44, expansion=1.12)
                             if break_shallow else None)

    def gather(self, xyz, velocity, volume, base=False):
        if base:
            ids = self.source.ravel() + 2 * self.bands
        else:
            ids = (self.source + self.bands * np.arange(2)[:, None, None]).ravel()
            x, y, z = np.moveaxis(velocity, -1, 0)
            velocity = np.stack(
                (
                    x * self.cosine - y * self.sine,
                    x * self.sine + y * self.cosine,
                    z * self.lift,
                ),
                axis=-1,
            )
            xyz = np.broadcast_to(xyz, velocity.shape)
            volume = volume * self.split
        mass = volume.ravel()
        self.feed += np.bincount(ids, weights=mass, minlength=self.count)
        for k in range(3):
            self.origin[:, k] += np.bincount(
                ids, weights=mass * xyz[..., k].ravel(), minlength=self.count
            )
            self.momentum[:, k] += np.bincount(
                ids, weights=mass * velocity[..., k].ravel(), minlength=self.count
            )

    def advance(self, dt, height, deposit):
        if self.breakup_mist is not None:
            self.breakup_mist.advance(dt, height, deposit)
        if len(self.mass):
            self.age += dt
            live = self.mass > 0.0
            flying = live & ~self.skim
            self.p[live] += self.v[live] * dt
            self.p[..., 2][flying] -= 0.5 * G * dt**2
            self.v[..., 2][flying] -= G * dt
            # Air entrainment brakes the rapid vertical lip. Slower, denser
            # water leaves the collar with less frontal area per unit mass.
            vz = self.v[..., 2]
            drag = np.where(self.fast, 0.034, 0.012)
            vz[flying] /= (1 + drag * np.abs(vz) * dt)[flying]
            # Short fingers lose forward momentum rapidly as they entrain
            # air. The returning edge breaks into more strongly braked drops.
            lateral_drag = np.where(self.detached, 3.4, 0.91)
            self.v[..., :2][flying] *= np.exp(-dt * lateral_drag[flying])[:, None]
            z = np.zeros_like(self.mass)
            z[live] = height(self.p[..., 0][live], self.p[..., 1][live])
            self.apex = np.maximum(self.apex, self.p[..., 2])
            # A stretched fast ligament breaks on its return from the crest.
            # Release the individual material parcels with a small spread in
            # velocity; they continue as spray and return their volume on impact.
            fall = self.apex - self.p[..., 2]
            scale = np.cbrt(self.mass)
            release = (
                flying
                & ~self.detached
                & self.fast
                & (self.age[:, None] > 0.30)
                & (fall > 0.16 + 1.8 * scale)
                & (vz < 0.0)
            )
            if np.any(release):
                speed = np.linalg.norm(self.v[release], axis=-1)
                shear = np.minimum(0.50, 0.075 * speed)
                self.v[release] += (
                    self.rng.normal(size=(release.sum(), 3)) * shear[:, None]
                )
                self.detached[release] = True
            # A grazing jet spends the rest of its horizontal impulse running
            # along the actual surface. Its frothy tip thus stays connected to
            # the airborne trailing column as liquid drains back into the sea.
            hit = flying & (self.p[..., 2] < z) & (self.v[..., 2] < 0)
            if self.breakup_mist is not None:
                self._mix_shallow(z, live, hit, deposit)
            fallen = hit & self.detached
            if np.any(fallen):
                deposit(self.p[fallen], self.v[fallen], self.mass[fallen])
                self.returned += self.mass[fallen].sum()
                self.mass[fallen] = 0.0
                live[fallen] = False
            self.skim |= hit
            running = self.skim & live
            if np.any(running):
                self.p[..., 2][running] = z[running] + 0.042
                self.v[..., :2][running] *= np.exp(-dt / self.skim_retention)
                loss = self.mass[running] * (-np.expm1(-dt / 0.41))
                residual = self.mass[running] - loss
                # Once the aerated tongue drains, its thin remnant joins
                # the moving foam field and follows the solved surface flow.
                end = residual < np.maximum(1e-5, self.initial_mass[running] * 0.09)
                loss[end] += residual[end]
                residual[end] = 0.0
                land_v = self.v[running].copy()
                land_v[:, 2] = np.minimum(-0.5, land_v[:, 2])
                deposit(self.p[running], land_v, loss)
                self.returned += loss.sum()
                self.mass[running] = residual
                self.v[..., 2][running] *= np.exp(-dt / 0.23)
            active = np.flatnonzero(np.any(self.mass > 0, axis=1))
            first = active[0] if len(active) else len(self.mass)
            self.p, self.v = self.p[first:], self.v[first:]
            self.mass, self.skim, self.age = (
                self.mass[first:],
                self.skim[first:],
                self.age[first:],
            )
            self.initial_mass = self.initial_mass[first:]
            self.apex = self.apex[first:]
            self.detached = self.detached[first:]
        self.elapsed += dt
        if self.elapsed + 1e-8 < self.interval:
            return
        elapsed = self.elapsed
        self.elapsed = 0.0
        if not np.any(self.feed) and not np.any(self.runup) and not len(self.mass):
            return
        # A portion of the displaced water must run up the flank before it
        # leaves the lip. The short, draining reservoir keeps feeding the base
        # as the first part of the column reaches its apex. Its impulse decays
        # by drag and mixing, hence later parcels have a lower launch speed.
        delayed = 0.53
        self.runup += delayed * self.feed
        self.runup_pos += delayed * self.origin
        self.runup_momentum *= np.exp(-elapsed / 0.47)
        self.runup_momentum += delayed * self.momentum
        release = -np.expm1(-elapsed / np.where(self.fast, 0.080, 0.135))
        release[self.runup < 2e-5] = 1.0
        vol = (1 - delayed) * self.feed + release * self.runup
        pos = (
            (1 - delayed) * self.origin + release[:, None] * self.runup_pos
        ) / np.maximum(1e-15, vol[:, None])
        speed = (
            (1 - delayed) * self.momentum + release[:, None] * self.runup_momentum
        ) / np.maximum(1e-15, vol[:, None])
        self.runup *= 1 - release
        self.runup_pos *= (1 - release)[:, None]
        self.runup_momentum *= (1 - release)[:, None]
        pos[:, 2] = height(pos[:, 0], pos[:, 1]) + 0.07
        self.p = np.concatenate((self.p, pos[None]))
        self.v = np.concatenate((self.v, speed[None]))
        self.mass = np.concatenate((self.mass, vol[None]))
        self.initial_mass = np.concatenate((self.initial_mass, vol[None]))
        self.apex = np.concatenate((self.apex, pos[None, :, 2]))
        self.skim = np.concatenate((self.skim, np.zeros((1, self.count), bool)))
        self.detached = np.concatenate((self.detached, np.zeros((1, self.count), bool)))
        self.age = np.append(self.age, 0.0)
        self.launched += vol.sum()
        self.feed.fill(0.0)
        self.origin.fill(0.0)
        self.momentum.fill(0.0)

    def _mix_shallow(self, sea, live, hit, deposit):
        # Fast shallow outflow mixes with the surface layer or disperses
        # into drops on the descending side of the trajectory. Joining
        # those parcels as a single strip would draw a solid return arc.
        horizontal = np.linalg.norm(self.v[..., :2], axis=-1)
        clearance = self.p[..., 2] - sea
        vz = self.v[..., 2]
        sheared = (live & ~self.fast & ~self.skim & ~self.detached & (self.age[:, None] > .22)
                   & (horizontal > 12.5) & (clearance < .82) & (vz < -.54))
        if not np.any(sheared):
            return
        liquid = self.mass[sheared]
        reaches_sea = hit[sheared]
        pos = self.p[sheared]
        start_v = self.v[sheared]
        if self.connected_impact:
            # The shallow collar breaks mostly into heavy droplets. Only
            # the component turning down into the sea can feed a fine spray.
            incidence = -start_v[:, 2] / horizontal[sheared]
            fine = liquid * (.27 * np.clip(incidence - .115, 0., .67))
        else:
            fine = liquid * np.where(reaches_sea, .20, 1.)
        remainder = liquid - fine
        settled = remainder * reaches_sea
        if np.any(reaches_sea):
            deposit(pos[reaches_sea], start_v[reaches_sea], settled[reaches_sea])
            pos[reaches_sea, 2] = sea[sheared][reaches_sea] + .04
        start_v[:, :2] *= .82
        start_v[:, 2] = np.where(reaches_sea, .23 - .21*start_v[:, 2], .70*start_v[:, 2])
        self.breakup_mist.emit(pos, start_v, fine)
        self.atomized += fine.sum()
        self.returned += settled.sum()
        # The remaining water stays as detached drops along the trajectory.
        # Only the fine fraction expands into mist away from the contact.
        self.mass[sheared] = remainder - settled
        live[sheared] = self.mass[sheared] > 0
        self.detached[sheared] = live[sheared]
        hit[sheared] = False

    def optical(self):
        # Volume = pi*r²*segment length*liquid fraction. A fast, stretching
        # segment becomes narrower; subsequent air entrainment softens its edge.
        p = self.p[::-1].transpose(1, 0, 2)
        v = self.v[::-1].transpose(1, 0, 2)
        mass = self.mass[::-1].T
        if mass.shape[1] == 0:
            return p, v, mass.copy(), mass.copy()
        spacing = self.interval * np.linalg.norm(v, axis=-1) + 0.04
        good = (mass[:, 1:] > 0) & (mass[:, :-1] > 0)
        gaps = np.linalg.norm(np.diff(p, axis=1), axis=-1)
        if gaps.size:
            spacing[:, 1:] = np.where(good, gaps, spacing[:, 1:])
        skimming = self.skim[::-1].T
        # The load-bearing collar is water rich, the lip is mostly entrained
        # air. Volume conservation gives each a different physical diameter.
        fraction = np.where(self.fast[:, None], 0.010, 0.038)
        liquid_fraction = (
            fraction * np.where(skimming, 0.55, 1.0) / (1 + 1.6 * self.age[::-1])
        )
        radius = np.sqrt(mass / (np.pi * np.maximum(0.06, spacing) * liquid_fraction))
        brim = np.where(skimming, 0.39, 0.46)
        collar = np.where(skimming, 1.04, 1.08)
        radius = np.minimum(radius, np.where(self.fast[:, None], brim, collar))
        tau = np.where(self.fast[:, None], 180.0, 90.0) * liquid_fraction * 2 * radius
        # Detached packets separated by an emission gap stay disconnected. A
        # broken tip can still be drawn as the end of a strand by the renderer.
        visible = (mass > 1e-5) & (radius > 0.018) & ~self.detached[::-1].T
        return p, v, np.where(visible, radius, 0.0), np.where(visible, tau, 0.0)

    def spray(self):
        mask = self.detached & (self.mass > 0.0)
        return self.p[mask], np.cbrt(3 * self.mass[mask] / (4 * np.pi))


def _impact_velocity(horizontal, vertical, lateral_limit, lift_limit):
    # The aerated water mixes with its surroundings as it leaves the hull.
    # In this reduced model the outgoing impulse saturates at that escape.
    ratio = np.linalg.norm(horizontal, axis=-1) / lateral_limit
    horizontal = horizontal / np.hypot(1, ratio)[..., None]
    vertical = vertical / np.hypot(1, vertical / lift_limit)
    return np.concatenate((horizontal, vertical[..., None]), axis=-1)


class _MaterialSheet:
    """Connected rows of finite water parcels, shed from a moving line."""

    def __init__(self, response, *, spacing=1.7, wet_edge=False):
        self.spacing = spacing
        self.response = response
        self.p = np.empty((0, 2, 0, 3))
        self.v = self.p.copy()
        self.volume = np.empty((0, 2, 0))
        self.contact = self.volume.copy() if wet_edge else None
        self.birth = np.empty(0)
        self.drops = np.empty((0, 3))
        self.drop_v = self.drops.copy()
        self.drop_volume = np.empty(0)
        self.step_time = 0.0
        self.flux = None
        self.launched_volume = 0.0
        self.returned_volume = 0.0
        self.atomized_volume = 0.0
        self.rng = np.random.default_rng(681)
        self.mist = _Mist(samples=response.spray_samples)

    def _return(self, p, v, volume, live, dt, height, deposit, contact=None):
        if not np.any(live):
            return
        p[live] += v[live] * dt
        p[..., 2][live] -= 0.5 * G * dt**2
        v[..., 2][live] -= G * dt
        if self.response.curtain_drag:
            vertical = v[..., 2][live]
            v[..., 2][live] = vertical / (1. + self.response.curtain_drag*dt*np.abs(vertical))
        v[..., :2][live] *= np.exp(-0.88 * dt)
        z = height(p[..., 0][live], p[..., 1][live])
        hit = live.copy()
        hit[live] = (p[..., 2][live] <= z) & (v[..., 2][live] < 0)
        if np.any(hit):
            landed = volume[hit]
            if contact is not None:
                # Keep the shared vertices at the surface for optical
                # clipping after their liquid has already returned to sea.
                p[..., 2][hit] = z[hit[live]] - .025
                contact[hit] = landed
            # Splashback atomises a small part of the returning sheet into
            # short outward jets. The rest directly feeds surface aeration.
            incident = v[hit]
            energetic = np.clip((-incident[:, 2] - 1.0) / 5.0, 0, 1)
            fine = landed * (0.010 * energetic)
            self.returned_volume += (landed - fine).sum()
            self.atomized_volume += fine.sum()
            rebound = incident.copy()
            rebound[:, 2] *= -0.58
            self.mist.emit(p[hit], rebound, fine)
            deposit(p[hit], incident, landed - fine)
            volume[hit] = 0.0

    def _break_rim(self, t, dt):
        live = self.volume > 0
        if not np.any(live):
            return
        # The first row exposed to air and the two ends are the free rim. Break
        # ligaments where this rim stretches relative to its nearest neighbours.
        pad = np.pad(live, ((1, 1), (0, 0), (1, 1)))
        interior = (
            pad[:-2, :, 1:-1] & pad[2:, :, 1:-1] & pad[1:-1, :, :-2] & pad[1:-1, :, 2:]
        )
        age = t - self.birth[:, None, None]
        rim = live & ~interior & (age > 0.11)
        gap = np.diff(self.p, axis=2)
        speed_gap = np.diff(self.v, axis=2)
        dist_sq = np.sum(gap**2, axis=-1)
        stretch_rate = np.maximum(
            0.0, np.sum(gap * speed_gap, axis=-1) / np.maximum(0.02, dist_sq)
        )
        bonded = live[:, :, :-1] & live[:, :, 1:]
        tension = np.zeros_like(self.volume)
        tension[:, :, :-1] = stretch_rate * bonded
        tension[:, :, 1:] = np.maximum(tension[:, :, 1:], stretch_rate * bonded)
        # As a ligament lengthens, its section narrows and fragments detach
        # more rapidly. No secondary droplets are emitted from an intact face.
        chance = -np.expm1(-dt * (1.4 + 3.2 * np.minimum(tension, 4.0)))
        shed = rim & (self.rng.random(live.shape) < chance)
        if np.any(shed):
            # Each released ligament is one water parcel. Its volume is
            # debited from the rim and returned to the water upon landing.
            mass = self.volume[shed] * self.rng.uniform(0.30, 0.62, shed.sum())
            initial = self.v[shed]
            slip = self.rng.normal(0, 0.25, initial.shape)
            self.drops = np.concatenate((self.drops, self.p[shed]))
            self.drop_v = np.concatenate((self.drop_v, initial + slip))
            # A strained free rim supplies small droplets travelling with the
            # detached ligament as well as coarse drops that remain ballistic.
            fine = mass * (0.035 + 0.03 * np.minimum(tension[shed], 2.0))
            self.mist.emit(self.p[shed], initial + slip, fine)
            self.drop_volume = np.concatenate((self.drop_volume, mass - fine))
            self.atomized_volume += fine.sum()
            self.volume[shed] -= mass

    def advance(self, t, dt, height, deposit):
        self.mist.advance(dt, height, deposit)
        if len(self.volume):
            if self.contact is not None:
                self.contact *= np.exp(-dt/.065)
                pinned = self.contact > 2e-6
                self.p[..., 2][pinned] = height(self.p[..., 0][pinned], self.p[..., 1][pinned]) - .025
            self._return(
                self.p, self.v, self.volume, self.volume > 0, dt, height, deposit, self.contact
            )
            # Remove only fully landed leading rows. Neighbours from different
            # emission windows must never be stitched across the gap.
            visible = self.volume > 0
            if self.contact is not None:
                visible |= self.contact > 2e-6
            keep = np.flatnonzero(np.any(visible, axis=(1, 2)))
            first = keep[0] if len(keep) else len(self.volume)
            self.p, self.v = self.p[first:], self.v[first:]
            self.volume, self.birth = self.volume[first:], self.birth[first:]
            if self.contact is not None:
                self.contact = self.contact[first:]
        if len(self.drop_volume):
            self._return(
                self.drops,
                self.drop_v,
                self.drop_volume,
                self.drop_volume > 0,
                dt,
                height,
                deposit,
            )
            keep = self.drop_volume > 0
            self.drops, self.drop_v, self.drop_volume = (
                self.drops[keep],
                self.drop_v[keep],
                self.drop_volume[keep],
            )
        self._break_rim(t, dt)
        self.step_time += dt

    def gather(self, pos, velocity, volume):
        if self.flux is None:
            self.flux = np.zeros_like(volume)
            self.momentum = np.zeros_like(velocity)
            self.origin = np.zeros_like(pos)
            self.p = np.empty((0, *pos.shape))
            self.v = self.p.copy()
            self.volume = np.empty((0, *volume.shape))
            if self.contact is not None:
                self.contact = self.volume.copy()
        self.flux += volume
        self.origin += volume[..., None] * pos
        self.momentum += volume[..., None] * velocity

    def release(self, t):
        if self.step_time + 1e-8 < 1 / 32:
            return
        self.step_time = 0.0
        if self.flux is None or not np.any(self.flux):
            return
        weight = np.maximum(self.flux[..., None], 1e-12)
        pos = self.origin / weight
        pos[..., 2] += 0.035
        self.p = np.concatenate((self.p, pos[None]))
        self.v = np.concatenate((self.v, (self.momentum / weight)[None]))
        self.volume = np.concatenate((self.volume, self.flux[None]))
        if self.contact is not None:
            self.contact = np.concatenate((self.contact, np.zeros_like(self.flux)[None]))
        self.birth = np.append(self.birth, t)
        self.launched_volume += self.flux.sum()
        self.flux.fill(0)
        self.origin.fill(0)
        self.momentum.fill(0)

    def mesh(self):
        if len(self.volume) < 2:
            return np.empty((0, 3)), np.empty((0, 3), int), np.empty(0)
        idx = np.arange(self.volume.size).reshape(self.volume.shape)
        a, b = idx[:-1, :, :-1], idx[1:, :, :-1]
        c, d = idx[1:, :, 1:], idx[:-1, :, 1:]
        faces = np.stack((a, b, c, a, c, d), axis=-1).reshape(-1, 3)
        continuous = np.broadcast_to(
            (np.diff(self.birth) < 0.07)[:, None, None, None], a.shape + (2,)
        )
        volume = self.volume.ravel()[faces]
        airborne = volume.max(axis=1) > 2e-6
        if self.contact is not None:
            volume += self.contact.ravel()[faces]
        valid = continuous.ravel() & (volume.min(axis=1) > 2e-6)
        valid &= airborne
        faces = faces[valid]
        xyz = self.p.reshape(-1, 3)
        tri = xyz[faces]
        area = 0.5 * np.linalg.norm(
            np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1
        )
        # A triangle represents half of one parcel cell. Area growth thins
        # it, exposing gaps between the dense parts of the sheet.
        thickness = 0.5 * volume[valid].mean(axis=1) / np.maximum(area, 0.002)
        # The remaining edge is optically denser than the stretched membrane.
        # Broken axial links expose new free edges on both adjacent strips.
        longest = np.maximum.reduce(
            [np.linalg.norm(tri[:, i] - tri[:, (i + 1) % 3], axis=1) for i in range(3)]
        )
        intact = (thickness > 0.0025) & (area > 0.0001) & (longest < self.spacing)
        faces = faces[intact]
        opacity = 0.87 * (-np.expm1(-28 * thickness[intact]))
        edges = np.sort(
            np.concatenate((faces[:, :2], faces[:, 1:], faces[:, [2, 0]])), axis=1
        )
        _, link, uses = np.unique(
            edges, axis=0, return_inverse=True, return_counts=True
        )
        rim = np.any((uses[link] == 1).reshape(3, -1), axis=0)
        opacity += rim * 0.54 * (1 - opacity)
        return xyz, faces, opacity

    def spray(self):
        return self.drops, np.cbrt(3 * self.drop_volume / (4 * np.pi))


class _BowFan(_MaterialSheet):
    """Sheets of spread launch directions fed by bands of the bow contact."""

    aperture = np.linspace(-1., 1., 11)

    def __init__(self, response):
        super().__init__(WaterResponse(curtain_drag=.046), spacing=3.5)
        self.fraction = response.bow_fan
        self.mist = _Mist(carry=(.28, 1.04), drag_time=.92, expansion=1.37,
                          samples=response.spray_samples)

    def feed(self, edge, axis, normals, force, available, bow_depth, *, connected=False):
        u = np.linspace(0., 1., available.shape[1])
        fwd = np.clip((u - .46) / .50, 0., 1.)
        shoulder = np.clip((u - .47) / .21, 0., 1.) * (1. - .36*fwd)
        # The submerged flank can move water before the head strikes. It
        # cannot drive the forward sheet until the bow closes against the sea.
        close = np.clip((bow_depth + .08)/.65, 0., 1.)
        close = close**2 * (3. - 2.*close)
        mass = available * (self.fraction*close*shoulder)
        if not np.any(mass):
            return
        # Nearby sections feed the same pocket of pressurised liquid. Water
        # spreads under the curved rim into a range of elevations, from the
        # low outer apron to the rising lip. Neighbouring directions stay
        # connected as long as the sheet has enough liquid to hold together.
        if connected:
            group = np.eye(len(u), dtype=bool)
        else:
            bands = np.minimum(3, (.5 + 6*u).astype(int) - 2)
            group = np.arange(4)[:, None] == bands
        amount = np.einsum("sn,kn->sk", mass, group)
        weight = mass[:, None, :] * group / np.maximum(amount[..., None], 1e-12)
        source = np.einsum("skn,snj->skj", weight, edge)
        forward = np.einsum("skn,nj->skj", weight, axis)
        outward = np.einsum("skn,snj->skj", weight, normals)
        compression = np.einsum("skn,sn->sk", weight, force)
        nose = np.einsum("skn,n->sk", weight, fwd)
        opening = self.aperture[None, None, :]
        speed = compression[..., None] * (.60 + .40*close)
        axial = speed * (3.9 + 2.65*nose[..., None]) * (1. - .16*opening)
        side = speed * (1.16 + 1.46*opening)
        vertical = speed * (2.25 + 1.24*nose[..., None] + 2.25*opening)
        if connected:
            vertical *= .83
        horizontal = axial[..., None] * forward[:, :, None] + side[..., None] * outward[:, :, None]
        velocity = np.concatenate((horizontal, vertical[..., None]), axis=-1)
        start = np.broadcast_to(source[:, :, None, :], velocity.shape).copy()
        start[..., :2] += (.16*opening)[..., None] * outward[:, :, None]
        # Water under the raised lip escapes as a shallower apron. It runs
        # out across the wave as the upper sheet turns over above it.
        shallow = speed * (4.8 + 1.75*opening)
        skim = (axial[..., None]*1.29*forward[:, :, None]
                + shallow[..., None]*outward[:, :, None])
        apron = np.concatenate((skim, (speed*(.70 + .74*opening))[..., None]), axis=-1)
        lanes = .85 + .15*np.cos(np.pi*self.aperture)
        spread = amount[..., None] * lanes / lanes.sum()
        apron_share = .37
        volume = np.stack(((1.-apron_share)*spread, apron_share*spread))
        fine_fraction = np.array([.39, .58] if connected else [.55, .63])
        atomized = volume * fine_fraction[:, None, None, None] * (1. + .32*np.abs(opening))
        start = np.stack((start, start))
        velocity = np.stack((velocity, apron))
        self.mist.emit(start, velocity, atomized)
        self.gather(start.reshape(-1, len(self.aperture), 3),
                    velocity.reshape(-1, len(self.aperture), 3),
                    (volume - atomized).reshape(-1, len(self.aperture)))


class _FlankFan(_MaterialSheet):
    """A shallow fan of parcels launched along each wetted shoulder section."""

    openings = np.linspace(-.58, .58, 9)

    def __init__(self, response):
        super().__init__(WaterResponse(curtain_drag=.03, spray_samples=response.spray_samples),
                         spacing=2.4, wet_edge=True)
        self.mist = _Mist(carry=(.12, .86), drag_time=.57, expansion=.85,
                          samples=response.spray_samples)
        self.ballistic = _BallisticSpray(response.spray_samples)

    def feed(self, edge, velocity, pressure, volume, deposit):
        flowing = volume > 0.
        if not np.any(flowing):
            return
        # Near-grazing flow mixes with the sea along the opening as the
        # rest clears the rim. The aerated layer starts at the same edge.
        skim = volume * np.clip(.42 - .19*velocity[..., 2], .08, .42)
        surface_velocity = velocity[flowing].copy()
        surface_velocity[:, 2] = 0.
        deposit(edge[flowing], surface_velocity, skim[flowing])
        angle = self.openings
        along = velocity[..., :2]
        across = np.stack((-along[..., 1], along[..., 0]), axis=-1)
        horizontal = (.66 + .18*np.cos(angle)) * np.cos(angle)
        drift = (horizontal[:, None]*along[..., None, :]
                 + .80*np.sin(angle)[:, None]*across[..., None, :])
        up = (.37 + .50*np.cos(angle))*pressure[..., None] + .37*velocity[..., 2, None]
        launch = np.concatenate((drift, up[..., None]), axis=-1)
        origin = np.broadcast_to(edge[..., None, :], launch.shape)
        profile = .70 + .30*np.cos(np.pi*angle/.58)
        spread = (volume - skim)[..., None] * profile/profile.sum()
        # Fine droplets start at the same rim as the faster sheet. The
        # slow end of the velocity range stays visible next to the hull.
        fine = .25 * spread
        self.mist.emit(origin, launch, fine)
        coarse = .63 * spread
        coarse_v = launch.copy()
        coarse_v[..., :2] *= 1.15
        coarse_v[..., 2] += .24*pressure[..., None]
        self.ballistic.emit(origin, coarse_v, coarse)
        dimensions = (-1, len(angle))
        self.gather(origin.reshape(*dimensions, 3), launch.reshape(*dimensions, 3),
                    (spread - fine - coarse).reshape(*dimensions))


class _ImpactSheet(_MaterialSheet):
    """Water released along the advancing intersection of hull and sea."""

    def __init__(self, response):
        super().__init__(response)
        self.edge_span = None
        self.omega = np.zeros(3)
        self.jets = None
        self.fan = _BowFan(response) if response.bow_fan else None
        self.flank = _FlankFan(response) if response.connected_impact else None

    def observe_roll(self, span, dt):
        if span is None:
            return
        span = span / max(np.linalg.norm(span), 1e-8)
        if self.edge_span is not None and dt > 0:
            self.omega = np.cross(self.edge_span, span) / dt
        self.edge_span = span

    def step(
        self, t, dt, incoming, vel, centers, width, radii, normal, height, deposit,
        *, waterline=None, bow_depth=None, forebody_depth=None, connected=False, jet_deposit=None
    ):
        self.advance(t, dt, height, deposit)
        if self.fan is not None:
            self.fan.advance(t, dt, height, deposit)
        if self.flank is not None:
            self.flank.advance(t, dt, height, deposit)
            self.flank.ballistic.advance(dt, height, jet_deposit or deposit)
        count = len(incoming)
        if self.jets is None:
            self.jets = _ImpactJets(count, self.response.skim_retention,
                                    break_shallow=self.response.break_shallow_jets)
        self.jets.connected_impact |= connected
        if np.any(incoming > 0):
            response = self.response
            # Approximate each side's waterline by its actual local tangent.
            # Near the snout the normals meet forward. Around the flank they
            # turn sideways. Rotation and incoming swell change entry speed.
            outward = np.array([-normal, normal])
            edge_xy = (centers[None, :, :2] + outward*width[None, :, None]
                       if waterline is None else waterline[..., :2])
            tangents = np.gradient(edge_xy, axis=1)
            normals = np.stack((-tangents[..., 1], tangents[..., 0]), axis=-1)
            normals /= np.maximum(np.linalg.norm(normals, axis=-1, keepdims=True), 1e-8)
            normals *= np.where(
                (normals * outward).sum(axis=-1, keepdims=True) >= 0, 1, -1
            )
            z = height(edge_xy[..., 0], edge_xy[..., 1])
            edge = np.concatenate((edge_xy, z[..., None]), axis=-1)
            spin = np.cross(self.omega, edge - centers[None, :, :])
            surface_speed = vel[None, :, :] + spin
            _, sx, sy = _swell(edge_xy[..., 0], edge_xy[..., 1], t, slopes=True)
            down = np.maximum(
                0.0,
                -surface_speed[..., 2]
                + sx * surface_speed[..., 0]
                + sy * surface_speed[..., 1],
            )
            normal_speed = (surface_speed[..., :2] * normals).sum(axis=-1)
            pressure = (down + np.maximum(0.0, normal_speed)) ** 2
            share = pressure / np.maximum(pressure.sum(axis=0), 1e-8)
            water = response.sheet_fraction * incoming[None, :] * share
            u = np.linspace(0.0, 1.0, count)
            bow = np.clip((u - 0.45) / 0.32, 0, 1)
            aft = np.clip((0.44 - u) / 0.28, 0, 1)
            # A thickening, obliquely immersed section turns the up-running jet
            # outwards. Local hull transport tips the entire sheet downstream.
            angle = np.clip(0.45 + 0.53 * width / radii, 0.45, 0.98)
            jet = down * (0.92 + 0.22 * width / radii) + 0.20 * np.maximum(
                0.0, normal_speed
            )
            lateral = normals * (np.sqrt(1 - angle**2) * jet)[..., None]
            horizontal = 0.43 * surface_speed[..., :2] + lateral
            axis = np.gradient(centers[:, :2], axis=0)
            axis /= np.maximum(1e-8, np.linalg.norm(axis, axis=1, keepdims=True))
            surge = np.sum(surface_speed[..., :2] * axis, axis=-1)
            # The rotating, rising side drags its attached boundary layer up
            # the flank. Water leaves the lip with this tangential velocity,
            # in addition to the impact-driven vertical run-up.
            upwash = 1.04 * np.maximum(0.0, spin[..., 2]) + 0.060 * down
            lift_gate = 1.
            gate = 0.
            rise = 0.
            if response.bow_curtain and bow_depth is not None:
                # The flank starts a shallow sheet. Its vertical curtain
                # rises as the rounded forebody closes the opening ahead.
                gate = np.clip((bow_depth - .08) / .62, 0., 1.)
                gate *= gate * (3. - 2.*gate)
                lift_gate = .16 + gate*(.18 + .94*bow)
            raised = None
            if response.flank_outflow and self.edge_span is not None:
                # The bank under the raised shoulder lets a shallow stream
                # out. The opposite bank supplies the rising head curtain.
                span = self.edge_span
                lateral_span = span[:2] / max(np.linalg.norm(span[:2]), 1e-8)
                bank = np.clip(span[2] / .6, -1., 1.)
                raised = .5 + .5*bank*(outward @ lateral_span)
            launch_v = response.sheet_speed * _impact_velocity(
                horizontal, lift_gate*(angle * jet + upwash) * (1 + 0.30 * bow), 3.65, 4.1 + 3.0 * bow
            )
            if raised is not None and bow_depth is not None:
                # The nose wall turns incoming lateral momentum upright once
                # the forebody has penetrated. This lift feeds the curtain,
                # leaving the fast surface ligaments on a separate budget.
                depth = bow_depth if forebody_depth is None else forebody_depth
                rise = np.clip((depth + .08)/.50, 0., 1.)
                rise *= rise*(3. - 2.*rise)
                shallow = np.exp(-max(0., bow_depth - .68)/.43)
                lift = response.curtain_lift*(1. - raised)*rise*shallow*(.3 + .7*bow)
                launch_v[..., 2] = np.minimum(25., launch_v[..., 2]*(1. + lift))
                if connected:
                    launch_v[..., 2] = 19.*np.tanh(launch_v[..., 2]/19.)
                # The wetted shoulder also drives the sheet along the axis
                # of the nose. The higher bank still drains sideways below.
                launch_v[..., :2] += (.82*lift*bow*np.maximum(0., surge))[..., None]*axis
            # A separate fraction of the displaced water atomises directly
            # at the moving contact. Local pressure controls both the onset
            # and the amount; a weak early contact produces very little mist.
            vigorous = np.clip((np.sqrt(pressure) - 1.55) / 4.45, 0.0, 1.0)
            supply = incoming[None, :] * share
            energetic_water = supply * vigorous**2
            fine = 0.0201 * response.mist_volume * energetic_water * lift_gate
            # The foreshoulder turns water up along the rounded bow. Escape
            # from a broad flank is chiefly across the path; the narrowing
            # caudal peduncle drains its fast surface layer astern. Section
            # velocities and the local waterline normal give the impulse axes.
            axial = (0.12 + 0.77 * bow - 0.76 * aft) * surge + 0.37 * (bow - aft) * down
            broadside = (1 - bow) * (1 - aft) * width / radii
            # Water squeezed out of the wide trunk also drains towards the
            # tapering tail. The head and its forward fan have separate flux.
            axial -= response.rear_runoff * broadside * (abs(surge) + .25*down)
            cross = (0.96 - 0.43 * bow - 0.58 * aft) * jet + broadside * (
                0.47 * abs(surge) + 0.36 * jet
            )
            # A section sinking at the centre drives water out of both sides,
            # even while one lip of the rotating section is still rising.
            squeeze = response.side_squeeze * broadside * np.maximum(0., -vel[:, 2])
            cross += squeeze
            horizontal = axial[..., None] * axis + cross[..., None] * normals
            vertical = (
                (0.36 + 0.75 * bow + 0.03 * aft) * jet
                + 0.31 * bow * abs(surge)
                + 0.42 * upwash
            )
            # At the bow the upper edge turns upward and forward. Farther
            # along the hull, the displaced water escapes as a low radial
            # tongue. Atomisation takes its water from the dense collar.
            fast_v = _impact_velocity(
                horizontal * (1.54 - 0.26 * aft + 0.25 * broadside)[..., None],
                vertical * (1.50 + 1.02 * bow),
                6.4 - 0.68 * bow - 1.2 * aft,
                3.05 + 5.70 * bow - 0.45 * aft,
            )
            base_v = _impact_velocity(
                horizontal, vertical, 3.22 - 0.52 * aft, 1.6 + 2.5 * bow
            )
            fast_v[..., :2] *= response.jet_speed
            base_v[..., :2] *= response.jet_speed
            # Only the bow redirects the faster lip upward. The broad flank
            # and tail feed shallow outward streams and the surface wake.
            bow_lift = (response.jet_lift - 1.) * bow
            fast_v[..., 2] *= 1. + bow_lift
            base_v[..., 2] *= 1. + .2 * bow_lift
            fast_v[..., 2] *= lift_gate
            base_v[..., 2] *= .70 + .30*lift_gate
            lip = (0.064 + 0.021 * broadside) * supply
            collar = response.jet_fraction * supply + 0.0058 * energetic_water - fine - lip
            atomized = 0.
            spread_water = 0.
            if raised is not None:
                # Divert the far lip's water into the collar at first and
                # into the coherent curtain as more of the head goes under.
                closed = (1. - raised)
                detained = .79*closed*lip
                lip -= detained
                water += rise*detained
                collar += (1. - rise)*detained
                # Fast thin water on the sinking bank breaks into a dense
                # cloud. Debit the droplets from the coherent curtain.
                breakup = np.clip((launch_v[..., 2]-4.)/12., 0., 1.)
                atomized = response.curtain_breakup*(1. - raised)*rise*breakup*water
                water -= atomized
                fast_v[..., :2] *= (1. - .58*closed)[..., None]
                base_v[..., :2] *= (1. - .50*closed)[..., None]
                shoulder = np.exp(-((u-.55)/.11)**2)
                escape = raised*shoulder*(.48 + .52*gate)
                discharge = np.maximum(0., -vel[:, 2])[None, :]
                channel = (discharge[..., None]*normals
                           - .54*np.abs(surge)[..., None]*axis)
                base_v[..., :2] += escape[..., None]*(response.flank_outflow*channel - base_v[..., :2])
                base_v[..., 2] *= 1. - .98*escape
                if connected:
                    # Start the low front at the shoulder opening using the
                    # same displaced liquid that would feed a collar jet.
                    forebody = np.exp(-((u-.68)/.19)**2)
                    diverted = .94*np.clip((escape + .32*raised*forebody - .12)/.48, 0., 1.)
                    spread_water = diverted*collar
                    collar -= spread_water
                    self.flank.feed(edge, base_v, np.sqrt(pressure), spread_water, deposit)
                    speed = np.linalg.norm(base_v[..., :2], axis=-1)
                    shallow = np.clip((.46 - base_v[..., 2]/np.maximum(speed, 1.)) / .40, 0., 1.)
                    fast = np.clip((speed - 7.) / 9., 0., 1.)
                    droplets = .57*raised*rise*shallow*fast*collar
                    collar -= droplets
                    spread_water += droplets
                    drop_v = base_v.copy()
                    drop_v[..., :2] += (.34*down)[..., None]*normals
                    drop_v[..., 2] = np.maximum(.16*speed, .68*base_v[..., 2])
                    self.flank.ballistic.emit(edge, drop_v, droplets)
            self.mist.emit(edge, launch_v, fine + atomized)
            dispersed = 0.
            if response.whitewater:
                # Each collar carries a continuum of velocities across the
                # wetted flank. Break some of that water into droplets before
                # collapsing the remainder into the coherent jet bands.
                dispersed = (response.whitewater * collar * (.19 + .45*vigorous)
                             * (.08 + .92*rise) * (.37 + .63*gate))
                collar -= dispersed
                scatter = .54 * base_v + .46 * fast_v
                scatter[..., :2] += ((.48 + .75 * broadside) * down)[..., None] * normals
                scatter[..., 2] += (.60 + .68*bow) * down
                # The lower fraction escapes in a flat sheet ahead of the
                # bow and across the flanks. Its small droplets carry more
                # of their momentum horizontally and fill the apron.
                apron = scatter.copy()
                pressure_speed = np.sqrt(pressure)
                apron[..., :2] += pressure_speed[..., None] * (
                    (1.2 + 1.2*bow)[:, None] * axis + (1.1 + .65*bow)[:, None] * normals
                )
                apron[..., 2] = .31*scatter[..., 2] + .35*down
                self.mist.emit(edge, scatter, .54*dispersed)
                apron_volume = .46*dispersed
                if connected and raised is not None:
                    drops = .74*raised*apron_volume
                    self.flank.ballistic.emit(edge, apron, drops)
                    apron_volume -= drops
                self.mist.emit(edge, apron, apron_volume)
            self.jets.gather(edge, fast_v, lip)
            self.jets.gather(edge, base_v, collar, base=True)
            self.gather(edge, launch_v, water)
            if self.fan is not None:
                residual = np.maximum(0., supply - water - fine - atomized
                                      - lip - collar - dispersed - spread_water)
                force = np.sqrt(pressure) + .45*np.maximum(0., surge)
                self.fan.feed(edge, axis, normals, force, residual*(.51 + .49*vigorous), bow_depth,
                              connected=connected)
        self.jets.advance(dt, height, jet_deposit or deposit)
        self.release(t)
        if self.fan is not None:
            self.fan.release(t)
        if self.flank is not None:
            self.flank.release(t)


class _HullRunoff:
    """Water carried through the surface, then drained around the rising hull."""

    angle = np.arange(32) * (2*np.pi/32)
    ring = np.stack((np.cos(angle), np.sin(angle)), axis=1)

    def __init__(self, response):
        self.carry = response.hull_carry
        self.contact = response.exit_contact
        self.sheet = _MaterialSheet(WaterResponse(spray_samples=response.spray_samples),
                                    spacing=2.1, wet_edge=bool(self.contact))
        self.attached = None
        self.seeded = 0.
        self.rewetted = 0.

    def step(self, t, dt, centers, axes, leaving, motion, height, deposit):
        self.sheet.advance(t, dt, height, deposit)
        radial = np.einsum("ka,naj->nkj", self.ring, axes)
        skin = centers[:, None, :] + 1.035*radial
        sea = height(skin[..., 0], skin[..., 1])
        above = skin[..., 2] - sea
        self.skin = skin
        if self.attached is None:
            self.attached = np.zeros_like(above)
        # The meniscus supplies a film only where a section clears the sea.
        # Entrainment grows with the local speed and vanishes in slow heave.
        entry = (above > 0) * (.40 + .60*np.exp(-np.maximum(above, 0.)/1.12))
        lift = np.clip(motion[:, 2]/2.0, 0., 1.0)
        volume = self.carry * lift * leaving
        coat = volume[:, None] * entry / np.maximum(entry.sum(axis=1, keepdims=True), 1e-12)
        self.attached += coat
        self.seeded += coat.sum()
        # Finite-volume exchange with lower neighbours integrates gravity
        # along the ellipse. Water continues to drain after emergence stops.
        lower_next = np.maximum(skin[..., 2] - np.roll(skin[..., 2], -1, axis=1), 0.)
        lower_prev = np.maximum(skin[..., 2] - np.roll(skin[..., 2], 1, axis=1), 0.)
        downhill = lower_next + lower_prev
        across = self.attached * -np.expm1(-dt * 7. * np.minimum(1., downhill/.24))
        to_next = across * lower_next / np.maximum(downhill, 1e-12)
        to_prev = across - to_next
        self.attached += np.roll(to_next, 1, axis=1) + np.roll(to_prev, -1, axis=1) - across
        wet = above <= 0
        rewetted = self.attached[wet]
        if np.any(rewetted > 0):
            self.rewetted += rewetted.sum()
            incident = np.broadcast_to(motion[:, None, :], skin.shape)[wet]
            incident[:, 2] = np.minimum(0., incident[:, 2])
            deposit(skin[wet], incident, rewetted)
            self.attached[wet] = 0.
        # A downward-facing side loses adhesion. Its drainage collects into
        # two continuous rails, so successive rows hang from the moving hull.
        extent = np.maximum(np.linalg.norm(axes[..., 2], axis=1), .04)
        underside = np.clip(-radial[..., 2]/extent[:, None], 0., 1.)
        turning = np.clip((4.4 - motion[:, 2])/3.2, 0., 1.)
        drain = self.attached * -np.expm1(-dt * (.72 + 2.7*turning[:, None] + 7.*underside**2))
        self.attached -= drain
        # The lower edge of each runnel feeds its own part of the curtain.
        # Using sectors also keeps the draining film on the visible bank
        # when the opposite side of the rotated ellipse lies above it.
        side = np.arange(8)[:, None] == (np.arange(len(self.angle)) // 4)
        mass = np.einsum("nk,sk->sn", drain, side)
        mean = np.einsum("nk,nkj,sk->snj", drain, skin, side) / np.maximum(mass[..., None], 1e-12)
        # Project each mean back to the outer skin to avoid starting a falling
        # sheet inside the opaque body.
        root = mean - centers
        weights = np.einsum("snj,naj->sna", root, axes)
        weights /= np.maximum((axes**2).sum(axis=2), 1e-6)
        weights /= np.maximum(np.linalg.norm(weights, axis=2, keepdims=True), 1e-6)
        root = np.einsum("sna,naj->snj", weights, axes)
        start = centers + 1.08*root
        start[..., 2] = np.maximum(start[..., 2], height(start[..., 0], start[..., 1])+.045)
        velocity = .56 * motion[None, :, :] + .65*root/extent[None, :, None]
        velocity[..., 2] -= 1.15
        if self.contact:
            # Water sliding down the exposed lip slips vertically against the
            # rising skin. Its horizontal momentum carries it under the nose.
            tangent = np.gradient(skin, axis=0).mean(axis=1)
            tangent /= np.maximum(1e-8, np.linalg.norm(tangent, axis=1, keepdims=True))
            slip = -1.8*tangent[:, 2:3]*tangent
            slip[:, 2] -= .90 + .29*np.maximum(0., motion[:, 2])
            velocity += self.contact * (slip + motion*[.44, .30, -.27])
        fine = mass * (.055 + .065*np.clip(motion[:, 2]/4., 0., 1.))
        self.sheet.mist.emit(start, velocity, fine)
        self.sheet.gather(start, velocity, mass - fine)
        self.sheet.release(t)

    def coating(self, station, azimuth):
        """Sample optical thickness on the render mesh's material coordinates."""
        if self.attached is None:
            return np.zeros_like(station)
        around = np.gradient(self.skin, axis=1)
        lengthwise = np.gradient(self.skin, axis=0)
        area = np.linalg.norm(np.cross(around, lengthwise), axis=2)
        film = self.attached / np.maximum(area, .002)
        index = azimuth * (len(self.angle)/(2*np.pi))
        i = np.minimum(station.astype(int), len(film)-2)
        j0 = index.astype(int)
        j1 = (j0 + 1) % len(self.angle)
        a, b = station-i, index-j0
        j0 %= len(self.angle)
        thickness = ((1.-a)*((1.-b)*film[i, j0] + b*film[i, j1])
                     + a*((1.-b)*film[i+1, j0] + b*film[i+1, j1]))
        # Specular threads modulate the film when it gets thin enough to
        # transmit the mottled skin. Thick water remains continuous.
        thread = .53 + .47*np.sin(12*azimuth)**4
        return -np.expm1(-455.*thickness * thread)


def _join_optics(layers):
    return tuple(np.concatenate(parts) for parts in zip(*layers))


class _ExitWash:
    """Air entrained in the surface layer as water flows out of the breach."""

    interval = 1 / 30
    angles = np.array([-.87, -.54, -.19, .35, .96])

    def __init__(self):
        self.xy = np.empty((0, 2))
        self.velocity = self.xy.copy()
        self.air = np.empty(0)
        self.width = np.empty(0)
        self.spreading = np.empty(0)
        self.persistence = np.empty(0)
        self.feed = np.zeros((2, 5))
        self.origin = np.zeros((2, 5, 2))
        self.momentum = np.zeros_like(self.origin)
        self.elapsed = 0.

    def advance(self, dt, impact_mixing=0.):
        self.xy += self.velocity * dt
        self.velocity *= np.exp(-dt / .94)
        self.air *= np.exp(-dt / self.persistence)
        if impact_mixing > 0.:
            # The return flow mixes the diffuse surface air into the water.
            # The fresh narrow streaks still ride at the surface.
            diffuse = np.clip((self.width - 1.55) / 1.20, 0., 1.)
            self.air *= np.exp(-5. * impact_mixing * diffuse * dt)
        self.width += self.spreading * dt
        self.spreading *= np.exp(-dt / .9)
        keep = self.air > .002
        self.xy, self.velocity = self.xy[keep], self.velocity[keep]
        self.air, self.width, self.spreading = self.air[keep], self.width[keep], self.spreading[keep]
        self.persistence = self.persistence[keep]
        self.elapsed += dt

    def gather(self, edges, tangent, outward, climb, lateral_slip, source):
        # The new opening drives water ahead of the chest and astern of the
        # shoulder. Across each bank there is a continuum of shallow outlets.
        angle = self.angles
        axis = tangent[None, :, None, :] * np.sin(angle)[None, None, :, None]
        across = np.cos(angle) * np.array([1.42, 1.36, 1., 1.31, 2.05])
        lateral = outward[:, :, None, :] * across[None, None, :, None]
        speed = 3.3 + 1.05*climb
        speed = speed[:, None] * np.array([1.21, 1.29, 1., 1.08, 1.32])
        velocity = (axis + lateral) * speed[None, :, :, None]
        # The forward shoulder loses its bubbles first. The aft blowout
        # receives water from across the broad, still-wetted trunk.
        fore = np.linspace(.18, 1., len(climb))
        weight = np.stack((np.full_like(fore, .23), np.full_like(fore, .29),
                           np.full_like(fore, .19), .33*fore, .78*fore), axis=1)
        # Lateral slip loads one bank more than the other as the animal rolls.
        side = np.array([-1., 1.])[:, None]
        bank = 1. + .73*side*np.tanh(lateral_slip/.35)
        supply = 1.85 * bank[..., None] * source[:, None] * weight
        self.feed += supply.sum(axis=1)
        self.origin += np.einsum("snj,snk->skj", edges, supply)
        self.momentum += np.einsum("snkj,snk->skj", velocity, supply)

    def release(self):
        if self.elapsed + 1e-8 < self.interval:
            return
        self.elapsed = 0.
        live = self.feed > 1e-5
        if not np.any(live):
            return
        air = self.feed[live]
        speed = self.momentum[live]/air[:, None]
        self.xy = np.concatenate((self.xy, self.origin[live]/air[:, None]))
        self.velocity = np.concatenate((self.velocity, speed))
        self.air = np.concatenate((self.air, air))
        self.width = np.concatenate((self.width, np.full(len(air), .38)))
        self.spreading = np.concatenate((self.spreading, .59 + .19*np.linalg.norm(speed, axis=1)))
        life = np.broadcast_to([1.38, 1.38, 1.38, 1.23, 1.13], live.shape)
        self.persistence = np.concatenate((self.persistence, life[live]))
        self.feed.fill(0.)
        self.origin.fill(0.)
        self.momentum.fill(0.)


class Water:
    """Advance sequentially, then sample at as many camera rays as needed."""

    spacing = 0.375
    nx, ny = 256, 192
    left, bottom = -35.0, -36.0

    def __init__(self, seed=48, response=None):
        self.t = 0.0
        self.response = response if response is not None else WaterResponse()
        self._rng = np.random.default_rng(seed)
        self._eta = np.zeros((self.ny, self.nx))
        self._dx = self._eta.copy()
        self._dy = self._eta.copy()
        self._foam = self._eta.copy()
        self._runoff_foam = self._eta.copy() if self.response.exit_contact else None
        self._jet_u = self._eta.copy()
        self._jet_v = self._eta.copy()
        kx = 2 * np.pi * np.fft.rfftfreq(self.nx, self.spacing)
        ky = 2 * np.pi * np.fft.fftfreq(self.ny, self.spacing)
        k = np.hypot(kx[None, :], ky[:, None])
        self._frequency = np.sqrt(G * k)
        # eta_t = |k| phi at the deep-water surface. Its horizontal flow is
        # grad(phi). The zero mode has no velocity.
        inv_k = np.divide(1.0, k, out=np.zeros_like(k), where=k > 0)
        self._flow_x = 1j * kx[None, :] * inv_k
        self._flow_y = 1j * ky[:, None] * inv_k
        x = self.left + np.arange(self.nx)[None, :] * self.spacing
        y = self.bottom + np.arange(self.ny)[:, None] * self.spacing
        angle = KX[:, None, None] * x + KY[:, None, None] * y + PHASE[:, None, None]
        self._swell_sine = np.sin(angle)
        self._swell_cosine = np.cos(angle)
        self._emerged = False
        self._free_foam = False
        self._damping = 0.065 + 0.021 * k**2
        self._elevation = np.zeros(k.shape, complex)
        self._speed = np.zeros_like(self._elevation)
        self._dt = None
        axis = np.arange(-7, 8)
        ox, oy = np.meshgrid(axis, axis)
        self._ox, self._oy = ox.ravel(), oy.ravel()
        self._previous = None
        self._old_load = None
        self._xyz = np.empty((0, 3))
        self._velocity = np.empty((0, 3))
        self._radius = np.empty(0)
        self._spray_credit = 0.0
        self._film = _FlipperFilm(self.response.film_seconds, self.response.fin_runoff)
        self._impact = _ImpactSheet(self.response)
        self._runoff = _HullRunoff(self.response) if self.response.hull_carry else None
        self._surface_spray = (_Mist(carry=(.58, 1.), drag_time=.56, expansion=.90,
                                    samples=self.response.spray_samples, settling=1.45)
                               if self.response.whitewater else None)
        self._wash = _ExitWash() if self._surface_spray is not None else None
        self._fluke_wake = _FlukeWake()

    def _stencil(self, xy, widths):
        """Indices and area-normalized section footprints on the wave grid."""
        ix = (xy[:, 0] - self.left) / self.spacing
        iy = (xy[:, 1] - self.bottom) / self.spacing
        cols = np.floor(ix).astype(int)[:, None] + self._ox
        rows = np.floor(iy).astype(int)[:, None] + self._oy
        d2 = (cols - ix[:, None]) ** 2 + (rows - iy[:, None]) ** 2
        weight = np.exp(-0.5 * d2 * (self.spacing / widths[:, None]) ** 2)
        weight /= weight.sum(axis=1, keepdims=True) * self.spacing**2
        valid = (cols >= 0) & (cols < self.nx) & (rows >= 0) & (rows < self.ny)
        indices = np.clip(rows * self.nx + cols, 0, self.nx * self.ny - 1)
        return indices, weight * valid

    def _field(self, indices, weights):
        return np.bincount(
            indices.ravel(), weights.ravel(), minlength=self.nx * self.ny
        ).reshape(self.ny, self.nx)

    def _sections(self, t, centers, radii, axes=None):
        lengths = np.linalg.norm(np.gradient(centers, axis=0), axis=1)
        lengths[[0, -1]] *= 0.5
        sea = _swell(*centers[:, :2].T, t)
        depth = sea - centers[:, 2]
        edge = None
        if axes is None:
            ratio = np.clip(depth / radii, -1., 1.)
            width = radii * np.sqrt(1 - ratio**2)
        else:
            ratio, edge = section_waterline(centers, axes, sea)
            width = .5*np.linalg.norm(edge[1, :, :2]-edge[0, :, :2], axis=1)
        # The unit-circle segment fraction also applies to an ellipse.
        area = radii**2 * (np.arccos(-ratio) + ratio * np.sqrt(1 - ratio**2))
        return area * lengths, width, depth, sea, lengths, edge

    def _propagate(self, load_change, dt):
        if self._dt != round(dt, 9):
            self._dt = round(dt, 9)
            self._cos = np.cos(self._frequency * dt)
            self._sin = np.sin(self._frequency * dt)
            self._sin_over_w = np.sinc(self._frequency * dt / np.pi) * dt
            self._decay = np.exp(-self._damping * dt)
        h, v = self._elevation, self._speed
        source = np.fft.rfft2(load_change)
        self._speed = self._decay * (v * self._cos - h * self._frequency * self._sin)
        self._elevation = self._decay * (h * self._cos + v * self._sin_over_w) + source
        self._eta = np.fft.irfft2(self._elevation, s=(self.ny, self.nx))
        self._dy, self._dx = np.gradient(self._eta, self.spacing)

    def _spawn(self, work, vel, xy, widths, sea, normal):
        # Marker density scales with section volume rate and crossing speed.
        # Accumulate fractional markers so changing fps does not thin the spray.
        self._spray_credit += work.sum() * 13
        count = int(self._spray_credit)
        if count == 0:
            return
        self._spray_credit -= count
        i = self._rng.choice(len(xy), count, p=work / work.sum())
        side = normal[i] * self._rng.choice([-1, 1], size=(count, 1))
        tangent = np.column_stack((-side[:, 1], side[:, 0]))
        launch = xy[i] + side * widths[i, None]
        launch += self._rng.normal(0, 0.15, (count, 1)) * tangent
        launch_height = sea[i] + self._lookup(self._eta, *launch.T)
        start = np.column_stack((launch, launch_height + 0.07))
        crossing = np.abs(vel[i, 2])
        # At re-entry the two water sheets peel out from the local waterline.
        # Upward motion sheds a smaller amount of water along the hull.
        jet = np.where(vel[i, 2] < 0, 0.92, 0.55) * crossing
        outward = side * (self._rng.uniform(0.30, 1.12, count) * jet)[:, None]
        horizontal = outward + 0.24 * vel[i, :2] + self._rng.normal(0, 0.32, (count, 2))
        vertical = self._rng.uniform(0.48, 1.27, count) * jet + 0.3
        self._xyz = np.concatenate((self._xyz, start))
        self._velocity = np.concatenate(
            (self._velocity, np.column_stack((horizontal, vertical)))
        )
        self._radius = np.r_[self._radius, self._rng.uniform(0.035, 0.105, count)]

    def _surface_velocity(self, t):
        shape = (self.ny, self.nx)
        u = np.fft.irfft2(self._flow_x * self._speed, s=shape)
        v = np.fft.irfft2(self._flow_y * self._speed, s=shape)
        # Airy orbital velocity at z=0 is a*omega along k, in phase with
        # elevation. Reuse the spatial phase of each swell on the fixed grid.
        for j, (a, omega, direction) in enumerate(zip(AMPLITUDE, OMEGA, DIRECTION)):
            orbit = (
                a
                * omega
                * (
                    self._swell_sine[j] * np.cos(omega * t)
                    - self._swell_cosine[j] * np.sin(omega * t)
                )
            )
            u += orbit * np.cos(direction)
            v += orbit * np.sin(direction)
        return u + self._jet_u, v + self._jet_v

    def _advect_foam(self, t, dt):
        # A finite-volume flux transports the amount of entrained air. Each
        # face transfers the same amount out of one cell and into the next.
        # Limited reconstruction keeps sharp foam boundaries without ringing.
        velocity = self._surface_velocity(t)
        courant = dt / self.spacing * max(np.max(np.abs(v)) for v in velocity)
        substeps = max(1, int(np.ceil(courant / 0.45)))
        for _ in range(substeps):
            for axis, v in zip((1, 0), velocity):
                c = self._foam
                forward = np.roll(c, -1, axis=axis) - c
                backward = np.roll(forward, 1, axis=axis)
                slope = np.where(
                    forward * backward > 0,
                    np.sign(forward) * np.minimum(abs(forward), abs(backward)),
                    0,
                )
                speed = 0.5 * (v + np.roll(v, -1, axis=axis))
                upstream = np.where(
                    speed >= 0, c + 0.5 * slope, np.roll(c - 0.5 * slope, -1, axis=axis)
                )
                flux = speed * upstream * dt / (substeps * self.spacing)
                self._foam += np.roll(flux, 1, axis=axis) - flux

    def _deposit(self, xyz, amount):
        col = np.rint((xyz[:, 0] - self.left) / self.spacing).astype(int)
        row = np.rint((xyz[:, 1] - self.bottom) / self.spacing).astype(int)
        inside = (col >= 0) & (col < self.nx) & (row >= 0) & (row < self.ny)
        np.add.at(self._foam, (row[inside], col[inside]), amount[inside])

    def _land_sheet(self, xyz, velocity, volume, rebound_scale=1.):
        # Each falling ligament entrains a short streak of bubbles in its own
        # direction of travel. Its residual horizontal momentum accelerates a
        # shallow layer. Subsequent wave advection draws out these streaks.
        if self._surface_spray is not None:
            incident = np.maximum(0., -velocity[:, 2])
            rebound = (.16 * self.response.whitewater * volume * rebound_scale
                       * np.clip((incident - .45) / 3.6, 0., 1.))
            throw = .76*velocity
            throw[:, 2] = .34*incident + .35
            self._surface_spray.emit(xyz, throw, rebound)
            volume = volume - rebound
        amount = 19 * volume * np.maximum(1.0, -velocity[:, 2])
        skim_time = np.minimum(0.32, -velocity[:, 2] / G * 0.55)
        for fraction, weight in (
            (0.08, 0.32),
            (0.31, 0.39),
            (0.61, 0.21),
            (0.92, 0.08),
        ):
            xy = xyz[:, :2] + velocity[:, :2] * (fraction * skim_time)[:, None]
            col = np.rint((xy[:, 0] - self.left) / self.spacing).astype(int)
            row = np.rint((xy[:, 1] - self.bottom) / self.spacing).astype(int)
            inside = (col >= 0) & (col < self.nx) & (row >= 0) & (row < self.ny)
            cells = (row[inside], col[inside])
            np.add.at(self._foam, cells, weight * amount[inside])
            # Inelastic mixing of the sheet with 14 cm of surface water.
            # Multiple parcels hitting the same cell share one momentum budget.
            idx = cells[0] * self.nx + cells[1]
            unique, key = np.unique(idx, return_inverse=True)
            source = weight * volume[inside]
            mixed = np.bincount(key, weights=source)
            cell = self.spacing**2 * 0.14
            for field, component in ((self._jet_u, 0), (self._jet_v, 1)):
                momentum = np.bincount(
                    key, weights=source * velocity[inside, component]
                )
                flat = field.ravel()
                flat[unique] = (cell * flat[unique] + momentum) / (cell + mixed)

    def _land_surface_spray(self, xyz, velocity, volume):
        # The fine return goes directly into the aerated layer. It does not
        # have the energy for another ballistic rebound.
        self._deposit(xyz, 26*volume*(1. + .62*np.maximum(0., -velocity[:, 2])))

    def _land_runoff(self, xyz, velocity, volume, axis, slip):
        self._land_sheet(xyz, velocity, volume)
        impact = np.maximum(0., -velocity[:, 2] - .33)
        air = self.response.exit_contact * volume*impact
        live = air > 1e-8
        if not np.any(live):
            return
        # Combine fine droplets landing in the same surface cell before
        # distributing their common impulse over the wave grid.
        xy = xyz[live, :2]
        cells = np.floor((xy - [self.left, self.bottom])/self.spacing).astype(int)
        _, group = np.unique(cells, axis=0, return_inverse=True)
        air = air[live]
        weight = np.bincount(group, weights=air)

        def mean(values):
            return np.bincount(group, weights=air*values) / weight

        position = np.column_stack((mean(xy[:, 0]), mean(xy[:, 1])))
        carried = np.column_stack((mean(velocity[live, 0]), mean(velocity[live, 1])))
        impulse = mean(impact[live])
        # A falling sheet turns into a shallow wall jet in the receiving
        # water. Its bubble footprint spreads along the surface normal to
        # the line of impact, carrying the incoming horizontal momentum.
        normal = np.array([-axis[1], axis[0]])
        skew = np.tanh(slip/.35)
        directions = np.array([-.55, -.29, .08, .36, .65])
        side = np.array([-1., 1.])[:, None]
        out = (.72*np.sin(directions)[None, :, None]*axis
               + side[..., None]*np.cos(directions)[None, :, None]*normal)
        share = np.broadcast_to((1. + .78*side*skew), out.shape[:2]) / directions.size
        parcel = weight * share[..., None]
        drift = .64*carried + out[:, :, None, :]*impulse[None, None, :, None]
        # Integrate the portion of the surface flow that stays aerated over
        # its short mixing length. The bright core starts at the actual hit.
        for travel, gain, width in ((.025, 3.3, .36), (.24, 5.3, .49),
                                    (.46, 4.1, .53), (.65, 3.6, .39)):
            xy = position + travel*drift
            idx, kernel = self._stencil(xy.reshape(-1, 2), np.full(parcel.size, width))
            self._runoff_foam += self._field(idx, kernel * (gain*parcel.reshape(-1, 1)))

    def _exit_splash(self, edges, tangent, normal, vel, radii, leaving, height, wet):
        climb = np.maximum(0., vel[:, 2])
        opening = .13 + .87*np.clip((.94 - wet)/.25, 0., 1.)
        source = leaving * opening * np.clip((climb - .40)/3.4, 0., 1.)
        if not np.any(source > 0):
            return
        gain = self.response.whitewater
        sides = np.array([-1., 1.])[:, None, None]
        outward = sides * normal
        speed = np.linalg.norm(vel[:, :2], axis=1)
        # The rising hull pulls water up from the section opening. It spills
        # down and away on either side, leaving an aerated wake astern.
        lateral = 1.1 + .60*climb + .65*radii
        outflow = outward*lateral[:, None] - tangent*(.68*speed)[:, None]
        start = np.concatenate((edges, (height(*np.moveaxis(edges, -1, 0)) + .045)[..., None]), axis=-1)
        launch = np.concatenate((outflow, np.broadcast_to((.54 + .27*climb)[None, :, None],
                                                         start.shape[:2] + (1,))), axis=-1)
        volume = np.broadcast_to(.017*gain*source, start.shape[:2])
        self._surface_spray.emit(start, launch, volume)
        slip = np.sum(vel[:, :2]*normal, axis=1)
        self._wash.gather(edges, tangent, outward, climb, slip, gain*source)

    def _fall(self, dt, t):
        if not len(self._xyz):
            return
        self._xyz += self._velocity * dt
        self._xyz[:, 2] -= 0.5 * G * dt**2
        self._velocity[:, 2] -= G * dt
        self._velocity[:, :2] *= np.exp(-0.22 * dt)
        xy = self._xyz[:, :2]
        sea = _swell(*xy.T, t) + self._lookup(self._eta, *xy.T)
        hit = (self._xyz[:, 2] <= sea) & (self._velocity[:, 2] < 0)
        if hit.any():
            self._deposit(
                self._xyz[hit], -1.7 * self._radius[hit] * self._velocity[hit, 2]
            )
            self._xyz = self._xyz[~hit]
            self._velocity = self._velocity[~hit]
            self._radius = self._radius[~hit]

    def advance(self, t, sections, radii, flipper_edges=None, fluke=None, *,
                body_span=None, section_axes=None):
        """Advance the wave field from previous to current hull cross sections."""
        centers = np.asarray(sections, float)
        radii = np.maximum(0.025, np.asarray(radii, float))
        if centers.ndim != 2 or centers.shape != (len(radii), 3) or len(radii) < 2:
            raise ValueError("sections must be (N,3) with N >= 2 and radii (N,)")
        dt = float(t) - self.t
        if self._previous is not None and dt < -1e-9:
            raise ValueError("water must advance in chronological order")
        if self._previous is not None and dt <= 1e-9:
            return
        volume, width, depth, sea, length, waterline = self._sections(t, centers, radii, section_axes)
        xy = centers[:, :2]
        indices, weights = self._stencil(xy, 0.33 + 0.42 * radii)
        # Surface signature of a submerged volume decays with depth (evanescent
        # pressure). Translating it produces a dipole; immersion adds a crest.
        effective = volume * np.exp(-np.maximum(0, depth - radii) / (0.58 + radii))
        load = self._field(indices, weights * effective[:, None])
        if body_span is None and flipper_edges is not None:
            body_span = flipper_edges[1, -1] - flipper_edges[0, -1]
        self._impact.observe_roll(body_span, dt)
        if self._previous is not None:
            self._propagate(0.29 * (load - self._old_load), dt)
            # Until re-entry, foam follows the existing skin/exit model. The
            # large detached patch is released when the bulk of the hull lands.
            wet_fraction = volume.sum() / (np.pi * radii**2 * length).sum()
            # A broad landing sheet also forms when the submerged tail keeps
            # more than a quarter of the hull volume in the water at the apex.
            self._emerged |= wet_fraction < 0.40
            self._free_foam |= self._emerged and wet_fraction >= 0.5
            if self._free_foam or self._surface_spray is not None:
                self._jet_u *= np.exp(-dt / 1.05)
                self._jet_v *= np.exp(-dt / 1.05)
                self._advect_foam(t - 0.5 * dt, dt)
            self._foam *= np.exp(-dt / 2.7)
            if self._runoff_foam is not None:
                # The forward froth drains faster once the closing surface
                # starts pulling it back beneath the descending body.
                closure = np.clip((wet_fraction - .23)/.25, 0., 1.) if self._emerged else 0.
                self._runoff_foam *= np.exp(-dt*(1/.58 + 4*closure))
            mix = 1 - np.exp(-1.65 * dt)
            neighbors = (
                np.roll(self._foam, 1, 0)
                + np.roll(self._foam, -1, 0)
                + np.roll(self._foam, 1, 1)
                + np.roll(self._foam, -1, 1)
            )
            self._foam += mix * (0.25 * neighbors - self._foam)
            self._fall(dt, t)
            vel = (centers - self._previous) / dt
            along = np.gradient(xy, axis=0)
            magnitude = np.maximum(np.linalg.norm(along, axis=1), 1e-8)
            normal = np.column_stack((-along[:, 1], along[:, 0])) / magnitude[:, None]
            if waterline is not None:
                chord = waterline[1, :, :2] - waterline[0, :, :2]
                swap = (chord*normal).sum(axis=1) < 0
                waterline[:, swap] = waterline[::-1, swap]
            dvolume = volume - self._old_volume
            entering = np.maximum(dvolume, 0)
            leaving = np.maximum(-dvolume, 0)
            cross_speed = np.abs(vel[:, 2])
            work = (entering + 0.24 * self.response.ascent_spray * leaving
                    ) * np.maximum(cross_speed - 0.55, 0)
            slam = self._emerged & (vel[:, 2] < -0.65) & (entering > 0)
            # Ascending spray and the separate flipper veil keep their original
            # behaviour. Re-entry transfers water into the coherent sheet.
            self._spawn(np.where(slam, 0.0, work), vel, xy, width, sea, normal)

            def current_height(x, y):
                return _swell(x, y, t) + self._lookup(self._eta, x, y)

            if self._surface_spray is not None:
                self._surface_spray.advance(dt, current_height, self._land_surface_spray)
                impact_mixing = 0.
                if self.response.connected_impact and self._emerged and vel[-1, 2] < -.65:
                    bow = depth[-1]
                    impact_mixing = np.clip(bow / .58, 0., 1.) * np.exp(-max(0., bow - 1.) / .65)
                self._wash.advance(dt, impact_mixing)
            if self._runoff is not None and section_axes is not None:
                runoff_heading = xy[-1] - xy[0]
                runoff_heading /= max(np.linalg.norm(runoff_heading), 1e-8)
                runoff_slip = np.mean(vel[:, 1]*runoff_heading[0] - vel[:, 0]*runoff_heading[1])

                def land_runoff(xyz, velocity, liquid):
                    self._land_runoff(xyz, velocity, liquid, runoff_heading, runoff_slip)

                self._runoff.step(t, dt, centers, section_axes, leaving, vel,
                                  current_height,
                                  land_runoff if self._runoff_foam is not None else self._land_sheet)

            connected = (self.response.connected_impact and section_axes is not None
                         and depth[-1] > -.23)

            def land_impact(xyz, velocity, liquid):
                bow_seal = np.clip((depth[-1] + .03)/.64, 0., 1.)
                rebound = .12 + .88*bow_seal
                if connected:
                    # A glancing return adds foam and surface momentum with
                    # little upward splash. Steeper drops can still rebound.
                    horizontal = np.linalg.norm(velocity[:, :2], axis=1)
                    downward = np.maximum(0., -velocity[:, 2])
                    rebound *= np.clip((downward / np.maximum(horizontal, .1) - .14) / .21, 0., 1.)
                self._land_sheet(xyz, velocity, liquid, rebound_scale=rebound)

            def join_impact_surface(xyz, velocity, liquid):
                self._land_sheet(xyz, velocity, liquid, rebound_scale=0.)

            incoming = np.where(slam, entering, 0.)
            impact_edge, impact_width = waterline, width
            if connected and np.any(incoming):
                ratio, impact_edge = section_waterline(centers, section_axes, current_height(*xy.T))
                chord = impact_edge[1, :, :2] - impact_edge[0, :, :2]
                swap = (chord*normal).sum(axis=1) < 0
                impact_edge[:, swap] = impact_edge[::-1, swap]
                impact_width = .5*np.linalg.norm(chord, axis=1)
                incoming = _contact_discharge(centers, ratio, incoming)
            self._impact.step(
                t,
                dt,
                incoming,
                vel,
                centers,
                impact_width,
                radii,
                normal,
                current_height,
                land_impact if self._surface_spray is not None else self._land_sheet,
                waterline=impact_edge, bow_depth=float(depth[-1]), connected=connected,
                forebody_depth=float(np.mean(depth[-6:])),
                jet_deposit=join_impact_surface if connected else None,
            )
            # Aeration starts at both sides of the hull and at droplet landings.
            # The smaller horizontal skin term leaves a wake while cruising.
            skim = width * length * np.linalg.norm(vel[:, :2], axis=1) * dt
            aeration = self.response.surface_aeration * (0.66 * entering + 0.23 * leaving + 0.06 * skim)
            foam_edges = (xy + np.array([-1., 1.])[:, None, None]*normal*width[:, None]
                          if waterline is None else waterline[..., :2])
            if self._surface_spray is not None:
                self._exit_splash(foam_edges, along / magnitude[:, None], normal, vel,
                                  radii, leaving, current_height, wet_fraction)
                self._wash.release()
            for edge in foam_edges:
                idx, w = self._stencil(edge, 0.27 + 0.13 * radii)
                self._foam += self._field(idx, w * aeration[:, None])
        if flipper_edges is not None:

            def local_height(x, y):
                return _swell(x, y, t) + self._lookup(self._eta, x, y)

            sea_at_edge = local_height(flipper_edges[..., 0], flipper_edges[..., 1])
            self._film.step(flipper_edges, sea_at_edge, dt, local_height, self._deposit)
        self._fluke_wake.advance(t, dt, fluke)
        self._previous = centers.copy()
        self._old_volume = volume
        self._old_load = load
        self.t = float(t)

    def _lookup(self, field, x, y):
        ix = (x - self.left) / self.spacing
        iy = (y - self.bottom) / self.spacing
        col = np.floor(ix).astype(int)
        row = np.floor(iy).astype(int)
        fx, fy = ix - col, iy - row
        valid = (col >= 0) & (col < self.nx - 1) & (row >= 0) & (row < self.ny - 1)
        col = np.clip(col, 0, self.nx - 2)
        row = np.clip(row, 0, self.ny - 2)
        low = field[row, col] * (1 - fx) + field[row, col + 1] * fx
        high = field[row + 1, col] * (1 - fx) + field[row + 1, col + 1] * fx
        return np.where(valid, low * (1 - fy) + high * fy, 0.0)

    def height(self, x, y):
        x, y = np.broadcast_arrays(x, y)
        return _swell(x, y, self.t) + self._lookup(self._eta, x, y)

    def disturbance(self, x, y):
        """Height induced by the hull, excluding ambient swell."""
        x, y = np.broadcast_arrays(x, y)
        return self._lookup(self._eta, x, y)

    def wake(self, x, y):
        """Return hull-induced height, positive XY slope, and foam coverage."""
        x, y = np.broadcast_arrays(x, y)
        dx = self._lookup(self._dx, x, y)
        dy = self._lookup(self._dy, x, y)
        gradient = np.stack((dx, dy, np.zeros_like(dx)), axis=-1)
        foam = -np.expm1(-self._lookup(self._foam, x, y))
        return self._lookup(self._eta, x, y), gradient, foam

    def sample(self, x, y):
        """Return height (m), upward unit normals and aerated surface coverage."""
        x, y = np.broadcast_arrays(x, y)
        height, dx, dy = _swell(x, y, self.t, slopes=True)
        height += self._lookup(self._eta, x, y)
        dx += self._lookup(self._dx, x, y)
        dy += self._lookup(self._dy, x, y)
        length = np.sqrt(1 + dx**2 + dy**2)
        normals = np.stack((-dx / length, -dy / length, 1 / length), axis=-1)
        air = self._lookup(self._foam, x, y)
        if self._runoff_foam is not None:
            air += self._lookup(self._runoff_foam, x, y)
        if self._wash is not None and len(self._wash.air):
            indices, kernel = self._stencil(self._wash.xy, self._wash.width)
            wash = self._field(indices, kernel*self._wash.air[:, None])
            air += self._lookup(wash, x, y)
        foam = -np.expm1(-air)
        return height, normals, foam

    def spray(self, include_film=True):
        """World positions and physical radii of currently airborne markers."""
        impact_points, impact_radius = self._impact.spray()
        points = [self._xyz, impact_points]
        radii = [self._radius, impact_radius]
        for sheet in self._extra_sheets():
            detached, sizes = sheet.spray()
            points.append(detached)
            radii.append(sizes)
        if self._impact.jets is not None:
            loose, sizes = self._impact.jets.spray()
            points.append(loose)
            radii.append(sizes)
        if include_film:
            film, sizes = self.veil()
            points.append(film)
            radii.append(sizes)
        return np.concatenate(points), np.concatenate(radii)

    def jets(self):
        """Streaklines (source, node): centres, 3-D velocities, radii and optical depths.

        Node order is newest first. A zero radius breaks the line. Connect
        nodes only within a source; the oldest nodes can run across the sea.
        """
        if self._impact.jets is None:
            xyz = np.empty((0, 0, 3))
            return xyz, xyz.copy(), np.empty((0, 0)), np.empty((0, 0))
        return self._impact.jets.optical()

    def fluke_wake(self):
        """Submerged trace samples, induced velocities and optical weights."""
        xyz, velocity, strength = self._fluke_wake.streaks()
        below = xyz[:, 2] < self.height(*xyz[:, :2].T)
        return xyz[below], velocity[below], strength[below]

    def mist(self):
        """World centres, Gaussian radii (metres) and centre-ray optical depths."""
        layers = [sheet.mist.optical() for sheet in (self._impact, *self._extra_sheets())]
        if self._impact.flank is not None:
            layers.append(self._impact.flank.ballistic.optical())
        jets = self._impact.jets
        if jets is not None and jets.breakup_mist is not None:
            layers.append(jets.breakup_mist.optical())
        if self._surface_spray is not None:
            layers.append(self._surface_spray.optical())
        return _join_optics(layers)

    def _extra_sheets(self):
        if self._impact.fan is not None:
            yield self._impact.fan
        if self._impact.flank is not None:
            yield self._impact.flank
        if self._runoff is not None:
            yield self._runoff.sheet

    def splash_mesh(self):
        """Material surface of the re-entry splash, world vertices/triangles/opacity."""
        xyz, indices, alpha = self._impact.mesh()
        flank = self._impact.flank
        if flank is None:
            return xyz, indices, alpha
        secondary, faces, opacity = flank.mesh()
        return (np.concatenate((xyz, secondary)), np.concatenate((indices, faces + len(xyz))),
                np.concatenate((alpha, opacity)))

    def bow_fan_mesh(self):
        fan = self._impact.fan
        return fan.mesh() if fan is not None else None

    def runoff_mesh(self):
        return self._runoff.sheet.mesh() if self._runoff is not None else None

    def hull_film(self, station, azimuth):
        return self._runoff.coating(station, azimuth)

    def veil(self):
        """Airborne markers shed by the flippers alone."""
        return self._film.points()

    def veil_mesh(self):
        """World-space vertices, triangle indices and per-face opacity of the sheet."""
        return self._film.mesh()
