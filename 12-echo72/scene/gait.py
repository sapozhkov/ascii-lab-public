"""#72. Planar steady running, SI. Axes right/up, ground y=0. See gait.md."""

from math import acos, atan2, ceil, cos, floor, hypot, radians, sin, sqrt, tanh
import numpy as np

G = 9.81
N = 320


def _sample(a, u):
    p = max(0.0, min(1.0, u)) * (len(a) - 1)
    i = min(int(p), len(a) - 2)
    return a[i] + (a[i + 1] - a[i]) * (p - i)


def _half(km, vx, h, speed, step, stance):
    """Integrate virtual leg from initial contact to midstance (velocity Verlet)."""
    air = step - stance
    d = (step * speed - air * vx) * 0.5
    x, y, vy = -d, 0.515 * h, -0.5 * G * air
    length = hypot(x, y)
    dt = stance / (2 * N)
    ax, ay = 0.0, -G
    states = [(x, y, vx, vy, ax, ay)]
    for _ in range(N):
        vx += ax * dt / 2
        vy += ay * dt / 2
        x += vx * dt
        y += vy * dt
        f = km * max(0.0, length / hypot(x, y) - 1)
        ax, ay = x * f, y * f - G
        vx += ax * dt / 2
        vy += ay * dt / 2
        states.append((x, y, vx, vy, ax, ay))
    return np.array(states)


class Runner:
    """Steady run for the two #72 silhouettes. Phase is a time offset (seconds)."""

    def __init__(self, height=1.78, speed=3.35, duration=10.0, phase=0.0):
        h = self.height = float(height)
        self.speed = float(speed)
        self.duration, self.phase = duration, phase
        # Timing targets for level running around 3.5 m/s.
        self.step = 0.350 * sqrt(h / 1.74) * (3.5 / speed) ** 0.30
        self.stance = 0.221 * sqrt(h / 1.74) * (3.5 / speed) ** 0.62
        self.flight = self.step - self.stance
        self.stride = 2 * self.step
        self.contacts = [
            i * self.step - phase
            for i in range(ceil(phase / self.step), floor((phase + duration) / self.step) + 1)
        ]
        self.bone = 0.238 * h
        self.fore, self.rear, self.sole = 0.095 * h, 0.048 * h, 0.049 * h

        # Symmetric orbit: at midstance the hip is over the toe and vy is zero.
        def trial(z):
            return _half(*z, h, speed, self.step, self.stance)

        z = np.array([160.0 * 1.74 / h, speed + 0.1])
        for _ in range(8):
            residual = trial(z)[-1, [0, 3]]
            if abs(residual).max() < 1.0e-11:
                break
            eps = [1.0e-3, 1.0e-5]
            jac = np.stack(
                [(trial(z + dz)[-1, [0, 3]] - residual) / e for dz, e in zip(np.diag(eps), eps)],
                axis=1,
            )
            z -= np.linalg.solve(jac, residual)
        if abs(trial(z)[-1, [0, 3]]).max() > 1.0e-8:
            raise ValueError("No periodic gait for this height and speed")
        self.km, self.launch_vx = map(float, z)
        half = trial(z)
        self.d = -half[0, 0]
        self.support = np.vstack((half, half[-2::-1] * [-1, 1, 1, -1, -1, 1]))
        self.support[:, 0] += self.d
        self._legs()
        self._torso()
        self.offset = self._body(phase)[0]

    def _body(self, t):
        n = floor(t / self.step)
        u = t - n * self.step
        if u < self.stance:
            state = _sample(self.support, u / self.stance)
        else:
            dt = u - self.stance
            x, y, vx, vy = self.support[-1, :4]
            state = np.array([x + vx * dt, y + vy * dt - G * dt * dt / 2, vx, vy - G * dt, 0.0, -G])
        state[0] += n * self.step * self.speed
        return state

    def force(self, t):
        """Horizontal and vertical ground reaction in multiples of body weight."""
        ax, ay = self._body(t + self.phase)[4:]
        return ax / G, 1.0 + ay / G

    def _plant(self, x, y, a):
        ax = self.d - self.fore * cos(a) + self.sole * sin(a) - x
        ay = y - self.fore * sin(a) - self.sole * cos(a)
        b = 2 * acos(hypot(ax, ay) / (2 * self.bone))
        return atan2(ax, ay), b, a

    def _legs(self):
        # Angle toward the ankle, knee flexion, and foot pitch down.
        self.planted = []
        # Touch down on the forefoot. Solve shoe pitch from the triangle
        # hip/ankle/toe and knee bend; load at IC then turns the heel downward.
        L = hypot(self.d, 0.515 * self.height)
        sole = hypot(self.fore, self.sole)

        def pitch(bend):
            span = 2 * self.bone * cos(radians(bend) / 2)
            return acos((L * L + sole * sole - span * span) / (2 * L * sole))

        al = atan2(self.d, 0.515 * self.height)
        a = atan2(self.fore, self.sole) - al - pitch(21)
        lift = atan2(self.fore, self.sole) + al - pitch(27)
        fx = self.fore * cos(a) - self.sole * sin(a)
        fy = self.fore * sin(a) + self.sole * cos(a)
        x0 = self.d - fx
        y0 = 0.515 * self.height - fy
        radial = -self.bone * sin(radians(21) / 2) * radians(282)
        w = (radial * hypot(x0, y0) + x0 * self.launch_vx + y0 * G * self.flight / 2) / (
            x0 * fy - y0 * fx
        )
        dt = self.stance / (2 * N)
        rate = 39.0
        # Compensate approximate lag of a second-order ankle response.
        push = lift / (1 - 2 * 0.70 / (rate * self.stance / 2))
        for x, y, *_ in self.support:
            # Ankle extensor torque unloads the heel after the hip passes the toe.
            dx = max(0.0, (x - self.d) / self.d)
            if x > 0.0:
                damping = 1.08 if dx == 0 else 0.7
                w += (rate**2 * (push * dx - a) - 2 * damping * rate * w) * dt
                a += w * dt
                if a < 0:
                    a = w = 0.0
            self.planted.append(self._plant(x, y, a))
        self.planted = np.array(self.planted)
        dur = self.stride - self.stance
        q = self.planted[-1].copy()
        v = (q - self.planted[-2]) / dt
        land = self.planted[0]
        # Zero fore-aft speed with the shoe descending into contact.
        pitch_v = -1.2
        angle_v = (fy * pitch_v - self.launch_vx - radial * sin(land[0])) / y0
        land_v = np.array([angle_v, radians(282), pitch_v])
        count = N * 4
        dt = dur / count
        self.free = [q.copy()]
        for j in range(count):
            t = dt * j
            left = dur - t
            if left > self.flight:
                # Hip flexors lead recovery. Knee flexors shorten the free leg.
                if t < self.flight + 0.04:
                    target = np.radians([-47.0, 113.0, 81.0])
                    rate = np.array([23.0, 20.0, 24.0])
                else:
                    target = np.radians([29.0, 46.0, 2.0])
                    rate = np.array([18.0, 12.0, 18.0])
                acc = rate**2 * (target - q) - 1.55 * rate * v
            else:
                # Landing feedback, acceleration from current angle/velocity errors.
                acc = 6 * (land - q) / left**2 - (4 * v + 2 * land_v) / left
            q += dt * (v + 0.5 * dt * acc)
            v += dt * acc
            self.free.append(q.copy())
        self.free = np.array(self.free)

    def _leg(self, t):
        s = t % self.stride
        if s <= self.stance:
            f = s / self.stance
            x, y = _sample(self.support, f)[:2]
            return self._plant(x, y, _sample(self.planted[:, 2], f))
        return _sample(self.free, (s - self.stance) / (self.stride - self.stance))

    def _torso(self):
        # Opposite shoulder follows the thighs via damped elastic coupling.
        m = 2 * N
        dt = self.step / m
        drives = []
        for i in range(2 * m):
            t = i * dt
            left, right = self._leg(t), self._leg(t + self.step)
            delta = right[0] + right[1] / 2 - left[0] - left[1] / 2
            ax, ay = self._body(t)[4:]
            drives.append([tanh(delta * 1.45), 0.47 - 0.004 * ax + 0.002 * ay])
        u, du = np.array([0.0, 0.47]), np.zeros(2)
        rate = np.array([25.0, 21.0])
        self.swing = []
        for cycle in range(4):
            for target in drives:
                if cycle == 3:
                    self.swing.append(u.copy())
                du += (rate**2 * (target - u) - 1.6 * rate * du) * dt
                u += dt * du
        self.swing = np.array(self.swing + [u])

    def pose(self, t):
        t += self.phase
        h = self.height
        x, y = self._body(t)[:2]
        x -= self.offset
        twist, lean = _sample(self.swing, t % self.stride / self.stride)
        sx, sy = x + 0.278 * h * sin(lean), y + 0.278 * h * cos(lean)
        p = {
            "hip": (x, y),
            "shoulder": (sx, sy),
            "neck": (sx + 0.027 * h, sy + 0.025 * h),
            "head": (sx + 0.086 * h, sy + 0.068 * h),
        }
        for side, shift, sign in [("l_", 0.0, 1), ("r_", self.step, -1)]:
            a, b, f = self._leg(t + shift)
            kx = x + self.bone * sin(a + b / 2)
            ky = y - self.bone * cos(a + b / 2)
            ax = kx + self.bone * sin(a - b / 2)
            ay = ky - self.bone * cos(a - b / 2)
            c, s = cos(f), sin(f)
            p[side + "hip"] = (x, y)
            p[side + "knee"] = (kx, ky)
            p[side + "ankle"] = (ax, ay)
            for name, length in [("toe", self.fore), ("heel", -self.rear)]:
                p[side + name] = (ax + length * c - self.sole * s, ay - length * s - self.sole * c)
            u = sign * twist
            ox = sx + 0.033 * h * u
            arm = radians(-29 + 52 * u)
            forearm = arm + radians(64 + 37 * u)
            ex, ey = ox + 0.178 * h * sin(arm), sy - 0.178 * h * cos(arm)
            p[side + "shoulder"] = (ox, sy)
            p[side + "elbow"] = (ex, ey)
            p[side + "wrist"] = (ex + 0.154 * h * sin(forearm), ey - 0.154 * h * cos(forearm))
        return p


def _verify(r):
    """Check the emitted joints, force and modular contacts, including both feet."""
    times = np.linspace(0, r.stride, 2001)
    poses = [r.pose(t) for t in times]
    p = {name: np.array([row[name] for row in poses]) for name in poses[0]}
    step_slip = 0.0
    for i, t in enumerate(r.contacts):
        key = "lr"[i % 2] + "_toe"
        track = np.array([r.pose(t + u)[key] for u in np.linspace(0, r.stance, 41)])
        step_slip = max(step_slip, np.abs(track - [track[0, 0], 0]).max())
    assert step_slip < 1.0e-9
    assert min(p[n][:, 1].min() for n in p if n.endswith(("toe", "heel"))) >= -1.0e-9
    for side in ["l_", "r_"]:
        for a, b in [
            ("hip", "knee"),
            ("knee", "ankle"),
            ("shoulder", "elbow"),
            ("elbow", "wrist"),
            ("heel", "toe"),
        ]:
            lengths = np.linalg.norm(p[side + a] - p[side + b], axis=1)
            assert np.ptp(lengths) < 1.0e-9
    span = np.linalg.norm(p["l_ankle"] - p["hip"], axis=1)
    bend = np.degrees(2 * np.arccos(span / (2 * r.bone)))
    knee_max = bend[times < r.stance].max()
    knee_time = times[np.argmax(bend[times < r.stance])]
    pre = np.flatnonzero(times >= r.stride - r.flight)
    pre_bend = r.stride - times[pre[np.argmin(bend[pre])]]
    assert bend.min() > 0 and 96.0 <= bend.max() <= 121.0
    assert 38.0 <= knee_max <= 50.0 and 0.070 < knee_time < 0.110
    assert np.abs((p["hip"][-1, 0] - p["hip"][0, 0]) / r.stride - r.speed) < 1.0e-9
    forces = np.array([r.force(t) for t in times])
    mean = (forces[:-1] + forces[1:]).mean(axis=0) / 2
    assert abs(mean[0]) < 1.0e-5 and abs(mean[1] - 1) < 1.0e-5
    air = (times > r.stance) & (times < r.step)
    assert np.abs(forces[air]).max() < 1.0e-9
    assert min(p[n][air, 1].min() for n in p if n.endswith(("toe", "heel"))) > 0.0
    accel = np.diff(p["hip"][air], n=2, axis=0) / (times[1] - times[0]) ** 2
    assert np.abs(accel - [0.0, -G]).max() < 1.0e-6
    wrists = p["l_wrist"][:, 0] - p["r_wrist"][:, 0]
    knees = p["l_knee"][:, 0] - p["r_knee"][:, 0]
    opposition = np.corrcoef(wrists, knees)[0, 1]
    assert opposition < -0.60
    print(
        f"{r.height:.2f} m, {r.speed:.2f} m/s | {60 / r.step:.1f} steps/min, "
        f"stance {r.stance * 1000:.1f}, air {r.flight * 1000:.1f} ms, "
        f"k/m {r.km:.2f} s^-2, GRF {forces[:, 1].max():.3f} BW, "
        f"hip excursion {100 * np.ptp(p['hip'][:, 1]):.2f} cm, "
        f"knee IC/stance/swing {bend[0]:.1f}/{knee_max:.1f}/{bend.max():.1f} deg, "
        f"peak {knee_time * 1000:.1f} ms, pre-flex {pre_bend * 1000:.1f} ms, "
        f"pin error {step_slip:.1e} m, mean GRF {mean}, wrist/knee r {opposition:.3f}"
    )
