# Optional independent replay of the mechanical calculation.
from pathlib import Path
import numpy as np, sys, json

D = Path(__file__).resolve().parent

import suspension as m

m.roughness_mm = 2
m.quality = []


def run(n, level):
    # Origin of the longitudinal coordinate and engine phase is B6 frame 0.
    dt = 1 / (60 * n)
    model = m.model(dt)
    d = m.mj.MjData(model)
    t = np.arange(-282 * n, 930 * n + 1) * dt
    h = m.road(t[:, None] * m.V - [0, m.L]) * level
    dh = np.gradient(h, dt, axis=0)
    engine = 8 * np.sin(2 * np.pi * 23.5 * t)
    q = np.empty((len(t), len(m.M)))
    v = q.copy()
    loads = np.empty_like(h)
    for i, f in enumerate(engine):
        q[i], v[i] = d.qpos, d.qvel
        normal = m.PRE + m.KT * (h[i] - d.qpos[2:4]) + m.CT * (dh[i] - d.qvel[2:4])
        loads[i] = normal
        d.qfrc_applied[2:4] = normal - m.PRE
        d.qfrc_applied[7], d.qfrc_applied[0], d.qfrc_applied[1] = f, -f, -m.BAR * f
        m.mj.mj_step(model, d)
    m.audit(*(x[120 * n :] for x in (q, v, h, dh, engine, loads)), dt)
    ix = slice(120 * n, -1, n)
    out = dict(zip(m.M, q[ix].T))
    out.update(
        t=np.arange(1092) / 60,
        s=t[ix] * m.V,
        roadf=h[ix, 0],
        roadr=h[ix, 1],
        normalf=loads[ix, 0],
        normalr=loads[ix, 1],
    )
    out["bar"] = out["grip"] - out["body"] - m.BAR * out["pitch"]
    return out


base = m.road


def X(i):
    return (i - 162) / 60 * m.V


def road(x):
    return (
        base(x)
        + 0.027 * np.exp(-0.5 * ((x - X(504)) / np.where(x < X(504), 0.65, 8.0)) ** 2)
        - 0.014 * np.exp(-0.5 * ((x - X(671)) / 1.65) ** 2)
    )


m.road = road
a = run(80, 1)
b = run(160, 1)
dx = max(abs(a[k] - b[k]).max() for k in ["front", "rear", "body"])
assert dx < 0.0005

with np.load(D / "drive.npz") as cache:
    for key in cache.files:
        np.testing.assert_allclose(cache[key], a[key], rtol=1e-7, atol=1e-8)
print("Motion cache verified. Half-step difference (mm)", dx * 1000)
