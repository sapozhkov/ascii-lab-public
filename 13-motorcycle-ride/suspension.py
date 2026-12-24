"""B6. Linearized vertical dynamics relative to the loaded equilibrium, SI.
Erdelyi et al., ISMA 2012 tables 1,2. Our chassis 230 kg, Iyy 72 kg m².
One road for both axles. Check positive contact, phase, half step (<0.5 mm).
"""

from pathlib import Path
import mujoco as mj
import numpy as np

OUT = Path(__file__).parent
roughness_mm = 2
quality = []
V, L = 100 / 3.6, 1.62
SADDLE, BAR = -0.26, 0.48
# Independent absolute coordinates. Positive pitch about -y raises the nose.
M = dict(
    body=230.0,
    pitch=72.0,
    front=24.0,
    rear=28.0,
    torso=70.0,
    head=6.0,
    headpitch=0.032,
    grip=3.0,
)
# Fixed tendons encode linear spring/damper elongations. Motion ratio is
# shock travel divided by wheel travel, hence squared for stiffness and damping.
LINKS = [
    (38000.0, 1200.0, dict(front=1.0, body=-1.0, pitch=-L / 2)),
    (210000 * 0.45**2, 12000 * 0.45**2, dict(rear=1.0, body=-1.0, pitch=L / 2)),
    (49800.0, 574.0, dict(torso=1.0, body=-1.0, pitch=-SADDLE)),
    (11300.0, 215.0, dict(head=1.0, headpitch=-0.039, torso=-1.0)),
    (28.0, 1.28, dict(headpitch=1.0, pitch=-0.38)),
    (72000.0, 148.0, dict(grip=1.0, body=-1.0, pitch=-BAR)),
    (3150.0, 45.0, dict(grip=1.0, torso=-1.0)),
]
KT, CT = np.array([130000.0, 141000.0]), 800.0
weight = (230 + 24 + 28 + 76 + 3) * 9.81
moment = ((24 - 28) * L / 2 + 76 * SADDLE + 3 * BAR) * 9.81
PRE = weight / 2 + np.array([1.0, -1.0]) * moment / L


def model(dt):
    bodies, tendons = "", ""
    for name, m in M.items():
        hinge = "pitch" in name
        kind, axis = ("hinge", "0 -1 0") if hinge else ("slide", "0 0 1")
        mass, inertia = (1.0, m) if hinge else (m, 1.0)
        bodies += f'<body><joint name="{name}" type="{kind}" axis="{axis}"/><inertial pos="0 0 0" mass="{mass}" diaginertia="{inertia} {inertia} {inertia}"/></body>'
    for k, c, coef in LINKS:
        jac = "".join(f'<joint joint="{j}" coef="{a}"/>' for j, a in coef.items())
        tendons += f'<fixed stiffness="{k}" damping="{c}">{jac}</fixed>'
    return mj.MjModel.from_xml_string(
        f'<mujoco><option gravity="0 0 0" timestep="{dt}" integrator="RK4"/><worldbody>{bodies}</worldbody><tendon>{tendons}</tendon></mujoco>'
    )


def profile(x):
    # Same road in spatial coordinates at all amplitudes.
    rng = np.random.default_rng(93100)
    z = np.zeros_like(x, dtype=float)
    for f in np.geomspace(0.033, 0.72, 46):
        z += (
            0.028
            * (0.094 / f) ** 0.62
            * np.sin(2 * np.pi * f * x + rng.uniform(0, 2 * np.pi))
        )
    for center, height, sigma in [
        (8.2, 0.23, 1.32),
        (22, 0.91, 1.32),
        (33, -0.41, 1.47),
        (54, 0.47, 2.1),
        (74, -0.50, 1.27),
        (79, 0.67, 1.43),
        (96, 0.22, 1.65),
        (106, -0.25, 1.5),
    ]:
        z += height * np.exp(-0.5 * ((x - center) / sigma) ** 2)
    return z


extent = abs(profile(np.linspace(0, 4 * V, 25001))).max()


def road(x):
    return roughness_mm * 0.001 * profile(x) / extent


def audit(q, v, h, dh, drive, loads, dt):
    # Perturbation energy about static equilibrium. Integration includes t=4.
    jac = np.array([[coef.get(j, 0.0) for j in M] for _, _, coef in LINKS])
    K, C = np.array([(k, c) for k, c, _ in LINKS]).T
    stretch, speed = q @ jac.T, v @ jac.T
    gravity = 76 * 9.81
    seat = gravity - K[2] * stretch[:, 2] - C[2] * speed[:, 2]
    e = 0.5 * (v**2 @ list(M.values()) + stretch**2 @ K + (h - q[:, 2:4]) ** 2 @ KT)

    def integrate(y):
        return (y.sum() - 0.5 * (y[0] + y[-1])) * dt

    wroad = integrate(((loads - PRE) * dh).sum(axis=1))
    wmotor = integrate(drive * speed[:, 5])
    losses = integrate(speed**2 @ C + CT * ((dh - v[:, 2:4]) ** 2).sum(axis=1))
    change = e[-1] - e[0]
    err = wroad + wmotor - losses - change
    print(
        "work road, engine, losses, stored change, residual (J)",
        np.round([wroad, wmotor, losses, change, err], 5),
    )
    print("seat force N", seat.min(), seat.max())
    print(
        "suspension min / max, mm",
        stretch[:, :2].min(axis=0) * 1000,
        stretch[:, :2].max(axis=0) * 1000,
    )
    print("min tire compression, mm", 1000 * (PRE / KT + h - q[:, 2:4]).min(axis=0))
    print(
        "min-max torso acceleration",
        np.gradient(v[:, 4], dt).min(),
        np.gradient(v[:, 4], dt).max(),
    )
    quality.append(
        [
            float(loads.min()),
            float(seat.min()),
            float((PRE / KT + h - q[:, 2:4]).min() * 1000),
            float(abs(err) / max(wroad + wmotor, 0.001)),
        ]
    )
    assert seat.min() > 0 and loads.min() > 0 and (PRE / KT + h - q[:, 2:4]).min() > 0
    assert abs(err) < 0.01 * max(wroad + wmotor, 0.001)
