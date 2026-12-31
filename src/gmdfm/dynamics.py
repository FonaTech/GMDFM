"""Independent trajectories for a held-equation test. No fitted parameters.

All equations are stated here; integration time is dimensionless. Simulation
and labels run on CPU in float64. Model receives observations only.
"""

from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp

# (sampling interval, substeps, discarded samples, dimension of measured state)
EQUATIONS = {
    "vdp": (0.12, 6, 220, 2),
    "pendulum": (0.10, 5, 60, 2),
    "duffing": (0.16, 8, 400, 3),
    "halvorsen": (0.035, 6, 400, 3),
    "sprott_a": (0.13, 7, 540, 3),
    "thomas": (0.45, 12, 490, 3),
    "lorenz": (0.02, 8, 610, 3),
    "rossler": (0.12, 20, 650, 3),
    "kepler": (0.08, 16, 65, 4),
}
TRAIN_DYN = ("vdp", "pendulum", "duffing", "halvorsen", "sprott_a")
VAL_DYN = ("thomas",)
TEST_DYN = ("lorenz", "rossler", "kepler")


def parameters(name, n, seed):
    rng = np.random.default_rng(seed)

    def u(lo, hi):
        return rng.uniform(lo, hi, n)

    p = np.ones((n, 1))
    dt, sub, burn, d = EQUATIONS[name]
    if name == "vdp":
        x = np.array([u(0.4, 2.2), u(-1.4, 1.4)])
        p = u(0.25, 3)
    elif name == "pendulum":
        x = np.array([u(0.3, 2.65), u(-0.45, 0.45)])
        p = u(0.65, 1.8)
    elif name == "duffing":
        x = np.array([u(-1, 1), u(-0.8, 0.8), u(-np.pi, np.pi)])
        p = u(0.25, 0.45)
    elif name == "halvorsen":
        x = np.array([u(-5.2, -4.75), u(-0.2, 0.2), u(-0.65, -0.35)])
    elif name == "sprott_a":
        x = np.array([u(0.05, 0.65), u(0.6, 1.25), u(-0.1, 0.4)])
    elif name == "thomas":
        x = np.array([u(-3, 3), u(-3, 3), u(-3, 3)])
    elif name == "lorenz":
        x = np.array([u(-14, 14), u(-14, 14), u(12, 38)])
    elif name == "rossler":
        x = np.array([u(-5, 5), u(-5, 5), u(0.05, 1.5)])
    elif name == "kepler":
        # Bound two-body orbit, mu=1, initialised at pericentre.
        a = u(0.8, 1.5)
        e = u(0.05, 0.57)
        theta = u(0, 2 * np.pi)
        r = a * (1 - e)
        v = np.sqrt((1 + e) / r)
        x = np.array([r * np.cos(theta), r * np.sin(theta), -v * np.sin(theta), v * np.cos(theta)])
    else:
        raise KeyError(name)
    return x.astype("float64"), p.reshape(-1), dt, sub, burn


def field(name, x, p):
    a, b = x[:2]
    if name == "vdp":
        return np.array([b, p * (1 - a * a) * b - a])
    if name == "pendulum":
        return np.array([b, -p * np.sin(a)])
    c = x[2]
    if name == "duffing":
        return np.array([b, a - a**3 - 0.22 * b + p * np.cos(c), 1.2 * np.ones_like(c)])
    if name == "halvorsen":
        return np.array(
            [
                -1.4 * a - 4 * b - 4 * c - b * b,
                -1.4 * b - 4 * c - 4 * a - c * c,
                -1.4 * c - 4 * a - 4 * b - a * a,
            ]
        )
    if name == "sprott_a":
        return np.array([b, -a + b * c, 1 - b * b])
    if name == "thomas":
        return np.array([np.sin(b) - 0.18 * a, np.sin(c) - 0.18 * b, np.sin(a) - 0.18 * c])
    if name == "lorenz":
        return np.array([10 * (b - a), a * (28 - c) - b, a * b - (8 / 3) * c])
    if name == "rossler":
        return np.array([-b - c, a + 0.2 * b, 0.2 + c * (a - 5.7)])
    if name == "kepler":
        r3 = (a * a + b * b) ** 1.5
        return np.array([c, x[3], -a / r3, -b / r3])
    raise KeyError(name)


def observe(name, x):
    if name == "duffing":
        return np.array([x[0], x[1], np.cos(x[2])])
    return x.copy()


def simulate(name, n, length, seed, check=False, speed=None):
    x, p, dt, steps, burn = parameters(name, n, seed)
    if speed is not None:
        dt = dt * np.asarray(speed)
        if check:
            raise ValueError("Use scalar time step for the independent solver check")
        steps *= 2
    h = dt / steps
    path = []
    sample = None
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        for t in range(length + burn):
            if t == burn:
                sample = x[:, 0].copy()
            if t >= burn:
                path.append(observe(name, x))
            for _ in range(steps):
                a = field(name, x, p)
                b = field(name, x + 0.5 * h * a, p)
                c = field(name, x + 0.5 * h * b, p)
                d = field(name, x + h * c, p)
                x = x + (h / 6) * (a + 2 * (b + c) + d)
    y = np.stack(path).transpose(2, 0, 1)
    if not np.isfinite(y).all():
        raise FloatingPointError(name)
    if check:
        # Cross-solver check on the first 12 steps of a post-burn-in state.
        ts = np.arange(13) * dt
        oracle = solve_ivp(
            lambda t, x: field(name, x, p[0]),
            (0, ts[-1]),
            sample,
            t_eval=ts,
            method="DOP853",
            atol=1e-12,
            rtol=1e-11,
        )
        if not oracle.success:
            raise ArithmeticError(oracle.message)
        err = np.max(np.abs(observe(name, oracle.y).T - y[0, :13]))
        if err > 3e-4:
            raise ArithmeticError(f"{name}: RK4 short-run crosscheck {err:g}")
        return y, float(err)
    return y


def invariants(s):
    """Kepler energy and angular momentum per unit reduced mass."""
    x, y, u, v = np.moveaxis(s, -1, 0)
    return 0.5 * (u * u + v * v) - 1 / np.maximum(np.hypot(x, y), 1e-10), x * v - y * u
