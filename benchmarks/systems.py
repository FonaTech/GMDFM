"""Four simulation families held out from temporal training."""

from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp

SYSTEMS = {
    # Realisations, random seed, dimension, dt, internal RK4 subdivisions, burn-in.
    "l96": (96, 210741, 8, 0.035, 10, 460),
    "euler": (96, 210742, 3, 0.16, 8, 24),
    "heiles": (96, 210743, 4, 0.13, 10, 80),
    "henon": (96, 210744, 2, 1, 1, 300),
}
LENGTH = 128 + 240
INERTIA = np.array([1.0, 1.5, 2.1])


def initial(name):
    n, seed, d, dt, subs, burn = SYSTEMS[name]
    g = np.random.default_rng(seed)
    p = None
    if name == "l96":
        p = g.uniform(7.0, 9.0, (n, 1))
        state = g.normal(0, 1, (n, d))
    elif name == "euler":
        direction = g.normal(size=(n, d))
        state = (
            direction
            / np.linalg.norm(direction, axis=1, keepdims=True)
            * g.uniform(0.8, 1.75, (n, 1))
        )
    elif name == "heiles":
        # Energy below 1/6. Initial positions are strictly in the central well.
        theta = g.uniform(-np.pi, np.pi, n)
        angle = g.uniform(-np.pi, np.pi, n)
        radius = g.uniform(0.01, 0.14, n)
        x = radius * np.cos(theta)
        y = radius * np.sin(theta)
        speed = np.sqrt(2 * (g.uniform(0.035, 0.12, n) - potential(x, y)))
        state = np.stack([x, y, speed * np.cos(angle), speed * np.sin(angle)], 1)
    elif name == "henon":
        state = g.uniform([-0.12, -0.05], [0.12, 0.05], (n, d))
    return state, p


def potential(x, y):
    return 0.5 * (x * x + y * y) + x * x * y - y * y * y / 3


def rhs(name, u, p):
    if name == "l96":
        return (np.roll(u, -1, 1) - np.roll(u, 2, 1)) * np.roll(u, 1, 1) - u + p
    if name == "euler":
        x, y, z = u.T
        i, j, k = INERTIA
        return np.stack([(j - k) / i * y * z, (k - i) / j * z * x, (i - j) / k * x * y], 1)
    if name == "heiles":
        x, y, px, py = u.T
        return np.stack([px, py, -x - 2 * x * y, -y - x * x + y * y], 1)
    raise ValueError("Unknown continuous equation")


def invariants(name, u):
    if name == "heiles":
        x, y, px, py = np.moveaxis(u, -1, 0)
        return dict(energy=0.5 * (px**2 + py**2) + potential(x, y))
    if name == "euler":
        return dict(
            energy=0.5 * np.sum(INERTIA * u * u, -1),
            momentum_squared=np.sum((INERTIA * u) ** 2, -1),
        )
    return {}


def generate(name):
    n, seed, d, dt, subs, burn = SYSTEMS[name]
    u, p = initial(name)
    out = np.empty((n, LENGTH, d))
    h = dt / subs
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        for step in range(burn + LENGTH):
            if step >= burn:
                out[:, step - burn] = u
            if name == "henon":
                x, y = u.T
                u = np.stack([1.0 - 1.4 * x * x + y, 0.3 * x], 1)
            else:
                for _ in range(subs):
                    a = rhs(name, u, p)
                    b = rhs(name, u + h * a / 2, p)
                    c = rhs(name, u + h * b / 2, p)
                    f = rhs(name, u + h * c, p)
                    u = u + h / 6 * (a + 2 * b + 2 * c + f)
    if not np.isfinite(out).all() or len(np.unique(out[:, 0], axis=0)) != n:
        raise RuntimeError("Invalid paths")
    meta = dict(
        n=n,
        seed=seed,
        dimensions=d,
        sample_dt=dt,
        substeps=subs,
        burn=burn,
        history=128,
        rollout=240,
        min_scale64=float(out[:, 64:128].std(1).min()),
        maximum_coordinate=float(abs(out).max()),
    )
    if name == "henon":
        # Independently check each recurrence on its preceding state. Never
        # treat long-horizon disagreement of two chaotic paths as solver error.
        x, y = out[:, :-1, 0], out[:, :-1, 1]
        rx = out[:, 1:, 0] - (1 + y - 1.4 * x**2)
        ry = out[:, 1:, 1] - 0.3 * x
        meta["max_single_step_residual"] = float(max(abs(rx).max(), abs(ry).max()))
        if meta["max_single_step_residual"] > 1.0e-12:
            raise FloatingPointError(name)
    else:
        # Sample 127 is the final observed vector for each trajectory.
        ref = solve_ivp(
            lambda t, flat: rhs(name, flat.reshape(n, d), p).ravel(),
            (0, 12 * dt),
            out[:, 127].ravel(),
            method="DOP853",
            t_eval=np.arange(1, 13) * dt,
            rtol=2.0e-12,
            atol=1.0e-13,
        )
        if not ref.success:
            raise FloatingPointError(ref.message)
        err = ref.y.T.reshape(12, n, d).transpose(1, 0, 2) - out[:, 128:140]
        meta["max_abs_check12"] = float(abs(err).max())
        meta["rms_check12"] = float(np.sqrt((err**2).mean()))
        if meta["max_abs_check12"] > 1.0e-4:
            raise FloatingPointError(name)
        for key, y in invariants(name, out).items():
            rel = abs(y / y[:, :1] - 1.0)
            meta["max_relative_drift_" + key] = float(rel.max())
            if rel.max() > 1.0e-5:
                raise FloatingPointError(name)
    return out, meta
