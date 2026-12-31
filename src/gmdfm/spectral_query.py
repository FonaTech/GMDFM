"""Sparse sensor readings -> future values on a high-dimensional periodic grid.

Only grid addresses and low-rank coefficient arrays are materialized. Basis,
sensors and queries are known at the forecast origin. This interface does
not recover information outside the specified product Fourier subspace.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from .field_guard import LIMIT
from .fields import temporal


def require(b, msg):
    if not b:
        raise ValueError(msg)


def addresses(v, d, shape, what, mode=False):
    require(isinstance(v, list) and len(v) > 0, "Nonempty " + what + " list required")
    require(len(v) <= (2048 if mode else 100000), what + " budget exceeded")
    for row in v:
        require(
            isinstance(row, list) and len(row) == d and all(type(j) is int for j in row),
            what + " requires integer tuples",
        )
        if mode:
            require(
                all(-(n - 1) // 2 <= k <= n // 2 and k * 2 != -n for k, n in zip(row, shape)),
                "Unsupported real Fourier frequency",
            )
        else:
            require(all(0 <= k < n for k, n in zip(row, shape)), "Site outside the grid")
    require(len(set(map(tuple, v))) == len(v), "Duplicate " + what)
    return np.asarray(v, dtype=np.int64)


class PeriodicBasis:
    """Equally weighted periodic neighbours along each axis. No self links."""

    def __init__(self, shape, modes):
        require(
            isinstance(shape, list)
            and len(shape) > 0
            and all(type(n) is int and 3 <= n <= 1_000_000 for n in shape),
            "Use periodic axes of integer length 3 to 1000000",
        )
        self.d = len(shape)
        self.shape = tuple(shape)
        self.size = math.prod(shape)
        self.k = addresses(modes, self.d, self.shape, "modes", mode=True)
        self.r = len(modes)
        self.constant = (self.k == 0).all(axis=1).astype(float)
        self.lam = np.cos(self.k * (2 * np.pi / np.array(shape))).mean(axis=1) - 1.0

    def evaluate(self, ids):
        coords = addresses(ids, self.d, self.shape, "sites")
        require(len(ids) * self.r <= 4_000_000, "Use fewer queries per batch")
        out = np.ones((len(ids), self.r), dtype=float)
        for j, n in enumerate(self.shape):
            k = self.k[:, j]
            freq = np.abs(k)
            # Reduce integer arguments before converting to angles.
            angle = (coords[:, j, None] * freq[None, :] % n) * (2 * np.pi / n)
            z = np.where(k >= 0, np.cos(angle), np.sin(angle))
            out *= z * np.where((k == 0) | (freq * 2 == n), 1.0, np.sqrt(2.0))
        require(np.isfinite(out).all(), "Basis overflow")
        return out

    def project(self, x, P):
        require(P.shape[0] >= self.r, "Underdetermined sampling matrix")
        u, s, vh = np.linalg.svd(P, full_matrices=False)
        require(
            s[0] > 0 and s[-1] > 0 and s[0] / s[-1] <= 10000.0, "Ill-conditioned sampling matrix"
        )
        a = (x @ u / s) @ vh
        fit = a @ P.T
        scale = np.sqrt(np.mean(x * x, axis=(1, 2))).clip(min=1e-8)
        return a, float(s[0] / s[-1]), np.sqrt(np.mean((fit - x) ** 2, axis=(1, 2))) / scale


def statistics(a, basis):
    # Intercept is present only when a constant mode is declared. Norm
    # over all grid sites equals coefficient norm, by discrete orthogonality.
    dc = basis.constant
    mu = (a[:, -64:] @ dc).mean(axis=1)[:, None, None]
    z = a - mu * dc
    sd = np.sqrt((z[:, -64:] ** 2).sum(axis=2).mean(axis=1))[:, None, None].clip(min=1.0e-6)
    z = z / sd
    u = z[:, -64:]
    r = u[:, 1:-1]
    v = r - u[:, :-2]
    after = u[:, 2:] - r
    q = r * basis.lam
    block = np.stack([r, v, q, after - v], axis=-1).reshape(len(a), -1, 4)
    gram = block.transpose(0, 2, 1) @ block / 62
    rms = np.sqrt(np.maximum(np.diagonal(gram, axis1=1, axis2=2), 1.0e-10))
    cor = gram / (rms[:, :, None] * rms[:, None, :])
    i, j = np.triu_indices(4)
    feat = np.column_stack([gram[:, i, j], cor[:, i, j], rms])
    return feat, mu, sd, z, (r, v, q, after)


@torch.inference_mode()
def compute(predictor, basis, sensors, queries, x):
    """x is [batch, 128, sensors]. The complete grid is never instantiated."""
    x = np.asarray(x, dtype=float)
    require(
        x.ndim == 3
        and x.shape[1:] == (128, len(sensors))
        and len(x) > 0
        and np.isfinite(x).all()
        and np.max(abs(x)) <= 1.0e12,
        "Finite regular history required",
    )
    require((len(sensors) + len(queries)) * len(x) <= 100000, "Reduce batch or query size")
    P = basis.evaluate(sensors)
    Q = basis.evaluate(queries)
    a, condition, fit = basis.project(x, P)
    feats, mu, sd, z, (r, v, q, after) = statistics(a, basis)
    past = a @ Q.T
    require(np.isfinite(past).all() and np.max(abs(past)) <= 1.0e12, "Change units or check basis")
    hidden, sensor_path = temporal(predictor.core, x)
    _, temp = temporal(predictor.core, past)
    inp = np.column_stack([feats, 0.05 * hidden]).astype("float32")
    co = predictor.net(torch.from_numpy(inp)).cpu().numpy().astype(float)
    rho, kap, beta, mix = (co[:, i, None, None] for i in range(4))
    error = rho * v - kap * r + beta * q - after

    def rms(u):
        return np.sqrt((u * u).sum(axis=2).mean(axis=1))

    speed = rms(after)
    score = rms(error) / np.maximum(speed, 1.0e-8)
    use = (score <= LIMIT) & (speed > 1.0e-8)
    state = z[:, -1:]
    velocity = state - z[:, -2:-1]
    pred = []
    for _ in range(12):
        velocity = rho * velocity - kap * state + beta * (basis.lam * state)
        state = state + velocity
        pred.append(state)
    pure = np.concatenate(pred, axis=1) @ Q.T * sd + mu
    out = (1.0 - mix) * pure + mix * temp
    require(np.isfinite(out).all() and np.isfinite(score).all(), "Invalid output")
    return dict(
        guarded=np.where(use[:, None, None], out, temp),
        spatial=out,
        temporal=temp,
        score=score,
        select=use,
        parameters=co,
        history=past,
        mode_history=a,
        sensor_path=sensor_path,
        fit=fit,
        condition=condition,
    )


def forecast(req, model):
    required = {"schema", "shape", "modes", "sensors", "queries", "history", "channel", "cadence"}
    require(
        set(req) == required and req["schema"] == "periodic-0.1", "Supply a periodic-0.1 request"
    )
    ch, dt = req["channel"], req["cadence"]

    def good(v):
        return isinstance(v, str) and v.strip()

    require(
        isinstance(ch, dict) and good(ch.get("name")) and good(ch.get("unit")),
        "Supply a channel name and unit",
    )
    require(
        isinstance(dt, dict)
        and good(dt.get("unit"))
        and type(dt.get("step")) in (int, float)
        and math.isfinite(dt["step"])
        and dt["step"] > 0,
        "Specify a regular cadence",
    )
    b = PeriodicBasis(req["shape"], req["modes"])
    x = np.asarray(req["history"], dtype=float)
    if x.shape == (128,) and len(req["sensors"]) == 1:
        x = x[:, None]
    y = compute(model, b, req["sensors"], req["queries"], x[None])
    return dict(
        schema=req["schema"],
        weight_id=model.desc["weight_id"],
        operator_id=model.meta["sha256"],
        axis_lengths=b.shape,
        dense_site_count=str(b.size),
        modes=req["modes"],
        channel=ch,
        cadence=dt,
        sensors=req["sensors"],
        queries=req["queries"],
        condition=y["condition"],
        relative_fit_error=float(y["fit"][0]),
        history_residual_ratio=float(y["score"][0]),
        threshold=LIMIT,
        choice="spatial" if y["select"][0] else "temporal",
        shape="12 steps, query locations",
        forecast=y["guarded"][0].tolist(),
        spatial=y["spatial"][0].tolist(),
        temporal=y["temporal"][0].tolist(),
        coefficients=y["parameters"][0].tolist(),
        assumption="Only declared orthogonal modes are reconstructed. Sensor-mean temporal hidden state. No out-of-basis guarantee.",
    )
