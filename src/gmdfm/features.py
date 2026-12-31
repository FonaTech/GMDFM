"""Right-aligned features for a frozen model. Transformations have no fitted parameters."""

from __future__ import annotations

import numpy as np

T, W, H = 64, 64, 12
HISTORY = T + W
E_DIM = 6
C_DIM = 12 * 3 + 2 * H
PAD = 0
ALPHABET = b"abcdefghijklmnopqrstuvwxyz0123456789 "
_CHARMAP = np.full(256, len(ALPHABET) - 1, dtype=np.int64)
_CHARMAP[list(ALPHABET)] = np.arange(len(ALPHABET))


def moving(z):
    """Trailing window sum, positions W .. len(z)-1. Uses no future values."""
    a = np.cumsum(z, axis=0, dtype=np.float64)
    return (a[W:] - a[:-W]) / W


def continuous(a, targets=True):
    """For one series [time,channel]. Produces [target,origin,feature] and labels.
    Each channel is selected once as target. Other coordinates are exchangeable.
    The target frame uses only observations through its own origin, even in training.
    """
    a = np.asarray(a, dtype=np.float64)
    if a.ndim == 1:
        a = a[:, None]
    if a.ndim != 2 or not np.isfinite(a).all() or a.shape[1] < 1:
        raise ValueError("Expected a finite time × channels matrix")
    n, d = a.shape
    if n < HISTORY + (H if targets else 0):
        raise ValueError("History too short")
    # Shift once to avoid losing precision when a signal has a large constant level.
    x = a - a[0]
    mu = moving(x)
    sc = np.sqrt(np.maximum(moving(x * x) - mu * mu, 0.0)).clip(min=1e-6)
    v = x[W:]
    d1 = np.diff(x, axis=0, prepend=x[:1])
    rms = np.sqrt(np.maximum(moving(d1 * d1), 0)).clip(min=1e-6)
    vel = d1[W:]
    acc = vel - d1[W - 1 : -1]
    jerk = acc - d1[W - 1 : -1] + d1[W - 2 : -2]

    def diff(lag):
        return (v - x[W - lag : -lag]) / sc

    f = np.stack(
        [
            (v - mu) / sc,
            vel / sc,
            acc / sc,
            vel / rms,
            acc / rms,
            jerk / rms,
            rms / sc,
            diff(3),
            diff(6),
            diff(12),
            diff(24),
            np.ones_like(v),
        ],
        axis=-1,
    )
    if d > 1:
        avg = (f.sum(1, keepdims=True) - f) / (d - 1)
        var = ((f * f).sum(1, keepdims=True) - f * f) / (d - 1) - avg * avg
        spread = np.sqrt(np.maximum(var, 0)) if d > 2 else np.zeros_like(f)
    else:
        avg = np.zeros_like(f)
        spread = np.zeros_like(f)
    # Fixed lagged trajectories; all referenced indices <= the forecast origin.
    lagged = np.stack([-diff(lag - h) for lag in (24, 48) for h in range(1, H + 1)], axis=-1)
    feat = np.concatenate((f, avg, spread, lagged), axis=-1).clip(-15, 15)
    if targets:
        fut = np.lib.stride_tricks.sliding_window_view(x[W + 1 :], H, axis=0)
        y = (fut - v[:-H, :, None]) / sc[:-H, :, None]
        return feat[:-H].transpose(1, 0, 2).astype("f"), y.transpose(1, 0, 2).astype("f")
    return feat.transpose(1, 0, 2).astype("f"), a[W:].T.copy(), sc.T.copy()


def byte_bag(s):
    raw = str(s).lower().encode("utf-8")[:160]
    if not raw:
        return np.zeros(len(ALPHABET), dtype="f")
    ids = _CHARMAP[np.frombuffer(raw, dtype="u1")]
    c = np.bincount(ids, minlength=len(ALPHABET)).astype("f")
    return c / max(np.linalg.norm(c), 1e-8)


def event_arrays(share, gaps, questions):
    """At row i all fields describe event i, target refers to event i+1."""
    x = np.asarray(share, dtype=float)
    gap = np.asarray(gaps, dtype=float)
    if x.ndim != 1 or x.shape != gap.shape or len(x) != len(questions):
        raise ValueError("History fields must be equally long one-dimensional arrays")
    if (
        not np.isfinite(x).all()
        or np.any((x < 0) | (x > 1))
        or not np.isfinite(gap).all()
        or np.any(gap < 0)
    ):
        raise ValueError("Expected finite proportions in [0,1] and nonnegative gaps")
    delta = 2 * x - 1
    sign = (x > 0.5).astype(float)
    a = np.stack(
        (delta, sign * 2 - 1, np.abs(delta), np.log1p(gap).clip(0, 5) / 2, gap == 0, x >= 0.95),
        axis=-1,
    )
    t = np.stack([byte_bag(s) for s in questions])
    return np.column_stack((a, t)).astype("f"), sign.astype("f")
