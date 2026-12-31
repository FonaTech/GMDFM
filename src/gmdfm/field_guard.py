"""Check the spatial update against observed motion before using it to forecast."""

from __future__ import annotations

import numpy as np

from .fields import spatial

LIMIT = 0.25


def diagnostic(p, geo, co):
    x = p["x"][:, -64:]
    r = x[:, 1:-1]
    before = r - x[:, :-2]
    after = x[:, 2:] - r
    a, b, c = (co[:, i, None, None].astype(float) for i in range(3))
    est = a * before - b * r + c * geo.contrast(r)
    speed = np.sqrt((after**2).mean((1, 2)))
    departure = np.sqrt(((est - after) ** 2).mean((1, 2)))
    score = departure / np.maximum(speed, 1e-8)
    passed = (speed > 1.0e-8) & (score <= LIMIT)
    return score, passed


def checked(net, p, geo):
    first, co = spatial(net, p, geo)
    score, use = diagnostic(p, geo, co)
    base = p["base"] * p["sd"] + p["mu"]
    pred = np.where(use[:, None, None], first, base)
    return dict(guarded=pred, shared=first, temporal=base, score=score, choose_field=use, coef=co)
