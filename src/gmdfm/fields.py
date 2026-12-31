"""Rank-independent field extension to one unchanged temporal parameter file.

Public tensors are [time,sites,channels] in C order. A sparse graph defines
the semantics of any coupling. Time, site and channel have separate roles.
The learned map is a conditional graph oscillator.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .features import H, continuous
from .field_structure import compile_layout
from .model import weight_id
from .sources import sha

SEEDS = (137, 229, 337)


def inputs(a):
    x = np.asarray(a, dtype=float)
    if x.ndim != 3 or x.shape[1] != 128 or not np.isfinite(x).all() or min(x.shape) <= 0:
        raise ValueError("Finite [systems,128,sites] required")
    if np.max(np.abs(x)) > 1.0e12:
        raise ValueError("Use sensible physical units, rescale to absolute values below 1e12")
    mu = x[:, -64:].mean((1, 2), keepdims=True)
    sc = x[:, -64:].std((1, 2), keepdims=True).clip(min=1.0e-6)
    return (x - mu) / sc, mu, sc


@torch.inference_mode()
def temporal(core, a, chunk=160):
    """The identical frozen scalar path per site. No cross-sample attention."""
    if core.training or any(p.requires_grad for p in core.parameters()):
        raise ValueError("Model must be frozen")
    b, t, n = a.shape
    stream = np.ascontiguousarray(a.transpose(0, 2, 1)).reshape(-1, t)
    states = []
    outputs = []
    device = core.pos.device
    for j in range(0, len(stream), chunk):
        series = stream[j : j + chunk].T
        # Vectorized point features. Remove all inter-channel features before projection.
        x, last, scale = continuous(series, targets=False)
        x[:, :, 12:36] = 0.0
        v = torch.from_numpy(np.ascontiguousarray(x)).to(device)
        z = core.backbone(core.value(v) + core.kind[1])[:, -1]
        q = core.decode(z, v[:, -1])[..., 1].cpu().numpy()
        outputs.append(q * scale[:, -1, None] + last[:, -1, None])
        states.append(z.cpu().numpy())
    states = np.concatenate(states).reshape(b, n, 128)
    pred = np.concatenate(outputs).reshape(b, n, 12).transpose(0, 2, 1)
    if not np.isfinite(pred).all():
        raise ValueError("Nonfinite temporal state")
    return states.mean(axis=1, dtype=float), pred


def moments(x, geo):
    # Last time used in the acceleration is the very last observed frame.
    u = x[:, -64:]
    r = u[:, 1:-1]
    v = r - u[:, :-2]
    q = geo.contrast(r)
    acc = u[:, 2:] - r - v
    z = np.stack([r, v, q, acc], axis=-1).reshape(len(x), -1, 4)
    gram = z.transpose(0, 2, 1) @ z / z.shape[1]
    rms = np.sqrt(np.maximum(np.diagonal(gram, axis1=1, axis2=2), 1.0e-10))
    corr = gram / (rms[:, :, None] * rms[:, None, :])
    i, j = np.triu_indices(4)
    return np.column_stack([gram[:, i, j], corr[:, i, j], rms]).astype("float32")


class Coefficients(nn.Module):
    def __init__(self):
        super().__init__()
        self.f = nn.Sequential(
            nn.Linear(152, 64), nn.SiLU(), nn.Linear(64, 48), nn.SiLU(), nn.Linear(48, 4)
        )

    def forward(self, a):
        u = self.f(a).sigmoid()
        return torch.stack(
            (0.95 + 0.05 * u[:, 0], 0.012 + 0.24 * u[:, 1], 0.68 * u[:, 2], u[:, 3]), -1
        )


def features(x, g, hidden, mode):
    key = moments(x, g)
    side = hidden * 0.05 if mode == "shared" else np.zeros_like(hidden)
    return np.concatenate([key, side], axis=1).astype("float32")


def make_batch(core, hist):
    x, mu, sd = inputs(hist)
    hidden, base = temporal(core, hist)
    return dict(x=x, mu=mu, sd=sd, hidden=hidden, base=(base - mu) / sd)


def propagate(x, temporal_path, coef, geo, mode):
    q = coef.astype(float).T
    a, b, c, d = (z[:, None] for z in q)
    if mode == "stats":
        d = np.zeros_like(a)
    u = x[:, -1]
    v = u - x[:, -2]
    out = []
    for h in range(H):
        v = a * v - b * u + c * geo.contrast(u)
        u = u + v
        out.append((1.0 - d) * u + d * temporal_path[:, h])
    return np.stack(out, 1)


@torch.inference_mode()
def spatial(net, p, geo, mode="shared"):
    if mode not in ("shared", "stats") or geo.size != p["x"].shape[2]:
        raise ValueError("Geometry or mode")
    inp = features(p["x"], geo, p["hidden"], mode)
    params = net(torch.from_numpy(inp)).cpu().numpy()
    if mode == "stats":
        params[:, 3] = 0
    path = propagate(p["x"], p["base"], params, geo, mode)
    pred = path * p["sd"] + p["mu"]
    if not np.isfinite(pred).all():
        raise ValueError("Nonfinite output")
    return pred, params


def read_field(path, core):
    path = Path(path)
    f = path / "operator.npz"
    cfg = json.loads((path / "operator.json").read_text())
    if sha(f) != cfg["sha256"] or cfg["base_weight_id"] != weight_id(core):
        raise ValueError("Wrong field bundle")
    m = Coefficients()
    with np.load(f, allow_pickle=False) as z:
        m.load_state_dict({k: torch.from_numpy(z[k]) for k in z})
    return m.requires_grad_(False).eval(), cfg


class FieldPredictor:
    def __init__(self, temporal, operator):
        self.core, self.desc = temporal.model, temporal.meta
        with torch.random.fork_rng(devices=[]):
            self.net, self.meta = read_field(operator, self.core)
        if self.meta["variant"] != "shared":
            raise ValueError("Supply a shared operator")

    def predict(self, request):
        allowed = {"schema", "layout", "history", "channels", "cadence", "query_sites", "horizons"}
        if set(request) - allowed or request.get("schema") != "field-0.2":
            raise ValueError("Unknown field version or key")
        geom = compile_layout(request["layout"])
        channels = request["channels"]
        if not isinstance(channels, list) or not channels:
            raise ValueError("Name at least one channel")
        names = [v.get("name", "") for v in channels]
        units = [v.get("unit", "") for v in channels]
        if not all(isinstance(z, str) and z.strip() for z in names + units) or len(names) != len(
            set(names)
        ):
            raise ValueError("Give names and units")
        dt = request["cadence"]
        if (
            not isinstance(dt, dict)
            or type(dt.get("step")) not in (float, int)
            or not np.isfinite(dt["step"])
            or dt["step"] <= 0
            or not isinstance(dt.get("unit"), str)
            or not dt["unit"].strip()
        ):
            raise ValueError("Regular positive time step and unit required")
        if geom.size * len(names) > 100000:
            raise ValueError(
                "This reference implementation allows 100000 site-channel pairs per call"
            )
        raw = np.asarray(request["history"], dtype=np.float64)
        n = geom.size
        ch = len(names)
        # Flat site order, optional explicit grid or omission of singleton channel.
        shapes = {(128, n, ch), (128, *geom.shape, ch)}
        if ch == 1:
            shapes |= {(128, n), (128, *geom.shape)}
        if raw.shape not in shapes:
            raise ValueError("Shape mismatch. Provide [128,sites,channels] in C order")
        subset = request.get("query_sites", list(range(n)))
        h = request.get("horizons", list(range(1, 13)))
        for seq, lo, hi in [(subset, 0, n - 1), (h, 1, 12)]:
            if (
                not isinstance(seq, list)
                or not seq
                or not all(type(i) is int and lo <= i <= hi for i in seq)
                or len(set(seq)) != len(seq)
            ):
                raise ValueError("Invalid or duplicate query index")
        a = raw.reshape(128, n, ch).transpose(2, 0, 1)
        p = make_batch(self.core, a)
        pred, coef = spatial(self.net, p, geom)

        def select(b):
            return b.transpose(1, 2, 0)[np.array(h) - 1][:, subset].tolist()

        return dict(
            schema=request["schema"],
            weight_id=self.desc["weight_id"],
            operator_id=self.meta["sha256"],
            graph_id=geom.identity(),
            layout_kind=geom.kind,
            rank=geom.rank,
            physical_site_count=geom.size,
            storage_shape=geom.shape,
            axis_names=geom.labels,
            channels=channels,
            site_indices=subset,
            cadence=dt,
            horizons=h,
            shape="horizon, selected site (row-major), channel",
            forecast=select(pred),
            independent_temporal=select(p["base"] * p["sd"] + p["mu"]),
            coefficient_names=["momentum", "restoring", "neighbour", "temporal_mix"],
            coefficients_by_channel=coef.tolist(),
            limits="Separate channels. Assumes commensurable sites and a regular clock. No calibrated spatial interval.",
        )
