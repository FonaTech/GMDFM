"""Compose arbitrary spatial selections and reductions on a direct field prediction."""

from __future__ import annotations

from math import prod

import numpy as np

from .field_guard import LIMIT, diagnostic
from .field_structure import compile_layout
from .fields import inputs


def blocks(g, s):
    """Return retained axis order, shape, and a list of old sites per output site."""
    if not isinstance(s, dict):
        raise ValueError("Each projection requires a specification")
    if set(s) - {"name", "keep", "slice", "reduce", "nodes", "weights"}:
        raise ValueError("Unsupported projection field")
    if "nodes" in s:
        if "keep" in s or "slice" in s:
            raise ValueError("Select explicit nodes or grid axes, not both")
        ids = s["nodes"]
        if (
            not isinstance(ids, list)
            or not ids
            or not all(type(i) is int and 0 <= i < g.size for i in ids)
            or len(set(ids)) != len(ids)
        ):
            raise ValueError("Invalid sites")
        if s.get("reduce", "none") == "none":
            return ["site"], [len(ids)], [[i] for i in ids]
        return [], [], [ids]
    if g.kind != "grid":
        raise ValueError("Specify explicit nodes for an unstructured graph")
    select = s.get("slice", {})
    keep = s.get("keep", [v for v in g.labels if v not in select])
    if (
        not isinstance(keep, list)
        or not isinstance(select, dict)
        or len(set(keep)) != len(keep)
        or set(keep) & set(select)
    ):
        raise ValueError("Each axis has one role")
    if (set(select) | set(keep)) - set(g.labels):
        raise ValueError("Unrecognised axis")
    dims = dict(zip(g.labels, g.shape))
    for k, i in select.items():
        if type(i) is not int or not 0 <= i < dims[k]:
            raise ValueError("Slice index outside layout")
    outshape = [dims[k] for k in keep]
    if len(keep) + len(select) < len(g.labels) and s.get("reduce", "none") == "none":
        raise ValueError("State a reduction for omitted axes")
    groups = [[] for _ in range(prod(outshape))]
    for i in range(g.size):
        n = i
        pt = {}
        for k, a in reversed(list(zip(g.labels, g.shape))):
            n, pt[k] = divmod(n, a)
        if any(pt[k] != j for k, j in select.items()):
            continue
        target = 0
        for k in keep:
            target = target * dims[k] + pt[k]
        groups[target].append(i)
    if any(not c for c in groups):
        raise ValueError("Empty region")
    return keep, outshape, groups


def project(values, geom, spec):
    data = np.asarray(values, dtype=float)
    if data.ndim != 3 or data.shape[1] != geom.size:
        raise ValueError("Expected [time,site,channel]")
    keep, shape, groups = blocks(geom, spec)
    mode = spec.get("reduce", "none")
    if mode not in ("mean", "sum", "max", "min", "none", "weighted_mean"):
        raise ValueError("Unsupported reduction")
    if "weights" in spec and mode != "weighted_mean":
        raise ValueError("Unexpected weights")
    weights = spec.get("weights")
    if mode == "weighted_mean":
        w = np.array(weights, dtype=float)
        if w.shape != (geom.size,) or not np.isfinite(w).all() or w.min() < 0:
            raise ValueError("Supply nonnegative weights per original site")
    out = []
    for group in groups:
        if mode == "none":
            if len(group) != 1:
                raise ValueError("Missing reduction")
            out.append(data[:, group[0], :])
        elif mode == "weighted_mean":
            if w[group].sum() <= 0:
                raise ValueError("No positive weight for an output")
            out.append(np.average(data[:, group, :], axis=1, weights=w[group]))
        else:
            out.append(getattr(np, mode)(data[:, group, :], axis=1))
    v = np.stack(out, axis=1)
    if not np.isfinite(v).all():
        raise ValueError("Overflow in aggregation")
    return dict(
        axis_order=keep,
        spatial_rank=len(shape),
        storage_shape=shape,
        reduction=mode,
        values=v.tolist(),
        shape="horizon, projected site (C order), channel",
    )


def forecast(req, predictor):
    req = dict(req)
    projs = req.pop("projections", [])
    if not isinstance(projs, list) or len(projs) > 256:
        raise ValueError("Expected a list of projections")
    if projs and "query_sites" in req:
        raise ValueError("Use either selection or projection")
    raw = predictor.predict(req)
    g = compile_layout(req["layout"])
    a = np.asarray(req["history"], dtype=float)
    x = a.reshape(128, g.size, -1).transpose(2, 0, 1)
    normalized = inputs(x)[0]
    ratio, use = diagnostic(dict(x=normalized), g, np.array(raw["coefficients_by_channel"]))
    chosen = np.where(use[None, None, :], raw["forecast"], raw["independent_temporal"])
    raw.update(
        unguarded_spatial=raw["forecast"],
        forecast=chosen.tolist(),
        threshold=LIMIT,
        history_residual_ratio=ratio.tolist(),
        channel_decision=["spatial" if i else "temporal" for i in use],
    )
    result = {}
    for spec in projs:
        tag = spec["name"]
        if not isinstance(tag, str) or not tag.strip() or tag in result:
            raise ValueError("Unique output name required")
        result[tag] = project(chosen, g, spec)
    raw["projections"] = result
    return raw
