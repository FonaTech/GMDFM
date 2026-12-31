"""Simulated oscillator fields with fixed train and evaluation geometries."""

import json
from pathlib import Path

import numpy as np

from .field_structure import compile_layout, coords_graph, grid
from .sources import sha

TRAIN = [
    ("scalar", [], []),
    ("chain", [12], ["line"]),
    ("ring16", [16], ["ring"]),
    ("ring24", [24], ["ring"]),
]
TEST = [
    ("point", [], []),
    ("circle", [30], ["ring"]),
    ("plane", [8, 11], ["line", "line"]),
    ("volume", [5, 6, 7], ["line", "line", "line"]),
    ("rank4", [3, 4, 4, 5], ["line"] * 4),
    ("rank6", [2, 3, 2, 3, 2, 3], ["line"] * 6),
    ("cloud12", None, None),
    ("nonlinear", [8, 11], ["line", "line"]),
]


def generate(key, shape, links, seed, n):
    g = np.random.default_rng(seed)
    spec = grid(shape, links) if shape is not None else coords_graph(g.normal(size=(72, 12)), 4)
    geom = compile_layout(spec)
    m = geom.size
    rho = g.uniform(0.987, 0.999, (n, 1))
    spring = g.uniform(0.045, 0.19, (n, 1))
    coupling = g.uniform(0.085, 0.54, (n, 1))
    offset = g.uniform(-5, 5, (n, 1))
    amp = np.exp(g.uniform(-1.0, 1.0, (n, 1)))
    u = g.normal(0, 0.85, (n, m))
    v = g.normal(0, 0.4, (n, m))
    states = []
    for j in range(140):
        states.append(amp * u + offset)
        q = geom.contrast(u)
        if key == "nonlinear":
            q = 1.2 * np.tanh(q / 1.2)
        v = rho * v - spring * u + coupling * q
        u = u + v
    data = np.stack(states, axis=1)
    if not np.isfinite(data).all() or (np.std(data[:, 64:128], axis=(1, 2)) < 1.0e-8).any():
        raise ValueError("Degenerate history")
    return spec, dict(
        x=data[:, :128],
        y=data[:, 128:],
        offset=offset,
        amplitude=amp,
        coefficients=np.column_stack([rho, spring, coupling]),
        sample=np.arange(n),
    )


def prepare(out, train_only=True):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)

    def store(split, key, spec, items, meta):
        p = out / split
        p.mkdir(exist_ok=True)
        geo = compile_layout(spec)
        np.savez_compressed(p / (key + ".npz"), **items)
        rec = dict(
            key=key,
            split=split,
            layout=spec,
            rank=geo.rank,
            sites=geo.size,
            n=len(items["x"]),
            source=meta,
            sha256=sha(p / (key + ".npz")),
            graph_hash=geo.identity(),
        )
        (p / (key + ".json")).write_text(json.dumps(rec, indent=1))
        print(split, key, geo.rank, geo.size, items["x"].shape, flush=True)

    for split, rows, n, seed in [("train", TRAIN, 192, 87800), ("test", TEST, 24, 94100)]:
        if train_only and split != "train":
            break
        for i, (key, shape, links) in enumerate(rows):
            spec, items = generate(key, shape, links, seed + i, n)
            store(
                split,
                key,
                spec,
                items,
                dict(
                    kind="synthetic",
                    law="saturated" if key == "nonlinear" else "linear",
                    seed=seed + i,
                ),
            )


def load(root, split, key):
    d = Path(root) / split
    meta = json.loads((d / (key + ".json")).read_text())
    path = d / (key + ".npz")
    if meta["key"] != key or meta["split"] != split or sha(path) != meta["sha256"]:
        raise ValueError("Modified data")
    with np.load(path, allow_pickle=False) as z:
        x = z["x"]
        y = z["y"]
    geo = compile_layout(meta["layout"])
    if geo.identity() != meta["graph_hash"]:
        raise ValueError("Different adjacency")
    return x, y, geo, meta
