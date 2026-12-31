"""Only 0D and 1D system histories are permitted in the spatial training stage."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from .field_data import TRAIN, load
from .fields import Coefficients, features, make_batch
from .model import load_model, weight_id
from .sources import sha

STEPS = 1800


def tensor(a):
    return torch.tensor(np.asarray(a), dtype=torch.float32)


def frozen_set(data, model, device):
    core, meta = load_model(model, device)
    arrays = []
    log = {}
    for key, shapes, _ in TRAIN:
        a, y, g, info = load(data, "train", key)
        if g.rank > 1 or len(a) != 192 or info["split"] != "train":
            raise ValueError("Prospective inputs only")
        p = make_batch(core, a)
        z = [tensor(features(p["x"], g, p["hidden"], mode)) for mode in ["shared", "stats"]]
        arrays.append(
            (
                z,
                tensor(p["x"][:, -2:]),
                tensor(g.adjacency.toarray()),
                tensor(p["base"]),
                tensor((y - p["mu"]) / p["sd"]),
            )
        )
        log[key] = dict(data=info["sha256"], nodes=g.size, systems=len(a), rank=g.rank)
        print("Loaded training histories", key, len(a), flush=True)
    if weight_id(core) != meta["weight_id"]:
        raise ValueError("Base changed")
    return arrays, meta["weight_id"], log


def differentiable(coef, x, A, base, use_temporal):
    a, b, c, d = coef.T.unsqueeze(-1).unbind(0)
    u = x[:, -1]
    v = u - x[:, -2]
    out = []
    for i in range(12):
        v = a * v - b * u + c * (u @ A.T - u)
        u = u + v
        out.append(u)
    path = torch.stack(out, dim=1)
    if use_temporal:
        return (1 - d[:, None]) * path + d[:, None] * base
    return path


def fit(dst, seed, mode, arrays, mid, log):
    dest = Path(dst)
    dest.mkdir(parents=True, exist_ok=True)
    f = dest / "operator.npz"
    if f.exists():
        raise FileExistsError(dest)
    train_seed = np.random.default_rng(42 * seed)
    torch.manual_seed(seed)
    m = Coefficients()
    opt = torch.optim.AdamW(m.parameters(), lr=0.002)
    mode_i = ["shared", "stats"].index(mode)
    running = 0.0
    curve = []
    t = time.perf_counter()
    for j in range(STEPS):
        z, h, adj, baseline, target = arrays[train_seed.integers(len(arrays))]
        ix = train_seed.integers(len(h), size=24)
        pred = differentiable(m(z[mode_i][ix]), h[ix], adj, baseline[ix], not mode_i)
        loss = (pred - target[ix]).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        running += float(loss.item())
        if (j + 1) % 300 == 0:
            curve.append(dict(update=j + 1, training_loss=running / 300))
            running = 0
    np.savez(f, **{k: v.detach().numpy() for k, v in m.state_dict().items()})
    cfg = dict(
        variant=mode,
        seed=seed,
        parameters=sum(p.numel() for p in m.parameters()),
        training=log,
        base_weight_id=mid,
        steps=STEPS,
        batch=24,
        lr=0.002,
        elapsed_seconds=time.perf_counter() - t,
        diagnostics=curve,
        sha256=sha(f),
        source={
            s: sha(Path(__file__).with_name(s + ".py"))
            for s in ["fields", "field_structure", "field_data", "field_train"]
        },
    )
    (dest / "operator.json").write_text(json.dumps(cfg, indent=2))
    print(
        "finished",
        mode,
        seed,
        cfg["parameters"],
        curve[-1],
        round(cfg["elapsed_seconds"], 2),
        flush=True,
    )
