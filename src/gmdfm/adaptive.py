"""Training-only per-domain JEPA gate for the shared model.

The probe consults only two batches the primary optimizer already sees.  No
validation or test observations, labels or externally selected checkpoint enter
the controller.  All decisions are made before the corresponding update.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from .features import E_DIM
from .jepa import (
    CUT,
    GAIN,
    A,
    FutureHead,
    K,
    future_features,
    shift_target,
    target_state,
)
from .train import BATCH, WEIGHT, parts

# This must be the order in SharedDynamics.forward, including when some
# modalities are absent. Only continuous samples can share the same readout.
ORDER = "LNPE"
POLICIES = ("direct", "fixed", "auto", "own", "mean", "permuted", "mismatch", "longer")
REPLAY = ("mean", "permuted", "mismatch")


@dataclass(frozen=True)
class Options:
    domains: str = "LNEP"
    policy: str = "auto"
    steps: int = 4000
    seed: int = 17
    every: int = 25
    burn: int = 100
    scale: float = GAIN
    ceiling: float = 0.24
    decay: float = 0.75
    mix: float = 0.5
    open_at: float = 0.15
    close_at: float = 0.03
    saturation: float = 0.75
    floor: float = 0.001
    balance: bool = False

    def __post_init__(self):
        if (
            not isinstance(self.domains, str)
            or not self.domains
            or self.domains != "".join(k for k in "LNEP" if k in self.domains)
        ):
            raise ValueError("Supply one or more unique members of LNEP in that order")
        if self.policy not in POLICIES:
            raise ValueError("Unknown policy")
        if type(self.balance) is not bool:
            raise ValueError("balance must be a boolean")
        if self.balance and len(self.domains) != 1:
            raise ValueError("Position match is a single-domain control")
        if any(type(v) is not int for v in [self.steps, self.seed, self.every, self.burn]):
            raise ValueError("Integer steps, seed, every, burn required")
        if not (0 <= self.seed < 2**31 and self.steps >= 20 and self.every > 0 and self.burn >= 1):
            raise ValueError("Invalid seed or update counts")
        if self.policy in ("auto", "own", *REPLAY) and self.burn >= self.steps:
            raise ValueError("Warm-up leaves no adaptive updates")
        for value in (
            self.scale,
            self.ceiling,
            self.decay,
            self.mix,
            self.open_at,
            self.close_at,
            self.saturation,
            self.floor,
        ):
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError("Expected finite hyperparameters")
        if not (
            0 < self.scale <= self.ceiling
            and 0 <= self.decay < 1
            and 0 <= self.mix <= 1
            and 0 <= self.close_at < self.open_at < self.saturation <= 1
            and self.floor > 0
        ):
            raise ValueError("Invalid gate thresholds or scale")

    @property
    def keys(self):
        return "".join(k for k in ORDER if k in self.domains)

    @property
    def sizes(self):
        return {
            k: (sum(BATCH.values()) if self.balance else n)
            for k, n in BATCH.items()
            if k in self.domains
        }

    @property
    def active(self):
        return self.policy not in ("direct", "longer")

    @property
    def probing(self):
        return self.policy in ("auto", "own")

    @property
    def cross_weight(self):
        return 0.0 if self.policy == "own" or len(self.keys) == 1 else self.mix


class Gate:
    """Signed evidence, normalised by recent absolute magnitude, with hysteresis."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.trend = np.zeros(len(cfg.keys))
        self.size = np.zeros_like(self.trend)
        self.on = np.zeros(len(self.trend), bool)
        self.age = 0

    def update(self, matrix):
        m = np.array(matrix, dtype="float64", copy=True)
        n = len(self.cfg.keys)
        if m.shape != (n, n) or not np.isfinite(m).all() or (abs(m) > 1.0001).any():
            raise ValueError("Malformed gradient cosine matrix")
        c = self.cfg
        diag = m.diagonal()
        off = (m.sum(axis=1) - diag) / max(1, n - 1)
        score = (1 - c.cross_weight) * diag + c.cross_weight * off
        self.trend = c.decay * self.trend + (1 - c.decay) * score
        self.size = c.decay * self.size + (1 - c.decay) * abs(score)
        self.age += 1
        conf = self.trend / (self.size + c.floor * (1 - c.decay**self.age))
        self.on = np.where(self.on, conf > c.close_at, conf >= c.open_at)
        weight = (
            c.ceiling * np.clip((conf - c.close_at) / (c.saturation - c.close_at), 0, 1) * self.on
        )
        values = dict(zip(c.keys, weight.tolist()))
        return values, dict(
            cos=m.tolist(),
            within=diag.tolist(),
            other=off.tolist(),
            score=score.tolist(),
            signed_avg=self.trend.tolist(),
            abs_avg=self.size.tolist(),
            strength=conf.tolist(),
            on=self.on.tolist(),
        )


@torch.no_grad()
def targets(teacher, inp, y, cfg):
    """Generalise the six eight-position targets to domain-removal experiments."""
    if teacher.training or any(p.requires_grad for p in teacher.parameters()):
        raise ValueError("Unfrozen teacher")
    if cfg.keys == ORDER:
        return target_state(teacher, inp, y)
    xs = []
    if "L" in y:
        xs.append(teacher.byte(inp["language"][:, 16:].reshape(-1, K)) + teacher.kind[0])
    seq = [y[k][:, CUT, :K] for k in "NP" if k in y]
    if seq:
        xs.append(teacher.value(future_features(torch.cat(seq, 0))) + teacher.kind[1])
    if "E" in y:
        x = inp["events"]
        ev = x[:, 16:].reshape(-1, K, x.shape[-1]).clone()
        ev[:, 0, 3:5] = 0.0
        q = ev[..., E_DIM:] @ teacher.byte(teacher.alpha)
        xs.append(teacher.event(ev[..., :E_DIM]) + teacher.words(q) + teacher.kind[2])
    latent = teacher.backbone(torch.cat(xs, 0)).mean(dim=1).reshape(-1, A, 128)
    return F.layer_norm(latent, (128,))


def mispair(z, cfg):
    if cfg.keys == ORDER:
        return shift_target(z)
    splits = []
    for k in cfg.keys:
        n = cfg.sizes[k]
        splits.extend([n - n // 2, n // 2] if k == "L" else [n])
    return torch.cat([u.roll(1, dims=0) for u in z.split(splits)], dim=0)


def supervised(terms):
    return sum(WEIGHT[k] * v for k, v in terms.items()) / sum(WEIGHT[k] for k in terms)


def weighted(losses, rates):
    """Keep the full supervised denominator when a domain is turned off."""
    if set(losses) != set(rates):
        raise ValueError("Missing rate for a supervised domain")
    rate = list(rates.values())
    if min(rate) == max(rate):
        return rate[0] * supervised(losses)
    return sum(WEIGHT[k] * rates[k] * v for k, v in losses.items()) / sum(WEIGHT[k] for k in losses)


class Branch:
    def __init__(self, model, cfg):
        if not cfg.active:
            raise ValueError("No auxiliary state in direct mode")
        self.cfg = cfg
        with torch.random.fork_rng(devices=[]):
            self.head = FutureHead().to(model.pos.device)
        self.teacher = copy.deepcopy(model).eval().requires_grad_(False)
        self.state = None
        self.hook = model.norm_out.register_forward_hook(self._capture)

    def _capture(self, layer, args, out):
        if torch.is_grad_enabled():
            self.state = out

    def losses(self, inp, y):
        state = self.state
        self.state = None
        if state is None or state.shape != (sum(self.cfg.sizes.values()), 64, 128):
            raise ValueError("Missing causal state")
        pred = self.head(state[:, CUT])
        z = targets(self.teacher, inp, y, self.cfg)
        if self.cfg.policy == "mismatch":
            z = mispair(z, self.cfg)
        each = (pred - z).square().mean(dim=(1, 2))
        return {
            k: v.mean()
            for k, v in zip(self.cfg.keys, each.split([self.cfg.sizes[d] for d in self.cfg.keys]))
        }

    def detach(self):
        self.state = None
        self.hook.remove()


def row_grads(terms, keys, params):
    """Vector-Jacobian products; autograd.grad never writes to optimizer buffers."""
    rows = []
    for j, k in enumerate(keys):
        g = torch.autograd.grad(terms[k], params, retain_graph=j + 1 < len(keys))
        rows.append(torch.cat([p.detach().flatten() for p in g]))
    return torch.stack(rows)


def alignment(model, branch, previous, current, quant):
    """Rows are previous-batch auxiliary gradients; columns current task gradients."""
    train = model.training
    model.eval()
    cfg = branch.cfg
    try:
        # Two projection matrices used by every domain, one in each of the two last blocks.
        params = [model.blocks[-2].out.weight, model.blocks[-1].ff[2].weight]
        x, y = previous
        model(**x)
        aux = row_grads(branch.losses(x, y), cfg.keys, params)
        a, b = current
        loss = parts(model(**a), b, quant, True)
        branch.state = None
        task = row_grads(loss, cfg.keys, params)
        mat = F.normalize(aux, dim=1, eps=1.0e-10) @ F.normalize(task, dim=1, eps=1.0e-10).T
        norms = torch.stack([aux.norm(dim=1), task.norm(dim=1)])
        data = torch.cat([mat, norms], dim=0).cpu().numpy()
        if not np.isfinite(data).all():
            raise FloatingPointError("Gradient probe failed")
        return data[:-2], dict(aux_norm=data[-2].tolist(), task_norm=data[-1].tolist())
    finally:
        model.train(train)
        branch.state = None


def replay_rates(trace, cfg):
    """Controls derived from the auto trajectory before any evaluation."""
    if cfg.policy not in REPLAY:
        raise ValueError("Not a control")
    if not trace or trace[-1]["end"] != cfg.steps:
        raise ValueError("Incomplete auto trajectory")
    prev = 0
    windows = []
    for e in trace:
        if (
            e["start"] != prev + 1
            or not prev < e["end"] <= cfg.steps
            or set(e["rates"]) != set(cfg.keys)
        ):
            raise ValueError("Bad window")
        if not all(0 <= v <= cfg.ceiling for v in e["rates"].values()):
            raise ValueError("Bad rate")
        windows.append(np.tile([e["rates"][k] for k in cfg.keys], (e["end"] - prev, 1)))
        prev = e["end"]
    w = np.concatenate(windows)
    if cfg.policy == "mean":
        w = np.broadcast_to(w.mean(0), w.shape)
    if cfg.policy == "permuted":
        # Keep warm-up and any partial interval in place, permute whole full intervals jointly.
        n = (cfg.steps - cfg.burn) // cfg.every
        if n < 2:
            raise ValueError("Not enough full intervals for time permutation")
        inds = cfg.burn + np.arange(n * cfg.every)
        order = np.random.default_rng(360113 + cfg.seed).permutation(n)
        if np.array_equal(order, np.arange(n)):
            order = order[::-1]
        w[inds] = w[inds.reshape(n, cfg.every)[order].ravel()]
    return [dict(zip(cfg.keys, r.tolist())) for r in w]
