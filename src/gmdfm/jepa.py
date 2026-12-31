"""Predict future block embeddings jointly with the original four supervised heads.
No changes to SharedDynamics or to its inference schema.
"""

from __future__ import annotations

import hashlib

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .features import E_DIM
from .sources import sha

GAIN = 0.12
EMA = 0.996
K = 8
A = 6
GROUPS = (("en", 12), ("zh", 12), ("N", 16), ("P", 16), ("E", 4))

# Zero-based 15,23,...,55. Teacher positions 16 through 63.
CUT = slice(15, 56, 8)


class FutureHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.f = nn.Sequential(
            nn.Linear(128, 256), nn.GELU(approximate="tanh"), nn.Linear(256, 128)
        )

    def forward(self, z):
        return F.layer_norm(self.f(z), (128,))


def future_features(y):
    """[batch,6,8] scale- and shift-free 8-step segments. No anchor observation."""

    def lag(v, m=1):
        return torch.cat([v[..., :1].expand(*v.shape[:-1], m), v[..., :-m]], dim=-1)

    z = y - y.mean(-1, keepdim=True)
    x = z / z.square().mean(-1, keepdim=True).sqrt().clamp_min(1.0e-6)
    v = x - lag(x)
    a = v - lag(v)
    j = a - lag(a)
    rms = v.square().mean(-1, keepdim=True).sqrt().clamp_min(1.0e-6)
    first = torch.stack(
        [
            x,
            v,
            a,
            v / rms,
            a / rms,
            j / rms,
            rms.expand_as(x),
            x - lag(x, 3),
            x - lag(x, 6),
            torch.zeros_like(x),
            torch.zeros_like(x),
            torch.ones_like(x),
        ],
        dim=-1,
    )
    return F.pad(first.clamp(-15.0, 15.0), (0, 48)).reshape(-1, K, 60)


def future_inputs(inp, y):
    lang = inp["language"][:, 16:].reshape(-1, K)
    cont = future_features(torch.cat([y["N"][:, CUT, :K], y["P"][:, CUT, :K]], 0))
    evt = inp["events"][:, 16:].reshape(-1, K, inp["events"].shape[-1]).clone()
    evt[:, 0, 3:5] = 0.0
    return lang, cont, evt


def projected(m, lang, cont, evt):
    a = m.byte(lang) + m.kind[0]
    b = m.value(cont) + m.kind[1]
    q = evt[..., E_DIM:] @ m.byte(m.alpha)
    c = m.event(evt[..., :E_DIM]) + m.words(q) + m.kind[2]
    return torch.cat([a, b, c], dim=0)


@torch.no_grad()
def target_state(teacher, inp, y):
    if teacher.training or any(p.requires_grad for p in teacher.parameters()):
        raise ValueError("Stop gradients and disable dropout in target encoder")
    b = projected(teacher, *future_inputs(inp, y))
    latent = teacher.backbone(b).mean(dim=1).reshape(-1, A, 128)
    return F.layer_norm(latent, (128,))


def shift_target(t):
    return torch.cat([a.roll(1, dims=0) for a in t.split([n for _, n in GROUPS])], dim=0)


@torch.no_grad()
def update(teacher, online):
    for t, p in zip(teacher.parameters(), online.parameters()):
        t.lerp_(p, 1.0 - EMA)


def checkpt(teacher, head, d):
    f = d / "auxiliary.npz"
    np.savez(
        f,
        **{
            prefix + k: v.detach().cpu().numpy()
            for prefix, network in [("teacher.", teacher), ("head.", head)]
            for k, v in network.state_dict().items()
        },
    )
    return sha(f)


def minibatch_hash(inp, y):
    h = hashlib.sha256()
    for d in [inp, y]:
        for k in sorted(d):
            h.update(k.encode())
            h.update(d[k].detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
