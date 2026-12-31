"""One causal backbone, modality interfaces and no domain routers.

The two continuous domains are packed together before any learned operation.
Apart from loss bookkeeping, the model never receives their origin labels.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .features import ALPHABET, C_DIM, E_DIM, H, T


class Block(nn.Module):
    def __init__(self, d, heads, drop):
        super().__init__()
        self.n = heads
        self.pre = nn.LayerNorm(d)
        self.mid = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        self.ff = nn.Sequential(
            nn.Linear(d, 3 * d), nn.GELU(approximate="tanh"), nn.Linear(3 * d, d)
        )
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = (
            self.qkv(self.pre(x))
            .reshape(b, t, 3, self.n, d // self.n)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.drop(self.out(a.transpose(1, 2).reshape(b, t, d)))
        return x + self.drop(self.ff(self.mid(x)))


class SharedDynamics(nn.Module):
    def __init__(self, d=128, depth=4, heads=4, drop=0.07, basis="scale"):
        super().__init__()
        self.config = dict(d=d, depth=depth, heads=heads, drop=drop, basis=basis)
        self.byte = nn.Embedding(256, d)
        self.value = nn.Sequential(nn.Linear(C_DIM, d), nn.GELU(), nn.Linear(d, d))
        self.event = nn.Linear(E_DIM, d)
        self.words = nn.Linear(d, d, bias=False)
        self.kind = nn.Parameter(torch.empty(3, d))
        self.pos = nn.Parameter(torch.empty(1, T, d))
        self.norm_in = nn.LayerNorm(d)
        self.blocks = nn.ModuleList([Block(d, heads, drop) for _ in range(depth)])
        self.norm_out = nn.LayerNorm(d)
        self.read_cont = nn.Linear(d, 3 * H)
        self.read_evt = nn.Linear(d, 1)
        self.read_text = nn.Linear(d, 256, bias=False)
        self.register_buffer(
            "alpha", torch.tensor(list(ALPHABET), dtype=torch.long), persistent=False
        )
        nn.init.normal_(self.kind, std=0.04)
        nn.init.normal_(self.pos, std=0.055)
        nn.init.normal_(self.byte.weight, std=0.18)
        nn.init.normal_(self.read_cont.weight, std=0.012)
        nn.init.zeros_(self.read_cont.bias)
        nn.init.zeros_(self.read_evt.bias)
        if basis not in ("scale", False):
            raise ValueError("Unknown readout")
        if basis == "scale":
            self.anchor = nn.Linear(d, 2 * H)
            nn.init.zeros_(self.anchor.bias)
            self.register_buffer(
                "horizon", torch.arange(1, H + 1, dtype=torch.float32), persistent=False
            )

    def decode(self, row, history):
        center, lo, hi = self.read_cont(row).chunk(3, -1)
        amp = 1.0
        if self.config["basis"] == "scale":
            shift, period = self.anchor(row).chunk(2, -1)
            amp = (0.03 + self.horizon * history[..., 6:7]).clamp(max=1.0)
            lastday, previous = history[..., 36:].chunk(2, -1)
            alpha = period.sigmoid()
            center = amp * center + shift.sigmoid() * (alpha * lastday + (1 - alpha) * previous)
        return torch.stack(
            (center - amp * F.softplus(lo), center, center + amp * F.softplus(hi)), -1
        )

    def backbone(self, x):
        z = self.norm_in(x + self.pos[:, : x.shape[1]])
        for block in self.blocks:
            z = block(z)
        return self.norm_out(z)

    def forward(self, language=None, continuous=None, events=None):
        # Batched histories are independent. No sample can read another row.
        xs = []
        kinds = []
        lens = []
        if language is not None:
            xs.append(self.byte(language) + self.kind[0])
            kinds.append("L")
        if continuous is not None:
            xs.append(self.value(continuous) + self.kind[1])
            kinds.append("C")
        if events is not None:
            lexical = events[..., E_DIM:] @ self.byte(self.alpha)
            xs.append(self.event(events[..., :E_DIM]) + self.words(lexical) + self.kind[2])
            kinds.append("E")
        if not xs:
            raise ValueError("No observations")
        for x in xs:
            if x.shape[1] != xs[0].shape[1] or x.shape[1] > T:
                raise ValueError("Inconsistent context length")
            lens.append(len(x))
        z = self.backbone(torch.cat(xs, 0))
        out = {}
        for k, row in zip(kinds, z.split(lens, dim=0)):
            if k == "L":
                out[k] = self.read_text(row)
            if k == "E":
                out[k] = self.read_evt(row).squeeze(-1)
            if k == "C":
                out[k] = self.decode(row, continuous)
        return out

    def sizes(self):
        common = 0
        total = 0
        for n, p in self.named_parameters():
            total += p.numel()
            if n == "pos" or n.startswith(("blocks.", "norm_in.", "norm_out.")):
                common += p.numel()
        return dict(
            total=total, common=common, interfaces=total - common, common_fraction=common / total
        )


def weight_id(model):
    """Canonical parameter fingerprint, independent of file metadata and device."""
    h = hashlib.sha256()
    for name, p in sorted(model.state_dict().items()):
        arr = p.detach().cpu().contiguous().numpy()
        h.update(f"{name}/{arr.dtype}/{arr.shape}".encode())
        h.update(arr.tobytes())
    return h.hexdigest()


def save_model(model, folder, meta):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    # Non-pickle, pure arrays. Model construction is local.
    import numpy as np

    np.savez(
        folder / "weights.npz",
        **{k: p.detach().cpu().numpy() for k, p in model.state_dict().items()},
    )
    desc = dict(meta, model=model.config, sizes=model.sizes(), weight_id=weight_id(model))
    (folder / "model.json").write_text(json.dumps(desc, indent=2))
    return desc


def load_model(folder, device="cpu"):
    import numpy as np

    folder = Path(folder)
    meta = json.loads((folder / "model.json").read_text())
    with torch.random.fork_rng(devices=[]):
        m = SharedDynamics(**dict({"basis": False}, **meta["model"]))
    with np.load(folder / "weights.npz", allow_pickle=False) as st:
        m.load_state_dict({k: torch.from_numpy(st[k]) for k in st}, strict=True)
    if weight_id(m) != meta["weight_id"]:
        raise ValueError("Weights did not match model.json")
    m = m.to(device).eval().requires_grad_(False)
    return m, meta
