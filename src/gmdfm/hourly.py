"""Hourly observations with weather descriptions and calendar features."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .features import HISTORY, T, continuous
from .model import weight_id
from .sources import sha


@torch.no_grad()
def lang(net, texts):
    device = net.pos.device
    words, inv = np.unique(texts, return_inverse=True)
    z = []
    for word in words:
        ids = np.frombuffer(str(word).encode("utf8")[-T:], dtype="uint8").astype("int64")
        if not len(ids):
            z.append(np.zeros(128, "f"))
            continue
        x = torch.from_numpy(ids).to(device)[None]
        v = net.backbone(net.byte(x) + net.kind[0])[0, -1].cpu().numpy()
        z.append(v / max(np.linalg.norm(v), 1.0e-6))
    return np.stack(z)[inv.reshape(-1)]


def auxiliary(a, letter):
    h = np.asarray(a["hour"], dtype="int64")
    phase = (h % 24) * (2 * np.pi / 24.0)
    day = (h // 24 + 3) % 7
    week = day * (2 * np.pi / 7.0)
    temp = np.asarray(a["temp"], float)
    mask = np.isfinite(temp)
    cal = np.column_stack(
        [
            np.sin(phase),
            np.cos(phase),
            np.sin(week),
            np.cos(week),
            day >= 5,
            np.asarray(a["holiday"]),
            np.where(mask, (temp - 15) / 20, 0),
            mask,
        ]
    )
    return np.concatenate([cal, lang(letter, a["text"])], axis=-1).astype("f")


class Adapter(nn.Sequential):
    def __init__(self):
        super().__init__(nn.Linear(136, 64), nn.GELU(), nn.Linear(64, 128))
        nn.init.zeros_(self[-1].weight)
        nn.init.zeros_(self[-1].bias)


def predict_tensor(core, x, aux, adapter):
    vx = core.value(x) + core.kind[1]
    if adapter is not None:
        vx = vx + adapter(aux)
    return core.decode(core.backbone(vx), x)


def read_adapter(dest, core, letter):
    dest = Path(dest)
    wp = dest / "adapter.npz"
    meta = json.loads((dest / "metadata.json").read_text())
    spec = meta["spec"]
    if (
        meta["adapter_sha256"] != sha(wp)
        or spec["core"] != weight_id(core)
        or spec["language"] != weight_id(letter)
    ):
        raise ValueError("Wrong pair of model and adapter")
    with torch.random.fork_rng(devices=[]):
        m = Adapter()
    with np.load(wp, allow_pickle=False) as st:
        m.load_state_dict({k: torch.from_numpy(st[k]) for k in st})
    return m.to(core.pos.device).eval().requires_grad_(False), meta


def request_to_data(req):
    if req.get("schema") != "hourly-public-v1":
        raise ValueError("Specify schema hourly-public-v1")
    rows = req.get("observations")
    if not isinstance(rows, list) or len(rows) != HISTORY:
        raise ValueError("Supply exactly 128 historical hours")
    h = []
    c = []
    temp = []
    flag = []
    notes = []
    for r in rows:
        if set(r) != set(("hour", "count", "temp_c", "holiday", "description")):
            raise ValueError("Unexpected observed fields")
        dt = datetime.strptime(r["hour"], "%Y-%m-%d %H")
        if type(r["count"]) not in (int, float) or not np.isfinite(r["count"]) or r["count"] < 0:
            raise ValueError("Provide nonnegative observed counts")
        if type(r["holiday"]) is not bool or not isinstance(r["description"], str):
            raise ValueError("Specify flag and short phrase")
        v = r["temp_c"]
        if v is not None and (
            type(v) not in (float, int) or not np.isfinite(v) or not -80 <= v <= 60
        ):
            raise ValueError("Temperature in Celsius, use null for missing values")
        h.append(int((dt - datetime(1970, 1, 1)).total_seconds() // 3600))
        c.append(r["count"])
        temp.append(v if v is not None else np.nan)
        flag.append(r["holiday"])
        notes.append(r["description"])
    if not np.all(np.diff(h) == 1) or rows[-1]["hour"] != req["last_hour"]:
        raise ValueError("Unaligned history, gap or cutoff")
    return {
        k: np.array(v)
        for k, v in dict(hour=h, count=c, temp=temp, holiday=flag, text=notes).items()
    }


@torch.inference_mode()
def forecast(request, core, adapter):
    data = request_to_data(request)
    x, level, scale = continuous(data["count"], False)
    aux = auxiliary(data, core)[-T:]
    device = core.pos.device
    pred = predict_tensor(
        core, torch.from_numpy(x).to(device), torch.from_numpy(aux[None]).to(device), adapter
    )
    q = pred[0, -1].cpu().numpy().astype("float64") * scale[0, -1] + level[0, -1]
    if not np.isfinite(q).all() or np.any(np.diff(q, axis=1) < 0):
        raise ValueError("Unexpected hourly forecast")
    return q.tolist()
