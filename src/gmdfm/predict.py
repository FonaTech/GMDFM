"""Frozen inference API. Requires only NumPy and PyTorch, no network."""

from __future__ import annotations

import numpy as np
import torch

from .features import HISTORY, H, T, continuous, event_arrays
from .model import load_model


def prepare_cont(batch):
    """A batch of exactly HISTORY observations. Returns [batch*dim,T,C_DIM]."""
    batch = np.asarray(batch, dtype=np.float64)
    if batch.ndim == 2:
        batch = batch[:, :, None]
    if batch.ndim != 3 or batch.shape[1] != HISTORY:
        raise ValueError("Expected batch × 128 × channels")
    features, levels, scales = zip(*(continuous(a, False) for a in batch))
    return np.concatenate(features), np.stack(levels)[:, :, -1], np.stack(scales)[:, :, -1]


def undo_cont(pred, last, scale):
    b, d = last.shape
    z = pred.reshape(b, d, H, 3).transpose(0, 2, 1, 3)
    return z * scale[:, None, :, None] + last[:, None, :, None]


class Predictor:
    """Load exactly once. All public methods use this same frozen object."""

    def __init__(self, folder, device="cpu"):
        self.model, self.meta = load_model(folder, device)
        self.device = device

    def _x(self, a):
        return torch.from_numpy(np.ascontiguousarray(a)).to(self.device)

    @torch.inference_mode()
    def cont(self, a):
        x, last, scale = prepare_cont(a)
        z = self.model(continuous=self._x(x))["C"][:, -1].cpu().numpy()
        return undo_cont(z, last, scale)

    @torch.inference_mode()
    def events(self, x):
        p = self.model(events=self._x(np.asarray(x, dtype="f")))["E"][:, -1].sigmoid()
        return p.cpu().numpy()

    @torch.inference_mode()
    def text(self, x):
        z = self.model(language=self._x(np.asarray(x, dtype="int64")))["L"]
        return z.log_softmax(-1).cpu().numpy()

    def predict(self, req):
        typ = req.get("kind")
        out = {"kind": typ, "weight_id": self.meta["weight_id"]}
        if typ in ("series", "physics"):
            s = np.asarray(req.get("values"), dtype=float)
            if s.ndim not in (1, 2) or len(s) < HISTORY or s.size == 0 or not np.isfinite(s).all():
                raise ValueError("Need at least 128 finite observations per channel")
            point = self.cont(s[None, -HISTORY:])[0]
            out["quantiles"] = [0.1, 0.5, 0.9]
            out["shape"] = "step,channel,quantile"
            out["forecast"] = point.tolist()
        elif typ == "event":
            rows = req.get("events")
            if not isinstance(rows, list) or len(rows) < T:
                raise ValueError("Need 64 observed events")
            s = rows[-T:]
            if any(
                not isinstance(r, dict)
                or type(r.get("share")) not in (int, float)
                or type(r.get("gap_days")) not in (int, float)
                or not isinstance(r.get("question", ""), str)
                for r in s
            ):
                raise ValueError(
                    "Each event needs numeric share and gap_days with optional question text"
                )
            x, _ = event_arrays(
                [o["share"] for o in s],
                [o["gap_days"] for o in s],
                [o.get("question", "") for o in s],
            )
            out["p_next_yea_gt_nay"] = float(self.events(x[None])[0])
        elif typ == "text":
            if not isinstance(req.get("text"), str):
                raise ValueError("Provide a string in text")
            b = req["text"].encode("utf-8")
            if not b:
                raise ValueError("Nonempty text required")
            x = np.frombuffer(b[-T:], dtype="u1")[None]
            p = np.exp(self.text(x)[0, -1])
            out["top_bytes"] = [
                {"byte": int(i), "prob": float(p[i]), "ascii": chr(i) if 32 <= i < 127 else ""}
                for i in np.argsort(-p)[:10]
            ]
            out["probabilities"] = p.tolist()
        else:
            raise ValueError("kind: series | physics | text | event")
        return out
