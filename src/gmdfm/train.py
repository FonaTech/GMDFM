"""Supervised objectives and optional validation on independent sequences."""

from __future__ import annotations

import torch
from torch.nn import functional as F

from .batches import BatchStream
from .features import T

BATCH = {"L": 24, "N": 16, "E": 4, "P": 16}
WEIGHT = {"L": 0.6, "N": 1.0, "E": 0.28, "P": 1.0}


def allocation(domains, balanced):
    if not domains or set(domains) - set(BATCH):
        raise ValueError(domains)
    sizes = {k: v for k, v in BATCH.items() if k in domains}
    if balanced:
        n = sum(BATCH.values())
        scale = n / sum(sizes.values())
        sizes = {k: int(round(v * scale)) for k, v in sizes.items()}
        sizes[next(iter(sizes))] += n - sum(sizes.values())
    return sizes


def parts(pred, y, quant, training):
    ret = {}
    off = 0
    if "L" in y:
        ret["L"] = F.cross_entropy(pred["L"].flatten(0, 1), y["L"].reshape(-1))
    if "E" in y:
        # Predict at sparse, fixed positions to curb memorisation of small event archives.
        stride = 8 if training else 1
        ret["E"] = F.binary_cross_entropy_with_logits(
            pred["E"][:, stride - 1 :: stride], y["E"][:, stride - 1 :: stride]
        )
    for k in ("N", "P"):
        if k not in y:
            continue
        q = pred["C"][off : off + len(y[k])]
        off += len(y[k])
        e = y[k].unsqueeze(-1) - q
        if training:
            # Combine pinball loss at three quantiles with absolute error at the median.
            loss = torch.maximum(e * quant, e * (quant - 1.0)).mean()
            ret[k] = loss * 2 + 0.45 * e[..., 1].abs().mean()
        else:
            ret[k] = e[:, T // 2 :, :, 1].abs().mean()
    return ret


@torch.no_grad()
def validation(m, pools, sizes, device, quant):
    m.eval()
    stream = BatchStream(pools, 303, device, False)
    s = {k: max(6, BATCH[k]) for k in sizes}
    vals = []
    for _ in range(12):
        inp, y = stream.get(s)
        p = m(**inp)
        d = parts(p, y, quant, False)
        if "E" in y:
            d["E_brier"] = (torch.sigmoid(p["E"]) - y["E"]).square().mean()
        vals.append(torch.stack(list(d.values())))
    out = {k: round(float(v), 6) for k, v in zip(d, torch.stack(vals).mean(0).cpu().numpy())}
    m.train()
    return out


def sync(device):
    if device == "mps":
        torch.mps.synchronize()
    if device.startswith("cuda"):
        torch.cuda.synchronize()
