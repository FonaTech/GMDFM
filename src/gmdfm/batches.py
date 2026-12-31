"""Sampling consumes only a named train/validation split. No windows cross units."""

from __future__ import annotations

import numpy as np
import torch

from .data import load_part
from .features import E_DIM, H, T, continuous


class WindowPool:
    def __init__(self, arrays, length):
        if min(map(len, arrays)) < length:
            raise ValueError("Short unit")
        self.data = np.ascontiguousarray(np.concatenate(arrays))
        self.size = np.array([len(x) for x in arrays])
        self.pos = np.cumsum(self.size) - self.size
        self.length = length
        self.indices = np.arange(length)[None, :]

    def sample(self, g, b):
        k = g.integers(len(self.size), size=b)
        j = self.pos[k] + (g.random(b) * (self.size[k] - self.length + 1)).astype("int64")
        return self.data[j[:, None] + self.indices]


def build_pools(cache, split, domains):
    if split not in ("train", "val"):
        raise ValueError("Only train and val pools are available")
    lists = {}
    for r, arr in load_part(cache, split, domains):
        k = r["domain"]
        if k == "L":
            lists.setdefault("L" + r["source"], []).append(arr)
        elif k == "E":
            lists.setdefault("E", []).append(np.ascontiguousarray(arr[:, 2:], dtype="f"))
        else:
            x, y = continuous(arr)
            pair = np.concatenate((x, y), axis=-1)
            lists.setdefault(k, []).extend(pair)
    if "L" in domains and "Len" in lists and "Lzh" not in lists:
        lists["Lzh"] = lists["Len"]
    if "L" in domains and "Lzh" in lists and "Len" not in lists:
        lists["Len"] = lists["Lzh"]
    if not set(domains.replace("L", "")).issubset(lists) or ("L" in domains and "Len" not in lists):
        raise ValueError("Missing " + split + " records for one or more requested domains")
    return {
        k: WindowPool(a, T + 1 if k.startswith("L") or k == "E" else T) for k, a in lists.items()
    }


class BatchStream:
    """Independent RNGs preserve the exact task streams in exposure-matched ablations."""

    def __init__(self, pools, seed, device, train=True):
        self.pools = pools
        self.device = device
        self.train = train
        self.rng = {
            k: np.random.default_rng(seed * 31 + i)
            for i, k in enumerate(("Len", "Lzh", "E", "N", "P"))
        }
        self.aug = np.random.default_rng(31 * seed + 13)
        self.aug_e = np.random.default_rng(31 * seed + 14)

    def tensor(self, a):
        return torch.from_numpy(np.ascontiguousarray(a)).to(self.device)

    def sample(self, k, b):
        return self.pools[k].sample(self.rng[k], b)

    def get(self, sizes):
        inp = {}
        y = {}
        if sizes.get("L", 0):
            b = sizes["L"]
            a = np.concatenate([self.sample("Len", b - b // 2), self.sample("Lzh", b // 2)])
            obj = self.tensor(a.astype(np.int64))
            inp["language"] = obj[:, :T]
            y["L"] = obj[:, 1:]
        data = []
        for k in ("N", "P"):
            if sizes.get(k, 0):
                a = self.sample(k, sizes[k])
                if self.train and k == "P":
                    # Hide auxiliary channels on a random subset. This makes scalar transfer testable.
                    mask = self.aug.random(len(a)) < 0.35
                    a[mask, :, 12:36] = 0
                data.append(a)
        if data:
            a = self.tensor(np.concatenate(data, axis=0))
            inp["continuous"] = a[..., :-H]
            off = 0
            for k in ("N", "P"):
                b = sizes.get(k, 0)
                if b:
                    y[k] = a[off : off + b, :, -H:]
                    off += b
        if sizes.get("E", 0):
            a = self.sample("E", sizes["E"])
            if self.train:
                # Text dropout only. Prior values and row order are unchanged.
                mask = self.aug_e.random(len(a)) < 0.12
                a[mask, :, E_DIM:-1] = 0
            a = self.tensor(a)
            inp["events"] = a[:, :T, :-1]
            y["E"] = a[:, 1:, -1]
        return inp, y
