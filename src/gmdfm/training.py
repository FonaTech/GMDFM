"""Local training entry points for independent records and cached archives."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .adaptive import Options
from .data import digest
from .features import HISTORY, H, T, event_arrays
from .kernel import POLICIES

DOMAINS = {"text": "L", "series": "N", "event": "E", "physics": "P"}


def synthetic_records(seed=17):
    """Yield a small deterministic corpus for testing the training pipeline."""
    g = np.random.default_rng(seed)
    t = np.arange(256, dtype=float)
    for i in range(4):
        period = 12 + 4 * i
        yield {
            "kind": "text",
            "text": (
                "A storm passed the station. At dawn, the wind fell and the tide turned. " * (i + 2)
            ),
        }
        yield {
            "kind": "series",
            "values": (np.sin(2 * np.pi * t / period) + 0.04 * g.normal(size=t.size)).tolist(),
        }
        z = np.exp(-t / 320 + 1j * t / (i + 2))
        yield {"kind": "physics", "values": np.column_stack((z.real, z.imag)).tolist()}
        yield {
            "kind": "event",
            "events": [
                dict(
                    share=float(v),
                    gap_days=int(g.integers(0, 5)),
                    question="On adoption" if j % 2 else "On amendment",
                )
                for j, v in enumerate(
                    0.5 + 0.32 * np.sin(t / period) + g.uniform(-0.12, 0.12, t.size)
                )
            ],
        }


def _encode(row):
    if not isinstance(row, dict) or row.get("kind") not in DOMAINS:
        raise ValueError("Use a text, series, event or physics record")
    domain = DOMAINS[row["kind"]]
    source = "local"
    if domain == "L":
        source = row.get("language", "en")
        if source not in ("en", "zh") or not isinstance(row.get("text"), str):
            raise ValueError("Text requires a string and an optional en or zh sampling group")
        arr = np.frombuffer(row["text"].encode("utf-8"), dtype="u1")
    elif domain == "E":
        events = row.get("events")
        if not isinstance(events, list) or len(events) < T + 1:
            raise ValueError(f"Each event sequence needs at least {T + 1} events")
        if any(
            not isinstance(r, dict)
            or type(r.get("share")) not in (float, int)
            or type(r.get("gap_days")) not in (float, int)
            or not isinstance(r.get("question", ""), str)
            for r in events
        ):
            raise ValueError("Invalid event fields")
        x, y = event_arrays(
            [r["share"] for r in events],
            [r["gap_days"] for r in events],
            [r.get("question", "") for r in events],
        )
        # The first two columns hold order metadata and never enter the model.
        order = np.arange(len(x))
        arr = np.column_stack((order, order, x, y))
    else:
        arr = np.asarray(row.get("values"), dtype=np.float64)
        if arr.ndim not in (1, 2) or not arr.size or not np.isfinite(arr).all():
            raise ValueError("Supply finite [time] or [time, channels] values")
    minimum = T + 1 if domain in ("L", "E") else HISTORY + H
    if len(arr) < minimum:
        raise ValueError(f"A {row['kind']} record needs at least {minimum} positions")
    return domain, source, np.ascontiguousarray(arr)


def prepare_records(records, folder):
    """Write one independent train unit per record, without generating windows across units."""
    root = Path(folder)
    root.mkdir(exist_ok=False, parents=True)
    rows = []
    for i, row in enumerate(records, 1):
        try:
            domain, source, arr = _encode(row)
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError(f"Record {i} is invalid ({exc})") from exc
        name = f"unit_{i:06d}"
        path = Path("train") / domain / (name + ".npy")
        (root / path).parent.mkdir(exist_ok=True, parents=True)
        np.save(root / path, arr, allow_pickle=False)
        rows.append(
            dict(
                id=name,
                domain=domain,
                source=source,
                split="train",
                n=len(arr),
                shape=list(arr.shape),
                path=path.as_posix(),
                sha256=digest(arr.tobytes()),
            )
        )
    if not rows:
        raise ValueError("Supply at least one training record")
    (root / "manifest.json").write_text(
        json.dumps({"format": 1, "records": rows}, indent=2) + "\n", encoding="utf-8"
    )
    return "".join(k for k in "LNEP" if any(r["domain"] == k for r in rows))


def train(
    output,
    *,
    policy="direct",
    steps=4000,
    seed=17,
    device="cpu",
    cache=None,
    records=None,
    domains=None,
    burn=None,
    every=25,
    monitor=False,
):
    """Fit one model. Pass either a cache directory or an iterable of input records."""
    if policy not in POLICIES:
        raise ValueError(f"Select a training policy from {POLICIES}")
    if (records is None) == (cache is None):
        raise ValueError("Supply either records or cache")
    if Path(output).exists():
        raise FileExistsError("Choose a new output directory")
    if monitor and records is not None:
        raise ValueError("Validation requires a separate val split in a cache directory")
    with TemporaryDirectory(prefix="gmdfm-") as tmp:
        if records is not None:
            cache = Path(tmp) / "units"
            available = prepare_records(records, cache)
            if domains is None:
                domains = available
            if not set(domains).issubset(available):
                raise ValueError(f"Records only contain these domains {available}")
        elif not (Path(cache) / "manifest.json").is_file():
            raise ValueError("The cache must contain manifest.json")
        cfg = Options(
            policy="auto" if policy in ("learned", "consensus") else policy,
            steps=steps,
            seed=seed,
            domains=domains if domains is not None else "LNEP",
            burn=min(100, max(2, steps // 5)) if burn is None else burn,
            every=every,
        )
        if policy == "learned":
            from .adaptive_learn import train as fit
        elif policy == "consensus":
            from .adaptive_consensus import train as fit
        else:
            from .adaptive_train import fit
        return fit(cfg, Path(output), device=device, cache=cache, monitor=monitor)


def train_operator(checkpoint, output, *, seed=137, device="cpu"):
    """Fit a spatial operator on deterministic scalar, chain and ring simulations."""
    from .field_data import prepare
    from .field_train import fit, frozen_set

    if Path(output).exists():
        raise FileExistsError("Choose a new directory for the spatial operator")
    with TemporaryDirectory(prefix="gmdfm-fields-") as data:
        prepare(data)
        arrays, identity, log = frozen_set(data, checkpoint, device)
        fit(output, seed, "shared", arrays, identity, log)
