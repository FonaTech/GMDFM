"""Build immutable disjoint units. Every text is a different title; a vote stream
does not cross Congress/chamber boundaries. External series never touch training."""

from __future__ import annotations

import csv
import datetime
import hashlib
import io
import json
import re
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np

from .dynamics import EQUATIONS, TRAIN_DYN, VAL_DYN, simulate
from .features import HISTORY, H, event_arrays
from .sources import SOURCES, ZH, sha


def digest(x):
    return hashlib.sha256(x).hexdigest()


def read_texts(raw):
    with zipfile.ZipFile(raw / "en.zip") as z:
        for member in sorted(z.namelist()):
            if not member.endswith(".txt"):
                continue
            name = Path(member).stem
            author = name.split("-")[0]
            if author in {"bible", "blake", "whitman", "milton"}:
                continue
            split = (
                "val"
                if author == "edgeworth"
                else "test"
                if author in {"carroll", "melville", "shakespeare"}
                else "train"
            )
            s = z.read(member).decode("latin1")
            s = re.sub(r"^\s*\[.*?\]\s*", "", s, count=1, flags=re.S)
            s = " ".join(s.split())
            s = s.split("End of Project Gutenberg")[0].strip()
            if "gutenberg" in s.lower():
                raise ValueError("Unexpected archive header in " + name)
            yield name, split, "en", np.frombuffer(s.encode("utf-8"), dtype="u1")
    for key in ZH:
        s = (raw / ("cn" + key + ".txt")).read_text(encoding="utf-8-sig")
        s = re.split(r"(?m)^\*\*\* (?:START|END) OF THE PROJECT GUTENBERG EBOOK .*?\*\*\*", s)[1]
        s = re.sub(r"\s+", "", s)
        s = re.sub(r"^[^\u3400-\u9fff]+", "", s)
        s = re.sub(r"-{6,}|p/$", "", s)
        spl = {"24032": "val", "24264": "test"}.get(key, "train")
        yield "cn" + key, spl, "zh", np.frombuffer(s.encode("utf-8"), dtype="u1")


def read_votes(raw):
    rows = defaultdict(list)
    with (raw / "vote.csv").open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            k = int(r["congress"])
            c = r["chamber"]
            if not (103 <= k <= 118 and (c == "House" or (c == "Senate" and k >= 114))):
                continue
            y, n = int(r["yea_count"]), int(r["nay_count"])
            if y + n <= 0:
                continue
            date = datetime.date.fromisoformat(r["date"]).toordinal()
            rows[c, k].append((date, int(r["rollnumber"]), y, n, r["vote_question"].strip()))
    for (c, k), v in sorted(rows.items()):
        v.sort()
        dates, roll, y, n, q = zip(*v)
        if len(set(roll)) != len(v):
            raise ValueError(f"Duplicate roll number in {c} {k}")
        a, b = np.array(y), np.array(n)
        x, sg = event_arrays(a / (a + b), np.diff(dates, prepend=dates[:1]), q)
        data = np.column_stack((dates, roll, x, sg))
        # Derived content checksum ignores changes to unused fields and unrelated future records.
        yield c + str(k), "train" if k <= 111 else "val" if k <= 113 else "test", c, data


def external(raw):
    with zipfile.ZipFile(raw / "bike.zip") as f:
        rows = list(csv.DictReader(io.StringIO(f.read("hour.csv").decode("utf8"))))

    def sec(r):
        return datetime.date.fromisoformat(r["dteday"]).toordinal() * 24 + int(r["hr"])

    t = np.array([sec(r) for r in rows])
    a = np.full(t[-1] - t[0] + 1, np.nan)
    a[t - t[0]] = [float(r["cnt"]) for r in rows]
    yield "bike", a, t[0]
    with zipfile.ZipFile(raw / "beijing.zip") as f:
        rows = list(
            csv.DictReader(
                io.StringIO(
                    f.read(next(k for k in f.namelist() if k.endswith(".csv"))).decode("utf-8-sig")
                )
            )
        )
    t = np.array(
        [
            datetime.date(*[int(r[i]) for i in ["year", "month", "day"]]).toordinal() * 24
            + int(r["hour"])
            for r in rows
        ]
    )
    if not (np.diff(t) == 1).all():
        raise ValueError("Beijing measurements require an hourly index")
    y = np.array([float(r["pm2.5"]) if r["pm2.5"] != "NA" else np.nan for r in rows])
    yield "beijing", y, t[0]


def prior_series(seed=2271, n=256, length=448):
    # Explicit simulated prior. No empirical metadata from the external test sets.
    g = np.random.default_rng(seed)
    t = np.arange(length)
    for i in range(n):
        p = g.choice([6, 8, 12, 16, 18, 24, 24, 24, 32, 48, 72])
        u = g.normal(0, g.uniform(0.04, 0.55), length)
        if i % 5 == 0:
            a = np.cumsum(u) + g.normal(0, 0.1) * t
        elif i % 5 == 1:
            a = np.zeros(length)
            phi = g.uniform(-0.4, 0.96)
            for j in range(1, length):
                a[j] = phi * a[j - 1] + u[j]
        else:
            phase = g.uniform(-np.pi, np.pi)
            a = g.uniform(0.1, 2) * np.sin(t * 2 * np.pi / p + phase)
            a += g.uniform(-1, 1) * np.cos(4 * np.pi * t / p - phase) + g.uniform(-1, 1) * np.sin(
                6 * np.pi * t / p
            )
            a = (1 + 0.3 * np.sin(t * 2 * np.pi / (7 * p))) * a + g.uniform(-0.01, 0.01) * t + u
            if i % 5 == 2:
                a += np.cumsum(g.normal(0, 0.055, length))
        if i % 7 == 0:
            a[g.integers(50, length - 50) :] += g.uniform(-3, 3)
        yield "prior%03d" % i, a


def build(raw, cache, lock=None):
    raw = Path(raw)
    cache = Path(cache)
    files = {k: sha(raw / k) for k in SOURCES}
    cache.mkdir(parents=True, exist_ok=False)
    rec = []
    seen = set()
    eq = {}

    def write(name, split, domain, source, a, **kw):
        x = np.ascontiguousarray(a)
        key = digest(x.tobytes())
        if key in seen:
            raise ValueError("Identical content: " + name)
        seen.add(key)
        rel = Path(split) / domain / (name + ".npy")
        (cache / rel).parent.mkdir(exist_ok=True, parents=True)
        np.save(cache / rel, x, allow_pickle=False)
        rec.append(
            dict(
                id=name,
                domain=domain,
                split=split,
                source=source,
                path=rel.as_posix(),
                n=len(a),
                shape=list(x.shape),
                sha256=key,
                **kw,
            )
        )

    for name, split, lang, x in read_texts(raw):
        write(name, split, "L", lang, x)
    for name, spl, c, data in read_votes(raw):
        write(
            name,
            spl,
            "E",
            c,
            data,
            first=datetime.date.fromordinal(int(data[0, 0])).isoformat(),
            last=datetime.date.fromordinal(int(data[-1, 0])).isoformat(),
        )
    with (raw / "m4.csv").open() as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            idx, vals = row[0], row[1:]
            if not re.fullmatch(r"H[0-9]+", idx):
                raise ValueError("Expected an M4 hourly series ID such as H1")
            x = np.array([float(v) for v in vals if v not in ("", "NA")], dtype="float64")
            if not np.isfinite(x).all() or len(x) < HISTORY + H:
                raise ValueError(idx)
            split = {"8": "val", "9": "test"}.get(idx[-1], "train")
            write(idx, split, "N", "M4", x)
    for name, x in prior_series():
        write(name, "train", "N", "prior", x)
    for name, x, t0 in external(raw):
        write(
            name, "test", "N", name, x, first_hour_ordinal=int(t0), missing=int(np.isnan(x).sum())
        )
    for i, system in enumerate(EQUATIONS):
        split = "train" if system in TRAIN_DYN else "val" if system in VAL_DYN else "test"
        n, length = {"train": (64, 512), "val": (24, 420), "test": (64, 512)}[split]
        seed = 23000 + i
        path, err = simulate(system, n, length, seed, check=True)
        eq[system] = dict(
            solver_error_first_12=err,
            seed=seed,
            dt=EQUATIONS[system][0],
            substeps=EQUATIONS[system][1],
            burn=EQUATIONS[system][2],
            n=n,
            length=length,
            split=split,
        )
        for j, a in enumerate(path):
            write(system + "_%03d" % j, split, "P", system, a)
        print(system, "solver check", err, flush=True)
    # Additional training trajectories vary the sampling rate and observation basis.
    # No solver/state from a held equation is reused. Per-trajectory cadence stays fixed.
    for j, name in enumerate(TRAIN_DYN):
        rng = np.random.default_rng(4137 + j)
        n = 128
        speed = np.exp(rng.uniform(np.log(0.45), np.log(2.0), size=n))
        z = simulate(name, n, 448, 9720 + j, speed=speed)
        for i, point in enumerate(z):
            d = point.shape[-1]
            if i % 4:
                basis = np.linalg.qr(rng.normal(size=(d, d)))[0]
                point = point @ basis
            write(
                name + "_aug%03d" % i,
                "train",
                "P",
                name,
                point,
                relative_dt=float(speed[i]),
                rotated=bool(i % 4),
            )
    check_ids = {(r["domain"], r["id"]) for r in rec}
    if len(check_ids) != len(rec):
        raise ValueError("Duplicate record IDs in the source archives")
    table = defaultdict(lambda: [0, 0])
    for r in rec:
        a = table[(r["domain"], r["split"], r["source"])]
        a[0] += 1
        a[1] += r["n"]
    info = {"format": 1, "files": files, "equations": eq, "records": rec}
    if lock:
        original = json.loads(Path(lock).read_text())
        old = {
            (r["domain"], r["id"]): r["sha256"]
            for r in original["records"]
            if r["domain"] != "P" and r["source"] != "prior"
        }
        new = {
            (r["domain"], r["id"]): r["sha256"]
            for r in rec
            if r["domain"] != "P" and r["source"] != "prior"
        }
        if old != new:
            raise ValueError(
                "Data changed since snapshot. Use matching source files or build a separately labelled evaluation."
            )
    (cache / "manifest.json").write_text(json.dumps(info, ensure_ascii=False, indent=1))
    print(*sorted(table.items()), sep="\n")
    return info


def load_part(cache, split, domains="LNEP", validate=True):
    if split not in {"train", "val", "test"}:
        raise ValueError(split)
    base = Path(cache)
    meta = json.loads((base / "manifest.json").read_text())
    for r in meta["records"]:
        if r["split"] == split and r["domain"] in domains:
            if (base / r["path"]).resolve().parent != base.resolve() / split / r["domain"] or r[
                "domain"
            ] not in set("LNEP"):
                raise ValueError("Invalid index path")
            a = np.load(base / r["path"], allow_pickle=False)
            if validate and digest(a.tobytes()) != r["sha256"]:
                raise ValueError("content mismatch: " + r["id"])
            yield r, a
