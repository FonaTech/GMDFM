"""Time-aware input boundary for offline records.

A single model object can serve several queries. Each query has an explicit
information cutoff. The loader handles independent streams and never
silently consumes a future action, a new modality or a missing time series.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from datetime import datetime, timedelta, timezone

from .features import HISTORY, T

TYPES = {"series", "physics", "event", "text"}


def moment(s):
    if not isinstance(s, str):
        raise ValueError("time must be an ISO-8601 string")
    x = datetime.fromisoformat(s.replace("Z", "+00:00"))
    if x.utcoffset() is None:
        raise ValueError("timestamp requires a time zone")
    return x.astimezone(timezone.utc)


def readable(x):
    return x.isoformat().replace("+00:00", "Z")


def finite(x):
    return type(x) in (int, float) and math.isfinite(x)


def identifier(x):
    return isinstance(x, str) and bool(x.strip())


def visible(records, query):
    """Select only a single declared system and stream. Revisions are immutable."""
    t = moment(query["as_of"])
    system = query["system_id"]
    typ = query["kind"]
    stream = query["stream"]
    if typ not in TYPES or not identifier(system) or not identifier(stream):
        raise ValueError("Unregistered query")
    by_id = defaultdict(list)
    eligible = 0
    for r in records:
        if (r.get("system_id"), r.get("kind"), r.get("stream")) != (system, typ, stream):
            continue
        if r.get("role") != "observation":
            continue
        seen = moment(r["available_at"])
        if seen > t:
            continue
        occurred = moment(r["observed_at"])
        if occurred > t:
            continue
        if seen < occurred:
            raise ValueError("Availability cannot precede the observation time.")
        key = r["record_id"]
        rev = r["revision"]
        rank = r.get("order", 0)
        if (
            not identifier(key)
            or type(rev) is not int
            or rev < 0
            or type(rank) is not int
            or rank < 0
        ):
            raise ValueError("Bad observation identity")
        by_id[key].append((seen, rev, occurred, rank, r))
        eligible += 1
    selected = []
    for k, versions in by_id.items():
        versions.sort(key=lambda z: (z[0], z[1]))
        if len({z[2:4] for z in versions}) != 1 or any(
            a[1] >= b[1] for a, b in zip(versions, versions[1:])
        ):
            raise ValueError("Ambiguous or nonmonotone revision")
        v = versions[-1]
        if v[4].get("withdrawn", False):
            continue
        selected.append(v)
    selected.sort(key=lambda z: (z[2], z[3]))
    if len({v[2:4] for v in selected}) != len(selected):
        raise ValueError("Ambiguous time ordering")
    if not selected:
        raise ValueError("No available history for this stream")
    return selected


def compile_request(records, query):
    items = visible(records, query)
    typ = query["kind"]
    req = {"kind": typ}
    extra = {}
    if typ in ("series", "physics"):
        if len(items) < HISTORY:
            raise ValueError("Not enough available measurements")
        items = items[-HISTORY:]
        seconds = query["cadence_seconds"]
        if not finite(seconds) or seconds <= 0:
            raise ValueError("Positive sampling interval required")
        delta = timedelta(seconds=seconds)
        if any(b[2] - a[2] != delta for a, b in zip(items, items[1:])):
            raise ValueError("Irregular or missing time points")
        if items[-1][2] + delta <= moment(query["as_of"]):
            raise ValueError("Stale history at prediction time")
        channels = query["channels"]
        units = query["units"]
        if (
            not isinstance(channels, list)
            or not isinstance(units, list)
            or len(channels) != len(units)
            or not channels
            or len(set(channels)) != len(channels)
            or not all(map(identifier, channels + units))
        ):
            raise ValueError("Each channel requires a unique name and explicit unit")
        a = []
        for _, _, _, _, row in items:
            p = row["payload"]
            if p.get("channels") != channels or p.get("units") != units:
                raise ValueError("Changed units or channel order")
            if len(p["values"]) != len(channels) or not all(map(finite, p["values"])):
                raise ValueError("Missing value or dimension mismatch")
            a.append(p["values"])
        req["values"] = a
        extra.update(channels=channels, units=units, cadence_seconds=seconds)
    elif typ == "event":
        if len(items) < T:
            raise ValueError("At least 64 already observed valid votes are needed")
        items = items[-(T + 1) :]
        rows = []
        prev = items[0][2].date()
        for _, _, t, _, row in items:
            p = row["payload"]
            y = p["yea"]
            n = p["nay"]
            question = p.get("question", "")
            if (
                type(y) is not int
                or type(n) is not int
                or min(y, n) < 0
                or y + n <= 0
                or not isinstance(question, str)
            ):
                raise ValueError("Bad vote fields")
            rows.append(dict(share=y / (y + n), gap_days=(t.date() - prev).days, question=question))
            prev = t.date()
        req["events"] = rows[-T:]
        extra["clock"] = "UTC dates. With exactly 64 valid votes, set first interval to zero."
    else:
        # One UTF-8 string, forming the latest suffix from consecutive messages.
        used = []
        n = 0
        for x in reversed(items):
            s = x[4]["payload"]["text"]
            if not isinstance(s, str) or not s:
                raise ValueError("Empty language observation")
            used.append(x)
            n += len(s.encode("utf-8")) + (len(used) > 1)
            if n >= T:
                break
        items = used[::-1]
        req["text"] = "\n".join(q[4]["payload"]["text"] for q in items)
    desc = dict(
        system_id=query["system_id"],
        stream=query["stream"],
        kind=typ,
        as_of=readable(moment(query["as_of"])),
        last_observation=readable(items[-1][2]),
        latest_availability=readable(max(x[0] for x in items)),
        ids=[[o[-1]["record_id"], o[1]] for o in items],
        **extra,
    )
    msg = json.dumps(
        [desc, req], separators=(",", ":"), ensure_ascii=False, sort_keys=True, allow_nan=False
    )
    desc.update(input_digest=hashlib.sha256(msg.encode()).hexdigest())
    return req, desc


def forecast_bundle(bundle, model):
    if bundle.get("schema_version") != "0.1":
        raise ValueError("Unknown record schema")
    results = []
    for q in bundle["queries"]:
        if set(q) - {
            "as_of",
            "system_id",
            "stream",
            "kind",
            "cadence_seconds",
            "channels",
            "units",
        }:
            raise ValueError("Unsupported query option")
        req, trace = compile_request(bundle["records"], q)
        results.append(dict(trace=trace, prediction=model.predict(req)))
    return {"schema_version": "0.1", "results": results}
