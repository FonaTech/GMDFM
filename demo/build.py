"""Pack the browser demo with the same float32 temporal weights as Python."""

from __future__ import annotations

import argparse
import base64
import hashlib
import html as html_tools
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
POLICIES = ("direct", "fixed", "auto", "learned", "consensus")


def export(policy):
    folder = ROOT / "src/gmdfm/checkpoints" / policy
    meta = json.loads((folder / "model.json").read_text())
    md = hashlib.sha256()
    storage = bytearray()
    entries = {}
    with np.load(folder / "weights.npz", allow_pickle=False) as tensors:
        for key in sorted(tensors):
            data = np.ascontiguousarray(tensors[key], dtype="<f4")
            raw = data.tobytes()
            md.update(f"{key}/{data.dtype}/{data.shape}".encode())
            md.update(raw)
            entries[key] = [len(storage) // 4, data.size]
            storage.extend(raw)
    if md.hexdigest() != meta["weight_id"] or meta["policy"] != policy:
        raise ValueError(f"Unexpected weights for {policy}")
    return dict(
        weight_id=md.hexdigest(), entries=entries, f32=base64.b64encode(storage).decode("ascii")
    )


def embed(obj):
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=True, allow_nan=False).replace(
        "<", r"\u003c"
    )


def build(output):
    requests = {}
    for name in ("series", "lorenz", "event", "text"):
        r = json.loads((ROOT / "examples" / (name + ".json")).read_text(encoding="utf-8"))
        requests[r["kind"]] = r
    assets = {
        "/*STYLE*/": (HERE / "style.css").read_text(encoding="utf-8"),
        "/*KERNEL*/": (HERE / "kernel.js").read_text(encoding="utf-8"),
        "/*APP*/": (HERE / "lab.js").read_text(encoding="utf-8"),
        "##EXAMPLES##": embed(requests),
        "##WEIGHTS##": embed({name: export(name) for name in POLICIES}),
        "##LICENSE##": html_tools.escape(
            (ROOT / "NOTICE").read_text() + "\n" + (ROOT / "LICENSE").read_text()
        ),
    }
    html = (HERE / "template.html").read_text(encoding="utf-8")
    for marker, value in assets.items():
        if html.count(marker) != 1:
            raise ValueError(f"Missing or duplicated marker {marker}")
        html = html.replace(marker, value)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(html, encoding="utf-8")
    print(output, output.stat().st_size, "bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "dist/GMDFM-Lab.html")
    build(parser.parse_args().output)
