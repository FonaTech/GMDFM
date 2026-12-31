"""Compare all browser models against Python. Requires Node.js 18 or later."""

from __future__ import annotations

import json
import subprocess

import numpy as np
import torch
from build import HERE, POLICIES, ROOT, export

from gmdfm import GMDFM


def check():
    torch.set_num_threads(2)
    requests = [
        json.loads((ROOT / "examples" / (name + ".json")).read_text(encoding="utf-8"))
        for name in ("series", "lorenz", "text", "event")
    ]
    program = """
    const { makeKernel } = require('./kernel.js');
    const { bundle, inputs } = JSON.parse(require('node:fs').readFileSync(0, 'utf-8'));
    const model = makeKernel(bundle);
    process.stdout.write(JSON.stringify(inputs.map(row => model.predict(row))));
    """
    for name in POLICIES:
        data = json.dumps({"bundle": export(name), "inputs": requests})
        js = json.loads(
            subprocess.run(
                ["node", "-e", program],
                cwd=HERE,
                check=True,
                capture_output=True,
                input=data,
                text=True,
            ).stdout
        )
        reference = GMDFM(name).many(requests)
        for expected, actual in zip(reference, js, strict=True):
            if actual["weight_id"] != expected["weight_id"] or actual["kind"] != expected["kind"]:
                raise ValueError("The browser selected a different checkpoint or task")
            key = {"text": "probabilities", "event": "p_next_yea_gt_nay"}.get(
                expected["kind"], "forecast"
            )
            np.testing.assert_allclose(actual[key], expected[key], rtol=1e-5, atol=5e-5)
        print(name, "matches Python for all four examples")


if __name__ == "__main__":
    check()
