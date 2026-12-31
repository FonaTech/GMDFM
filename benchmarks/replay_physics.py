"""Regenerate four simulated tasks and check the published seed-17 joint comparisons."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import torch
from systems import SYSTEMS, generate

from gmdfm import GMDFM, POLICIES


def main():
    torch.set_num_threads(2)
    with Path(__file__).with_name("seed_gains.csv").open(encoding="utf-8", newline="") as f:
        checks = [
            row
            for row in csv.DictReader(f)
            if row["domain"] == "physics" and row["comparison"] == "joint"
        ]
    models = {k: GMDFM(k) for k in POLICIES}
    count = 0
    for name in SYSTEMS:
        trajectories, meta = generate(name)
        history = trajectories[:, :128]
        actual = trajectories[:, 128:140]
        scale = history[:, -64:].std(axis=1, keepdims=True).clip(min=1e-6)
        scores = {}
        for policy, model in models.items():
            median = model.forecast_batch(history)[..., 1]
            scores[policy] = np.mean(abs(median - actual) / scale)
        print(name, meta["n"], "trajectories", *(f"{k} {v:.6f}" for k, v in scores.items()))
        for row in checks:
            if row["dataset"] != name:
                continue
            observed = 100 * (1 - scores[row["policy"]] / scores[row["baseline"]])
            expected = float(row["seed_17"])
            # The original evaluation used different accelerator kernels.
            np.testing.assert_allclose(
                observed,
                expected,
                atol=0.02,
                rtol=0,
                err_msg=f"{name} {row['policy']} vs {row['baseline']}",
            )
            count += 1
    if count != 24:
        raise ValueError("Incomplete physics score table")
    print("Verified all 24 seed-17 joint comparisons within 0.02 percentage points.")


if __name__ == "__main__":
    main()
