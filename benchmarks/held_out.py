"""Test every temporal policy on new trajectories of three held-out equations."""

from __future__ import annotations

import argparse
import csv
import sys

import numpy as np
import torch

from gmdfm import GMDFM, POLICIES
from gmdfm.dynamics import TEST_DYN, simulate

SEED = 81071
TRAJECTORIES = 16


def score(history, actual, forecast):
    """Average the absolute error in units of each channel's trailing deviation."""
    scale = history[:, -64:].std(axis=1, keepdims=True).clip(min=1e-6)
    return float(np.mean(np.abs(actual - forecast) / scale))


def evaluate():
    engines = {k: GMDFM(k) for k in POLICIES}
    for i, system in enumerate(TEST_DYN):
        data, _ = simulate(system, TRAJECTORIES, 140, SEED + i, check=True)
        x, y = data[:, :128], data[:, 128:]
        velocity = x[:, -1:] - x[:, -2:-1]
        estimates = {
            "persistence": x[:, -1:],
            "linear": x[:, -1:] + velocity * np.arange(1, 13)[None, :, None],
        }
        requests = [dict(kind="physics", values=a.tolist()) for a in x]
        for name, model in engines.items():
            estimates[name] = np.stack([z["forecast"] for z in model.many(requests)])[..., 1]
        for name, forecast in estimates.items():
            yield dict(
                equation=system,
                predictor=name,
                trajectories=TRAJECTORIES,
                simulation_seed=SEED + i,
                scaled_mae=f"{score(x, y, forecast):.8f}",
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Compare with the bundled CPU results")
    args = parser.parse_args()
    torch.set_num_threads(2)
    rows = list(evaluate())
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    if args.check:
        from pathlib import Path

        with Path(__file__).with_name("held_out.csv").open(newline="", encoding="utf-8") as f:
            published = list(csv.DictReader(f))
        if len(published) != len(rows):
            raise ValueError("Unexpected number of reference rows")
        for current, reference in zip(rows, published):
            measured = float(current.pop("scaled_mae"))
            expected = float(reference.pop("scaled_mae"))
            if {k: str(v) for k, v in current.items()} != reference:
                raise ValueError("Different simulation or predictor")
            np.testing.assert_allclose(measured, expected, rtol=0.003, atol=0.0001)
