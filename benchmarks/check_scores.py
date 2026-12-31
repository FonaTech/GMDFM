"""Recompute point estimates, paired seed wins and the six primary adjusted p-values.

The descriptive bootstrap endpoints use original sampling units. This script
checks their ordering but cannot regenerate them from the per-seed summaries.
"""

from __future__ import annotations

import csv
import itertools
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
SEEDS = (17, 37, 73, 101, 149, 199, 251, 307)


def read(name):
    with (ROOT / name).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def key(r):
    return r["policy"], r["comparison"], r["baseline"]


def pvalue(log_gain):
    signs = np.array(list(itertools.product((-1, 1), repeat=len(log_gain))))
    stats = abs(signs @ log_gain / len(log_gain))
    return np.mean(stats >= abs(log_gain.mean()) - 1e-14)


def holm(p):
    order = np.argsort(p)
    result = np.empty(len(p))
    result[order] = np.minimum(
        1, np.maximum.accumulate(np.asarray(p)[order] * np.arange(len(p), 0, -1))
    )
    return result


def check():
    by_comparison = defaultdict(lambda: defaultdict(dict))
    for r in read("seed_gains.csv"):
        values = np.array([float(r[f"seed_{i}"]) for i in SEEDS])
        group = by_comparison[key(r)][r["domain"]]
        if r["dataset"] in group:
            raise ValueError("Duplicate dataset")
        group[r["dataset"]] = -np.log1p(-values / 100)
    summary = read("summary.csv")
    observed = []
    expected = []
    if len(summary) != 18 or {key(r) for r in summary} != set(by_comparison):
        raise ValueError("Incomplete comparison table")
    for r in summary:
        groups = by_comparison[key(r)]
        if sum(map(len, groups.values())) != (8 if r["comparison"] == "transfer" else 11):
            raise ValueError("Unexpected dataset count")
        # Each domain has equal weight. Within a domain, each dataset has equal weight.
        log_gain = np.mean([np.mean(list(g.values()), axis=0) for g in groups.values()], axis=0)
        gain = -100 * np.expm1(-log_gain.mean())
        np.testing.assert_allclose(gain, float(r["gain_pct"]), atol=1e-9)
        if sum(log_gain > 0) != int(r["wins"]) or not float(r["low_pct"]) <= gain <= float(
            r["high_pct"]
        ):
            raise ValueError(f"Invalid summary for {key(r)}")
        if r["policy"] == "auto":
            observed.append(pvalue(log_gain))
            expected.append(float(r["holm_p"]))
    if len(expected) != 6:
        raise ValueError("Expected six primary tests")
    np.testing.assert_allclose(holm(observed), expected, atol=1e-12)
    return len(summary)


if __name__ == "__main__":
    print(f"Verified {check()} estimates and seed win counts, plus six Holm-adjusted p-values.")
