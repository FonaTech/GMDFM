# Forecast evaluation

[Home](../README.md) · [Training policies](../docs/training.md) · [Data and attribution](../docs/data.md)

We evaluated frozen checkpoints on histories from systems excluded from training. Each forecast uses observations through its cutoff, with no gradient update on the new system. The first example below runs entirely from the distributed package and simulated trajectories.

## Reproduce a short forecast benchmark

```bash
python benchmarks/held_out.py --check
```

For each equation, [the benchmark](held_out.py) generates 16 simulated trajectories with independent initial conditions. Each model receives the first 128 steps of a trajectory and predicts the following 12 steps in one call. The two baselines either repeat the last value or extend the most recent change in each coordinate.

The table reports **mean scaled absolute error** on simulated trajectories, with lower values indicating better forecasts. We divide each coordinate's absolute error by its standard deviation over the final 64 observed steps, with a floor of 0.000001. We average the resulting errors across coordinates and forecast horizons before averaging across the 16 trajectories.

| Predictor | Lorenz | Rössler | Kepler |
| --- | ---: | ---: | ---: |
| Last value | 0.8402 | 1.5213 | 0.4448 |
| Linear extrapolation | 0.8086 | 1.6926 | 0.1594 |
| `direct` | 0.1814 | **0.8885** | 0.0359 |
| `fixed` | 0.1674 | 0.9121 | 0.0295 |
| `auto` | **0.1663** | 0.9278 | **0.0276** |
| `learned` | 0.1755 | 0.9035 | 0.0277 |
| `consensus` | 0.1759 | 0.9566 | 0.0281 |

The [CPU results](held_out.csv) record the simulation seed for each equation and the errors from the packaged seed-17 checkpoints. The adaptive gate produced the smallest errors on Lorenz and Kepler, while direct training performed best on Rössler. These three equations form a separate illustration of short-horizon performance.

## Compare policies across eight training seeds

The broader evaluation covers 11 datasets or system families, with 36,145 forecast origins grouped into 839 sampling units. For observed records, we grouped forecasts by speaker, attribution, time block or parliamentary session. We treated each simulated trajectory as one unit regardless of how many coordinates it contained. Multiple forecast origins from one archive therefore contribute information about a shared system.

| Domain | Held-out sources | Loss per forecast origin |
| --- | --- | --- |
| Text | Inaugural addresses and Tang poetry | Mean bits per byte on the final 32 targets, using each true prefix |
| Measurements | Power demand, air sensor response, buoy wind speed and sunspot counts | Scaled absolute error over 12 steps |
| Events | UK House of Commons divisions | Brier score for more yeas than nays on the next vote |
| Physics | Lorenz 96, Euler rigid body, Hénon–Heiles and Hénon map | Scaled absolute error over 12 steps and all observed coordinates |

We tested whether a Joint Embedding Predictive Architecture (JEPA) objective helped when the model could adjust its weight separately for each domain. The primary analysis compared the `auto` gate with direct training and a fixed auxiliary weight of 0.12.

The table reports **relative loss reduction** for the adaptive gate, with positive values favoring `auto` over the indicated baseline. The intervals describe variation across the sampled units and training seeds for this fixed collection of tasks. The final column reports two-sided paired tests with a Holm correction across the six comparisons.

| Comparison | Baseline | Gain | 95% descriptive interval | Seeds with lower loss | Adjusted p |
| --- | --- | ---: | ---: | ---: | ---: |
| Joint | Direct | −0.065% | −0.698% to +0.580% | 3/8 | 1.000 |
| Joint | Fixed | −0.182% | −0.480% to +0.106% | 4/8 | 1.000 |
| Transfer | Direct | +0.830% | −2.558% to +4.209% | 5/8 | 1.000 |
| Transfer | Fixed | +0.209% | −1.587% to +2.632% | 2/8 | 1.000 |
| Interaction | Direct | +0.813% | −0.909% to +2.236% | 6/8 | 1.000 |
| Interaction | Fixed | −0.179% | −1.537% to +1.185% | 3/8 | 1.000 |

| Comparison | How to interpret the gain |
| --- | --- |
| Joint | Compare two policies after training each on all four domains. |
| Transfer | Train on measurements and test individual physical coordinates, or train on physics and test measurements. |
| Interaction | Subtract the single-domain log gain from the joint log gain before converting the result to a percentage. |

A positive interaction can occur when both models regress and the single-domain model regresses more.

None of the six adjusted tests established an improvement for the adaptive gate. We explored two other controllers on the same held-out data and recorded their results separately in the [summary table](summary.csv). Against direct training, the joint gain was +0.224% for `learned` and −0.017% for `consensus`, with both descriptive intervals spanning zero.

### How we aggregate losses

For each dataset and training seed, we average origin losses within each sampling unit and give each unit equal weight. The paired effect is the natural logarithm of the baseline loss divided by the candidate loss. We average log effects across datasets within each domain, across domains and across seeds. If the resulting mean is `g`, the reported gain is `100 × (1 − exp(−g))`.

For each primary comparison, we enumerated all 256 sign assignments of the eight paired seed effects. The descriptive intervals use 8,000 bootstrap draws over seeds and sampling units with a fixed collection of datasets. Those intervals describe uncertainty within the selected datasets and cannot predict the range of effects across all possible new systems.

### What the release can verify

```bash
python benchmarks/check_scores.py
python benchmarks/replay_physics.py
```

[`check_scores.py`](check_scores.py) reads the [per-seed gains](seed_gains.csv) and checks all 18 summary estimates, their seed win counts and the six adjusted p-values. The bootstrap endpoints depend on the original sampling units and cannot be reconstructed from the per-seed table.

[`replay_physics.py`](replay_physics.py) generates 96 trajectories for each of the four [held-out physical systems](systems.py) and reruns all five policies. This replay directly compares predictions from the bundled weights against the original evaluation. It checks 24 seed-17 comparisons with a tolerance of 0.02 percentage points for numerical differences across devices.

The release contains one checkpoint per training policy, with all five checkpoints trained using seed 17. A fresh eight-seed evaluation would require retraining the other seeds and the single-domain models, along with access to the [evaluation archives](../docs/data.md).
