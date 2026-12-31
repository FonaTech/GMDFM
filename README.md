# GMDFM

**General-Purpose Multimodal Dynamics Foundation Model**

[![Tests](https://github.com/FonaTech/GMDFM/actions/workflows/ci.yml/badge.svg)](https://github.com/FonaTech/GMDFM/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache%202.0-00685f)](LICENSE)
[![Python 3.10 or newer](https://img.shields.io/badge/python-3.10+-315a6b)](pyproject.toml)

GMDFM is a small research model for forecasting across text, time series, roll-call votes and physical trajectories. We trained one causal Transformer on all four tasks, with separate interfaces for the different inputs and outputs. You can switch tasks between calls while keeping the same 668,160 shared parameters in memory.

[**Try the live forecast lab →**](https://fonatech.github.io/GMDFM/) · [Download the offline lab](https://github.com/FonaTech/GMDFM/releases/download/v0.2.0/GMDFM-Lab.html) · [Python examples](examples/quickstart.py) · [Model card](docs/model-card.md) · [Benchmark results](benchmarks/README.md)

The live demo opens with a 12-step forecast that you can explore without an account or installation. Edit the history, select **Run prediction** and drag the slider to inspect each step. Switch the training policy to compare five models on the same input. Your browser loads each model on demand and runs predictions locally without uploading your observations.

[![GMDFM forecast lab showing simulated history in teal and a 12-step model forecast in orange](demo/preview.png)](https://fonatech.github.io/GMDFM/)

## Run a forecast

With Python 3.10 or newer, you can run the examples on a CPU using the bundled weights. After installation, you can run inference without a network connection or an account with a model provider.

```bash
git clone https://github.com/FonaTech/GMDFM.git
cd GMDFM
python -m pip install .
gmdfm verify
gmdfm predict examples/series.json
```

To build the offline demo from this checkout, run `python demo/build.py` and open `dist/GMDFM-Lab.html` in a browser. For a [prebuilt download](https://github.com/FonaTech/GMDFM/releases/tag/v0.2.0), compare the file's SHA-256 digest with the [published checksums](releases/v0.2.0.sha256).

In Python, reuse the same model for a sequence of measurements and a text prefix.

```python
import math

from gmdfm import GMDFM

model = GMDFM()
history = [math.sin(i * math.pi / 12) for i in range(128)]
series, text = model.many([
    {"kind": "series", "values": history},
    {"kind": "text", "text": "The rain had stopped, and the river was "},
])

assert series["weight_id"] == text["weight_id"]
print(series["forecast"][0][0])  # First step, first channel, three quantiles
print(text["top_bytes"][:3])
```

The [four-task example](examples/quickstart.py) also predicts a Lorenz trajectory and the next outcome in a simulated vote sequence.

## Choose an input

| Example | History | Prediction |
| --- | --- | --- |
| [Time series](examples/series.json) | 128 or more equally spaced observations | 12 steps per channel at the 10th, 50th and 90th percentiles |
| [Physics](examples/lorenz.json) | 128 or more state vectors | The same continuous forecast for every coordinate |
| [Text](examples/text.json) | Up to the last 64 UTF-8 bytes | A distribution over the next byte |
| [Votes](examples/event.json) | 64 or more aggregate roll calls | Probability that yeas outnumber nays on the next vote |
| [Spatial field](examples/field.json) | 128 frames with a grid or graph | Site values and optional spatial reductions |
| [Periodic field](examples/periodic.json) | 128 frames at selected sensors plus a Fourier basis | Values at requested locations |
| [Timestamped records](examples/timeline.json) | Observations and their availability times | Forecasts using information available at each cutoff |
| [Hourly counts](examples/hourly.json) | Counts, temperatures, weather descriptions and calendar data | 12 hourly steps with the `reference` bundle |

The spatial operator accepts a point, a grid with user-defined axes or an explicit graph. The [rank examples](examples/ranks.py) show how to move from a point to a six-axis grid without retraining the model. The [input guide](docs/inputs.md) gives the accepted shapes, memory limits and output fields for each request.

## Compare training policies

The default policy, `direct`, uses supervised losses for the four prediction tasks without an auxiliary training objective. We also tested a Joint Embedding Predictive Architecture (JEPA) objective that asks the model to predict representations of future observations.

```bash
gmdfm predict --policy auto examples/lorenz.json
gmdfm predict --policy learned examples/field.json
gmdfm train --synthetic --policy auto --steps 20 --every 5 --output runs/demo
gmdfm predict --checkpoint runs/demo examples/series.json
```

Use this short run to check your installation before training on a larger dataset. The [training guide](docs/training.md) covers custom data, auxiliary loss weights and fitting a spatial operator.

Across 11 held-out datasets and simulated systems, the adaptive gate increased aggregate loss by 0.065% relative to direct training. The descriptive interval included both improvements and regressions, and **we found no consistent overall benefit from adaptive weighting**.

[Inspect the eight-seed comparisons](benchmarks/README.md) or [rerun the physical simulations](benchmarks/replay_physics.py). We measure how accurately the model continues short histories under a fixed information cutoff. The evaluation does not establish causal effects or reliable forecasts of arbitrary historical events.

## Project information

- The [model card](docs/model-card.md) explains which parameters the tasks share and where the approach can fail.
- The [data inventory](docs/data.md) lists the providers, transformations and checksums for the inputs used in training and evaluation.
- The [contribution guide](CONTRIBUTING.md) explains how to run the test suite and report reproducible results on new systems.

We release the original code, documentation and trained parameters in this repository under the [Apache License 2.0](LICENSE). The repository includes synthetic examples and aggregate scores, while upstream datasets retain their original terms.
