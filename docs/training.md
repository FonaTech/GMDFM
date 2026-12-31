# Train a temporal model

[Home](../README.md) · [Model card](model-card.md) · [Input guide](inputs.md) · [Evaluation](../benchmarks/README.md)

The training command initializes a new model and writes the final checkpoint to a new directory. You can reuse the temporal checkpoint for inference by keeping `model.json` and `weights.npz` in the same directory. Run the examples below from the repository root after installing the package in your Python environment.

## Check a local installation

```bash
gmdfm train --synthetic --policy auto --steps 20 --every 5 --output runs/smoke
gmdfm predict --checkpoint runs/smoke examples/series.json
```

This run exercises the four task interfaces, the auxiliary objective and four gate updates on a small simulated corpus. The trainer stores the generated observations in a temporary directory and removes them at the end of the run. We use this run to check the software and exclude it from the reported accuracy comparisons.

## Bring your own data

To train on local observations, write each independent history on one line of a UTF-8 JSON Lines file. The sampler selects a history before choosing a window, keeping each window inside one sequence. Reserve entire systems or later periods for evaluation before creating the training file.

| Kind | Required content per record | Minimum length |
| --- | --- | --- |
| `text` | `text` string with optional `language` sampling group | 65 UTF-8 bytes |
| `series` | `values` as a vector or a time-by-channel matrix | 140 steps |
| `physics` | Same structure as `series` | 140 steps |
| `event` | `events` with `share`, `gap_days` and optional `question` | 65 votes |

The following example creates a collection of simulated periodic signals and saves them for use in later comparisons. Each call to `train` initializes a fresh set of parameters with the specified random seed.

```python
import json
import math
from pathlib import Path

from gmdfm import GMDFM
from gmdfm.training import train

rows = []
for period in (12, 16, 24, 32):
    x = [math.sin(2 * math.pi * t / period) for t in range(240)]
    rows.append({"kind": "series", "values": x})

with Path("signals.jsonl").open("x", encoding="utf-8") as stream:
    for row in rows:
        print(json.dumps(row), file=stream)

train("runs/signals", records=rows, policy="direct", steps=20)
model = GMDFM.from_checkpoint("runs/signals")
print(model.predict({"kind": "series", "values": rows[0]["values"]})["forecast"][0])
```

To compare training policies on the saved file, select a different policy and a new output directory.

```bash
gmdfm train --data signals.jsonl --policy auto --steps 100 --output runs/signals-auto
```

By default, the trainer infers the active domains from the kinds of records in the input file. To select a subset with `--domains`, keep the order `LNEP` for language, numeric measurements, events and physics. A numeric-only job trains the continuous interface and leaves the text and vote readouts without supervision.

The optional language field on a text record assigns it to the `en` or `zh` sampling pool. Both pools use UTF-8 bytes and share a single embedding table throughout training and inference. When the input contains only one pool, the sampler draws all language windows from that pool.

## Reuse an archive cache

The [data inventory](data.md) lists the ten input files that the archive loader expects in the `raw/` directory. Save the files with the listed names and compare their checksums against the original snapshot. The preparation step writes split arrays, hashes and a manifest to a new cache directory.

```bash
gmdfm prepare --raw raw --output cache
gmdfm train --cache cache --policy direct --steps 4000 --seed 17 --monitor --output runs/direct
gmdfm train --cache cache --policy auto --steps 4000 --seed 17 --monitor --output runs/auto
```

The training sampler opens only the training split, while `--monitor` reads validation records through a separate sampler. The trainer logs validation scores without using them to change a gate decision or select a checkpoint. Results can vary with the input snapshot, software versions, device and numerical precision.

## Choose the auxiliary objective

The supervised model learns byte and vote probabilities alongside conditional quantiles for measurements and physical trajectories. During joint training each batch contains 24 language windows, 16 numeric windows, four event windows and 16 physical windows. We combine their mean losses using weights of 0.60, 1.00, 0.28 and 1.00, respectively.

The optional Joint Embedding Predictive Architecture (JEPA) objective predicts six successive blocks of eight future positions. A separate encoder reads each future block and supplies a target representation without receiving gradients. The encoder follows the online model through an exponential moving average with decay 0.996. The inference checkpoint contains only the online model, which can make predictions without the teacher or auxiliary head.

| Policy | How each domain receives its auxiliary weight |
| --- | --- |
| `direct` | Skip the auxiliary branch throughout training. |
| `fixed` | Apply a weight of 0.12 at every update. |
| `auto` | Compare auxiliary and supervised gradient directions on successive training batches. Smooth the agreement score and use different thresholds for opening and closing each gate. |
| `learned` | Choose 0, 0.12 or 0.24 with an online controller. Simulated optimizer steps on two shared matrices provide feedback for later choices. |
| `consensus` | Compare two supervised batches and use the lower of the two proposed weights for each domain. |

Each adaptive policy uses a fixed auxiliary weight during warm-up before it makes its first decision. The following settings reproduce the decision schedule of the released adaptive runs.

| Setting | Value |
| --- | --- |
| Initial weight | 0.12 for the first 100 updates |
| Decision interval | Every 25 updates, starting at update 101 |
| Weight range | 0 to 0.24 per domain |
| Short-run default | One fifth of the updates for warm-up, bounded between two and 100 updates |

For example, the [adaptive checkpoint](../src/gmdfm/checkpoints/auto/model.json) kept the auxiliary loss active for 3,550 physics updates and 1,975 event updates. Its different activation rates show that the gate responded to the domain during training. The [benchmark results](../benchmarks/README.md) measure how these decisions affected prediction accuracy.

The [gate](../src/gmdfm/adaptive.py) measures gradient agreement on two projection matrices in the last two Transformer blocks. The [online controller](../src/gmdfm/adaptive_learn.py) uses a matrix of 30 learned parameters to select one of three actions per domain. The [consensus variant](../src/gmdfm/adaptive_consensus.py) keeps two independent estimates of gradient agreement.

## Inspect a training run

| Output | Contents |
| --- | --- |
| `model.json` and `weights.npz` | Configuration, weight ID and final model arrays |
| `recipe.json` | Run settings, data fingerprint and source fingerprints |
| `history.jsonl` | Training loss, elapsed time and optional validation metrics |
| `rates.jsonl` | Consecutive intervals of constant auxiliary weights |
| `probes.jsonl` | Policy decisions and diagnostics for adaptive runs |

Use `--device cpu`, `--device mps` or `--device cuda` with a compatible PyTorch installation. A fixed seed preserves sampling choices within a given setup. The [evaluation guide](../benchmarks/README.md) describes which comparisons can be checked directly from the published weights.

## Fit the spatial operator

The operator trainer freezes a trained temporal checkpoint and generates scalar, chain and ring simulations locally. The following commands use the joint model saved during the initial installation check.

```bash
gmdfm train-operator --checkpoint runs/smoke --output runs/spatial
gmdfm predict --checkpoint runs/smoke --operator runs/spatial examples/field.json
```

For each of 1,800 updates, the operator trainer samples a batch of 24 simulated systems. The trainer records the parent model’s weight ID in `operator.json` alongside the checksum of the fitted operator. If the loaded checkpoint has a different ID, the prediction call stops before evaluating the field.
