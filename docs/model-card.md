# GMDFM model card

[Home](../README.md) · [Input guide](inputs.md) · [Training](training.md) · [Evaluation](../benchmarks/README.md)

We built GMDFM to measure how much computation a single model can share across different forecasting tasks. The released model reads short observation histories through a fixed set of input and output interfaces. We use *zero-shot* to mean that a checkpoint predicts an unseen system from its observed history without updating its parameters.

## What the model shares

The [temporal model](../src/gmdfm/model.py) contains **783,549 parameters**. Its four causal attention blocks, positional embeddings and boundary normalizations account for **668,160 parameters**, or 85.27% of the total. Each block uses four attention heads and processes a sequence of vectors with 128 features per position.

| Stage | Computation | Where to look |
| --- | --- | --- |
| Encode | Embed bytes, project numeric features or combine vote statistics with a byte histogram | [Feature extraction](../src/gmdfm/features.py) |
| Evolve | Apply the same sequence of causal attention and feedforward layers to every stream | [SharedDynamics](../src/gmdfm/model.py) |
| Read out | Produce byte logits, a binary vote logit or ordered quantiles at 12 horizons | [Temporal prediction](../src/gmdfm/predict.py) |
| Extend | Attach a compatible field operator or the hourly adapter when requested | [Model selection](../src/gmdfm/kernel.py) |

Numeric measurements and simulated physical states share a continuous interface that takes each channel in turn as the target. At each forecast origin, the model sees a normalized target channel, lagged changes and summary statistics of the other channels. The input omits the equation name and the distinction between measured values and simulated states.

The event interface combines past vote shares, time gaps and a short description of each observed question. To encode this description, the event interface reuses the byte embedding table from the language model.

Calling `many` on unrelated histories shares parameters across forecasts while keeping the observations in separate streams. The hourly adapter demonstrates a specific form of input fusion by combining counts with calendar, temperature and language features at aligned hours.

## Checkpoints

Each row identifies a separate set of parameters that the model loads once for all temporal tasks. We trained the first five checkpoints with the same architecture, seed 17 and 4,000 optimizer updates. Across those five runs, we varied the auxiliary objective and the rule for weighting it.

| Name | Training objective | Field operator | Hourly adapter | Weight ID prefix |
| --- | --- | --- | --- | --- |
| [`direct`](../src/gmdfm/checkpoints/direct/model.json) | Supervised prediction | Yes | No | `4433d88a6221` |
| [`fixed`](../src/gmdfm/checkpoints/fixed/model.json) | Future representations with weight 0.12 | Yes | No | `8599d2800215` |
| [`auto`](../src/gmdfm/checkpoints/auto/model.json) | Gradient-based gate for each domain | Yes | No | `e497cbf172ce` |
| [`learned`](../src/gmdfm/checkpoints/learned/model.json) | Online controller with three actions | Yes | No | `8270cfeacbaf` |
| [`consensus`](../src/gmdfm/checkpoints/consensus/model.json) | Lower of two proposed weights | No | No | `d61d23731939` |
| [`reference`](../src/gmdfm/checkpoints/reference/model.json) | Earlier supervised checkpoint | Yes | Yes | `0f5971aca11f` |

The [spatial operator](../src/gmdfm/fields.py) adds 13,108 parameters to a compatible frozen model. The [hourly adapter](../src/gmdfm/hourly.py) adds 17,088 parameters to `reference`. The parameter counts above exclude these extensions and all training-only components.

The loader reads numeric arrays from `weights.npz` with pickle disabled and verifies a SHA-256 digest over parameter names, data types, shapes and values. Extension metadata binds each operator or adapter to the exact checkpoint used during training. Run `gmdfm verify` to inspect the full identifiers for the trained models and their extensions.

## Where forecasts can fail

**Short histories.** The continuous interface uses 128 observations to form 64 feature vectors for each target channel. Earlier regime changes and future interventions fall outside that window unless their effects already appear in the observations. During repeated forecasts of a chaotic system, small errors in the current state can grow rapidly.

**Text and votes.** The text score measures how well the model predicts adjacent bytes and gives no evidence of factual accuracy. The probability of more yeas than nays can differ from the probability that a motion passes under a particular rule.

**Geometry.** We trained the field operator on simulated points, chains and rings with oscillator-like motion. Its update assumes that graph neighbors describe the actual coupling between sites in the system. A field with more axes may satisfy the shape checks and still violate those assumptions.

**Uncertainty.** The coverage of the learned conditional quantiles can change when the model encounters a new system. The field interface returns point predictions without estimates of uncertainty at individual sites. Check errors and coverage on representative time periods before using the estimates in a new setting.

## Evaluation scope

We compared training policies on observed records and simulated systems. The [results](../benchmarks/README.md) separate a repeatable seed-17 replay from the broader eight-seed comparisons. The evidence concerns predictive accuracy on these inputs. It does not establish a causal account of historical events or general transfer to every system.

The [source inventory](data.md) lists the original data providers and how we transformed their records. The [Apache License 2.0](../LICENSE) covers the original project materials.
