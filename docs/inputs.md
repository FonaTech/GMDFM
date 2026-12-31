# Forecast inputs and outputs

[Home](../README.md) · [Model card](model-card.md) · [Training](training.md)

Pass a Python dictionary to `GMDFM.predict` or save the same object as JSON for `gmdfm predict`. Each request uses a single top-level field to identify the type of history you provide. Choose `kind` for a temporal stream, `schema` for a field or hourly count, and `schema_version` for timestamped records.

```bash
gmdfm predict examples/text.json examples/series.json
gmdfm predict examples/field.json --output field-result.json
echo '{"kind":"text","text":"As the sun rose, "}' | gmdfm predict -
```

A single input file produces one object, while multiple files produce a list in argument order. Choose a new path for `--output` because the command refuses to overwrite results from an earlier run. Each result identifies the training policy, seed and full weight ID of the temporal model.

## Continuous observations

Use [`series`](../examples/series.json) for ordinary measurements and [`physics`](../examples/lorenz.json) for observed state vectors. Both accept an array of numbers or a matrix with one row per observation time. Keep the sampling interval and channel order fixed across the entire history you provide.

The model uses the final 128 rows, each containing the same number of finite values. The forecast array has shape `[12, channels, 3]` with quantiles in the order 0.1, 0.5 and 0.9. For example, `forecast[5][0][1]` gives the median for the first channel six steps beyond the last observation.

For several histories with the same shape, `forecast_batch` returns a NumPy array with a leading batch dimension.

```python
import numpy as np
from gmdfm import GMDFM

time = np.arange(128)
histories = np.stack([np.sin(time / 4), np.cos(time / 6)])[:, :, None]
forecasts = GMDFM().forecast_batch(histories)
assert forecasts.shape == (2, 12, 1, 3)
```

## Text and votes

For a nonempty [text prefix](../examples/text.json), the model reads up to the last 64 bytes of its UTF-8 encoding. The entry `probabilities[i]` gives the probability of byte `i`, and `top_bytes` lists the ten most likely values. A single byte can be one part of a character that uses several UTF-8 bytes.

For [vote histories](../examples/event.json), the model reads the most recent 64 roll calls in chronological order. Set `share` to the number of yeas divided by the sum of yeas and nays. Record the elapsed time in `gap_days` and optionally describe the observed vote in `question`. The output `p_next_yea_gt_nay` treats a tie on the next roll call as a negative outcome.

## Timestamped records

The [timeline example](../examples/timeline.json) queries the same stream before and after a correction becomes available. Give each record an observation time and a separate availability time, both with explicit time zones. A revision enters the forecast history only if both times fall at or before the query cutoff, `as_of`.

Within the selected system and stream, the loader keeps the latest visible revision of each `record_id`. A withdrawal removes that record from the history for all subsequent queries until another revision appears. Each result includes the record IDs, revision numbers, cutoff and a digest of the selected input.

After checking timestamps, the loader extracts the observations that match the type of stream in each query.

| Record type | Payload | Query requirements |
| --- | --- | --- |
| Text | `text` | Select the text stream and cutoff. |
| Votes | `yea`, `nay` and an optional `question` | Select the event stream and cutoff. |
| Numeric or physical | `channels`, `units` and `values` | Repeat the channel names and units and supply `cadence_seconds`. Gaps, changed units and stale histories raise an error. |

## Spatial fields

The [field example](../examples/field.json) places the time axis before a spatial grid with three rows and four columns. Spatial axes describe the sites, while channels describe the quantities measured at each site. A scalar field at a single site has zero spatial axes and still has a history.

```python
import math
from gmdfm import GMDFM

point = {
    "schema": "field-0.2",
    "layout": {"kind": "grid", "axes": []},
    "channels": [{"name": "displacement", "unit": "m"}],
    "cadence": {"step": 1, "unit": "s"},
    "history": [[math.cos(t / 3)] for t in range(128)],
    "horizons": [1, 6, 12],
}
result = GMDFM().predict(point)
print(result["channel_decision"], result["forecast"])
```

- **Grid.** Give each axis a unique `name`, positive integer `size` and `links`. Choose `line`, `ring`, `independent` or `explicit`. Explicit links use a list of edges.
- **Graph.** Set `kind` to `graph` and supply both `coordinates` and `edges` to define how sites interact. List each undirected edge once as `[i, j]` or `[i, j, weight]` with a positive weight.
- **Storage.** Use exactly 128 frames in `[time, site, channel]` order. A grid also accepts explicit spatial axes in row-major order. You may omit the last dimension for a single channel.
- **Selection.** Use zero-based `query_sites` and one-based `horizons` from 1 through 12. The model keeps the requested order.
- **Reduction.** Use `projections` instead of `query_sites` to slice axes, keep named axes or pool regions. Supported reductions include `mean`, `weighted_mean`, `sum`, `min` and `max`.

For each channel, the field operator compares its oscillator update with changes in the final 64 observed frames. The spatial estimate applies when the residual-to-motion ratio is at most 0.25 and motion exceeds a numerical floor. Channels that fail either check keep the independent temporal forecast for every requested site and horizon. The response includes both candidates, the residual ratio and the decision for each channel.

The dense runner limits a request to 100,000 site-channel pairs and a graph to 3,000,000 adjacency entries. The [rank example](../examples/ranks.py) runs a point, a chain, several grids and a graph in a 12-dimensional coordinate space. For large layouts, consider the number of sites and edges before increasing the number of axes.

## Periodic fields from sparse sensors

[`periodic-0.1`](../examples/periodic.json) represents an eight-axis periodic grid using four sensors and three declared Fourier modes. It queries three locations without allocating a dense grid. The example signal varies along only the first axis.

Define each mode with one integer per axis and give sensor and query locations as integer grid indices. Zero selects a constant, a positive frequency selects a cosine and a negative frequency selects a sine. The product of these functions across all axes defines one spatial basis function for the field.

The solver requires a sensor matrix with full column rank and a condition number at most 10,000. The implementation accepts up to 2,048 modes and limits each evaluation of the basis to 4,000,000 entries. Inspect `relative_fit_error` and `condition` together, since a small sensor residual cannot rule out an unobserved mode elsewhere.

## Hourly counts and descriptions

```bash
gmdfm predict --policy reference examples/hourly.json
```

The [hourly example](../examples/hourly.json) uses 128 consecutive local hours to predict the next 12 hours of demand. Each row contains `hour` in `YYYY-MM-DD HH` format, a nonnegative `count`, `temp_c`, a Boolean `holiday` and a weather `description`. Use `null` for a missing temperature and set `last_hour` to the time of the last observed count.

The adapter combines past observations into a `[12, 3]` array of count quantiles without reading future weather. The output can include fractional or negative values because the model uses a continuous readout. We trained this adapter on the `reference` checkpoint, whose parameter ID the loader verifies before use.
