"""Change geometry without fitting weights or modifying the temporal model."""

import numpy as np

from gmdfm import GMDFM
from gmdfm.field_data import generate

model = GMDFM()
for i, (name, shape) in enumerate(
    (
        ("point", []),
        ("chain", [8]),
        ("plane", [3, 4]),
        ("volume", [2, 3, 4]),
        ("rank6", [2] * 6),
        ("graph", None),
    )
):
    graph, data = generate(name, shape, None, 8990 + i, 1)
    request = {
        "schema": "field-0.2",
        "layout": graph,
        "channels": [{"name": "position", "unit": "m"}],
        "cadence": {"step": 1, "unit": "tick"},
        "history": data["x"][0].tolist(),
    }
    result = model.predict(request)
    prediction = np.asarray(result["forecast"])[:, :, 0]
    error = np.mean(np.abs(prediction - data["y"][0]))
    print(
        f"{name:8} {result['physical_site_count']:3} sites  "
        f"{result['channel_decision'][0]:8}  mean absolute error {error:.5f} m"
    )
