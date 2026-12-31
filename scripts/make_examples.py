"""Write reproducible JSON inputs without reading a training archive."""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from gmdfm.dynamics import simulate
from gmdfm.field_data import generate

ROOT = Path(__file__).resolve().parents[1] / "examples"


def field():
    layout, data = generate("plane", [3, 4], ["line", "ring"], 4021, 1)
    for axis, name in zip(layout["axes"], ("row", "column")):
        axis["name"] = name
    return dict(
        schema="field-0.2",
        layout=layout,
        channels=[dict(name="displacement", unit="m")],
        cadence=dict(step=1, unit="tick"),
        history=data["x"][0].round(8).tolist(),
        horizons=[1, 6, 12],
        projections=[
            dict(name="row_means", keep=["row"], reduce="mean"),
            dict(name="middle_row", slice={"row": 1}),
            dict(name="global_mean", keep=[], reduce="mean"),
        ],
    )


def periodic():
    # A low-rank signal sampled at four locations on a much larger periodic grid.
    shape = [16] * 8
    sensors = [[x] + [0] * 7 for x in (0, 4, 8, 12)]
    modes = [[k] + [0] * 7 for k in (0, 1, -1)]
    phase = np.arange(128)[:, None] * 0.33 - 2 * np.pi * np.arange(4) / 4
    return dict(
        schema="periodic-0.1",
        shape=shape,
        modes=modes,
        sensors=sensors,
        queries=[[1] * 8, [7] * 8, [12] * 8],
        channel=dict(name="amplitude", unit="m"),
        cadence=dict(step=1, unit="tick"),
        history=(0.2 + np.cos(phase)).round(8).tolist(),
    )


def hourly():
    start = datetime(2024, 2, 5)
    observations = []
    for i in range(128):
        time = start + timedelta(hours=i)
        phase = 2 * np.pi * (time.hour - 8) / 24
        observations.append(
            dict(
                hour=time.strftime("%Y-%m-%d %H"),
                count=round(90 + 55 * np.sin(phase)),
                temp_c=round(11 + 6 * np.sin(phase), 2),
                holiday=False,
                description="cloudy" if time.day % 3 == 0 else "clear",
            )
        )
    return dict(
        schema="hourly-public-v1", last_hour=observations[-1]["hour"], observations=observations
    )


def timeline():
    stream = dict(kind="text", system_id="station", stream="weather-log")
    row = dict(**stream, role="observation", record_id="wind", observed_at="2024-02-05T07:00:00Z")
    records = [
        dict(
            **row,
            revision=0,
            available_at="2024-02-05T07:15:00Z",
            payload={"text": "Wind from the west"},
        ),
        dict(
            **row,
            revision=1,
            available_at="2024-02-05T09:30:00Z",
            payload={"text": "Wind from the northwest"},
        ),
    ]
    queries = [dict(**stream, as_of=f"2024-02-05T{h}:00:00Z") for h in ("08", "10")]
    return dict(schema_version="0.1", records=records, queries=queries)


def requests():
    t = np.arange(128)
    series = 4 + 0.01 * t + np.sin(t * np.pi / 12) + 0.3 * np.cos(t * np.pi / 6)
    xyz = simulate("lorenz", 1, 140, 8042)[0]
    events = [
        dict(
            share=round(0.55 + 0.29 * np.sin(i * 0.61), 4),
            gap_days=i % 4,
            question="On amendment" if i % 3 else "On adoption",
        )
        for i in range(64)
    ]
    return {
        "series": dict(kind="series", values=series.round(8).tolist()),
        "text": dict(kind="text", text="The rain had stopped, and the river was "),
        "event": dict(kind="event", events=events),
        "lorenz": dict(kind="physics", values=xyz[:128].round(8).tolist()),
        "field": field(),
        "periodic": periodic(),
        "timeline": timeline(),
        "hourly": hourly(),
    }


if __name__ == "__main__":
    for key, request in requests().items():
        (ROOT / (key + ".json")).write_text(
            json.dumps(request, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
