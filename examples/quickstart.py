"""Run different tasks with the same frozen model."""

import json
from pathlib import Path

from gmdfm import GMDFM


def read(name):
    return json.loads(Path(__file__).with_name(name + ".json").read_text(encoding="utf-8"))


model = GMDFM()
series, physics, text, event = model.many(read(k) for k in ("series", "lorenz", "text", "event"))

assert {r["weight_id"] for r in (series, physics, text, event)} == {model.weight_id}
print("Checkpoint", model.weight_id)
print("First step [0.1, 0.5, 0.9]", series["forecast"][0][0])
print("Lorenz medians at step 12", [row[1] for row in physics["forecast"][-1]])
print("Most likely next bytes", text["top_bytes"][:3])
print("Next vote has more yeas than nays", event["p_next_yea_gt_nay"])
