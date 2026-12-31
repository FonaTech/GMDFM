"""Regressions for the frozen model, history boundary and typed requests."""

import json
import shutil

import numpy as np
import pytest
import torch

from gmdfm import GMDFM
from gmdfm.kernel import BUNDLES, CHECKPOINTS


@pytest.mark.parametrize("policy", BUNDLES)
def test_single_backbone(policy, example):
    rng = torch.get_rng_state().clone()
    m = GMDFM(policy)
    result = m.many(example(name) for name in ("text", "event", "lorenz", "series"))
    assert m.sizes["common"] == 668160
    assert m.sizes["total"] == 783549
    assert {x["weight_id"] for x in result} == {m.verify()}
    assert {x["training_arm"] for x in result} == {policy}
    text, vote, xyz, single = result
    assert len(text["probabilities"]) == 256
    assert sum(text["probabilities"]) == pytest.approx(1, abs=1e-5)
    assert all(p >= 0 for p in text["probabilities"])
    assert 0 <= vote["p_next_yea_gt_nay"] <= 1
    for item, n in ((xyz, 3), (single, 1)):
        a = np.array(item["forecast"])
        assert a.shape == (12, n, 3)
        assert np.all(np.diff(a, axis=-1) >= 0)
        assert np.isfinite(a).all()
    assert torch.equal(torch.get_rng_state(), rng)


def test_reference_values(model, example):
    series, text, votes = model.many(example(k) for k in ("series", "text", "event"))
    np.testing.assert_allclose(
        series["forecast"][0][0], [5.92812496, 5.95811644, 5.98285132], atol=1e-4
    )
    assert text["top_bytes"][0]["byte"] == 97
    assert votes["p_next_yea_gt_nay"] == pytest.approx(0.8148815, abs=2e-5)


def test_suffix_and_shared_continuous_interface(model, example):
    series = example("series")
    data = series["values"]
    result = model.predict(series)["forecast"]
    assert result == model.predict(dict(kind="physics", values=[-7300] + data))["forecast"]
    suffix = "The wet grass at dawn. " * 4
    rows = model.many([dict(kind="text", text=x + suffix) for x in ("one", "two")])
    assert rows[0]["probabilities"] == rows[1]["probabilities"]


def test_channel_permutation(model, example):
    request = example("lorenz")
    a = model.predict(request)
    request["values"] = np.array(request["values"])[:, ::-1].tolist()
    b = model.predict(request)
    np.testing.assert_allclose(
        a["forecast"], np.array(b["forecast"])[:, ::-1], atol=2e-5, rtol=1e-5
    )


def test_causal_mask(model):
    net = model._predictor.model
    x = torch.arange(64)[None]
    y = x.clone()
    y[:, 41:] = 0
    with torch.no_grad():
        torch.testing.assert_close(
            net(language=x)["L"][:, :41], net(language=y)["L"][:, :41], rtol=0, atol=0
        )


@pytest.mark.parametrize(
    "bad",
    [
        None,
        {},
        {"kind": "unknown"},
        {"schema": "unknown"},
        {"kind": "text", "text": ""},
        {"kind": "text", "text": 3},
        {"kind": "text", "text": "a", "schema_version": "0.1"},
        {"kind": "series", "values": [1] * 127},
        {"kind": "series", "values": [float("nan")] * 128},
        {"kind": "series", "values": [[]] * 128},
        {"kind": "physics", "values": [float("inf")] * 128},
        {"kind": "event", "events": [{"share": 0.1, "gap_days": 1}] * 63},
        {"kind": "event", "events": [{"share": 0.1, "gap_days": -1}] * 64},
        {"kind": "event", "events": [{"share": 1.1, "gap_days": 0}] * 64},
    ],
)
def test_invalid(model, bad):
    with pytest.raises(ValueError):
        model.predict(bad)


def test_revisions_and_cutoffs(model, example):
    bundle = example("timeline")
    a, b = model.predict(bundle)["results"]
    assert a["trace"]["ids"] == [["wind", 0]]
    assert b["trace"]["ids"] == [["wind", 1]]
    assert a["trace"]["input_digest"] != b["trace"]["input_digest"]
    bundle["records"][1]["payload"]["text"] = "Edited later"
    assert a == model.predict(bundle)["results"][0]
    bundle["records"][1]["withdrawn"] = True
    with pytest.raises(ValueError, match="No available history"):
        model.predict(bundle)


def test_detect_wrong_model(tmp_path):
    path = tmp_path / "test"
    shutil.copytree(CHECKPOINTS / "direct", path)
    info = json.loads((path / "model.json").read_text())
    info["weight_id"] = "0" * 64
    (path / "model.json").write_text(json.dumps(info))
    with pytest.raises(ValueError, match="Weights"):
        GMDFM.from_checkpoint(path)


def test_hourly_alignment(model, example):
    request = example("hourly")
    with pytest.raises(ValueError, match="reference"):
        model.predict(request)
    base = GMDFM("reference")
    result = base.predict(request)
    assert np.asarray(result["forecast"]).shape == (12, 3)
    assert result["weight_id"] == base.verify()
    request["observations"][50]["hour"] = request["observations"][51]["hour"]
    with pytest.raises(ValueError, match="Unaligned"):
        base.predict(request)
