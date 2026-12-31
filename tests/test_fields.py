import numpy as np
import pytest

from gmdfm import GMDFM
from gmdfm.field_data import generate
from gmdfm.field_structure import compile_layout, grid
from gmdfm.kernel import CHECKPOINTS


@pytest.mark.parametrize("policy", ["direct", "fixed", "auto", "learned", "reference"])
def test_paired_extensions(policy, example):
    m = GMDFM(policy)
    full = m.predict(example("field"))
    spectral = m.predict(example("periodic"))
    assert full["operator_id"] == spectral["operator_id"]
    assert full["weight_id"] == spectral["weight_id"] == m.verify()
    assert spectral["dense_site_count"] == str(16**8)
    assert np.asarray(spectral["forecast"]).shape == (12, 3)
    assert spectral["relative_fit_error"] < 1e-6
    assert spectral["forecast"] == spectral[spectral["choice"]]
    y = np.asarray(full["forecast"]).reshape(3, 3, 4, 1)
    for tag, arr in [
        ("row_means", y.mean(2)),
        ("middle_row", y[:, 1]),
        ("global_mean", y.reshape(3, 12, 1).mean(1, keepdims=True)),
    ]:
        np.testing.assert_allclose(arr, full["projections"][tag]["values"])


def test_pairing_errors(example):
    with pytest.raises(ValueError, match="No paired"):
        GMDFM("consensus").predict(example("field"))
    with pytest.raises(ValueError, match="Wrong field"):
        GMDFM.from_checkpoint(CHECKPOINTS / "direct", operator=CHECKPOINTS / "auto")


@pytest.mark.parametrize("size", [[], [4], [2, 3], [2, 2, 2], [2] * 6, None])
def test_rank_and_site_selection(model, size):
    layout, data = generate("sample", size, None, 9764, 1)
    req = dict(
        schema="field-0.2",
        layout=layout,
        channels=[dict(name="x", unit="m")],
        cadence=dict(step=1, unit="s"),
        history=data["x"][0].tolist(),
        query_sites=[0],
        horizons=[12, 1],
    )
    result = model.predict(req)
    assert result["rank"] == (12 if size is None else len(size))
    assert np.shape(result["forecast"]) == (2, 1, 1)
    assert result["horizons"] == [12, 1]


def test_field_guard_and_weights(model, example):
    req = example("field")
    req["history"] = np.ones((128, 12)).tolist()
    req["projections"] = [
        dict(name="first", keep=[], reduce="weighted_mean", weights=[1] + [0] * 11)
    ]
    result = model.predict(req)
    assert result["channel_decision"] == ["temporal"]
    assert result["forecast"] == result["independent_temporal"]
    np.testing.assert_allclose(
        result["projections"]["first"]["values"], np.asarray(result["forecast"])[:, :1, :]
    )


def test_rank_bounds_and_graph_edges():
    with pytest.raises(ValueError, match="budget"):
        compile_layout(grid([1000, 2000]))
    with pytest.raises(ValueError, match="Duplicate edge"):
        compile_layout({"kind": "graph", "coordinates": [[0], [1]], "edges": [[0, 1], [1, 0]]})


def test_periodic_sensor_coverage(model, example):
    req = example("periodic")
    req["sensors"] = req["sensors"][:2]
    req["history"] = [r[:2] for r in req["history"]]
    with pytest.raises(ValueError, match="Underdetermined"):
        model.predict(req)
