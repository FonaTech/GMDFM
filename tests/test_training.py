import json
from pathlib import Path

import numpy as np
import pytest
import torch

from gmdfm import GMDFM, POLICIES
from gmdfm.adaptive import Branch, Gate, Options
from gmdfm.adaptive_consensus import decide
from gmdfm.batches import WindowPool
from gmdfm.features import continuous
from gmdfm.model import SharedDynamics
from gmdfm.training import prepare_records, synthetic_records, train


def test_windows_never_cross_units():
    pool = WindowPool([np.full(130, i) for i in (10, 20, 30)], 65)
    batch = pool.sample(np.random.default_rng(29), 100)
    assert (batch == batch[:, :1]).all()


def test_features_ignore_future():
    a = np.random.default_rng(8).normal(size=(155, 3))
    x, y = continuous(a)
    a[128:] += 100
    other, labels = continuous(a)
    np.testing.assert_array_equal(x[:, :64], other[:, :64])
    assert not np.array_equal(y[:, 63], labels[:, 63])


def test_gate_changes_and_consensus():
    cfg = Options()
    gate = Gate(cfg)
    pos = np.ones((4, 4))
    rates, _ = gate.update(pos)
    assert set(rates.values()) == {cfg.ceiling}
    rates, _ = gate.update(-pos)
    assert not any(rates.values())
    again, _ = gate.update(pos)
    assert all(v > 0 for v in again.values())
    agreed, _ = decide(Gate(cfg), Gate(cfg), np.stack((pos, -pos)))
    assert not any(agreed.values())


def test_teacher_is_frozen():
    net = SharedDynamics()
    branch = Branch(net, Options())
    try:
        assert not branch.teacher.training
        assert all(not p.requires_grad for p in branch.teacher.parameters())
        assert all(p.requires_grad for p in branch.head.parameters())
        assert branch.teacher.pos.data_ptr() != net.pos.data_ptr()
        assert torch.equal(branch.teacher.pos, net.pos)
    finally:
        branch.detach()


@pytest.mark.parametrize("policy", POLICIES)
def test_train_save_reload(policy, tmp_path):
    # A small single-domain job exercises the same updates as a joint run.
    records = [r for r in synthetic_records() if r["kind"] == "event"]
    result = train(tmp_path / "model", policy=policy, steps=20, records=records, every=5)
    assert result["domains"] == "E"
    assert result["adaptive"]["probes"] == (4 if policy in ("auto", "learned", "consensus") else 0)
    loaded = GMDFM.from_checkpoint(tmp_path / "model")
    assert loaded.policy == policy
    assert loaded.predict(records[0])["weight_id"] == result["weight_id"]
    assert not (tmp_path / "model" / "auxiliary.npz").exists()


def test_train_boundaries(tmp_path):
    with pytest.raises(FileExistsError):
        train(tmp_path, records=synthetic_records(), steps=20)
    with pytest.raises(ValueError, match="140"):
        prepare_records([{"kind": "series", "values": [1] * 139}], tmp_path / "short")
    root = tmp_path / "joint"
    assert prepare_records(synthetic_records(), root) == "LNEP"
    rows = json.loads((root / "manifest.json").read_text())["records"]
    assert len(rows) == 16
    assert all(Path(r["path"]).parts[0] == "train" for r in rows)
