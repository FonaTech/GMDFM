import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from gmdfm.cli import main


def test_batch_matches_single(model, example):
    x = np.asarray(example("lorenz")["values"])
    histories = np.stack([x, 2 * x + 1, x[::-1]])
    a = model.forecast_batch(histories, batch_size=2)
    assert a.shape == (3, 12, 3, 3)
    b = [model.predict({"kind": "physics", "values": h})["forecast"] for h in histories]
    np.testing.assert_allclose(a, b, rtol=1e-5, atol=5e-5)
    with pytest.raises(ValueError):
        model.forecast_batch(histories[:, :127])


def test_cli_stdin_and_json(monkeypatch, capsys, example):
    monkeypatch.setattr(sys, "argv", ["gmdfm", "predict", "--policy", "auto"])
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(example("text"))))
    main()
    result = json.loads(capsys.readouterr().out)
    assert result["training_arm"] == "auto"
    assert len(result["probabilities"]) == 256


def test_cli_files_and_overwrite(monkeypatch, tmp_path):
    examples = Path(__file__).resolve().parents[1] / "examples"
    path = tmp_path / "out.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "gmdfm",
            "predict",
            str(examples / "series.json"),
            str(examples / "field.json"),
            "--output",
            str(path),
        ],
    )
    main()
    a, b = json.loads(path.read_text())
    assert a["weight_id"] == b["weight_id"]
    assert b["schema"] == "field-0.2"
    before = path.read_bytes()
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2
    assert path.read_bytes() == before


def test_invalid_stdin(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["gmdfm", "predict", "-"])
    monkeypatch.setattr(sys, "stdin", io.StringIO('{"kind":"text","text":""}'))
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2
    stderr = capsys.readouterr().err
    assert "Nonempty" in stderr and "Traceback" not in stderr
