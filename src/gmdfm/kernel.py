"""Pin one temporal model per instance. Extensions must name its exact weight ID."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import torch

from .model import weight_id
from .predict import Predictor

POLICIES = ("direct", "fixed", "auto", "learned", "consensus")
BUNDLES = (*POLICIES, "reference")
CHECKPOINTS = Path(__file__).resolve().parent / "checkpoints"


class GMDFM:
    """A frozen predictor for typed Python dictionaries or decoded JSON.

    Pass a bundled policy name, or supply a custom checkpoint directory with
    `GMDFM.from_checkpoint(path)`. One call to `many` reuses the same parameters
    for every input. Spatial and hourly extensions load on first use.
    """

    def __init__(self, policy: str = "direct", *, device: str = "cpu"):
        if policy not in BUNDLES:
            raise ValueError(f"Unknown bundle {policy!r}. Choose one of {', '.join(BUNDLES)}")
        folder = CHECKPOINTS / policy
        self._attach(folder, device, folder if policy != "consensus" else None)
        if self.policy != policy or self.seed != 17:
            raise ValueError("Checkpoint metadata does not match the selected bundle")

    @classmethod
    def from_checkpoint(
        cls, folder: str | Path, *, operator: str | Path | None = None, device: str = "cpu"
    ) -> "GMDFM":
        """Read a local weights.npz and model.json, with an optional spatial operator."""
        engine = cls.__new__(cls)
        path = Path(folder).resolve()
        if operator is None and (path / "operator.json").is_file():
            operator = path
        engine._attach(path, device, Path(operator).resolve() if operator else None)
        if operator is not None:
            engine._spatial()
        return engine

    def _attach(self, folder, device, operator):
        self._folder = folder
        self._operator = operator
        self._field = None
        self._adapter = None
        self._predictor = Predictor(folder, device)
        meta = self._predictor.meta
        self.weight_id = meta["weight_id"]
        self.policy = meta.get(
            "policy", meta.get("adaptive", {}).get("settings", {}).get("policy", "custom")
        )
        self.seed = meta.get("seed")
        self.sizes = dict(meta["sizes"])

    def _spatial(self):
        if self._operator is None:
            raise ValueError(
                f"No paired spatial operator for {self.policy}. Supply a matching operator or choose direct."
            )
        if self._field is None:
            from .fields import FieldPredictor

            self._field = FieldPredictor(self._predictor, self._operator)
        return self._field

    def _hourly(self, req):
        if self.policy != "reference":
            raise ValueError("The hourly adapter requires the reference bundle")
        from .hourly import forecast, read_adapter

        core = self._predictor.model
        if self._adapter is None:
            self._adapter = read_adapter(self._folder, core, core)
        adapter, info = self._adapter
        return dict(
            schema="hourly-public-v1",
            last_hour=req["last_hour"],
            weight_id=self.weight_id,
            adapter_id=info["adapter_sha256"],
            quantiles=[0.1, 0.5, 0.9],
            shape="step,quantile",
            forecast=forecast(req, core, adapter),
        )

    def verify(self) -> str:
        """Recompute the parameter ID and check that the model remains frozen."""
        core = self._predictor.model
        if (
            core.training
            or any(p.requires_grad for p in core.parameters())
            or weight_id(core) != self.weight_id
        ):
            raise ValueError("The model changed after loading")
        return self.weight_id

    @torch.no_grad()
    def predict(self, request: dict) -> dict:
        """Return a JSON-compatible prediction with the checkpoint identity."""
        if not isinstance(request, dict):
            raise ValueError("Expected a JSON object")
        if sum(k in request for k in ("schema", "schema_version", "kind")) != 1:
            raise ValueError("Specify exactly one of kind, schema or schema_version")
        self.verify()
        schema = request.get("schema")
        try:
            if "schema_version" in request:
                from .timeline import forecast_bundle

                answer = forecast_bundle(request, self._predictor)
                answer["weight_id"] = self.weight_id
            elif schema == "field-0.2":
                from .field_query import forecast

                answer = forecast(request, self._spatial())
            elif schema == "periodic-0.1":
                from .spectral_query import forecast

                answer = forecast(request, self._spatial())
            elif schema == "hourly-public-v1":
                answer = self._hourly(request)
            elif "kind" in request:
                answer = self._predictor.predict(request)
            else:
                raise ValueError("Unknown schema")
        except KeyError as exc:
            raise ValueError(f"Missing required field {exc}") from exc
        except (TypeError, AttributeError, IndexError, OverflowError) as exc:
            raise ValueError(f"Invalid request structure or value ({exc})") from exc
        if answer["weight_id"] != self.weight_id:
            raise ValueError("Mismatched model identity")
        return dict(training_arm=self.policy, seed=self.seed, **answer)

    def forecast_batch(self, histories, *, batch_size: int = 16) -> np.ndarray:
        """Map [batch, time, channels] to [batch, 12, channels, 3] in chunks.

        The last axis contains quantiles 0.1, 0.5 and 0.9 in increasing order.
        Every series in a batch has the same number of channels.
        """
        values = np.asarray(histories, dtype=np.float64)
        if (
            values.ndim != 3
            or not values.size
            or values.shape[1] < 128
            or not np.isfinite(values).all()
        ):
            raise ValueError(
                "Expected finite [batch, time, channels] histories with at least 128 steps"
            )
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("Use a positive batch size")
        self.verify()
        return np.concatenate(
            [
                self._predictor.cont(values[i : i + batch_size, -128:])
                for i in range(0, len(values), batch_size)
            ]
        )

    def many(self, requests: Iterable[dict]) -> list[dict]:
        """Evaluate a sequence of heterogeneous requests in input order."""
        return [self.predict(r) for r in requests]
