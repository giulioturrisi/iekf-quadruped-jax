"""Dataset builder for IsaacLab IEKF state-estimation rollouts."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import torch


def _to_cpu(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, Mapping):
        return {key: _to_cpu(item) for key, item in value.items()}
    return value


def _slice_batch(value: Any, stop: int) -> Any:
    if isinstance(value, torch.Tensor) and value.ndim > 0:
        return value[:stop]
    if isinstance(value, Mapping):
        return {key: _slice_batch(item, stop) for key, item in value.items()}
    return value


def _cat(values: list[Any]) -> Any:
    first = values[0]
    if isinstance(first, torch.Tensor):
        if first.ndim == 0:
            return torch.stack(values)
        return torch.cat(values, dim=0)
    if isinstance(first, Mapping):
        return {key: _cat([value[key] for value in values]) for key in first}
    return values


class StateEstimationDatasetBuilder:
    """Accumulates rollout batches on CPU and saves a single ``torch.save`` payload."""

    def __init__(self, metadata: Mapping[str, Any], max_samples: int | None = None):
        self.metadata = dict(metadata)
        self.max_samples = None if max_samples is None else int(max_samples)
        self._batches: list[dict[str, Any]] = []
        self._num_samples = 0

    @property
    def num_samples(self) -> int:
        return self._num_samples

    def add_batch(self, sample: Mapping[str, Any]) -> None:
        if self.max_samples is not None and self._num_samples >= self.max_samples:
            return
        batch_size = self._infer_batch_size(sample)
        if self.max_samples is not None:
            batch_size = min(batch_size, self.max_samples - self._num_samples)
        if batch_size <= 0:
            return
        batch = _slice_batch(_to_cpu(dict(sample)), batch_size)
        self._batches.append(batch)
        self._num_samples += batch_size

    def build(self) -> dict[str, Any]:
        if not self._batches:
            payload = {"metadata": {**self.metadata, "num_samples": 0}}
            return payload
        keys = self._batches[0].keys()
        payload = {key: _cat([batch[key] for batch in self._batches]) for key in keys}
        payload["metadata"] = {**self.metadata, "num_samples": self._num_samples}
        return payload

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.build(), path)

    def _infer_batch_size(self, sample: Mapping[str, Any]) -> int:
        for value in sample.values():
            size = self._infer_value_batch_size(value)
            if size is not None:
                return size
        raise ValueError("Could not infer batch size from sample")

    def _infer_value_batch_size(self, value: Any) -> int | None:
        if isinstance(value, torch.Tensor) and value.ndim > 0:
            return int(value.shape[0])
        if isinstance(value, Mapping):
            for item in value.values():
                size = self._infer_value_batch_size(item)
                if size is not None:
                    return size
        return None
