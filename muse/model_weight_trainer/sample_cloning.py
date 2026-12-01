"""Cheap zero-loss views of immutable rollout samples."""

from __future__ import annotations

import copy
from typing import Any, Mapping


def _shallow_clone(value: Any) -> Any:
    model_copy = getattr(value, "model_copy", None)
    if callable(model_copy):
        return model_copy(deep=False)
    pydantic_copy = getattr(value, "copy", None)
    if callable(pydantic_copy):
        try:
            return pydantic_copy(deep=False)
        except TypeError:
            pass
    return copy.copy(value)


def clone_sample_with_zero_loss(sample: Any, *, marker: str) -> Any:
    """Clone only fields mutated by zero-loss padding; share read-only payloads."""
    cloned = _shallow_clone(sample)
    response_loss_mask = getattr(sample, "response_loss_mask", None)
    prompt_loss_mask = getattr(sample, "prompt_loss_mask", None)
    if response_loss_mask is not None and prompt_loss_mask is not None:
        zero_response_mask = [0] * len(response_loss_mask)
        cloned.response_loss_mask = zero_response_mask
        cloned.loss_mask = list(prompt_loss_mask) + zero_response_mask
    cloned.extras = dict(getattr(sample, "extras", {}) or {})
    cloned.extras[marker] = True
    return cloned


def clone_result_with_zero_loss(
    result: Mapping[str, Any],
    *,
    marker: str,
) -> dict[str, Any]:
    """Create a zero-loss result without copying trajectory/messages/token IDs."""
    cloned = dict(result)
    cloned[marker] = True
    training_samples = result.get("training_sample")
    if isinstance(training_samples, list):
        cloned["training_sample"] = [
            clone_sample_with_zero_loss(sample, marker=marker)
            for sample in training_samples
        ]
    return cloned
