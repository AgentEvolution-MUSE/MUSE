"""Canonical MUSE model-runtime configuration and legacy compatibility."""

from __future__ import annotations

from copy import deepcopy
from muse.paths import resolve_config_paths
from typing import Any, Mapping


_MISSING = object()

_RUNTIME_ALIASES: dict[str, tuple[tuple[str, ...], ...]] = {
    "model_path": (("agent", "model_path"),),
    "tensor_parallel_size": (
        ("agent", "tensor_parallel_size"),
        ("training", "rollout", "tensor_model_parallel_size"),
    ),
    "gpu_memory_utilization": (
        ("agent", "gpu_util"),
        ("training", "rollout", "gpu_memory_utilization"),
    ),
    "max_num_seqs": (
        ("agent", "max_num_seqs"),
        ("training", "rollout", "max_num_seqs"),
        ("rollout_runtime", "vllm", "max_num_seqs"),
    ),
    "max_num_batched_tokens": (
        ("agent", "max_num_batched_tokens"),
        ("training", "rollout", "max_num_batched_tokens"),
    ),
    "max_model_len": (
        ("context_manager", "max_model_len"),
        ("training", "rollout", "max_model_len"),
    ),
    "enforce_eager": (
        ("agent", "enforce_eager"),
        ("training", "rollout", "enforce_eager"),
    ),
    "free_cache_engine": (
        ("training", "rollout", "free_cache_engine"),
    ),
}


def _get_path(config: Mapping[str, Any], path: tuple[str, ...]) -> Any:
    current: Any = config
    for key in path:
        if not isinstance(current, Mapping) or key not in current:
            return _MISSING
        current = current[key]
    return current


def _set_path(config: dict[str, Any], path: tuple[str, ...], value: Any) -> None:
    current = config
    for key in path[:-1]:
        child = current.get(key)
        if child is None:
            child = {}
            current[key] = child
        if not isinstance(child, dict):
            dotted = ".".join(path[:-1])
            raise ValueError(f"configuration path {dotted} must be a mapping")
        current = child
    current[path[-1]] = deepcopy(value)


def get_model_runtime_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Return canonical runtime values without modifying ``config``."""

    canonical = config.get("model_runtime")
    if canonical is not None:
        if not isinstance(canonical, Mapping):
            raise ValueError("model_runtime must be a mapping")
        return deepcopy(dict(canonical))

    resolved: dict[str, Any] = {}
    for name, aliases in _RUNTIME_ALIASES.items():
        for path in aliases:
            value = _get_path(config, path)
            if value is not _MISSING:
                resolved[name] = deepcopy(value)
                break
    return resolved


def normalize_weight_trainer_config(config):
    """Project optional optimizer settings into the internal training dialect.

    ``training`` retains task sampling and shared VERL worker settings. Explicit
    ``model_weight_trainer`` settings select and configure weight evolution only.
    The projection is idempotent and retains legacy training-only callers.
    """
    normalized = deepcopy(dict(config))
    module = normalized.get("model_weight_trainer")
    if module is None:
        return normalized
    if not isinstance(module, dict):
        raise ValueError("model_weight_trainer must be a mapping or null")
    if module.get("enabled", True) is False:
        return normalized
    training = normalized.setdefault("training", {})
    def merge(target, source, prefix):
        for key, value in source.items():
            if key == "enabled" and prefix == "training":
                continue
            if key not in target:
                target[key] = deepcopy(value)
            elif isinstance(value, dict) and isinstance(target[key], dict):
                merge(target[key], value, f"{prefix}.{key}")
            elif target[key] != value:
                raise ValueError(f"model_weight_trainer conflicts with {prefix}.{key}")
    merge(training, module, "training")
    return normalized


def get_metacognitive_gating_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Return the canonical metacognitive_gating mapping, falling back to legacy metacognitive_trigger."""
    if not isinstance(config, Mapping):
        return {}
    canonical = config.get("metacognitive_gating")
    if isinstance(canonical, Mapping):
        return dict(canonical)
    legacy = config.get("metacognitive_trigger")
    if isinstance(legacy, Mapping):
        return dict(legacy)
    return {}


def normalize_model_runtime_config(
    config: Mapping[str, Any],
) -> dict[str, Any]:
    """Deep-copy and expand canonical runtime values for legacy consumers."""

    normalized = resolve_config_paths(normalize_weight_trainer_config(config))
    gating = normalized.get("metacognitive_gating")
    legacy_trigger = normalized.get("metacognitive_trigger")
    if gating is not None and not isinstance(gating, Mapping):
        raise ValueError("metacognitive_gating must be a mapping")
    if legacy_trigger is not None and not isinstance(legacy_trigger, Mapping):
        raise ValueError("metacognitive_trigger must be a mapping")
    if gating is None and legacy_trigger is not None:
        normalized["metacognitive_gating"] = deepcopy(dict(legacy_trigger))
    elif gating is not None and legacy_trigger is not None and dict(gating) != dict(legacy_trigger):
        raise ValueError("metacognitive_gating conflicts with legacy metacognitive_trigger")
    for section in ("experience", "general_principles", "functional_toolset"):
        if normalized.get(section) is None:
            normalized.pop(section, None)
    canonical = normalized.get("model_runtime")
    if canonical is None:
        return normalized
    if not isinstance(canonical, Mapping):
        raise ValueError("model_runtime must be a mapping")

    for name, aliases in _RUNTIME_ALIASES.items():
        if name not in canonical:
            continue
        canonical_value = canonical[name]
        canonical_path = f"model_runtime.{name}"
        for alias in aliases:
            legacy_value = _get_path(normalized, alias)
            if name == "max_model_len" and alias == ("context_manager", "max_model_len"):
                # Training trajectories have their own memory budget. Only
                # inherit the runtime limit for legacy configs with no budget.
                if legacy_value is _MISSING:
                    context = normalized.get("context_manager", {})
                    if "max_prompt_length" in context and "max_response_length" in context:
                        legacy_value = int(context["max_prompt_length"]) + int(context["max_response_length"])
                    else:
                        legacy_value = canonical_value
                _set_path(normalized, alias, legacy_value)
                continue
            legacy_path = ".".join(alias)
            if legacy_value is not _MISSING and legacy_value != canonical_value:
                raise ValueError(
                    f"{canonical_path}={canonical_value!r} conflicts with "
                    f"{legacy_path}={legacy_value!r}"
                )
            _set_path(normalized, alias, canonical_value)
    return normalized


def resolve_training_temperature(config: Mapping[str, Any]) -> float:
    """Return the unified training rollout/PPO sampling temperature."""
    if not isinstance(config, Mapping):
        return 0.9
    agent_cfg = config.get("agent")
    agent_temp = (
        agent_cfg.get("training_temperature")
        if isinstance(agent_cfg, Mapping)
        else None
    )
    training_cfg = config.get("training")
    rollout_cfg = (
        training_cfg.get("rollout")
        if isinstance(training_cfg, Mapping)
        else None
    )
    rollout_temp = (
        rollout_cfg.get("temperature")
        if isinstance(rollout_cfg, Mapping)
        else None
    )
    if agent_temp is not None and rollout_temp is not None:
        if abs(float(agent_temp) - float(rollout_temp)) > 1e-9:
            raise ValueError(
                f"agent.training_temperature={agent_temp!r} conflicts with "
                f"training.rollout.temperature={rollout_temp!r}"
            )
    if agent_temp is not None:
        return float(agent_temp)
    if rollout_temp is not None:
        return float(rollout_temp)
    return 0.9


__all__ = [
    "get_metacognitive_gating_config",
    "get_model_runtime_config",
    "normalize_model_runtime_config",
    "resolve_training_temperature",
]
