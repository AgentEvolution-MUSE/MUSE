"""Dependency-light configuration helpers for the VERL model runtime."""

from __future__ import annotations

import os
from collections.abc import Mapping, MutableMapping
from copy import deepcopy
from typing import cast

from muse.type_contracts import ConfigMapping


def configure_runtime_logging(training_config: ConfigMapping) -> str:
    """Set compact child-runtime defaults while preserving user overrides."""
    level = str(training_config.get("runtime_log_level", "WARNING")).upper()
    os.environ.setdefault("VLLM_LOGGING_LEVEL", level)
    os.environ.setdefault("VERL_LOGGING_LEVEL", level)
    return level


def remove_deprecated_global_micro_batch_sizes(
    config: MutableMapping[str, object],
) -> dict[str, object]:
    """Keep only current per-GPU micro-batch keys in a merged VERL config."""
    deprecated = (
        ("actor", "ppo_micro_batch_size"),
        ("ref", "log_prob_micro_batch_size"),
        ("rollout", "log_prob_micro_batch_size"),
    )
    removed: dict[str, object] = {}
    for section_name, key in deprecated:
        raw_section = config.get(section_name)
        if raw_section is None:
            continue
        section = cast(MutableMapping[str, object], raw_section)
        if key not in section:
            continue
        removed[f"{section_name}.{key}"] = section[key]
        del section[key]
    return removed


def resolve_rollout_topology(training_config: ConfigMapping) -> dict[str, int]:
    """Return the GPU topology shared by Trainer and the rollout runtime."""
    return {
        "n_gpus_per_node": int(training_config.get("n_gpus_per_node", 1)),
        "nnodes": int(training_config.get("nnodes", 1)),
    }


def resolve_rollout_engine_options(
    training_config: ConfigMapping,
) -> dict[str, object]:
    """Preserve user-selected vLLM stability options in the VERL config."""
    rollout = training_config.get("rollout", {}) or {}
    if not isinstance(rollout, Mapping):
        raise ValueError("training.rollout must be a mapping")
    engine_kwargs = rollout.get("engine_kwargs", {}) or {}
    if not isinstance(engine_kwargs, Mapping):
        raise ValueError("training.rollout.engine_kwargs must be a mapping")
    capture_sizes = rollout.get("cudagraph_capture_sizes")
    return {
        "enable_prefix_caching": bool(
            rollout.get("enable_prefix_caching", True)
        ),
        "enable_chunked_prefill": bool(
            rollout.get("enable_chunked_prefill", True)
        ),
        "cudagraph_capture_sizes": deepcopy(capture_sizes),
        "engine_kwargs": deepcopy(dict(engine_kwargs)),
    }


def resolve_dynamic_batching(actor_config: ConfigMapping) -> bool:
    """Resolve the one dynamic-batch switch propagated to every VERL path."""
    if "use_dynamic_bsz" in actor_config:
        return bool(actor_config["use_dynamic_bsz"])
    if "log_prob_use_dynamic_bsz" in actor_config:
        return bool(actor_config["log_prob_use_dynamic_bsz"])
    return False


def resolve_model_memory_configuration(
    actor_config: ConfigMapping,
) -> dict[str, bool]:
    """Resolve model-level activation memory controls for VERL."""
    return {
        "enable_gradient_checkpointing": bool(
            actor_config.get("enable_gradient_checkpointing", True)
        ),
        "enable_activation_offload": bool(
            actor_config.get("enable_activation_offload", False)
        ),
    }


def resolve_phase_resident_training(
    training_config: ConfigMapping,
    *,
    use_in_memory_rollout: bool,
) -> bool:
    """Resolve and validate phase-level VERL training-state residency."""
    enabled = bool(
        training_config.get(
            "phase_resident_training",
            use_in_memory_rollout,
        )
    )
    if not enabled:
        return False
    if not use_in_memory_rollout:
        raise ValueError(
            "training.phase_resident_training requires "
            "training.weight_sync_mode=memory"
        )

    actor_config = training_config.get("actor", {}) or {}
    conflicts = [
        key
        for key in ("param_offload", "optimizer_offload")
        if bool(actor_config.get(key, False))
    ]
    if conflicts:
        names = ", ".join(f"training.actor.{key}" for key in conflicts)
        raise ValueError(
            "training.phase_resident_training conflicts with "
            f"{names}; keep legacy per-call offload disabled"
        )
    return True


def validate_visible_gpu_capacity(
    training_config: ConfigMapping,
    *,
    visible_gpu_count: int,
) -> None:
    """Fail before Ray when the local trainer topology exceeds visible GPUs."""
    requested = resolve_rollout_topology(training_config)["n_gpus_per_node"]
    if requested <= visible_gpu_count:
        return
    visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES", "<not set>")
    raise RuntimeError(
        f"training.n_gpus_per_node requests {requested} GPU(s), but this "
        f"process can see only {visible_gpu_count} CUDA device(s). "
        f"CUDA_VISIBLE_DEVICES={visible_devices!r}. CUDA device IDs are "
        "zero-based; verify every listed physical GPU exists before starting "
        "VERL workers."
    )
