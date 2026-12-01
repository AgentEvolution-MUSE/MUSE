"""Canonical configuration resolution for General Principles."""

from __future__ import annotations

import copy
from collections.abc import Mapping
from typing import Any


APPLICABLE_ONLY_DEFAULTS: dict[str, Any] = {
    "deployment_mode": "global_policy",
    "max_capacity": 4,
    "max_active_principles": 2,
    "global_min_relevance": 0.32,
    "max_global_principle_chars": 3000,
    "runtime_applicability_enabled": True,
    "runtime_applicability_min_confidence": 0.7,
    "runtime_applicability_prefilter_top_k": 4,
    "runtime_applicability_cache_max_entries": 2048,
    "score_threshold": 0.2,
    "freq_threshold": 0.02,
    "deduplicate_threshold": 0.68,
    "cna_threshold": 0.05,
    "distillation_mode": "structured",
    "verification_mode": "applicable_only",
    "distill_max_tokens": 1024,
    "distill_repair_attempts": 1,
    "applicability_judge_repair_attempts": 1,
    "max_distillation_training_contexts": 6,
    "hard_min_words": 12,
    "hard_max_words": 90,
    "max_verification_candidates_per_iteration": 6,
    "applicable_verify_task_num": 8,
    "verify_repeats": 6,
    "verify_temperature": 0.3,
    "min_positive_task_count": 2,
    "min_applicable_task_count": 2,
    "min_applicable_family_count": 1,
    "applicable_sr_tolerance": 0.0,
    "applicability_judge_temperature": 0.0,
    "applicability_judge_max_tokens": 256,
    "applicability_judge_disable_thinking": True,
    "pruning": {
        "enabled": True,
        "n_repeats": 4,
        "threshold": 0.7,
        "decay_factor": 0.8,
    },
}

SUPPORTED_VERIFICATION_MODES = frozenset({"applicable_only"})


def resolve_general_principle_config(
    root_config: Mapping[str, Any],
) -> dict[str, Any]:
    """Return the effective Principle section without mutating input config."""
    raw_value = root_config.get("general_principles", {})
    raw = dict(raw_value) if isinstance(raw_value, Mapping) else {}
    verification_mode = str(raw.get("verification_mode") or "").strip().lower()
    if not verification_mode:
        return copy.deepcopy(raw)
    if verification_mode not in SUPPORTED_VERIFICATION_MODES:
        supported = ", ".join(sorted(SUPPORTED_VERIFICATION_MODES))
        raise ValueError(
            "general_principles.verification_mode must be one of "
            f"{supported}; got {verification_mode!r}"
        )

    resolved = copy.deepcopy(APPLICABLE_ONLY_DEFAULTS)
    explicit_pruning = raw.get("pruning")
    resolved.update(copy.deepcopy(raw))
    resolved["verification_mode"] = verification_mode
    if isinstance(explicit_pruning, Mapping):
        resolved["pruning"] = {
            **copy.deepcopy(APPLICABLE_ONLY_DEFAULTS["pruning"]),
            **copy.deepcopy(dict(explicit_pruning)),
        }
    if str(resolved.get("deployment_mode") or "").strip().lower() != "global_policy":
        raise ValueError(
            "general_principles.verification_mode='applicable_only' "
            "requires deployment_mode='global_policy'"
        )
    if resolved.get("runtime_applicability_enabled") is not True:
        raise ValueError(
            "general_principles.verification_mode='applicable_only' "
            "requires runtime_applicability_enabled=true"
        )
    return resolved


def with_resolved_general_principles(
    root_config: Mapping[str, Any],
) -> dict[str, Any]:
    """Return a root config copy containing its effective Principle section."""
    resolved_root = copy.deepcopy(dict(root_config))
    if root_config.get("general_principles") is None or root_config.get("general_principles", {}).get("enabled", True) is False:
        return resolved_root
    resolved_root["general_principles"] = resolve_general_principle_config(
        root_config
    )
    return resolved_root


__all__ = [
    "APPLICABLE_ONLY_DEFAULTS",
    "SUPPORTED_VERIFICATION_MODES",
    "resolve_general_principle_config",
    "with_resolved_general_principles",
]
