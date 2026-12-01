from __future__ import annotations

import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from typing import Any, Mapping, Optional, Sequence

from muse.supervision_generator.env_profile import EnvProfile


_SUPPORT_DOMAINS = frozenset({"supervisor", "api_docs"})


def normalize_business_domain(name: str) -> str:
    """Normalize an EnvProfile entity name to an API-style domain."""
    normalized = re.sub(r"[^a-z0-9]+", "_", str(name or "").strip().lower())
    return normalized.strip("_")


@dataclass(frozen=True)
class CoverageAnchor:
    name: str
    domain: str
    description: str
    operations: tuple[str, ...]
    schedule_index: int = -1


@dataclass(frozen=True)
class ExplorationCoverageConfig:
    enabled: bool = False
    strategy: str = "balanced_anchor"
    anchor_reminder_step: int = 8
    prefer_cross_app_dependency: bool = True
    allow_single_app_fallback: bool = True

    @classmethod
    def from_supervision_generator_config(
        cls,
        supervision_generator_config: Mapping[str, Any],
    ) -> "ExplorationCoverageConfig":
        raw = (supervision_generator_config or {}).get("exploration_coverage", {})
        if raw is None:
            raw = {}
        if not isinstance(raw, Mapping):
            raise ValueError(
                "supervision_generator.exploration_coverage must be a mapping"
            )

        enabled = raw.get("enabled", False)
        if not isinstance(enabled, bool):
            raise ValueError(
                "supervision_generator.exploration_coverage.enabled must be a boolean"
            )
        strategy = str(raw.get("strategy", "balanced_anchor")).strip()
        if strategy != "balanced_anchor":
            raise ValueError(
                "supervision_generator.exploration_coverage.strategy must be "
                "'balanced_anchor'"
            )
        reminder_step = raw.get("anchor_reminder_step", 8)
        if (
            isinstance(reminder_step, bool)
            or not isinstance(reminder_step, int)
            or reminder_step < 1
        ):
            raise ValueError(
                "supervision_generator.exploration_coverage.anchor_reminder_step "
                "must be a positive integer"
            )

        prefer_cross_app = raw.get("prefer_cross_app_dependency", True)
        allow_single_app = raw.get("allow_single_app_fallback", True)
        if not isinstance(prefer_cross_app, bool):
            raise ValueError(
                "supervision_generator.exploration_coverage."
                "prefer_cross_app_dependency must be a boolean"
            )
        if not isinstance(allow_single_app, bool):
            raise ValueError(
                "supervision_generator.exploration_coverage."
                "allow_single_app_fallback must be a boolean"
            )
        return cls(
            enabled=enabled,
            strategy=strategy,
            anchor_reminder_step=reminder_step,
            prefer_cross_app_dependency=prefer_cross_app,
            allow_single_app_fallback=allow_single_app,
        )


class BalancedAnchorPlanner:
    def __init__(
        self,
        anchors: Sequence[CoverageAnchor],
        config: ExplorationCoverageConfig,
    ) -> None:
        self.config = config
        self.anchors = tuple(anchors)

    @classmethod
    def from_env_profile(
        cls,
        env_profile: EnvProfile,
        supervision_generator_config: Mapping[str, Any],
    ) -> "BalancedAnchorPlanner":
        config = ExplorationCoverageConfig.from_supervision_generator_config(
            supervision_generator_config
        )
        anchors = []
        seen = set()
        for entity in env_profile.entities:
            domain = normalize_business_domain(entity.name)
            if not domain or domain in _SUPPORT_DOMAINS or domain in seen:
                continue
            seen.add(domain)
            anchors.append(
                CoverageAnchor(
                    name=str(entity.name),
                    domain=domain,
                    description=str(entity.description or ""),
                    operations=tuple(
                        str(operation.name)
                        for operation in entity.operations
                        if str(operation.name or "").strip()
                    ),
                )
            )
        return cls(anchors, config)

    @property
    def enabled(self) -> bool:
        return self.config.enabled and len(self.anchors) >= 2

    def plan(
        self,
        task_ids: Sequence[str],
        seed: int,
    ) -> list[Optional[CoverageAnchor]]:
        task_ids = [str(task_id) for task_id in task_ids]
        if not self.enabled:
            return [None] * len(task_ids)

        rng = random.Random(int(seed))
        tie_order = list(self.anchors)
        rng.shuffle(tie_order)
        order_index = {
            anchor.domain: index for index, anchor in enumerate(tie_order)
        }
        counts: Counter[str] = Counter()
        used_by_seed: dict[str, set[str]] = defaultdict(set)
        assignments = []

        for schedule_index, task_id in enumerate(task_ids):
            unused = [
                anchor
                for anchor in tie_order
                if anchor.domain not in used_by_seed[task_id]
            ]
            candidates = unused or tie_order
            anchor = min(
                candidates,
                key=lambda item: (
                    counts[item.domain],
                    order_index[item.domain],
                ),
            )
            counts[anchor.domain] += 1
            used_by_seed[task_id].add(anchor.domain)
            assignments.append(
                replace(anchor, schedule_index=schedule_index)
            )
        return assignments

    def diagnostics(
        self,
        assignments: Sequence[Optional[CoverageAnchor]],
    ) -> dict[str, Any]:
        counts = Counter(
            anchor.domain for anchor in assignments if anchor is not None
        )
        return {
            "enabled": self.enabled,
            "strategy": self.config.strategy,
            "business_anchor_count": len(self.anchors),
            "scheduled_run_count": sum(counts.values()),
            "scheduled_anchor_distribution": dict(sorted(counts.items())),
            "anchor_reminder_step": self.config.anchor_reminder_step,
            "prefer_cross_app_dependency": (
                self.config.prefer_cross_app_dependency
            ),
            "allow_single_app_fallback": (
                self.config.allow_single_app_fallback
            ),
        }
