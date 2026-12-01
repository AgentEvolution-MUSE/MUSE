"""Route validated synthetic tasks to component-specific rollout pools."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence, TypeVar


TaskT = TypeVar("TaskT")


def _finite_number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _nonnegative_integer(value: Any, *, field: str) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or value < 0
    ):
        raise ValueError(f"{field} must be a non-negative integer")
    return value


@dataclass(frozen=True)
class _ConsumerRule:
    min_gap: float
    max_gap: float
    min_free_strict_successes: int = 0
    min_free_strict_failures: int = 0

    @classmethod
    def from_mapping(
        cls,
        consumer: str,
        value: Any,
    ) -> "_ConsumerRule":
        if not isinstance(value, Mapping):
            raise ValueError(
                f"supervision_generator.consumer_routing.{consumer} "
                "must be a mapping"
            )
        min_gap = _finite_number(value.get("min_gap"))
        max_gap = _finite_number(value.get("max_gap"))
        if (
            min_gap is None
            or max_gap is None
            or not -1.0 <= min_gap <= max_gap <= 1.0
        ):
            raise ValueError(
                f"supervision_generator.consumer_routing.{consumer} min_gap "
                "and max_gap must satisfy -1 <= min_gap <= max_gap <= 1"
            )
        return cls(
            min_gap=min_gap,
            max_gap=max_gap,
            min_free_strict_successes=_nonnegative_integer(
                value.get("min_free_strict_successes", 0),
                field=(
                    "supervision_generator.consumer_routing."
                    f"{consumer}.min_free_strict_successes"
                ),
            ),
            min_free_strict_failures=_nonnegative_integer(
                value.get("min_free_strict_failures", 0),
                field=(
                    "supervision_generator.consumer_routing."
                    f"{consumer}.min_free_strict_failures"
                ),
            ),
        )

    def accepts(self, metadata: Any) -> bool:
        if not isinstance(metadata, Mapping):
            return False
        gap = _finite_number(metadata.get("learnability_gap"))
        if gap is None or not self.min_gap <= gap <= self.max_gap:
            return False
        if not (
            self.min_free_strict_successes
            or self.min_free_strict_failures
        ):
            return True

        success_count = _finite_number(metadata.get("free_success_count"))
        observed_count = _finite_number(
            metadata.get("free_observed_rollout_count")
        )
        if (
            success_count is None
            or observed_count is None
            or success_count < 0
            or observed_count < success_count
        ):
            return False
        failure_count = observed_count - success_count
        return bool(
            success_count >= self.min_free_strict_successes
            and failure_count >= self.min_free_strict_failures
        )


class SyntheticTaskConsumerRouter:
    """Select synthetic tasks for Trainer or Symbolic consumption."""

    _CONSUMERS = ("trainer", "symbolic")

    def __init__(
        self,
        *,
        enabled: bool,
        rules: Mapping[str, _ConsumerRule] | None = None,
    ) -> None:
        self.enabled = enabled
        self._rules = dict(rules or {})

    @classmethod
    def from_supervision_generator_config(
        cls,
        config: Mapping[str, Any],
    ) -> "SyntheticTaskConsumerRouter":
        routing = config.get("consumer_routing", {})
        if not isinstance(routing, Mapping):
            raise ValueError(
                "supervision_generator.consumer_routing must be a mapping"
            )
        enabled = routing.get("enabled", False)
        if not isinstance(enabled, bool):
            raise ValueError(
                "supervision_generator.consumer_routing.enabled must be a boolean"
            )
        if not enabled:
            return cls(enabled=False)
        rules = {
            consumer: _ConsumerRule.from_mapping(
                consumer,
                routing.get(consumer),
            )
            for consumer in cls._CONSUMERS
        }
        return cls(enabled=True, rules=rules)

    def select(
        self,
        tasks: Sequence[TaskT],
        consumer: str | None,
    ) -> list[TaskT]:
        if not self.enabled or consumer is None:
            return list(tasks)
        if consumer not in self._rules:
            raise ValueError(
                f"Unknown synthetic-task consumer {consumer!r}; expected "
                f"one of {', '.join(self._CONSUMERS)}"
            )
        rule = self._rules[consumer]
        return [
            task
            for task in tasks
            if rule.accepts(getattr(task, "metadata", None))
        ]
