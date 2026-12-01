"""Value-aware sampling for persistent synthetic task pools."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, Mapping, Sequence, TypeAlias, Union

from muse.legacy.schema.task import Task
from muse.type_contracts import JsonValue


RotationValue: TypeAlias = Union[Any, JsonValue, Task]
RotationRecord: TypeAlias = Dict[str, RotationValue]
RotationMapping: TypeAlias = Mapping[str, RotationValue]


_ROTATION_KEYS = {
    "enabled",
    "frontier_success_rate_min",
    "audit_tasks_per_bucket",
}
_BUCKETS = (
    "cold_start",
    "frontier",
    "hard_audit",
    "mastery_audit",
)


@dataclass(frozen=True)
class SyntheticRotationConfig:
    enabled: bool = False
    frontier_success_rate_min: float = 0.25
    audit_tasks_per_bucket: int = 1

    @classmethod
    def from_supervision_generator_config(
        cls,
        supervision_generator_config: RotationMapping,
    ) -> "SyntheticRotationConfig":
        raw_value = supervision_generator_config.get("synthetic_rotation", {})
        if not isinstance(raw_value, Mapping):
            raise ValueError("supervision_generator.synthetic_rotation must be a mapping")
        raw = dict(raw_value)
        unknown = sorted(set(raw) - _ROTATION_KEYS)
        if unknown:
            raise ValueError(
                "supervision_generator.synthetic_rotation contains unsupported key(s): "
                + ", ".join(str(key) for key in unknown)
            )
        enabled = raw.get("enabled", False)
        if not isinstance(enabled, bool):
            raise ValueError(
                "supervision_generator.synthetic_rotation.enabled must be a boolean"
            )
        frontier_min = raw.get("frontier_success_rate_min", 0.25)
        if (
            isinstance(frontier_min, bool)
            or not isinstance(frontier_min, (int, float))
            or not math.isfinite(float(frontier_min))
            or not 0.0 <= float(frontier_min) <= 1.0
        ):
            raise ValueError(
                "supervision_generator.synthetic_rotation.frontier_success_rate_min "
                "must be in [0, 1]"
            )
        audit_count = raw.get("audit_tasks_per_bucket", 1)
        if (
            isinstance(audit_count, bool)
            or not isinstance(audit_count, int)
            or audit_count < 0
        ):
            raise ValueError(
                "supervision_generator.synthetic_rotation.audit_tasks_per_bucket "
                "must be a non-negative integer"
            )
        return cls(
            enabled=enabled,
            frontier_success_rate_min=float(frontier_min),
            audit_tasks_per_bucket=audit_count,
        )


@dataclass(frozen=True)
class SyntheticRotationSelection:
    selected: list[Task]
    rested: list[Task]
    diagnostics: RotationRecord


class SyntheticRotationSelector:
    """Select training-value tasks without deleting persistent pool entries."""

    def __init__(self, config: SyntheticRotationConfig) -> None:
        self.config = config

    @staticmethod
    def _latest_complete_record(
        state: RotationMapping,
    ) -> RotationMapping | None:
        records = [
            record
            for record in state.get("sampled_rounds", [])
            if isinstance(record, Mapping) and bool(record.get("complete"))
        ]
        if not records:
            return None
        return max(
            records,
            key=lambda record: (
                int(record.get("evolve_iteration", -1)),
                int(record.get("sample_sequence", 0)),
            ),
        )

    def _bucket(self, state: RotationMapping) -> str:
        record = self._latest_complete_record(state)
        if record is None:
            return "cold_start"
        try:
            success_rate = float(record.get("success_rate"))
        except (TypeError, ValueError):
            return "cold_start"
        if not math.isfinite(success_rate):
            return "cold_start"
        if success_rate < self.config.frontier_success_rate_min:
            return "hard_audit"
        if state.get("retirement_candidate") is True:
            return "mastery_audit"
        return "frontier"

    @staticmethod
    def _frontier_information(state: RotationMapping) -> float:
        record = SyntheticRotationSelector._latest_complete_record(state)
        if record is None:
            return 0.0
        try:
            success_rate = float(record.get("success_rate"))
        except (TypeError, ValueError):
            return 0.0
        if not math.isfinite(success_rate):
            return 0.0
        success_rate = min(1.0, max(0.0, success_rate))
        return 4.0 * success_rate * (1.0 - success_rate)

    @staticmethod
    def _normalized_transfer_quality(task: Task) -> float:
        metadata = getattr(task, "metadata", {}) or {}
        try:
            score = float(metadata.get("transfer_quality_score", 0.0))
        except (TypeError, ValueError):
            return 0.0
        if not math.isfinite(score):
            return 0.0
        return min(1.0, max(0.0, score / 4.0))

    @classmethod
    def _selection_utility(cls, task: Task, state: RotationMapping) -> float:
        return (
            0.6 * cls._frontier_information(state)
            + 0.4 * cls._normalized_transfer_quality(task)
        )

    @classmethod
    def _sort_key(
        cls,
        task: Task,
        state: RotationMapping,
        bucket: str,
    ) -> tuple[float, int, str]:
        record = cls._latest_complete_record(state)
        last_sampled = (
            int(record.get("evolve_iteration", -1))
            if record is not None
            else -1
        )
        if bucket == "frontier":
            priority = cls._selection_utility(task, state)
        elif bucket == "cold_start":
            priority = cls._normalized_transfer_quality(task)
        else:
            priority = 0.0
        return (
            -priority,
            last_sampled,
            str(getattr(task, "task_id", "")),
        )

    def select(
        self,
        tasks: Sequence[Task],
        *,
        mastery_states: Mapping[str, RotationMapping],
        ratio_budget: int,
        evolve_iteration: int,
    ) -> SyntheticRotationSelection:
        del evolve_iteration
        budget = max(0, int(ratio_budget))
        buckets: Dict[str, list[Task]] = {name: [] for name in _BUCKETS}
        states_by_id: Dict[str, RotationMapping] = {}
        for task in tasks:
            task_id = str(getattr(task, "task_id", ""))
            state = mastery_states.get(task_id, {})
            states_by_id[task_id] = state
            buckets[self._bucket(state)].append(task)
        for bucket, bucket_tasks in buckets.items():
            bucket_tasks.sort(
                key=lambda task: self._sort_key(
                    task,
                    states_by_id[str(getattr(task, "task_id", ""))],
                    bucket,
                )
            )

        candidates = (
            buckets["cold_start"]
            + buckets["frontier"]
            + buckets["hard_audit"][
                : self.config.audit_tasks_per_bucket
            ]
            + buckets["mastery_audit"][
                : self.config.audit_tasks_per_bucket
            ]
        )
        selected = list(candidates[:budget])
        selected_ids = {
            str(getattr(task, "task_id", "")) for task in selected
        }
        rested = [
            task
            for task in tasks
            if str(getattr(task, "task_id", "")) not in selected_ids
        ]
        selected_bucket_counts = {name: 0 for name in _BUCKETS}
        selected_frontier_information: list[float] = []
        selected_transfer_quality: list[float] = []
        for task in selected:
            task_id = str(getattr(task, "task_id", ""))
            bucket = self._bucket(states_by_id[task_id])
            selected_bucket_counts[bucket] += 1
            if bucket == "frontier":
                selected_frontier_information.append(
                    self._frontier_information(states_by_id[task_id])
                )
            selected_transfer_quality.append(
                self._normalized_transfer_quality(task)
            )
        return SyntheticRotationSelection(
            selected=selected,
            rested=rested,
            diagnostics={
                "enabled": self.config.enabled,
                "ratio_budget": budget,
                "bucket_counts": {
                    name: len(buckets[name]) for name in _BUCKETS
                },
                "selected_bucket_counts": selected_bucket_counts,
                "selected_count": len(selected),
                "rested_count": len(rested),
                "selected_frontier_information_mean": (
                    sum(selected_frontier_information)
                    / len(selected_frontier_information)
                    if selected_frontier_information
                    else 0.0
                ),
                "selected_transfer_quality_mean": (
                    sum(selected_transfer_quality)
                    / len(selected_transfer_quality)
                    if selected_transfer_quality
                    else 0.0
                ),
            },
        )
