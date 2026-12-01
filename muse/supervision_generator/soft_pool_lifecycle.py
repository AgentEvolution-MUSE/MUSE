"""Persistent soft-selection lifecycle for validated synthetic tasks."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence

from muse.legacy.schema.task import Task


FRONTIER = "frontier"
EASY_HOLD = "easy_hold"
HARD_HOLD = "hard_hold"
UNCERTAIN_HOLD = "uncertain_hold"
RETIRED_MASTERED = "retired_mastered"
RETIRED_NO_VALUE = "retired_no_value"

_HOLD_STATES = frozenset({EASY_HOLD, HARD_HOLD, UNCERTAIN_HOLD})
_SUPPORTED_KEYS = frozenset(
    {
        "enabled",
        "reservoir_capacity",
        "probe_tasks_per_evolution",
        "probe_rollouts_per_task",
        "frontier_success_rate_min",
        "frontier_success_rate_max",
        "partial_progress_min",
        "success_score_threshold",
        "mastered_probe_rounds",
        "mastered_success_rate_min",
        "mastered_mean_score_min",
        "no_value_probe_rounds",
        "no_value_success_rate_max",
        "no_value_best_score_max",
        "no_value_improvement_epsilon",
    }
)


def _positive_int(raw: Mapping[str, Any], name: str, default: int) -> int:
    value = raw.get(name, default)
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"supervision_generator.soft_pool_lifecycle.{name} must be a positive integer")
    return value


def _unit_interval(raw: Mapping[str, Any], name: str, default: float) -> float:
    value = raw.get(name, default)
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or not 0.0 <= float(value) <= 1.0
    ):
        raise ValueError(f"supervision_generator.soft_pool_lifecycle.{name} must be in [0, 1]")
    return float(value)


@dataclass(frozen=True)
class SoftPoolLifecycleConfig:
    enabled: bool = False
    reservoir_capacity: int = 384
    probe_tasks_per_evolution: int = 6
    probe_rollouts_per_task: int = 2
    frontier_success_rate_min: float = 0.25
    frontier_success_rate_max: float = 0.75
    partial_progress_min: float = 0.20
    success_score_threshold: float = 0.60
    mastered_probe_rounds: int = 2
    mastered_success_rate_min: float = 1.0
    mastered_mean_score_min: float = 0.75
    no_value_probe_rounds: int = 3
    no_value_success_rate_max: float = 0.25
    no_value_best_score_max: float = 0.20
    no_value_improvement_epsilon: float = 0.05

    @classmethod
    def from_supervision_generator_config(
        cls,
        supervision_generator_config: Mapping[str, Any],
    ) -> "SoftPoolLifecycleConfig":
        value = supervision_generator_config.get("soft_pool_lifecycle", {})
        if value is None:
            value = {}
        if not isinstance(value, Mapping):
            raise ValueError("supervision_generator.soft_pool_lifecycle must be a mapping")
        raw = dict(value)
        unknown = sorted(set(raw) - _SUPPORTED_KEYS)
        if unknown:
            raise ValueError(
                "supervision_generator.soft_pool_lifecycle contains unsupported key(s): "
                + ", ".join(unknown)
            )
        enabled = raw.get("enabled", False)
        if not isinstance(enabled, bool):
            raise ValueError("supervision_generator.soft_pool_lifecycle.enabled must be a boolean")
        minimum = _unit_interval(raw, "frontier_success_rate_min", 0.25)
        maximum = _unit_interval(raw, "frontier_success_rate_max", 0.75)
        if minimum > maximum:
            raise ValueError(
                "supervision_generator.soft_pool_lifecycle frontier success-rate bounds are inverted"
            )
        return cls(
            enabled=enabled,
            reservoir_capacity=_positive_int(raw, "reservoir_capacity", 384),
            probe_tasks_per_evolution=_positive_int(
                raw, "probe_tasks_per_evolution", 6
            ),
            probe_rollouts_per_task=_positive_int(
                raw, "probe_rollouts_per_task", 2
            ),
            frontier_success_rate_min=minimum,
            frontier_success_rate_max=maximum,
            partial_progress_min=_unit_interval(raw, "partial_progress_min", 0.20),
            success_score_threshold=_unit_interval(
                raw, "success_score_threshold", 0.60
            ),
            mastered_probe_rounds=_positive_int(raw, "mastered_probe_rounds", 2),
            mastered_success_rate_min=_unit_interval(
                raw, "mastered_success_rate_min", 1.0
            ),
            mastered_mean_score_min=_unit_interval(
                raw, "mastered_mean_score_min", 0.75
            ),
            no_value_probe_rounds=_positive_int(raw, "no_value_probe_rounds", 3),
            no_value_success_rate_max=_unit_interval(
                raw, "no_value_success_rate_max", 0.25
            ),
            no_value_best_score_max=_unit_interval(
                raw, "no_value_best_score_max", 0.20
            ),
            no_value_improvement_epsilon=_unit_interval(
                raw, "no_value_improvement_epsilon", 0.05
            ),
        )


class SoftPoolLifecycle:
    """Own soft-pool state without invoking inference or training."""

    schema_version = 1

    def __init__(
        self,
        config: SoftPoolLifecycleConfig,
        state_path: Optional[Path] = None,
    ) -> None:
        self.config = config
        self.state_path = Path(state_path) if state_path is not None else None
        self._entries: Dict[str, Dict[str, Any]] = {}
        self._tasks: Dict[str, Task] = {}

    def entries(self) -> Dict[str, Dict[str, Any]]:
        return deepcopy(self._entries)

    def snapshot(self) -> Dict[str, Any]:
        return {
            "entries": deepcopy(self._entries),
            "tasks": deepcopy(self._tasks),
        }

    def restore_snapshot(self, snapshot: Mapping[str, Any]) -> None:
        self._entries = deepcopy(dict(snapshot.get("entries", {})))
        self._tasks = deepcopy(dict(snapshot.get("tasks", {})))

    def entry(self, task_id: str) -> Optional[Dict[str, Any]]:
        value = self._entries.get(str(task_id))
        return deepcopy(value) if value is not None else None

    def task(self, task_id: str) -> Optional[Task]:
        task = self._tasks.get(str(task_id))
        return deepcopy(task) if task is not None else None

    @staticmethod
    def _initial_state(result: Mapping[str, Any]) -> str:
        if result.get("frontier_selected") is True:
            return FRONTIER
        stage = str(result.get("failure_stage") or "")
        if stage in {"free_too_easy", "free_above_max"}:
            return EASY_HOLD
        if stage in {"free_no_partial_progress", "free_below_min"}:
            return HARD_HOLD
        return UNCERTAIN_HOLD

    @staticmethod
    def _has_complete_frontier_metadata(task: Task) -> bool:
        metadata = getattr(task, "metadata", None)
        if not isinstance(metadata, Mapping):
            return False
        required = (
            "guided_score_mean",
            "guided_score_best",
            "free_score_mean",
            "free_score_std",
            "learnability_gap",
        )
        return all(
            not isinstance(metadata.get(name), bool)
            and isinstance(metadata.get(name), (int, float))
            and math.isfinite(float(metadata[name]))
            for name in required
        ) and isinstance(metadata.get("free_scores"), (list, tuple))

    def ingest(
        self,
        tasks: Sequence[Task],
        validation_results: Sequence[Mapping[str, Any]],
    ) -> Dict[str, Any]:
        if not self.config.enabled:
            return {"ingested_count": 0, "state_counts": {}}
        results_by_id = {
            str(result.get("task_id")): result
            for result in validation_results
            if isinstance(result, Mapping) and result.get("task_id")
        }
        ingested = 0
        for task in tasks:
            task_id = str(getattr(task, "task_id", "") or "")
            result = results_by_id.get(task_id)
            if (
                not task_id
                or result is None
                or result.get("guided_feasible") is not True
                or not self._has_complete_frontier_metadata(task)
            ):
                continue
            initial_state = self._initial_state(result)
            existing = self._entries.get(task_id)
            if existing is None:
                self._entries[task_id] = {
                    "task_id": task_id,
                    "state": initial_state,
                    "first_pass_reason": str(result.get("failure_stage") or "selected"),
                    "probe_history": [],
                }
            elif existing.get("state") not in {
                RETIRED_MASTERED,
                RETIRED_NO_VALUE,
            }:
                existing["first_pass_reason"] = str(
                    result.get("failure_stage") or "selected"
                )
            self._tasks[task_id] = deepcopy(task)
            ingested += 1
        self._enforce_capacity()
        return {
            "ingested_count": ingested,
            "state_counts": self.state_counts(),
        }

    def _enforce_capacity(self) -> None:
        capacity = self.config.reservoir_capacity
        if len(self._entries) <= capacity:
            return
        state_priority = {
            FRONTIER: 3,
            UNCERTAIN_HOLD: 2,
            EASY_HOLD: 1,
            HARD_HOLD: 0,
            RETIRED_MASTERED: -1,
            RETIRED_NO_VALUE: -1,
        }
        retained = sorted(
            self._entries,
            key=lambda task_id: (
                state_priority.get(str(self._entries[task_id].get("state")), -2),
                float(
                    (getattr(self._tasks.get(task_id), "metadata", None) or {}).get(
                        "learnability_gap", 0.0
                    )
                ),
                task_id,
            ),
            reverse=True,
        )[:capacity]
        retained_ids = set(retained)
        self._entries = {
            task_id: entry
            for task_id, entry in self._entries.items()
            if task_id in retained_ids
        }
        self._tasks = {
            task_id: task
            for task_id, task in self._tasks.items()
            if task_id in retained_ids
        }

    def state_counts(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for entry in self._entries.values():
            state = str(entry.get("state"))
            counts[state] = counts.get(state, 0) + 1
        return dict(sorted(counts.items()))

    def frontier_tasks(self) -> list[Task]:
        return [
            deepcopy(self._tasks[task_id])
            for task_id in sorted(self._entries)
            if self._entries[task_id].get("state") == FRONTIER
            and task_id in self._tasks
        ]

    @staticmethod
    def _evidence_key(evolve_iteration: int, model_path: str) -> tuple[int, str]:
        return int(evolve_iteration), str(model_path)

    def select_probe_tasks(
        self,
        evolve_iteration: int,
        model_path: str,
    ) -> list[Task]:
        if not self.config.enabled:
            return []
        current_key = self._evidence_key(evolve_iteration, model_path)
        candidates = []
        for task_id, entry in self._entries.items():
            if entry.get("state") not in _HOLD_STATES:
                continue
            history = entry.get("probe_history", [])
            if any(
                self._evidence_key(
                    int(record.get("evolve_iteration", -1)),
                    str(record.get("model_path", "")),
                )
                == current_key
                for record in history
            ):
                continue
            complete = [record for record in history if record.get("complete") is True]
            last_iteration = (
                int(complete[-1].get("evolve_iteration", -1))
                if complete
                else -1
            )
            candidates.append((last_iteration, task_id))
        candidates.sort(key=lambda item: (item[0], item[1]))
        return [
            deepcopy(self._tasks[task_id])
            for _, task_id in candidates[: self.config.probe_tasks_per_evolution]
            if task_id in self._tasks
        ]

    def record_probe(
        self,
        task_id: str,
        scores: Sequence[float],
        *,
        complete: bool,
        evolve_iteration: int,
        model_path: str,
    ) -> Dict[str, Any]:
        task_id = str(task_id)
        entry = self._entries.get(task_id)
        if entry is None:
            raise KeyError(task_id)
        key = self._evidence_key(evolve_iteration, model_path)
        history = entry.setdefault("probe_history", [])
        existing = next(
            (
                record
                for record in history
                if self._evidence_key(
                    int(record.get("evolve_iteration", -1)),
                    str(record.get("model_path", "")),
                )
                == key
            ),
            None,
        )
        if existing is not None:
            return deepcopy(existing)
        valid_scores = [
            float(score)
            for score in scores
            if not isinstance(score, bool)
            and isinstance(score, (int, float))
            and math.isfinite(float(score))
        ]
        is_complete = bool(
            complete
            and len(valid_scores) == self.config.probe_rollouts_per_task
        )
        success_count = sum(
            score >= self.config.success_score_threshold for score in valid_scores
        )
        record = {
            "evolve_iteration": int(evolve_iteration),
            "model_path": str(model_path),
            "scores": valid_scores,
            "complete": is_complete,
            "success_count": success_count,
            "success_rate": success_count / len(valid_scores) if valid_scores else 0.0,
            "mean_score": sum(valid_scores) / len(valid_scores) if valid_scores else 0.0,
            "best_score": max(valid_scores, default=0.0),
        }
        history.append(record)
        if is_complete:
            success_rate = float(record["success_rate"])
            best_score = float(record["best_score"])
            if success_rate >= self.config.frontier_success_rate_max:
                entry["state"] = EASY_HOLD
            elif (
                success_rate >= self.config.frontier_success_rate_min
                or best_score >= self.config.partial_progress_min
            ):
                entry["state"] = FRONTIER
            else:
                entry["state"] = HARD_HOLD
        return deepcopy(record)

    def retirement_decisions(self) -> Dict[str, str]:
        decisions: Dict[str, str] = {}
        for task_id, entry in self._entries.items():
            if entry.get("state") in {RETIRED_MASTERED, RETIRED_NO_VALUE}:
                continue
            complete = [
                record
                for record in entry.get("probe_history", [])
                if record.get("complete") is True
            ]
            mastered = complete[-self.config.mastered_probe_rounds :]
            if (
                len(mastered) == self.config.mastered_probe_rounds
                and all(
                    float(record.get("success_rate", 0.0))
                    >= self.config.mastered_success_rate_min
                    and float(record.get("mean_score", 0.0))
                    >= self.config.mastered_mean_score_min
                    for record in mastered
                )
            ):
                decisions[task_id] = RETIRED_MASTERED
                continue
            no_value = complete[-self.config.no_value_probe_rounds :]
            means = [float(record.get("mean_score", 0.0)) for record in no_value]
            if (
                len(no_value) == self.config.no_value_probe_rounds
                and all(
                    float(record.get("success_rate", 0.0))
                    < self.config.no_value_success_rate_max
                    and float(record.get("best_score", 0.0))
                    < self.config.no_value_best_score_max
                    for record in no_value
                )
                and max(means, default=0.0) - min(means, default=0.0)
                <= self.config.no_value_improvement_epsilon
            ):
                decisions[task_id] = RETIRED_NO_VALUE
        return dict(sorted(decisions.items()))

    def apply_retirement_decisions(
        self,
        decisions: Mapping[str, str],
    ) -> Dict[str, int]:
        counts = {
            RETIRED_MASTERED: 0,
            RETIRED_NO_VALUE: 0,
        }
        for task_id, reason in decisions.items():
            task_id = str(task_id)
            if reason not in counts or task_id not in self._entries:
                continue
            self._entries[task_id]["state"] = reason
            self._entries[task_id]["retirement_reason"] = reason
            counts[reason] += 1
        return counts

    @staticmethod
    def _serialize_task(task: Task) -> Dict[str, Any]:
        return {
            "task_id": getattr(task, "task_id", ""),
            "env_type": getattr(task, "env_type", None),
            "open_query": getattr(task, "open_query", False),
            "query": getattr(task, "query", None),
            "ground_truth": getattr(task, "ground_truth", None),
            "evaluator": getattr(task, "evaluator", "env"),
            "metadata": dict(getattr(task, "metadata", None) or {}),
        }

    @staticmethod
    def _deserialize_task(payload: Mapping[str, Any]) -> Task:
        return Task(
            task_id=str(payload.get("task_id", "")),
            env_type=payload.get("env_type"),
            open_query=bool(payload.get("open_query", False)),
            query=payload.get("query"),
            ground_truth=payload.get("ground_truth"),
            evaluator=payload.get("evaluator", "env"),
            metadata=dict(payload.get("metadata", {}) or {}),
        )

    def save(self) -> None:
        if not self.config.enabled or self.state_path is None:
            return
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": self.schema_version,
            "entries": {
                task_id: {
                    **deepcopy(entry),
                    "task": self._serialize_task(self._tasks[task_id]),
                }
                for task_id, entry in sorted(self._entries.items())
                if task_id in self._tasks
            },
        }
        temp_path = self.state_path.with_name(f".{self.state_path.name}.tmp")
        try:
            temp_path.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            os.replace(temp_path, self.state_path)
        finally:
            if temp_path.exists():
                temp_path.unlink()

    def load(self) -> None:
        if (
            not self.config.enabled
            or self.state_path is None
            or not self.state_path.exists()
        ):
            return
        payload = json.loads(self.state_path.read_text(encoding="utf-8"))
        if int(payload.get("schema_version", -1)) != self.schema_version:
            raise ValueError("unsupported synthetic candidate reservoir schema")
        entries = payload.get("entries", {})
        if not isinstance(entries, Mapping):
            raise ValueError("invalid synthetic candidate reservoir entries")
        restored_entries: Dict[str, Dict[str, Any]] = {}
        restored_tasks: Dict[str, Task] = {}
        for task_id, raw_entry in entries.items():
            if not isinstance(raw_entry, Mapping):
                continue
            task_payload = raw_entry.get("task")
            if not isinstance(task_payload, Mapping):
                continue
            entry = dict(raw_entry)
            entry.pop("task", None)
            restored_entries[str(task_id)] = entry
            restored_tasks[str(task_id)] = self._deserialize_task(task_payload)
        self._entries = restored_entries
        self._tasks = restored_tasks
        self._enforce_capacity()
