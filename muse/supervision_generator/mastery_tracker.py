"""Track stable mastery evidence for active synthetic tasks."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
from typing import Any, Collection, Dict, Mapping, Optional, Sequence, TypeAlias, Union

from muse.type_contracts import JsonValue


MasteryValue: TypeAlias = Union[Any, JsonValue]
MasteryRecord: TypeAlias = Dict[str, MasteryValue]
MasteryMapping: TypeAlias = Mapping[str, MasteryValue]


_RETIREMENT_KEYS = {
    "enabled",
    "mode",
    "full_score_sampled_rounds",
    "sampled_rollout_score_min",
    "history_evolution_rounds",
    "success_score_threshold",
    "success_rate_min",
    "history_mean_score_min",
    "evolution_probe_rollouts",
    "verification_rollouts",
    "verification_success_rate_min",
    "verification_mean_score_min",
}
_LEGACY_ONLY_KEYS = {
    "full_score_sampled_rounds",
    "sampled_rollout_score_min",
}
_INFRASTRUCTURE_ERROR_MARKERS = (
    "CRASH_",
    "FORCED_ABORT",
    "VLLM_",
    "INIT FAILED",
    "INIT TIMEOUT",
    "SYSTEM HANG",
)


@dataclass(frozen=True)
class PoolRetirementConfig:
    enabled: bool = False
    mode: str = "legacy"
    full_score_sampled_rounds: int = 2
    sampled_rollout_score_min: float = 1.0
    history_evolution_rounds: int = 2
    success_score_threshold: float = 0.60
    success_rate_min: float = 0.875
    history_mean_score_min: float = 0.80
    evolution_probe_rollouts: int = 4
    verification_rollouts: int = 2
    verification_success_rate_min: float = 1.0
    verification_mean_score_min: float = 0.95

    @classmethod
    def from_supervision_generator_config(
        cls,
        supervision_generator_config: MasteryMapping,
    ) -> "PoolRetirementConfig":
        raw_value = supervision_generator_config.get("pool_retirement", {})
        if not isinstance(raw_value, Mapping):
            raise ValueError("supervision_generator.pool_retirement must be a mapping")
        raw = dict(raw_value)
        unknown = sorted(set(raw) - _RETIREMENT_KEYS)
        if unknown:
            raise ValueError(
                "supervision_generator.pool_retirement contains unsupported key(s): "
                + ", ".join(str(key) for key in unknown)
            )

        enabled = raw.get("enabled", False)
        if not isinstance(enabled, bool):
            raise ValueError(
                "supervision_generator.pool_retirement.enabled must be a boolean"
            )
        mode = str(raw.get("mode", "legacy")).strip().lower()
        if mode not in {"legacy", "success_rate"}:
            raise ValueError(
                "supervision_generator.pool_retirement.mode must be legacy or "
                "success_rate"
            )
        if mode == "success_rate":
            legacy_keys = sorted(set(raw) & _LEGACY_ONLY_KEYS)
            if legacy_keys:
                raise ValueError(
                    "supervision_generator.pool_retirement contains legacy-only "
                    "key(s) in success_rate mode: "
                    + ", ".join(legacy_keys)
                )

        def positive_int(name: str, default: int) -> int:
            value = raw.get(name, default)
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value <= 0
            ):
                raise ValueError(
                    f"supervision_generator.pool_retirement.{name} "
                    "must be a positive integer"
                )
            return value

        def unit_interval(name: str, default: float) -> float:
            value = raw.get(name, default)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                or not 0.0 <= float(value) <= 1.0
            ):
                raise ValueError(
                    f"supervision_generator.pool_retirement.{name} must be in [0, 1]"
                )
            return float(value)

        return cls(
            enabled=enabled,
            mode=mode,
            full_score_sampled_rounds=positive_int(
                "full_score_sampled_rounds",
                2,
            ),
            sampled_rollout_score_min=unit_interval(
                "sampled_rollout_score_min",
                1.0,
            ),
            history_evolution_rounds=positive_int(
                "history_evolution_rounds",
                2,
            ),
            success_score_threshold=unit_interval(
                "success_score_threshold",
                0.60,
            ),
            success_rate_min=unit_interval(
                "success_rate_min",
                0.875,
            ),
            history_mean_score_min=unit_interval(
                "history_mean_score_min",
                0.80,
            ),
            evolution_probe_rollouts=positive_int(
                "evolution_probe_rollouts",
                4,
            ),
            verification_rollouts=positive_int(
                "verification_rollouts",
                2,
            ),
            verification_success_rate_min=unit_interval(
                "verification_success_rate_min",
                1.0,
            ),
            verification_mean_score_min=unit_interval(
                "verification_mean_score_min",
                0.75 if mode == "success_rate" else 0.95,
            ),
        )


class SyntheticTaskMasteryTracker:
    """Persist sampled-round mastery evidence keyed by canonical task ID."""

    schema_version = 2

    def __init__(
        self,
        config: PoolRetirementConfig,
        state_path: Optional[Path] = None,
    ):
        self.config = config
        self.state_path = Path(state_path) if state_path is not None else None
        self._tasks: Dict[str, MasteryRecord] = {}

    @staticmethod
    def _has_infrastructure_error(result: MasteryMapping) -> bool:
        error = str(result.get("error") or "").upper()
        return any(marker in error for marker in _INFRASTRUCTURE_ERROR_MARKERS)

    @staticmethod
    def _finite_score(result: MasteryMapping) -> Optional[float]:
        value = result.get("score")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        score = float(value)
        return score if math.isfinite(score) else None

    def record_sampled_round(
        self,
        task_id: str,
        results: Sequence[MasteryMapping],
        *,
        evolve_iteration: int,
        model_path: str,
        expected_rollouts: int,
    ) -> MasteryRecord:
        if not isinstance(task_id, str) or not task_id:
            raise ValueError("task_id must be a non-empty string")
        if (
            isinstance(expected_rollouts, bool)
            or not isinstance(expected_rollouts, int)
            or expected_rollouts <= 0
        ):
            raise ValueError("expected_rollouts must be a positive integer")

        scores: list[float] = []
        valid_results = []
        for result in results:
            if not isinstance(result, Mapping):
                continue
            if self._has_infrastructure_error(result):
                continue
            if result.get("execution_valid") is False:
                continue
            score = self._finite_score(result)
            if score is None:
                continue
            scores.append(score)
            valid_results.append(result)

        complete = (
            len(results) == expected_rollouts
            and len(valid_results) == expected_rollouts
        )
        state = self._tasks.setdefault(
            task_id,
            {
                "task_id": task_id,
                "sampled_rounds": [],
                "consecutive_full_score_rounds": 0,
                "retirement_candidate": False,
                "incomplete_update_count": 0,
                "last_sample_sequence": 0,
            },
        )
        sample_sequence = int(state.get("last_sample_sequence", 0)) + 1
        state["last_sample_sequence"] = sample_sequence
        if self.config.mode == "success_rate":
            return self._record_success_rate_round(
                state,
                results=results,
                scores=scores,
                complete=complete,
                evolve_iteration=evolve_iteration,
                model_path=model_path,
                expected_rollouts=expected_rollouts,
                sample_sequence=sample_sequence,
            )

        full_score = bool(
            complete
            and all(
                bool(result.get("success"))
                and float(score) >= self.config.sampled_rollout_score_min
                for result, score in zip(valid_results, scores)
            )
        )
        record = {
            "evolve_iteration": int(evolve_iteration),
            "model_path": str(model_path),
            "expected_rollouts": expected_rollouts,
            "observed_rollouts": len(results),
            "valid_rollouts": len(valid_results),
            "scores": scores,
            "complete": complete,
            "full_score": full_score,
            "sampled_rollout_score_min": (
                self.config.sampled_rollout_score_min
            ),
            "sample_sequence": sample_sequence,
        }
        state["sampled_rounds"].append(record)

        if complete:
            if full_score:
                state["consecutive_full_score_rounds"] = int(
                    state.get("consecutive_full_score_rounds", 0)
                ) + 1
            else:
                state["consecutive_full_score_rounds"] = 0
        state["retirement_candidate"] = (
            int(state.get("consecutive_full_score_rounds", 0))
            >= self.config.full_score_sampled_rounds
        )
        return dict(record)

    def _record_success_rate_round(
        self,
        state: MasteryRecord,
        *,
        results: Sequence[MasteryMapping],
        scores: Sequence[float],
        complete: bool,
        evolve_iteration: int,
        model_path: str,
        expected_rollouts: int,
        sample_sequence: int,
    ) -> MasteryRecord:
        success_count = sum(
            score >= self.config.success_score_threshold for score in scores
        )
        record = {
            "evolve_iteration": int(evolve_iteration),
            "model_path": str(model_path),
            "expected_rollouts": expected_rollouts,
            "observed_rollouts": len(results),
            "valid_rollouts": len(scores),
            "scores": list(scores),
            "success_count": int(success_count),
            "success_rate": (
                float(success_count) / len(scores) if scores else 0.0
            ),
            "mean_score": (
                float(sum(scores)) / len(scores) if scores else 0.0
            ),
            "complete": bool(complete),
            "sample_sequence": int(sample_sequence),
            "success_score_threshold": self.config.success_score_threshold,
        }
        rounds = state.setdefault("sampled_rounds", [])
        existing_index = next(
            (
                index
                for index, existing in enumerate(rounds)
                if int(existing.get("evolve_iteration", -1))
                == int(evolve_iteration)
            ),
            None,
        )
        if existing_index is not None:
            existing = rounds[existing_index]
            if bool(existing.get("complete")) and not complete:
                state["incomplete_update_count"] = int(
                    state.get("incomplete_update_count", 0)
                ) + 1
                return dict(record)
            rounds[existing_index] = record
        else:
            rounds.append(record)
        rounds.sort(
            key=lambda item: (
                int(item.get("evolve_iteration", -1)),
                int(item.get("sample_sequence", 0)),
            )
        )
        self._recompute_success_rate_candidate(state)
        return dict(record)

    def _recompute_success_rate_candidate(
        self,
        state: MasteryRecord,
    ) -> None:
        complete_rounds = [
            record
            for record in state.get("sampled_rounds", [])
            if bool(record.get("complete"))
        ]
        required = self.config.history_evolution_rounds
        history = complete_rounds[-required:]
        scores = [
            float(score)
            for record in history
            for score in record.get("scores", [])
            if isinstance(score, (int, float))
            and not isinstance(score, bool)
            and math.isfinite(float(score))
        ]
        history_mean = float(sum(scores)) / len(scores) if scores else 0.0
        stable_round_count = sum(
            float(record.get("success_rate", 0.0))
            >= self.config.success_rate_min
            for record in history
        )
        candidate = bool(
            len(history) == required
            and stable_round_count == required
            and history_mean >= self.config.history_mean_score_min
        )
        blocked_after = state.get("verification_blocked_after_evolution")
        if blocked_after is not None and history:
            candidate = bool(
                candidate
                and int(history[-1].get("evolve_iteration", -1))
                > int(blocked_after)
            )
        state["history_evolution_count"] = len(history)
        state["history_mean_score"] = history_mean
        state["stable_success_rate_rounds"] = stable_round_count
        state["retirement_candidate"] = candidate
        state["last_sampled_evolution"] = (
            int(complete_rounds[-1]["evolve_iteration"])
            if complete_rounds
            else None
        )

    def latest_complete_record(self, task_id: str) -> MasteryRecord:
        state = self._tasks.get(str(task_id), {})
        records = [
            record
            for record in state.get("sampled_rounds", [])
            if bool(record.get("complete"))
        ]
        return json.loads(json.dumps(records[-1] if records else {}))

    def mark_verification_failure(self, task_id: str) -> None:
        """Require fresh Evolution evidence after an ability-level failure."""
        if self.config.mode != "success_rate":
            return
        state = self._tasks.get(str(task_id))
        if not state:
            return
        latest = self.latest_complete_record(str(task_id))
        if not latest:
            return
        state["verification_blocked_after_evolution"] = int(
            latest["evolve_iteration"]
        )
        state["verification_ability_failure_count"] = int(
            state.get("verification_ability_failure_count", 0)
        ) + 1
        self._recompute_success_rate_candidate(state)

    def retirement_candidate_ids(
        self,
        active_task_ids: Collection[str],
    ) -> list[str]:
        if not self.config.enabled:
            return []
        active = set(active_task_ids)
        return sorted(
            task_id
            for task_id, state in self._tasks.items()
            if task_id in active and state.get("retirement_candidate") is True
        )

    def task_state(self, task_id: str) -> MasteryRecord:
        return json.loads(json.dumps(self._tasks.get(task_id, {})))

    def to_dict(self) -> MasteryRecord:
        return {
            "schema_version": self.schema_version,
            "tasks": self._tasks,
        }

    def save(self) -> None:
        if self.state_path is None:
            return
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = self.state_path.with_name(
            f".{self.state_path.name}.tmp-{os.getpid()}"
        )
        try:
            temp_path.write_text(
                json.dumps(
                    self.to_dict(),
                    ensure_ascii=False,
                    indent=2,
                    sort_keys=True,
                ),
                encoding="utf-8",
            )
            os.replace(temp_path, self.state_path)
        finally:
            if temp_path.exists():
                temp_path.unlink()

    def load(self) -> None:
        if self.state_path is None or not self.state_path.exists():
            return
        payload = json.loads(self.state_path.read_text(encoding="utf-8"))
        schema_version = payload.get("schema_version")
        if schema_version not in {1, self.schema_version}:
            raise ValueError("unsupported synthetic task mastery schema")
        tasks = payload.get("tasks")
        if not isinstance(tasks, dict):
            raise ValueError("invalid synthetic task mastery payload")
        if schema_version == 1:
            self._tasks = self._migrate_legacy_schema(tasks)
        else:
            self._tasks = {
                str(task_id): dict(state)
                for task_id, state in tasks.items()
                if isinstance(state, Mapping)
            }
        if self.config.mode == "success_rate":
            for state in self._tasks.values():
                self._recompute_success_rate_candidate(state)

    def _migrate_legacy_schema(
        self,
        tasks: MasteryMapping,
    ) -> Dict[str, MasteryRecord]:
        migrated: Dict[str, MasteryRecord] = {}
        for task_id, raw_state in tasks.items():
            if not isinstance(raw_state, Mapping):
                continue
            if self.config.mode != "success_rate":
                migrated[str(task_id)] = dict(raw_state)
                continue
            state: MasteryRecord = {
                "task_id": str(task_id),
                "sampled_rounds": [],
                "consecutive_full_score_rounds": 0,
                "retirement_candidate": False,
                "incomplete_update_count": 0,
                "last_sample_sequence": 0,
            }
            for sequence, raw_record in enumerate(
                raw_state.get("sampled_rounds", []),
                start=1,
            ):
                if not isinstance(raw_record, Mapping):
                    continue
                scores = [
                    float(score)
                    for score in raw_record.get("scores", [])
                    if isinstance(score, (int, float))
                    and not isinstance(score, bool)
                    and math.isfinite(float(score))
                ]
                success_count = sum(
                    score >= self.config.success_score_threshold
                    for score in scores
                )
                record = {
                    **dict(raw_record),
                    "scores": scores,
                    "success_count": int(success_count),
                    "success_rate": (
                        float(success_count) / len(scores) if scores else 0.0
                    ),
                    "mean_score": (
                        float(sum(scores)) / len(scores) if scores else 0.0
                    ),
                    "sample_sequence": sequence,
                    "success_score_threshold": (
                        self.config.success_score_threshold
                    ),
                }
                state["last_sample_sequence"] = sequence
                rounds = state["sampled_rounds"]
                existing_index = next(
                    (
                        index
                        for index, existing in enumerate(rounds)
                        if int(existing.get("evolve_iteration", -1))
                        == int(record.get("evolve_iteration", -1))
                    ),
                    None,
                )
                if existing_index is None:
                    rounds.append(record)
                elif not (
                    bool(rounds[existing_index].get("complete"))
                    and not bool(record.get("complete"))
                ):
                    rounds[existing_index] = record
                else:
                    state["incomplete_update_count"] += 1
            state["sampled_rounds"].sort(
                key=lambda item: int(item.get("evolve_iteration", -1))
            )
            self._recompute_success_rate_candidate(state)
            migrated[str(task_id)] = state
        return migrated
