"""Scoring policy for environment-validated synthetic tasks."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

from muse.legacy.schema.task import TaskObjective
from muse.supervision_generator.inference_port import SupervisionInferencePort
from muse.supervision_generator.outcome_judge import TaskOutcomeJudge


ValidationRecord = dict[str, object]


@dataclass(frozen=True)
class SyntheticTaskScorerSettings:
    synthetic_score_min: float
    synthetic_score_max: float
    gt_traj_save_threshold: float
    choice_frontier_metric: str = "reward"

    def __post_init__(self) -> None:
        if not (
            0.0
            <= self.synthetic_score_min
            <= self.synthetic_score_max
            <= 1.0
        ):
            raise ValueError("synthetic score interval must lie within [0, 1]")
        if not 0.0 <= self.gt_traj_save_threshold <= 1.0:
            raise ValueError("gt_traj_save_threshold must lie within [0, 1]")


@dataclass(frozen=True)
class SyntheticTaskScoreResult:
    retained: list[TaskObjective]
    records: list[ValidationRecord]


class SyntheticTaskScorer:
    """Own Judge scheduling, frontier policy and score annotations."""

    def __init__(
        self,
        outcome_judge: TaskOutcomeJudge,
        settings: SyntheticTaskScorerSettings,
    ) -> None:
        self.outcome_judge = outcome_judge
        self.settings = settings

    def in_learning_interval(self, score: float) -> bool:
        return (
            self.settings.synthetic_score_min
            <= float(score)
            <= self.settings.synthetic_score_max
        )

    def frontier_score(
        self,
        *,
        reward: float,
        diagnostics: Mapping[str, object] | None,
    ) -> float:
        if (
            self.outcome_judge.choice_enabled()
            and self.settings.choice_frontier_metric
            == "completion_probability"
            and isinstance(diagnostics, Mapping)
        ):
            try:
                return float(diagnostics.get("completion_probability", 0.0))
            except (TypeError, ValueError):
                return 0.0
        return float(reward)

    def should_save_gt_trajectory(
        self,
        *,
        selected: bool,
        execution_valid: bool,
        score: float,
        messages: Sequence[Mapping[str, object]],
    ) -> bool:
        return bool(
            selected
            and execution_valid
            and messages
            and float(score) >= self.settings.gt_traj_save_threshold
        )

    async def score_many(
        self,
        objectives: Sequence[TaskObjective],
        validation_records: Sequence[ValidationRecord],
        inference: SupervisionInferencePort,
        on_completed: Callable[[], object] | None = None,
    ) -> SyntheticTaskScoreResult:
        if len(objectives) != len(validation_records):
            raise ValueError(
                "objectives and validation_records must have equal length"
            )

        async def score_one(
            index: int,
            objective: TaskObjective,
            record: ValidationRecord,
        ) -> tuple[int, bool, float]:
            raw_messages = record.get("messages", [])
            messages = (
                list(raw_messages) if isinstance(raw_messages, list) else []
            )
            success, score = await self.outcome_judge.async_judge_single(
                query=objective.objective or "",
                ground_truth=objective.task.ground_truth or "",
                ground_truth_traj=None,
                messages=messages,
                inference=inference,
            )
            return index, success, score

        tasks = [
            asyncio.create_task(score_one(index, objective, record))
            for index, (objective, record) in enumerate(
                zip(objectives, validation_records)
            )
        ]
        scores: list[tuple[bool, float]] = [(False, 0.0)] * len(tasks)
        try:
            for completed in asyncio.as_completed(tasks):
                index, success, score = await completed
                scores[index] = (success, score)
                if on_completed is not None:
                    on_completed()
        finally:
            for task in tasks:
                if not task.done():
                    task.cancel()
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)

        retained: list[TaskObjective] = []
        updated_records: list[ValidationRecord] = []
        for objective, source_record, (judge_success, score) in zip(
            objectives,
            validation_records,
            scores,
        ):
            record = dict(source_record)
            raw_messages = record.get("messages", [])
            messages = (
                list(raw_messages) if isinstance(raw_messages, list) else []
            )
            execution_valid = bool(
                record.get("execution_valid", bool(messages))
            )
            learning_interval_passed = self.in_learning_interval(score)
            selected = bool(judge_success and learning_interval_passed)
            record.update(
                {
                    "llm_judge_success": bool(judge_success),
                    "llm_success": selected,
                    "llm_score": float(score),
                    "learning_interval_passed": learning_interval_passed,
                    "gt_traj_saved": False,
                }
            )
            if selected:
                objective.reward = float(score)
                metadata = dict(objective.task.metadata or {})
                for key in (
                    "gt_traj",
                    "gt_traj_score",
                    "gt_traj_env_reward",
                    "gt_traj_source_env_reward",
                ):
                    metadata.pop(key, None)
                if self.should_save_gt_trajectory(
                    selected=True,
                    execution_valid=execution_valid,
                    score=score,
                    messages=messages,
                ):
                    metadata["gt_traj"] = messages
                    metadata["gt_traj_score"] = float(score)
                    record["gt_traj_saved"] = True
                objective.task.metadata = metadata
                retained.append(objective)
            updated_records.append(record)

        return SyntheticTaskScoreResult(retained, updated_records)
