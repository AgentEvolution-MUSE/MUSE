"""Top-level TaskFilter stage orchestration without validation algorithms."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Protocol, Sequence

from muse.legacy.schema.task import Task, TaskObjective


ValidationRecord = dict[str, object]
BatchInferenceFunction = Callable[..., list[str]]
InferenceFunction = Callable[..., str]


class PipelineLogger(Protocol):
    def info(self, message: str, *args: object, **kwargs: object) -> None:
        ...


class OracleFilter(Protocol):
    def __call__(
        self,
        tasks: list[TaskObjective],
        oracle_tasks: Optional[list[Task]],
    ) -> list[TaskObjective]:
        ...


class EnvironmentFilter(Protocol):
    def __call__(
        self,
        tasks: list[TaskObjective],
        inference: BatchInferenceFunction,
    ) -> tuple[list[TaskObjective], list[ValidationRecord]]:
        ...


class TwoStageFilter(Protocol):
    def __call__(
        self,
        tasks: list[TaskObjective],
        records: list[ValidationRecord],
        *,
        batch_inference_fn: BatchInferenceFunction,
        inference_fn: InferenceFunction,
    ) -> tuple[list[TaskObjective], list[ValidationRecord]]:
        ...


class LLMFilter(Protocol):
    def __call__(
        self,
        tasks: list[TaskObjective],
        records: list[ValidationRecord],
        inference_fn: InferenceFunction,
    ) -> tuple[list[TaskObjective], list[ValidationRecord]]:
        ...


@dataclass(frozen=True)
class FilterPipelineSettings:
    use_llm_filter: bool
    two_stage_filter_enabled: bool
    guided_rollouts: int = 1


@dataclass(frozen=True)
class FilterPipelineResult:
    retained: list[TaskObjective]
    validation_results: list[ValidationRecord]


class TaskFilterPipeline:
    """Sequence cheap filters, environment rollout and optional LLM stages."""

    def __init__(
        self,
        settings: FilterPipelineSettings,
        *,
        logger: PipelineLogger,
    ) -> None:
        self.settings = settings
        self.logger = logger

    def run(
        self,
        tasks: Sequence[TaskObjective],
        *,
        oracle_tasks: Optional[list[Task]],
        batch_inference_fn: BatchInferenceFunction,
        inference_fn: InferenceFunction,
        dedup_filter: Callable[[list[TaskObjective]], list[TaskObjective]],
        oracle_filter: OracleFilter,
        static_filter: Callable[[list[TaskObjective]], list[TaskObjective]],
        env_filter: EnvironmentFilter,
        two_stage_filter: TwoStageFilter,
        llm_filter: LLMFilter,
        progress: object | None = None,
    ) -> FilterPipelineResult:
        values = list(tasks)
        if not values:
            return FilterPipelineResult([], [])
        rejected: list[ValidationRecord] = []

        def record_removed(
            before: list[TaskObjective],
            after: list[TaskObjective],
            reason: str,
        ) -> None:
            retained_ids = {item.task.task_id for item in after}
            rejected.extend(
                {
                    "task_id": item.task.task_id,
                    "failure_stage": "static_quality",
                    "static_quality_rejection_reason": reason,
                }
                for item in before
                if item.task.task_id not in retained_ids
            )

        self.logger.info(
            f'[TaskFilter] Starting filter pipeline with {len(values)} tasks'
        )
        deduplicated = dedup_filter(values)
        record_removed(values, deduplicated, "candidate_dedup")
        if not deduplicated:
            return FilterPipelineResult([], rejected)

        oracle_retained = oracle_filter(deduplicated, oracle_tasks)
        record_removed(
            deduplicated, oracle_retained, "oracle_near_duplicate"
        )
        if not oracle_retained:
            return FilterPipelineResult([], rejected)

        static_retained = static_filter(oracle_retained)
        record_removed(
            oracle_retained, static_retained, "static_quality_filter"
        )
        if not static_retained:
            return FilterPipelineResult([], rejected)
        self._capture_generation_inputs(static_retained)

        guided_tasks = static_retained
        if self.settings.use_llm_filter and self.settings.two_stage_filter_enabled:
            guided_tasks = [
                objective
                for objective in static_retained
                for _ in range(self.settings.guided_rollouts)
            ]
        judge_work = len(static_retained) if self.settings.use_llm_filter else 0
        if progress is not None:
            progress.reset(total=len(guided_tasks) + judge_work)
        env_retained, env_records = env_filter(
            guided_tasks, batch_inference_fn
        )
        if progress is not None:
            progress.update(len(guided_tasks))
        if not self.settings.use_llm_filter:
            return FilterPipelineResult(
                env_retained, rejected + env_records
            )
        if self.settings.two_stage_filter_enabled:
            retained, records = two_stage_filter(
                static_retained,
                env_records,
                batch_inference_fn=batch_inference_fn,
                inference_fn=inference_fn,
            )
        else:
            retained, records = llm_filter(
                static_retained, env_records, inference_fn
            )
        if progress is not None:
            progress.update(judge_work)
        return FilterPipelineResult(retained, rejected + records)

    async def async_run(
        self,
        tasks: Sequence[TaskObjective],
        *,
        oracle_tasks: Optional[Sequence[Task]],
        dedup_filter: Callable[[list[TaskObjective]], list[TaskObjective]],
        oracle_filter: OracleFilter,
        static_filter: Callable[[list[TaskObjective]], list[TaskObjective]],
        env_filter: Callable,
        two_stage_filter: Callable,
        scorer: Callable,
        progress: object | None = None,
    ) -> FilterPipelineResult:
        """Run filter services natively async without inference callables."""
        values = list(tasks)
        if not values:
            return FilterPipelineResult([], [])
        rejected: list[ValidationRecord] = []

        def record_removed(
            before: list[TaskObjective],
            after: list[TaskObjective],
            reason: str,
        ) -> None:
            retained_ids = {item.task.task_id for item in after}
            rejected.extend(
                {
                    "task_id": item.task.task_id,
                    "failure_stage": "static_quality",
                    "static_quality_rejection_reason": reason,
                }
                for item in before
                if item.task.task_id not in retained_ids
            )

        deduplicated = dedup_filter(values)
        record_removed(values, deduplicated, "candidate_dedup")
        oracle_retained = oracle_filter(deduplicated, oracle_tasks)
        record_removed(
            deduplicated, oracle_retained, "oracle_near_duplicate"
        )
        static_retained = static_filter(oracle_retained)
        record_removed(
            oracle_retained, static_retained, "static_quality_filter"
        )
        if not static_retained:
            return FilterPipelineResult([], rejected)
        self._capture_generation_inputs(static_retained)

        guided_tasks = static_retained
        if self.settings.use_llm_filter and self.settings.two_stage_filter_enabled:
            guided_tasks = [
                objective
                for objective in static_retained
                for _ in range(self.settings.guided_rollouts)
            ]
        env_retained, env_records = await env_filter(guided_tasks)
        if not self.settings.use_llm_filter:
            return FilterPipelineResult(
                env_retained, rejected + env_records
            )
        if self.settings.two_stage_filter_enabled:
            retained, records = await two_stage_filter(
                static_retained,
                env_records,
            )
        else:
            retained, records = await scorer(
                static_retained,
                env_records,
            )
        return FilterPipelineResult(retained, rejected + records)

    @staticmethod
    def _capture_generation_inputs(tasks: Sequence[TaskObjective]) -> None:
        for objective in tasks:
            task = objective.task
            metadata = dict(task.metadata or {})
            metadata.setdefault("generation_original_query", str(task.query or ""))
            metadata.setdefault(
                "generation_original_ground_truth",
                str(task.ground_truth or ""),
            )
            task.metadata = metadata
