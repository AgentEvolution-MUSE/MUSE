"""Run the main-aligned SG decision pipeline with async dependencies.

The synchronous pipeline remains the single semantic implementation.  It runs
once in a worker thread while model and environment calls are submitted back to
the owning asyncio loop.  This keeps the event loop responsive without
rediscovering and replaying completed stages for every dependency batch.
"""

from __future__ import annotations

import asyncio
import threading
from concurrent.futures import Future
from dataclasses import replace
from typing import Any, Callable, Coroutine, Dict, List, Optional, Sequence, Union, cast

from muse.legacy.schema.task import TaskObjective
from muse.supervision_generator.async_judge import AsyncJudgeRunner
from muse.supervision_generator.batch_judge import JudgeOutput, JudgeRequest
from muse.supervision_generator.environment_validation import (
    TaskEnvironmentValidator,
)
from muse.supervision_generator.inference_port import SupervisionInferencePort
from muse.supervision_generator.two_stage_validation import (
    TwoStageValidationPipeline,
)


ValidationValue = Union[object, None, bool, int, float, str]


class _AsyncDependencyBridge:
    """Expose synchronous callbacks backed by the owning asyncio loop."""

    def __init__(
        self,
        *,
        loop: asyncio.AbstractEventLoop,
        inference: SupervisionInferencePort,
        environment_validator: TaskEnvironmentValidator,
        validation_concurrency: int,
        on_completed: Optional[Callable[[], object]],
        on_scheduled: Optional[Callable[[int], object]],
        progress: Any = None,
    ) -> None:
        self.loop = loop
        self.inference_port = inference
        self.environment_validator = environment_validator
        self.validation_concurrency = validation_concurrency
        self.on_completed = on_completed
        self.on_scheduled = on_scheduled
        self.progress = progress
        self._environment_stage_index = 0

    def begin_progress(self, desc: str, total: int, unit: str = "item") -> None:
        if self.progress is not None:
            self.progress.start(total=total, desc=desc, unit=unit)

    def advance_progress(self, amount: int) -> None:
        if self.progress is not None:
            self.progress.update(amount)

    def _resolve(self, coroutine: Coroutine[object, object, object]) -> object:
        future: Future[object] = asyncio.run_coroutine_threadsafe(
            coroutine,
            self.loop,
        )
        return future.result()

    def batch_inference(
        self,
        messages: Sequence[Sequence[Dict[str, str]]],
        sampling_params: object = None,
        **options: object,
    ) -> List[str]:
        return list(
            self._resolve(
                self._batch_inference(
                    messages,
                    sampling_params=sampling_params,
                    enable_thinking=bool(options.get("enable_thinking", False)),
                )
            )
        )

    def inference(
        self,
        messages: Sequence[Dict[str, str]],
        sampling_params: object = None,
        **options: object,
    ) -> str:
        outputs = self.batch_inference(
            [list(messages)],
            sampling_params=sampling_params,
            **options,
        )
        return outputs[0] if outputs else JudgeOutput(error="missing_output")

    def batch_choice_logprobs(
        self,
        messages: Sequence[Sequence[Dict[str, str]]],
        *,
        choices: Sequence[str],
        sampling_params: object = None,
        assistant_prefill: Optional[str] = None,
    ) -> List[Dict[str, float]]:
        return list(
            self._resolve(
                self._batch_choice_logprobs(
                    messages,
                    choices=choices,
                    sampling_params=sampling_params,
                    assistant_prefill=assistant_prefill,
                )
            )
        )

    def environment_filter(
        self,
        tasks: Sequence[TaskObjective],
        _batch_inference_fn: Callable,
        *,
        inject_solution: bool = True,
        rollout_temperature: Optional[float] = None,
    ) -> object:
        return self._resolve(
            self._environment_filter(
                tasks,
                inject_solution=inject_solution,
                rollout_temperature=rollout_temperature,
            )
        )

    async def _batch_inference(
        self,
        messages: Sequence[Sequence[Dict[str, str]]],
        *,
        sampling_params: object,
        enable_thinking: bool,
    ) -> List[str]:
        requests = [
            JudgeRequest(str(index), list(item), lambda output: output)
            for index, item in enumerate(messages)
        ]
        results = await AsyncJudgeRunner(self.inference_port).run(
            requests,
            sampling_params=sampling_params,
            enable_thinking=enable_thinking,
        )
        return [
            JudgeOutput(result.raw_output, error=result.error)
            for result in results
        ]

    async def _batch_choice_logprobs(
        self,
        messages: Sequence[Sequence[Dict[str, str]]],
        *,
        choices: Sequence[str],
        sampling_params: object,
        assistant_prefill: Optional[str],
    ) -> List[Dict[str, float]]:
        async def score_one(item: Sequence[Dict[str, str]]) -> Dict[str, float]:
            return await self.inference_port.choice_logprobs(
                item,
                choices=choices,
                sampling_params=sampling_params,
                assistant_prefill=assistant_prefill,
            )

        resolved = await asyncio.gather(
            *(score_one(item) for item in messages),
            return_exceptions=True,
        )
        return [
            result if isinstance(result, dict) else {}
            for result in resolved
        ]

    async def _environment_filter(
        self,
        tasks: Sequence[TaskObjective],
        *,
        inject_solution: bool,
        rollout_temperature: Optional[float],
    ) -> object:
        stage_desc = (
            "SG Guided Rollout"
            if self._environment_stage_index == 0
            else "SG Free Rollout"
        )
        self._environment_stage_index += 1
        self.begin_progress(stage_desc, len(tasks), "traj")
        if self.on_scheduled is not None:
            self.on_scheduled(len(tasks))

        def completed_one() -> None:
            self.advance_progress(1)
            if self.on_completed is not None:
                self.on_completed()

        return await self.environment_validator.async_filter_tasks(
            tasks,
            self.inference_port,
            max_concurrency=self.validation_concurrency,
            inject_solution=inject_solution,
            rollout_temperature=rollout_temperature,
            on_completed=completed_one,
        )


class AsyncSemanticTwoStagePipeline:
    """One-pass async adapter around the authoritative synchronous pipeline."""

    def __init__(
        self,
        pipeline: TwoStageValidationPipeline,
        environment_validator: TaskEnvironmentValidator,
        *,
        validation_concurrency: int,
        progress: Any = None,
    ) -> None:
        self.pipeline = pipeline
        self.environment_validator = environment_validator
        self.validation_concurrency = max(1, int(validation_concurrency))
        self.progress = progress

    async def run(
        self,
        tasks: Sequence[TaskObjective],
        discovery_records: Sequence[Dict[str, ValidationValue]],
        *,
        inference: SupervisionInferencePort,
        on_completed: Optional[Callable[[], object]] = None,
        on_scheduled: Optional[Callable[[int], object]] = None,
    ) -> tuple[List[TaskObjective], List[Dict[str, ValidationValue]]]:
        loop = asyncio.get_running_loop()
        bridge = _AsyncDependencyBridge(
            loop=loop,
            inference=inference,
            environment_validator=self.environment_validator,
            validation_concurrency=self.validation_concurrency,
            on_completed=on_completed,
            on_scheduled=on_scheduled,
            progress=self.progress,
        )
        original_runtime = self.pipeline.reference_discovery.runtime
        bridged_runtime = replace(
            original_runtime,
            operations=replace(
                original_runtime.operations,
                env_validation_filter=bridge.environment_filter,
            ),
        )
        stages = (
            self.pipeline.reference_discovery,
            self.pipeline.guided_feasibility,
            self.pipeline.free_frontier,
        )
        for stage in stages:
            stage.runtime = bridged_runtime
        try:
            completed = threading.Event()
            outcome: Dict[str, object] = {}

            def run_pipeline() -> None:
                try:
                    outcome["result"] = self.pipeline.run(
                        list(tasks),
                        list(discovery_records),
                        bridge.batch_inference,
                        bridge.inference,
                    )
                except BaseException as error:
                    outcome["error"] = error
                finally:
                    completed.set()

            worker = threading.Thread(
                target=run_pipeline,
                name="muse-sg-two-stage",
                daemon=True,
            )
            worker.start()
            # Polling is intentional: supported qwen35/Ray environments do
            # not reliably wake an idle selector from another thread.  The
            # deadline lets the owning loop service dependency submissions.
            while not completed.is_set():
                await asyncio.sleep(0.05)
            worker.join()
            error = outcome.get("error")
            if isinstance(error, BaseException):
                raise error
            return cast(
                tuple[List[TaskObjective], List[Dict[str, ValidationValue]]],
                outcome["result"],
            )
        finally:
            for stage in stages:
                stage.runtime = original_runtime
