"""Environment rollout validation stage used by Supervision Generation."""

from __future__ import annotations

import asyncio
import copy
from concurrent.futures import as_completed
from dataclasses import dataclass
import inspect
from typing import Callable, Mapping, Optional, Protocol, Sequence, cast

from muse.legacy.schema.task import TaskObjective
from muse.supervision_generator.inference_port import SupervisionInferencePort


Message = dict[str, str]
ValidationResult = tuple[bool, float, list[Message], bool]
ValidationRecord = dict[str, object]
BatchInference = Callable[[list[list[Message]], object], list[str]]


class ResultFuture(Protocol):
    def result(self, timeout: Optional[float] = None) -> Mapping[str, object]:
        ...


class EnvironmentManagerPort(Protocol):
    def batch_env_init(self, task_ids: Sequence[str]) -> Sequence[ResultFuture]:
        ...

    def submit_step(self, instance_id: str, action: Message) -> ResultFuture:
        ...

    def evaluate(self, instance_id: str) -> float:
        ...

    def submit_evaluate(self, instance_id: str) -> ResultFuture:
        ...

    def submit_release(self, instance_id: str) -> object:
        ...


class ValidationLogger(Protocol):
    def info(self, message: str, *args: object, **kwargs: object) -> None:
        ...

    def warning(self, message: str, *args: object, **kwargs: object) -> None:
        ...

    def error(self, message: str, *args: object, **kwargs: object) -> None:
        ...

    def debug(self, message: str, *args: object, **kwargs: object) -> None:
        ...


SamplingParamsFactory = Callable[..., object]


@dataclass(frozen=True)
class EnvironmentValidationSettings:
    system_prompt: str
    max_validation_steps: int
    validation_temperature: float
    success_threshold: float
    max_tokens: int


class TaskEnvironmentValidator:
    """Drive existing environment futures without creating another executor."""

    def __init__(
        self,
        *,
        env_manager: EnvironmentManagerPort,
        settings: EnvironmentValidationSettings,
        sampling_params_factory: SamplingParamsFactory,
        logger: ValidationLogger,
    ) -> None:
        self.env_manager = env_manager
        self.settings = settings
        self.sampling_params_factory = sampling_params_factory
        self.logger = logger

    def build_conversation(
        self,
        task: TaskObjective,
        env_state: object,
        *,
        inject_solution: bool = True,
    ) -> list[Message]:
        conversation: list[Message] = [
            {"role": "system", "content": self.settings.system_prompt}
        ]
        ground_truth = task.task.ground_truth or ""
        if inject_solution and ground_truth.strip():
            conversation.append(
                {
                    "role": "system",
                    "content": (
                        "<reference>\nReference solution:\n"
                        f"{ground_truth.strip()}\n</reference>"
                    ),
                }
            )
        if isinstance(env_state, list):
            conversation.extend(
                copy.deepcopy(message)
                for message in env_state
                if isinstance(message, dict) and "content" in message
            )
        elif isinstance(env_state, dict):
            conversation.append(copy.deepcopy(env_state))
        query = task.objective or ""
        if conversation and conversation[-1].get("role") == "user":
            conversation[-1]["content"] = query
        else:
            conversation.append({"role": "user", "content": query})
        return conversation

    async def async_filter_tasks(
        self,
        tasks: Sequence[TaskObjective],
        inference: SupervisionInferencePort,
        *,
        max_concurrency: int,
        inject_solution: bool = True,
        rollout_temperature: Optional[float] = None,
        on_completed: Callable[[], object] | None = None,
    ) -> tuple[list[TaskObjective], list[ValidationRecord]]:
        """Validate independent trajectories without a round-level barrier."""
        if max_concurrency <= 0:
            raise ValueError("max_concurrency must be greater than zero")
        semaphore = asyncio.Semaphore(max_concurrency)
        ordered: list[ValidationResult | None] = [None for _ in tasks]

        async def run_one(
            index: int,
            objective: TaskObjective,
        ) -> tuple[int, ValidationResult]:
            async with semaphore:
                result = await self._async_validate_one(
                    objective,
                    inference,
                    inject_solution=inject_solution,
                    rollout_temperature=rollout_temperature,
                )
            if on_completed is not None:
                on_completed()
            return index, result

        pending = [
            asyncio.create_task(run_one(index, objective))
            for index, objective in enumerate(tasks)
        ]
        try:
            for completed in asyncio.as_completed(pending):
                index, result = await completed
                ordered[index] = result
        finally:
            for task in pending:
                if not task.done():
                    task.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)

        retained: list[TaskObjective] = []
        records: list[ValidationRecord] = []
        for objective, raw_result in zip(tasks, ordered):
            success, score, messages, execution_valid = (
                raw_result
                if raw_result is not None
                else (False, 0.0, [], False)
            )
            if success:
                objective.reward = score
                retained.append(objective)
            records.append(
                {
                    "task_id": objective.task.task_id,
                    "query": objective.objective or "",
                    "ground_truth": objective.task.ground_truth,
                    "confidence": objective.confidence,
                    "success": success,
                    "reward": score,
                    "source_env_success": success,
                    "source_env_reward": score,
                    "seed_env_success_diagnostic": success,
                    "seed_env_reward_diagnostic": score,
                    "execution_valid": execution_valid,
                    "messages": messages,
                }
            )
        return retained, records

    async def _async_validate_one(
        self,
        objective: TaskObjective,
        inference: SupervisionInferencePort,
        *,
        inject_solution: bool,
        rollout_temperature: Optional[float],
    ) -> ValidationResult:
        instance_id: str | None = None
        conversation: list[Message] = []
        initialized = False
        action_count = 0
        observation_count = 0
        infrastructure_error = False
        success = False
        score = 0.0
        metadata = objective.task.metadata or {}
        source_id = str(
            metadata.get(
                "source_task_id", objective.task.task_id
            )
        )
        try:
            init_futures = self.env_manager.batch_env_init([source_id])
            if not init_futures:
                return False, 0.0, [], False
            init_result = await self._await_result(
                init_futures[0], timeout=60
            )
            raw_instance_id = init_result.get("instance_id")
            if not raw_instance_id:
                return False, 0.0, [], False
            instance_id = str(raw_instance_id)
            initialized = True
            conversation = self.build_conversation(
                objective,
                init_result.get("state", []),
                inject_solution=inject_solution,
            )
            sampling_params = self.sampling_params_factory(
                temperature=(
                    self.settings.validation_temperature
                    if rollout_temperature is None
                    else float(rollout_temperature)
                ),
                max_tokens=self.settings.max_tokens,
                stop=["USER:", "\nUSER", "USER", "\nUSER:"],
            )

            for step in range(self.settings.max_validation_steps):
                generated = await inference.generate(
                    conversation,
                    sampling_params=sampling_params,
                )
                action = {"role": "assistant", "content": generated}
                conversation.append(action)
                action_count += 1
                step_result = await self._await_result(
                    self.env_manager.submit_step(instance_id, action),
                    timeout=120,
                )
                if self._step_has_infrastructure_error(step_result):
                    infrastructure_error = True
                    error_detail = (
                        step_result.get("error")
                        if isinstance(step_result, Mapping)
                        else f"invalid step payload {type(step_result).__name__}"
                    )
                    self.logger.error(
                        f"[TaskFilter] Environment step failed for "
                        f"{objective.task.task_id}: {error_detail}"
                    )
                    break
                observation = step_result.get("state", [])
                terminated = bool(step_result.get("is_terminated", False))
                if self._append_observation(conversation, observation):
                    observation_count += 1
                last_content = (
                    conversation[-1].get("content", "").strip()
                    if conversation
                    else ""
                )
                if terminated:
                    score = float(step_result.get("reward", 0.0))
                    if score == 0.0:
                        success, score = await self._async_evaluate(instance_id)
                    else:
                        success = score >= self.settings.success_threshold
                    break
                if not last_content:
                    success, score = await self._async_evaluate(instance_id)
                    break
            else:
                success, score = await self._async_evaluate(instance_id)
        except asyncio.CancelledError:
            raise
        except Exception as error:
            infrastructure_error = True
            self.logger.error(
                f"[TaskFilter] Validation failed for "
                f"{objective.task.task_id}: {error}"
            )
        finally:
            if instance_id is not None:
                release_task = asyncio.create_task(
                    self._async_release(instance_id)
                )
                try:
                    await asyncio.shield(release_task)
                except asyncio.CancelledError:
                    await release_task
                    raise

        execution_valid = bool(
            initialized
            and action_count > 0
            and observation_count > 0
            and not infrastructure_error
        )
        return success, score, conversation, execution_valid

    async def _async_evaluate(
        self,
        instance_id: str,
    ) -> tuple[bool, float]:
        try:
            reward = float(
                await self._await_result(
                    self.env_manager.submit_evaluate(instance_id),
                    timeout=120,
                )
            )
        except Exception:
            return False, 0.0
        return reward >= self.settings.success_threshold, reward

    async def _async_release(self, instance_id: str) -> None:
        try:
            future = self.env_manager.submit_release(instance_id)
            if future is not None:
                await self._await_result(future, timeout=120)
        except Exception as error:
            self.logger.warning(
                f"[TaskFilter] Validation release failed for "
                f"{instance_id}: {error}"
            )

    @staticmethod
    async def _await_result(future: object, *, timeout: float) -> object:
        awaitable = future if inspect.isawaitable(future) else asyncio.wrap_future(future)
        return await asyncio.wait_for(awaitable, timeout=timeout)

    def filter_tasks(
        self,
        tasks: Sequence[TaskObjective],
        batch_inference_fn: BatchInference,
        *,
        batch_size: int,
        inject_solution: bool = True,
        rollout_temperature: Optional[float] = None,
    ) -> tuple[list[TaskObjective], list[ValidationRecord]]:
        """Validate tasks in bounded batches and build stable diagnostics."""
        if batch_size <= 0:
            raise ValueError("batch_size must be greater than zero")
        retained: list[TaskObjective] = []
        records: list[ValidationRecord] = []
        total_batches = (len(tasks) + batch_size - 1) // batch_size
        for batch_index, start in enumerate(range(0, len(tasks), batch_size)):
            current = list(tasks[start : start + batch_size])
            self.logger.info(
                f'[TaskFilter] Validation batch {batch_index + 1}/{total_batches} (tasks {start + 1}-{start + len(current)}/{len(tasks)})...',
            )
            results = self.validate_batch(
                current,
                batch_inference_fn,
                inject_solution=inject_solution,
                rollout_temperature=rollout_temperature,
            )
            for objective, raw_result in zip(current, results):
                success, score, messages, execution_valid = (
                    self._normalize_result(raw_result, objective.task.task_id)
                )
                if success:
                    objective.reward = score
                    retained.append(objective)
                records.append(
                    {
                        "task_id": objective.task.task_id,
                        "query": objective.objective or "",
                        "ground_truth": objective.task.ground_truth,
                        "confidence": objective.confidence,
                        "success": success,
                        "reward": score,
                        "source_env_success": success,
                        "source_env_reward": score,
                        "seed_env_success_diagnostic": success,
                        "seed_env_reward_diagnostic": score,
                        "execution_valid": execution_valid,
                        "messages": messages,
                    }
                )
        return retained, records

    def _normalize_result(
        self,
        result: object,
        task_id: str,
    ) -> ValidationResult:
        if not isinstance(result, (tuple, list)):
            self.logger.warning(
                f'[TaskFilter] Malformed validation result for task {task_id}: {result!r}',
            )
            return False, 0.0, [], False
        if len(result) == 4:
            success, score, messages, execution_valid = result
        elif len(result) == 3:
            success, score, messages = result
            execution_valid = bool(messages)
        elif len(result) == 2:
            success, score = result
            messages, execution_valid = [], False
        else:
            self.logger.warning(
                f'[TaskFilter] Unexpected validation result length for task {task_id}: {result!r}',
            )
            return False, 0.0, [], False
        normalized_messages = messages if isinstance(messages, list) else []
        return (
            bool(success),
            float(score),
            normalized_messages,
            bool(execution_valid),
        )

    def validate_batch(
        self,
        batch: Sequence[TaskObjective],
        batch_inference_fn: BatchInference,
        *,
        inject_solution: bool = True,
        rollout_temperature: Optional[float] = None,
    ) -> list[ValidationResult]:
        size = len(batch)
        results: list[tuple[bool, float]] = [(False, 0.0)] * size
        initialized = [False] * size
        action_counts = [0] * size
        observation_counts = [0] * size
        infrastructure_errors = [False] * size
        conversations: list[list[Message]] = [[] for _ in range(size)]

        def public_results() -> list[ValidationResult]:
            return [
                (
                    results[index][0],
                    results[index][1],
                    list(conversations[index]),
                    bool(
                        initialized[index]
                        and action_counts[index] > 0
                        and observation_counts[index] > 0
                        and not infrastructure_errors[index]
                    ),
                )
                for index in range(size)
            ]

        source_ids = [
            str(
                objective.task.metadata.get(
                    "source_task_id", objective.task.task_id
                )
            )
            for objective in batch
        ]
        try:
            init_results = [
                future.result(timeout=60)
                for future in self.env_manager.batch_env_init(source_ids)
            ]
        except Exception as error:
            self.logger.error(f'Critical Error during Batch Init: {error}')
            init_results = [
                {"instance_id": None, "error": str(error)} for _ in source_ids
            ]

        instance_ids: list[Optional[str]] = []
        active = []
        for index, (result, objective) in enumerate(zip(init_results, batch)):
            instance_id = result.get("instance_id") if result else None
            if instance_id:
                instance_ids.append(str(instance_id))
                active.append(True)
                initialized[index] = True
                conversations[index] = self.build_conversation(
                    objective,
                    result.get("state", []),
                    inject_solution=inject_solution,
                )
            else:
                instance_ids.append(None)
                active.append(False)
        if not any(active):
            return public_results()

        sampling_params = self.sampling_params_factory(
            temperature=(
                self.settings.validation_temperature
                if rollout_temperature is None
                else float(rollout_temperature)
            ),
            max_tokens=self.settings.max_tokens,
            stop=["USER:", "\nUSER", "USER", "\nUSER:"],
        )
        for step in range(self.settings.max_validation_steps):
            active_indices = [index for index, value in enumerate(active) if value]
            if not active_indices:
                break
            try:
                generated = batch_inference_fn(
                    [conversations[index] for index in active_indices],
                    sampling_params,
                )
            except Exception as error:
                self.logger.error(
                    f'[TaskFilter] Validation LLM inference failed: {error}'
                )
                for index in active_indices:
                    infrastructure_errors[index] = True
                break
            if not isinstance(generated, list) or len(generated) != len(active_indices):
                self.logger.error(
                    f"[TaskFilter] Validation inference returned {(len(generated) if isinstance(generated, list) else 'non-list')} outputs for {len(active_indices)} active tasks.",
                )
                for index in active_indices:
                    infrastructure_errors[index] = True
                break

            step_futures: dict[ResultFuture, int] = {}
            for local_index, global_index in enumerate(active_indices):
                action = {"role": "assistant", "content": generated[local_index]}
                conversations[global_index].append(action)
                action_counts[global_index] += 1
                instance_id = instance_ids[global_index]
                if instance_id is not None:
                    step_futures[
                        self.env_manager.submit_step(instance_id, action)
                    ] = global_index

            for future in as_completed(step_futures):
                index = step_futures[future]
                try:
                    result = future.result(timeout=120)
                    if self._step_has_infrastructure_error(result):
                        error_detail = (
                            result.get("error")
                            if isinstance(result, Mapping)
                            else f"invalid step payload {type(result).__name__}"
                        )
                        self.logger.error(
                            f"[TaskFilter] Validation step infrastructure error: {error_detail}"
                        )
                        infrastructure_errors[index] = True
                        active[index] = False
                        continue
                    observation = result.get("state", [])
                    terminated = bool(result.get("is_terminated", False))
                    has_observation = self._append_observation(
                        conversations[index], observation
                    )
                    if has_observation:
                        observation_counts[index] += 1
                    last_content = (
                        conversations[index][-1].get("content", "").strip()
                        if conversations[index]
                        else ""
                    )
                    if not last_content and not terminated:
                        active[index] = False
                        results[index] = self._evaluate(instance_ids[index])
                    if terminated:
                        active[index] = False
                        reward = float(result.get("reward", 0.0))
                        if reward == 0 and instance_ids[index] is not None:
                            try:
                                reward = float(
                                    self.env_manager.evaluate(instance_ids[index])
                                )
                            except Exception:
                                pass
                        results[index] = (
                            reward >= self.settings.success_threshold,
                            reward,
                        )
                except Exception as error:
                    self.logger.error(
                        f'[TaskFilter] Validation step error: {error}'
                    )
                    infrastructure_errors[index] = True
                    active[index] = False

        for index, instance_id in enumerate(instance_ids):
            if (
                not infrastructure_errors[index]
                and results[index] == (False, 0.0)
                and instance_id
                and conversations[index]
            ):
                try:
                    results[index] = self._evaluate(instance_id)
                except Exception as error:
                    self.logger.debug(
                        f'[TaskFilter] Final evaluate for task {index} failed: {error}',
                    )
        for instance_id in instance_ids:
            if instance_id:
                self.env_manager.submit_release(instance_id)
        return public_results()

    def _evaluate(self, instance_id: Optional[str]) -> tuple[bool, float]:
        if instance_id is None:
            return False, 0.0
        try:
            reward = float(self.env_manager.evaluate(instance_id))
            return reward >= self.settings.success_threshold, reward
        except Exception:
            return False, 0.0

    @staticmethod
    def _step_has_infrastructure_error(step_result: object) -> bool:
        if not isinstance(step_result, Mapping):
            return True
        if step_result.get("error"):
            return True
        state = step_result.get("state")
        if isinstance(state, list):
            for message in state:
                if isinstance(message, Mapping) and str(
                    message.get("content", "")
                ).startswith("Step failed (timeout or exception)"):
                    return True
        return False

    @staticmethod
    def _append_observation(
        conversation: list[Message], observation: object
    ) -> bool:
        has_content = False
        messages: list[Mapping[str, object]] = []
        if isinstance(observation, list):
            messages = [item for item in observation if isinstance(item, dict)]
        elif isinstance(observation, dict):
            messages = [observation]
        for message in messages:
            if "content" not in message:
                continue
            copied = cast(Message, copy.deepcopy(dict(message)))
            conversation.append(copied)
            has_content = has_content or bool(copied.get("content", "").strip())
        return has_content
