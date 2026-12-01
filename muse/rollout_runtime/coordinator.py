"""Concurrency coordination for event-driven rollouts."""

from __future__ import annotations

import asyncio
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import AsyncIterator, Awaitable, Callable, Sequence

from muse.rollout_runtime.adapter import RolloutAdapter
from muse.rollout_runtime.contracts import (
    RolloutPhase,
    RolloutRequest,
    RolloutResult,
    RolloutState,
    RolloutStatus,
    RuntimeErrorInfo,
)
from muse.rollout_runtime.environment import EnvironmentGateway
from muse.rollout_runtime.inference import InferenceBroker


TrajectoryExecutor = Callable[[RolloutState], Awaitable[RolloutResult]]


@dataclass
class _GateEntry:
    lock: asyncio.Lock
    users: int = 0


class EnvTaskGate:
    """FIFO mutual exclusion keyed by environment task ID."""

    def __init__(self) -> None:
        self._entries: dict[str, _GateEntry] = {}

    @property
    def entry_count(self) -> int:
        return len(self._entries)

    @asynccontextmanager
    async def hold(self, env_task_id: str) -> AsyncIterator[None]:
        entry = self._entries.get(env_task_id)
        if entry is None:
            entry = _GateEntry(lock=asyncio.Lock())
            self._entries[env_task_id] = entry
        entry.users += 1
        acquired = False
        try:
            await entry.lock.acquire()
            acquired = True
            yield
        finally:
            if acquired:
                entry.lock.release()
            entry.users -= 1
            if entry.users == 0:
                self._entries.pop(env_task_id, None)


class RolloutCoordinator:
    """Apply global capacity and per-env-task isolation to trajectories.

    The trajectory executor owns the complete create-to-release lifecycle.  Its
    awaitable returns only after the environment has been released, so the
    keyed gate remains held across the full isolation boundary.
    """

    def __init__(self, max_active_trajectories: int) -> None:
        if max_active_trajectories <= 0:
            raise ValueError("max_active_trajectories must be greater than zero")
        self._capacity = asyncio.Semaphore(max_active_trajectories)
        self._env_task_gate = EnvTaskGate()

    async def run(
        self,
        requests: Sequence[RolloutRequest],
        execute_trajectory: TrajectoryExecutor,
        on_completed: Callable[[RolloutResult], object] | None = None,
    ) -> list[RolloutResult]:
        async def execute_and_report(index, request):
            result = await self._run_one(index, request, execute_trajectory)
            if on_completed is not None:
                on_completed(result)
            return result

        tasks = [
            asyncio.create_task(
                execute_and_report(index, request),
                name=f"rollout:{request.rollout_uid}",
            )
            for index, request in enumerate(requests)
        ]
        results: list[RolloutResult] = []
        try:
            for completed in asyncio.as_completed(tasks):
                result = await completed
                results.append(result)
        finally:
            for task in tasks:
                if not task.done():
                    task.cancel()
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
        return sorted(results, key=lambda result: result.input_index)

    async def _run_one(
        self,
        input_index: int,
        request: RolloutRequest,
        execute_trajectory: TrajectoryExecutor,
    ) -> RolloutResult:
        state = RolloutState(
            request=request,
            input_index=input_index,
            started_at=time.monotonic(),
            phase_started_at=time.monotonic(),
        )
        state.transition(RolloutPhase.WAITING_ENV_LOCK)
        lock_wait_started = time.monotonic()
        async with self._env_task_gate.hold(request.env_task_id):
            state.timings["env_lock_wait"] = (
                time.monotonic() - lock_wait_started
            )
            async with self._capacity:
                state.transition(RolloutPhase.INITIALIZING_ENV)
                return await execute_trajectory(state)


class RolloutLifecycle:
    """Execute one complete rollout using dependency-injected business hooks."""

    def __init__(
        self,
        environment: EnvironmentGateway,
        inference: InferenceBroker,
        adapter: RolloutAdapter,
    ) -> None:
        self._environment = environment
        self._inference = inference
        self._adapter = adapter

    async def execute(self, state: RolloutState) -> RolloutResult:
        if state.phase is not RolloutPhase.INITIALIZING_ENV:
            raise ValueError("lifecycle must start in INITIALIZING_ENV")

        status = RolloutStatus.DONE
        error: RuntimeErrorInfo | None = None
        adapter_result = None
        cleanup_cancelled = False

        async def cleanup_await(awaitable: Awaitable):
            nonlocal cleanup_cancelled
            task = asyncio.ensure_future(awaitable)
            while not task.done():
                try:
                    await asyncio.shield(task)
                except asyncio.CancelledError:
                    cleanup_cancelled = True
            return task.result()
        if state.started_at is None:
            state.started_at = time.monotonic()

        try:
            params = await self._timed(state, "adapter_env_params", self._adapter.env_params(state))
            init_result = await self._timed(
                state,
                "env_init",
                self._environment.create(state.request.env_task_id, params),
            )
            if init_result.error is not None or init_result.instance_id is None:
                status = RolloutStatus.FAILED
                error = init_result.error or RuntimeErrorInfo(
                    code="ENV_INIT_FAILED",
                    message="environment returned no instance ID",
                    operation="create",
                    retryable=False,
                )
            else:
                state.instance_id = init_result.instance_id
                await self._timed(
                    state,
                    "adapter_init",
                    self._adapter.on_env_initialized(state, init_result.state),
                )
                state.transition(RolloutPhase.READY_FOR_INFERENCE)
                terminated = False

                while state.step_index < state.request.max_steps:
                    inference_request = await self._adapter.build_inference_request(
                        state
                    )
                    state.pending_inference_request_id = (
                        inference_request.request_id
                    )
                    state.transition(RolloutPhase.WAITING_INFERENCE)
                    try:
                        inference_result = await self._timed(
                            state,
                            "inference",
                            self._inference.submit(inference_request),
                        )
                    except Exception as exc:
                        status = RolloutStatus.FAILED
                        error = RuntimeErrorInfo(
                            code="INFERENCE_FAILED",
                            message=str(exc),
                            operation="inference",
                            retryable=False,
                        )
                        break
                    finally:
                        state.pending_inference_request_id = None

                    state.transition(RolloutPhase.READY_FOR_ENV_STEP)
                    action = await self._adapter.parse_action(
                        state,
                        inference_result.output,
                    )
                    state.step_index += 1
                    if action is None:
                        state.transition(RolloutPhase.READY_FOR_INFERENCE)
                        continue

                    state.transition(RolloutPhase.WAITING_ENV_STEP)
                    step_result = await self._timed(
                        state,
                        "env_step",
                        self._environment.step(state.instance_id, action),
                    )
                    if step_result.error is not None:
                        status = RolloutStatus.FAILED
                        error = step_result.error
                        break
                    terminated = await self._adapter.on_observation(
                        state,
                        step_result,
                    )
                    if terminated:
                        break
                    state.transition(RolloutPhase.READY_FOR_INFERENCE)

                if (
                    status is RolloutStatus.DONE
                    and not terminated
                    and state.request.mode != "supervision_generation"
                ):
                    status = RolloutStatus.TIMED_OUT
                    error = RuntimeErrorInfo(
                        code="MAX_STEPS_REACHED",
                        message=(
                            f"rollout reached {state.request.max_steps} steps"
                        ),
                        operation="interaction",
                        retryable=False,
                    )

                if (
                    state.instance_id is not None
                    and state.adapter_state is not None
                    and status not in {RolloutStatus.CANCELLED}
                ):
                    judge_request = await self._adapter.build_judge_request(state)
                    if judge_request is not None:
                        interaction_status = status
                        interaction_error = error
                        state.transition(RolloutPhase.READY_FOR_JUDGE)
                        state.pending_inference_request_id = judge_request.request_id
                        state.transition(RolloutPhase.WAITING_JUDGE)
                        try:
                            judge_result = await self._timed(
                                state,
                                "judge",
                                self._inference.submit(judge_request),
                            )
                            await self._adapter.on_judge_result(
                                state,
                                judge_result,
                            )
                        except Exception as exc:
                            if interaction_status is RolloutStatus.DONE:
                                status = RolloutStatus.FAILED
                                error = RuntimeErrorInfo(
                                    code="JUDGE_FAILED",
                                    message=str(exc),
                                    operation="judge",
                                    retryable=False,
                                )
                            else:
                                status = interaction_status
                                error = interaction_error
                        finally:
                            state.pending_inference_request_id = None
        except asyncio.CancelledError:
            status = RolloutStatus.CANCELLED
            error = RuntimeErrorInfo(
                code="CANCELLED",
                message="rollout was cancelled",
                operation="rollout",
                retryable=False,
            )
            if state.pending_inference_request_id:
                await cleanup_await(
                    self._inference.abort(state.pending_inference_request_id)
                )
        except Exception as exc:
            status = RolloutStatus.FAILED
            error = RuntimeErrorInfo(
                code="ADAPTER_FAILED",
                message=str(exc),
                operation="adapter",
                retryable=False,
            )
        finally:
            self._move_to_finalizing(state)
            try:
                adapter_result = await cleanup_await(
                    self._timed(
                        state,
                        "finalize",
                        self._adapter.finalize(state),
                    )
                )
            except Exception as exc:
                status = RolloutStatus.FAILED
                error = RuntimeErrorInfo(
                    code="FINALIZE_FAILED",
                    message=str(exc),
                    operation="finalize",
                    retryable=False,
                )

            state.transition(RolloutPhase.RELEASING_ENV)
            if state.instance_id is not None:
                release_result = await cleanup_await(
                    self._timed(
                        state,
                        "env_release",
                        self._environment.release(state.instance_id),
                    )
                )
                if release_result.error is not None:
                    status = RolloutStatus.FAILED
                    error = release_result.error
            try:
                await cleanup_await(self._adapter.cleanup(state.request))
            except Exception as exc:
                status = RolloutStatus.FAILED
                error = RuntimeErrorInfo(
                    code="CLEANUP_FAILED",
                    message=str(exc),
                    operation="cleanup",
                    retryable=False,
                )
            if cleanup_cancelled:
                status = RolloutStatus.CANCELLED
                error = RuntimeErrorInfo(
                    code="CANCELLED",
                    message="rollout was cancelled during finalization",
                    operation="rollout",
                    retryable=False,
                )
            state.transition(self._terminal_phase(status))

        return RolloutResult(
            rollout_uid=state.request.rollout_uid,
            task_id=state.request.task_id,
            input_index=state.input_index,
            status=status,
            step_count=state.step_index,
            adapter_result=adapter_result,
            started_at=state.started_at,
            finished_at=time.monotonic(),
            error=error,
            timing_metrics=dict(state.timings),
        )

    @staticmethod
    def _move_to_finalizing(state: RolloutState) -> None:
        if state.phase is RolloutPhase.FINALIZING:
            return
        state.transition(RolloutPhase.FINALIZING)

    @staticmethod
    def _terminal_phase(status: RolloutStatus) -> RolloutPhase:
        return {
            RolloutStatus.DONE: RolloutPhase.DONE,
            RolloutStatus.FAILED: RolloutPhase.FAILED,
            RolloutStatus.CANCELLED: RolloutPhase.CANCELLED,
            RolloutStatus.TIMED_OUT: RolloutPhase.TIMED_OUT,
        }[status]

    @staticmethod
    async def _timed(
        state: RolloutState,
        name: str,
        awaitable: Awaitable,
    ):
        started = time.monotonic()
        try:
            return await awaitable
        finally:
            state.timings[name] = state.timings.get(name, 0.0) + (
                time.monotonic() - started
            )
