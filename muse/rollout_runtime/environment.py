"""Awaitable environment boundary with bounded concurrency and one retry owner."""

from __future__ import annotations

import asyncio
import inspect
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Mapping, Protocol, Union

from muse.rollout_runtime.contracts import RuntimeErrorInfo
from muse.type_contracts import (
    ActionRef,
    EnvironmentStateRef,
    EnvClientRef,
    InferenceOptionValue,
)


EnvironmentPayload = Union[
    Any,
    EnvironmentStateRef,
    Mapping[str, InferenceOptionValue],
    tuple[object, ...],
    bool,
    float,
    str,
    None,
]


class EnvironmentTransportError(RuntimeError):
    """The request did not reach a usable environment response."""


class EnvironmentNotSubmittedError(EnvironmentTransportError):
    """The transport failed before the server could accept the operation."""


class EnvironmentRequestTimeout(RuntimeError):
    """The client deadline expired and server execution may be unknown."""


class EnvironmentBackend(Protocol):
    async def create(
        self,
        env_task_id: str,
        params: Mapping[str, InferenceOptionValue],
    ) -> EnvironmentPayload: ...

    async def step(
        self,
        instance_id: str,
        action: ActionRef,
    ) -> EnvironmentPayload: ...

    async def evaluate(
        self,
        instance_id: str,
        params: Mapping[str, InferenceOptionValue],
    ) -> EnvironmentPayload: ...

    async def release(self, instance_id: str) -> EnvironmentPayload: ...


@dataclass(frozen=True)
class EnvInitResult:
    instance_id: str | None
    state: EnvironmentStateRef
    error: RuntimeErrorInfo | None = None
    execution_unknown: bool = False


@dataclass(frozen=True)
class EnvStepResult:
    state: EnvironmentStateRef
    reward: float
    is_terminated: bool
    error: RuntimeErrorInfo | None = None
    execution_unknown: bool = False


@dataclass(frozen=True)
class EnvEvaluateResult:
    score: float
    error: RuntimeErrorInfo | None = None


@dataclass(frozen=True)
class EnvReleaseResult:
    released: bool
    error: RuntimeErrorInfo | None = None


class ThreadedEnvBackend:
    """Run a synchronous environment client behind an awaitable interface.

    The wrapped client must accept ``max_retry=1``.  This disables its internal
    retry loop so EnvironmentGateway remains the single retry owner.
    """

    def __init__(
        self,
        client: EnvClientRef,
        env_type: str,
        *,
        release_observer: Callable[[str], EnvironmentPayload] | None = None,
        operation_max_workers: Mapping[str, int] | None = None,
    ) -> None:
        self._client = client
        self._env_type = env_type
        self._release_observer = release_observer
        worker_limits = {
            "create": 16,
            "step": 64,
            "evaluate": 16,
            "release": 16,
        }
        if operation_max_workers is not None:
            unknown_operations = set(operation_max_workers) - set(worker_limits)
            if unknown_operations:
                raise ValueError(
                    "unknown environment operations: "
                    f"{sorted(unknown_operations)}"
                )
            worker_limits.update(
                {
                    operation: int(max_workers)
                    for operation, max_workers in operation_max_workers.items()
                }
            )
        for operation, max_workers in worker_limits.items():
            if max_workers <= 0:
                raise ValueError(
                    f"environment {operation} max_workers must be greater than zero"
                )
        self._executors = {
            operation: ThreadPoolExecutor(
                max_workers=max_workers,
                thread_name_prefix=f"env-{operation}",
            )
            for operation, max_workers in worker_limits.items()
        }

    async def create(
        self,
        env_task_id: str,
        params: Mapping[str, InferenceOptionValue],
    ) -> EnvironmentPayload:
        try:
            raw = await self._call_client(
                "create",
                self._client.create_instance,
                self._env_type,
                env_task_id,
                params=dict(params),
                max_retry=1,
            )
        except Exception as exc:
            if isinstance(exc, EnvironmentNotSubmittedError):
                raise
            raise EnvironmentRequestTimeout(
                f"create execution state is unknown: {exc}"
            ) from exc
        info = raw.get("info", {}) if isinstance(raw, Mapping) else {}
        return {
            "instance_id": info.get("instance_id"),
            "state": raw.get("state", []) if isinstance(raw, Mapping) else [],
            "error": raw.get("error") if isinstance(raw, Mapping) else None,
        }

    async def step(
        self,
        instance_id: str,
        action: ActionRef,
    ) -> EnvironmentPayload:
        try:
            raw = await self._call_client(
                "step",
                self._client.step,
                instance_id,
                action,
                max_retry=1,
            )
        except Exception as exc:
            raise EnvironmentRequestTimeout(
                f"step execution state is unknown: {exc}"
            ) from exc
        if isinstance(raw, Mapping) and self._is_legacy_step_fallback(raw):
            normalized = dict(raw)
            normalized["error"] = "legacy EnvClient step fallback"
            normalized["is_terminated"] = True
            return normalized
        return raw

    async def evaluate(
        self,
        instance_id: str,
        params: Mapping[str, InferenceOptionValue],
    ) -> EnvironmentPayload:
        try:
            return await self._call_client(
                "evaluate",
                self._client.evaluate,
                instance_id,
                params=dict(params),
                max_retry=1,
            )
        except Exception as exc:
            raise EnvironmentTransportError(str(exc)) from exc

    async def release(self, instance_id: str) -> EnvironmentPayload:
        try:
            released = await self._call_client(
                "release",
                self._client.release_instance,
                instance_id,
                max_retry=1,
            )
        except Exception as exc:
            raise EnvironmentTransportError(str(exc)) from exc
        if released and self._release_observer is not None:
            observed = self._release_observer(instance_id)
            if inspect.isawaitable(observed):
                await observed
        return released

    async def _call_client(
        self,
        operation: str,
        method: Callable[..., EnvironmentPayload],
        *args: object,
        **kwargs: object,
    ) -> EnvironmentPayload:
        try:
            parameters = inspect.signature(method).parameters
        except (TypeError, ValueError):
            parameters = {}
        if "raise_on_failure" in parameters:
            kwargs["raise_on_failure"] = True
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            self._executors[operation],
            lambda: method(*args, **kwargs),
        )

    async def shutdown(self) -> None:
        for executor in self._executors.values():
            executor.shutdown(wait=False, cancel_futures=True)

    @staticmethod
    def _is_legacy_step_fallback(
        raw: Mapping[str, InferenceOptionValue],
    ) -> bool:
        state = raw.get("state")
        if not isinstance(state, list):
            return False
        return any(
            isinstance(message, Mapping)
            and str(message.get("content", "")).startswith(
                "Step failed (timeout or exception)"
            )
            for message in state
        )


class EnvironmentGateway:
    def __init__(
        self,
        backend: EnvironmentBackend,
        *,
        max_inflight_init: int = 16,
        max_inflight_step: int = 64,
        max_inflight_evaluate: int = 16,
        max_inflight_release: int = 16,
        max_attempts: int = 3,
        retry_delay_seconds: float = 0.1,
        init_timeout_seconds: float | None = None,
        step_timeout_seconds: float | None = None,
        evaluate_timeout_seconds: float | None = None,
        release_timeout_seconds: float | None = None,
        released_cache_size: int = 10000,
    ) -> None:
        limits = {
            "max_inflight_init": max_inflight_init,
            "max_inflight_step": max_inflight_step,
            "max_inflight_evaluate": max_inflight_evaluate,
            "max_inflight_release": max_inflight_release,
            "max_attempts": max_attempts,
            "released_cache_size": released_cache_size,
        }
        for name, value in limits.items():
            if value <= 0:
                raise ValueError(f"{name} must be greater than zero")
        if retry_delay_seconds < 0:
            raise ValueError("retry_delay_seconds cannot be negative")
        for name, value in {
            "init_timeout_seconds": init_timeout_seconds,
            "step_timeout_seconds": step_timeout_seconds,
            "evaluate_timeout_seconds": evaluate_timeout_seconds,
            "release_timeout_seconds": release_timeout_seconds,
        }.items():
            if value is not None and value <= 0:
                raise ValueError(f"{name} must be greater than zero")

        self._backend = backend
        self._init_capacity = asyncio.Semaphore(max_inflight_init)
        self._step_capacity = asyncio.Semaphore(max_inflight_step)
        self._evaluate_capacity = asyncio.Semaphore(max_inflight_evaluate)
        self._release_capacity = asyncio.Semaphore(max_inflight_release)
        self._max_attempts = max_attempts
        self._retry_delay_seconds = retry_delay_seconds
        self._init_timeout_seconds = init_timeout_seconds
        self._step_timeout_seconds = step_timeout_seconds
        self._evaluate_timeout_seconds = evaluate_timeout_seconds
        self._release_timeout_seconds = release_timeout_seconds
        self._released_cache_size = released_cache_size
        self._released_instances: OrderedDict[str, None] = OrderedDict()
        self._quarantined_env_tasks: set[str] = set()
        self._instance_env_tasks: dict[str, str] = {}

    async def create(
        self,
        env_task_id: str,
        params: Mapping[str, InferenceOptionValue] | None = None,
    ) -> EnvInitResult:
        if env_task_id in self._quarantined_env_tasks:
            return EnvInitResult(
                instance_id=None,
                state=[],
                error=RuntimeErrorInfo(
                    code="ENV_TASK_QUARANTINED",
                    message=(
                        f"{env_task_id} is quarantined after an uncertain create"
                    ),
                    operation="create",
                    retryable=False,
                ),
                execution_unknown=True,
            )
        async with self._init_capacity:
            try:
                raw = await self._retry_transport(
                    lambda: self._with_timeout(
                        self._backend.create(env_task_id, params or {}),
                        self._init_timeout_seconds,
                        "create",
                    ),
                    retry_exceptions=(EnvironmentNotSubmittedError,),
                )
            except EnvironmentRequestTimeout as exc:
                self._quarantined_env_tasks.add(env_task_id)
                return EnvInitResult(
                    instance_id=None,
                    state=[],
                    error=self._error(
                        "ENV_CREATE_EXECUTION_UNKNOWN",
                        exc,
                        "create",
                        False,
                    ),
                    execution_unknown=True,
                )
            except EnvironmentNotSubmittedError as exc:
                return EnvInitResult(
                    instance_id=None,
                    state=[],
                    error=self._error("TRANSPORT_ERROR", exc, "create", True),
                )
            except EnvironmentTransportError as exc:
                self._quarantined_env_tasks.add(env_task_id)
                return EnvInitResult(
                    instance_id=None,
                    state=[],
                    error=self._error(
                        "ENV_CREATE_EXECUTION_UNKNOWN", exc, "create", False
                    ),
                    execution_unknown=True,
                )
            except Exception as exc:
                return EnvInitResult(
                    instance_id=None,
                    state=[],
                    error=self._exception_error(exc, "create"),
                )

        if not isinstance(raw, Mapping):
            self._quarantined_env_tasks.add(env_task_id)
            return EnvInitResult(None, [], self._malformed("create"))
        if raw.get("error"):
            return EnvInitResult(
                None,
                raw.get("state", []),
                RuntimeErrorInfo(
                    code="ENV_INIT_FAILED",
                    message=str(raw["error"]),
                    operation="create",
                    retryable=False,
                ),
            )
        instance_id = raw.get("instance_id")
        if not isinstance(instance_id, str) or not instance_id.strip():
            self._quarantined_env_tasks.add(env_task_id)
            return EnvInitResult(None, raw.get("state", []), self._malformed("create"))
        self._instance_env_tasks[instance_id] = env_task_id
        return EnvInitResult(instance_id, raw.get("state", []))

    async def step(
        self,
        instance_id: str,
        action: ActionRef,
    ) -> EnvStepResult:
        async with self._step_capacity:
            try:
                raw = await self._with_timeout(
                    self._backend.step(instance_id, action),
                    self._step_timeout_seconds,
                    "step",
                )
            except EnvironmentRequestTimeout as exc:
                return EnvStepResult(
                    state=[],
                    reward=0.0,
                    is_terminated=True,
                    error=self._error("REQUEST_TIMEOUT", exc, "step", False),
                    execution_unknown=True,
                )
            except Exception as exc:
                return EnvStepResult(
                    state=[],
                    reward=0.0,
                    is_terminated=True,
                    error=self._exception_error(exc, "step"),
                )

        required = {"state", "reward", "is_terminated"}
        if not isinstance(raw, Mapping) or not required.issubset(raw):
            return EnvStepResult([], 0.0, True, self._malformed("step"))
        if raw.get("error"):
            return EnvStepResult(
                raw.get("state", []),
                float(raw.get("reward", 0.0)),
                True,
                RuntimeErrorInfo(
                    code="ENV_STEP_FAILED",
                    message=str(raw["error"]),
                    operation="step",
                    retryable=False,
                ),
            )
        return EnvStepResult(
            state=raw["state"],
            reward=float(raw["reward"]),
            is_terminated=bool(raw["is_terminated"]),
        )

    async def evaluate(
        self,
        instance_id: str,
        params: Mapping[str, InferenceOptionValue] | None = None,
    ) -> EnvEvaluateResult:
        async with self._evaluate_capacity:
            try:
                raw = await self._retry_transport(
                    lambda: self._with_timeout(
                        self._backend.evaluate(instance_id, params or {}),
                        self._evaluate_timeout_seconds,
                        "evaluate",
                    )
                )
                return EnvEvaluateResult(float(raw))
            except Exception as exc:
                return EnvEvaluateResult(
                    0.0,
                    self._exception_error(exc, "evaluate"),
                )

    async def release(self, instance_id: str) -> EnvReleaseResult:
        if instance_id in self._released_instances:
            return EnvReleaseResult(released=True)
        async with self._release_capacity:
            if instance_id in self._released_instances:
                return EnvReleaseResult(released=True)
            try:
                raw = await self._retry_transport(
                    lambda: self._with_timeout(
                        self._backend.release(instance_id),
                        self._release_timeout_seconds,
                        "release",
                    )
                )
            except EnvironmentRequestTimeout as exc:
                self._quarantine_instance_owner(instance_id)
                return EnvReleaseResult(
                    released=False,
                    error=self._error(
                        "ENV_RELEASE_EXECUTION_UNKNOWN",
                        exc,
                        "release",
                        False,
                    ),
                )
            except Exception as exc:
                self._quarantine_instance_owner(instance_id)
                return EnvReleaseResult(
                    released=False,
                    error=self._exception_error(exc, "release"),
                )
            released = bool(raw)
            if released:
                self._instance_env_tasks.pop(instance_id, None)
                self._released_instances[instance_id] = None
                self._released_instances.move_to_end(instance_id)
                while len(self._released_instances) > self._released_cache_size:
                    self._released_instances.popitem(last=False)
                return EnvReleaseResult(released=True)
            self._quarantine_instance_owner(instance_id)
            return EnvReleaseResult(
                released=False,
                error=RuntimeErrorInfo(
                    code="RELEASE_FAILED",
                    message=f"environment did not release {instance_id}",
                    operation="release",
                    retryable=False,
                ),
            )

    async def shutdown(self) -> None:
        shutdown = getattr(self._backend, "shutdown", None)
        if not callable(shutdown):
            return
        result = shutdown()
        if inspect.isawaitable(result):
            await result

    def _quarantine_instance_owner(self, instance_id: str) -> None:
        env_task_id = self._instance_env_tasks.get(instance_id)
        if env_task_id is not None:
            self._quarantined_env_tasks.add(env_task_id)

    async def _retry_transport(
        self,
        operation: Callable[[], Awaitable[EnvironmentPayload]],
        *,
        retry_exceptions: tuple[type[Exception], ...] = (
            EnvironmentTransportError,
        ),
    ) -> EnvironmentPayload:
        for attempt in range(1, self._max_attempts + 1):
            try:
                return await operation()
            except EnvironmentRequestTimeout:
                raise
            except retry_exceptions:
                if attempt == self._max_attempts:
                    raise
                if self._retry_delay_seconds:
                    await asyncio.sleep(self._retry_delay_seconds)
        raise AssertionError("unreachable retry state")

    @staticmethod
    async def _with_timeout(
        awaitable: Awaitable[EnvironmentPayload],
        timeout_seconds: float | None,
        operation: str,
    ) -> EnvironmentPayload:
        if timeout_seconds is None:
            return await awaitable
        try:
            return await asyncio.wait_for(awaitable, timeout_seconds)
        except asyncio.TimeoutError as exc:
            raise EnvironmentRequestTimeout(
                f"environment {operation} exceeded {timeout_seconds}s"
            ) from exc

    @staticmethod
    def _malformed(operation: str) -> RuntimeErrorInfo:
        return RuntimeErrorInfo(
            code="MALFORMED_RESPONSE",
            message=f"{operation} returned a malformed response",
            operation=operation,
            retryable=False,
        )

    @staticmethod
    def _error(
        code: str,
        exc: Exception,
        operation: str,
        retryable: bool,
    ) -> RuntimeErrorInfo:
        return RuntimeErrorInfo(
            code=code,
            message=str(exc),
            operation=operation,
            retryable=retryable,
        )

    @classmethod
    def _exception_error(
        cls,
        exc: Exception,
        operation: str,
    ) -> RuntimeErrorInfo:
        if isinstance(exc, EnvironmentRequestTimeout):
            return cls._error("REQUEST_TIMEOUT", exc, operation, False)
        if isinstance(exc, EnvironmentTransportError):
            return cls._error("TRANSPORT_ERROR", exc, operation, True)
        return cls._error(
            f"ENV_{operation.upper()}_FAILED",
            exc,
            operation,
            False,
        )
