"""Fair asynchronous admission and routing for model inference requests."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol

from muse.rollout_runtime.contracts import InferenceKind
from muse.type_contracts import (
    InferenceOutputRef,
    PromptRef,
    RequestMetadata,
    SamplingParamsRef,
)


class BrokerDrainingError(RuntimeError):
    pass


class DuplicateInferenceRequestError(ValueError):
    pass


class InferenceRequestTimeout(TimeoutError):
    pass


class InferenceDrainTimeout(TimeoutError):
    pass


class InferenceShutdownTimeout(TimeoutError):
    pass


class InferenceRoutingError(RuntimeError):
    pass


@dataclass(frozen=True)
class InferenceRequest:
    request_id: str
    rollout_uid: str
    kind: InferenceKind
    prompt: PromptRef
    sampling_params: SamplingParamsRef
    deadline_seconds: float | None = None
    metadata: RequestMetadata = field(default_factory=dict)
    precomputed_output: InferenceOutputRef | None = None

    def __post_init__(self) -> None:
        if not self.request_id.strip():
            raise ValueError("request_id must be non-empty")
        if not self.rollout_uid.strip():
            raise ValueError("rollout_uid must be non-empty")
        if self.deadline_seconds is not None and self.deadline_seconds <= 0:
            raise ValueError("deadline_seconds must be greater than zero")


@dataclass(frozen=True)
class InferenceResult:
    request_id: str
    output: InferenceOutputRef
    raw_output: InferenceOutputRef | None = None


class InferenceBackend(Protocol):
    async def generate(self, request: InferenceRequest) -> InferenceResult: ...

    async def abort(self, request_id: str) -> None: ...

    async def shutdown(self) -> None: ...


@dataclass
class _PendingRequest:
    request: InferenceRequest
    future: asyncio.Future[InferenceResult]
    enqueued_at: float


_DEFAULT_PRIORITIES = {
    InferenceKind.ACTION: 0,
    InferenceKind.LOGPROB: 5,
    InferenceKind.JUDGE: 10,
    InferenceKind.SUPERVISION_GENERATION: 20,
}


class InferenceBroker:
    """Admit individual requests without rebuilding static Python batches."""

    def __init__(
        self,
        backend: InferenceBackend,
        *,
        max_inflight_requests: int = 64,
        starvation_timeout_seconds: float = 5.0,
        abort_timeout_seconds: float = 5.0,
        priorities: Mapping[InferenceKind, int] | None = None,
    ) -> None:
        if max_inflight_requests <= 0:
            raise ValueError("max_inflight_requests must be greater than zero")
        if starvation_timeout_seconds <= 0:
            raise ValueError("starvation_timeout_seconds must be greater than zero")
        if abort_timeout_seconds <= 0:
            raise ValueError("abort_timeout_seconds must be greater than zero")
        self._backend = backend
        self._max_inflight_requests = max_inflight_requests
        self._starvation_timeout_seconds = starvation_timeout_seconds
        self._abort_timeout_seconds = abort_timeout_seconds
        self._priorities = dict(_DEFAULT_PRIORITIES)
        if priorities:
            self._priorities.update(priorities)
        self._pending: list[_PendingRequest] = []
        self._active: dict[str, _PendingRequest] = {}
        self._executions: dict[str, asyncio.Task[None]] = {}
        self._aborting: set[str] = set()
        self._lock = asyncio.Lock()
        self._accepting = True
        self._drained = asyncio.Event()
        self._drained.set()
        self._capacity_changed = asyncio.Event()
        self._capacity_changed.set()

    async def submit_batch(
        self,
        requests: list[InferenceRequest],
    ) -> list[InferenceResult]:
        if not requests:
            return []
        generate_batch = getattr(self._backend, "generate_batch", None)
        supports_native_batch = getattr(self._backend, "supports_native_batch", None)
        use_native_batch = callable(generate_batch) and (
            not callable(supports_native_batch)
            or bool(supports_native_batch(requests))
        )
        if not use_native_batch:
            async with self._lock:
                if not self._accepting:
                    raise BrokerDrainingError("inference broker is draining")
            return await asyncio.gather(*(self.submit(request) for request in requests))

        results_by_index: list[InferenceResult | None] = [None] * len(requests)
        live_items: list[tuple[int, InferenceRequest]] = []
        seen_ids: set[str] = set()
        for index, request in enumerate(requests):
            if request.precomputed_output is not None:
                results_by_index[index] = InferenceResult(
                    request_id=request.request_id,
                    output=request.precomputed_output,
                )
            else:
                if request.request_id in seen_ids:
                    raise DuplicateInferenceRequestError(request.request_id)
                seen_ids.add(request.request_id)
                live_items.append((index, request))

        if live_items:
            async with self._lock:
                if not self._accepting:
                    raise BrokerDrainingError("inference broker is draining")
            for start in range(0, len(live_items), self._max_inflight_requests):
                chunk_items = live_items[start : start + self._max_inflight_requests]
                chunk_results = await self._submit_native_batch_chunk(
                    [request for _, request in chunk_items],
                    generate_batch,
                )
                for (index, _), result in zip(chunk_items, chunk_results):
                    results_by_index[index] = result

        return [result for result in results_by_index if result is not None]

    async def _submit_native_batch_chunk(
        self,
        chunk: list[InferenceRequest],
        generate_batch: Any,
    ) -> list[InferenceResult]:
        deadlines = [
            request.deadline_seconds
            for request in chunk
            if request.deadline_seconds is not None
        ]
        batch_deadline = min(deadlines) if deadlines else None
        started_at = time.monotonic()

        while True:
            async with self._lock:
                if not self._accepting:
                    raise BrokerDrainingError("inference broker is draining")
                for request in chunk:
                    if self._contains_request_id(request.request_id):
                        raise DuplicateInferenceRequestError(request.request_id)
                if len(self._active) + len(chunk) <= self._max_inflight_requests:
                    loop = asyncio.get_running_loop()
                    enqueued_at = time.monotonic()
                    batch_pendings = [
                        _PendingRequest(
                            request=request,
                            future=loop.create_future(),
                            enqueued_at=enqueued_at,
                        )
                        for request in chunk
                    ]
                    self._drained.clear()
                    for pending in batch_pendings:
                        self._active[pending.request.request_id] = pending
                    exec_task = asyncio.create_task(
                        self._execute_batch(batch_pendings, generate_batch),
                        name=f"inference_batch:{batch_pendings[0].request.request_id}",
                    )
                    for pending in batch_pendings:
                        self._executions[pending.request.request_id] = exec_task
                    break
                self._capacity_changed.clear()

            if batch_deadline is None:
                await self._capacity_changed.wait()
            else:
                remaining = batch_deadline - (time.monotonic() - started_at)
                if remaining <= 0:
                    raise InferenceRequestTimeout(
                        f"inference batch exceeded {batch_deadline}s waiting for capacity"
                    )
                try:
                    await asyncio.wait_for(
                        self._capacity_changed.wait(),
                        timeout=remaining,
                    )
                except asyncio.TimeoutError as exc:
                    raise InferenceRequestTimeout(
                        f"inference batch exceeded {batch_deadline}s waiting for capacity"
                    ) from exc

        try:
            gather_future = asyncio.gather(
                *(asyncio.shield(pending.future) for pending in batch_pendings)
            )
            if batch_deadline is None:
                return list(await gather_future)
            remaining = batch_deadline - (time.monotonic() - started_at)
            if remaining <= 0:
                raise asyncio.TimeoutError()
            return list(await asyncio.wait_for(gather_future, timeout=remaining))
        except asyncio.CancelledError:
            await self._abort_batch_bounded(
                [pending.request.request_id for pending in batch_pendings],
                exec_task,
            )
            raise
        except asyncio.TimeoutError as exc:
            await self._abort_batch_bounded(
                [pending.request.request_id for pending in batch_pendings],
                exec_task,
            )
            raise InferenceRequestTimeout(
                f"inference batch exceeded {batch_deadline}s"
            ) from exc

    async def _abort_batch_bounded(
        self,
        request_ids: list[str],
        exec_task: asyncio.Task[None],
    ) -> None:
        """Abort batch requests cleanly and ensure the batch task terminates."""
        try:
            await asyncio.wait_for(
                asyncio.gather(*(self.abort(rid) for rid in request_ids)),
                timeout=self._abort_timeout_seconds,
            )
        except asyncio.TimeoutError:
            pass
        if not exec_task.done():
            exec_task.cancel()
            await asyncio.gather(exec_task, return_exceptions=True)

    async def _execute_batch(
        self,
        batch_pendings: list[_PendingRequest],
        generate_batch: Any,
    ) -> None:
        try:
            results = await generate_batch(
                [pending.request for pending in batch_pendings]
            )
            if len(results) != len(batch_pendings):
                raise InferenceRoutingError(
                    f"backend returned {len(results)} results for "
                    f"{len(batch_pendings)} batched requests"
                )
            for pending, result in zip(batch_pendings, results):
                if result.request_id != pending.request.request_id:
                    raise InferenceRoutingError(
                        f"backend returned {result.request_id!r} for "
                        f"{pending.request.request_id!r}"
                    )
            for pending, result in zip(batch_pendings, results):
                if not pending.future.done():
                    pending.future.set_result(result)
        except asyncio.CancelledError:
            for pending in batch_pendings:
                if not pending.future.done():
                    pending.future.cancel()
            raise
        except Exception as exc:
            for pending in batch_pendings:
                if not pending.future.done():
                    pending.future.set_exception(exc)
        finally:
            async with self._lock:
                for pending in batch_pendings:
                    request_id = pending.request.request_id
                    self._active.pop(request_id, None)
                    self._executions.pop(request_id, None)
                self._dispatch_locked()
                self._update_drained_locked()
                self._capacity_changed.set()

    async def submit(self, request: InferenceRequest) -> InferenceResult:
        if request.precomputed_output is not None:
            return InferenceResult(
                request_id=request.request_id,
                output=request.precomputed_output,
            )
        loop = asyncio.get_running_loop()
        future: asyncio.Future[InferenceResult] = loop.create_future()
        pending = _PendingRequest(
            request=request,
            future=future,
            enqueued_at=time.monotonic(),
        )
        async with self._lock:
            if not self._accepting:
                raise BrokerDrainingError("inference broker is draining")
            if self._contains_request_id(request.request_id):
                raise DuplicateInferenceRequestError(request.request_id)
            self._pending.append(pending)
            self._drained.clear()
            self._dispatch_locked()

        try:
            if request.deadline_seconds is None:
                return await future
            return await asyncio.wait_for(
                asyncio.shield(future),
                timeout=request.deadline_seconds,
            )
        except asyncio.CancelledError:
            await self._abort_bounded(request.request_id)
            raise
        except asyncio.TimeoutError as exc:
            await self._abort_bounded(request.request_id)
            raise InferenceRequestTimeout(
                f"inference request {request.request_id} exceeded "
                f"{request.deadline_seconds}s"
            ) from exc

    async def _abort_bounded(self, request_id: str) -> None:
        """Best-effort remote abort without extending the request deadline."""
        try:
            await asyncio.wait_for(
                self.abort(request_id),
                timeout=self._abort_timeout_seconds,
            )
        except asyncio.TimeoutError:
            async with self._lock:
                execution = self._executions.get(request_id)
                if execution is not None and not execution.done():
                    execution.cancel()

    async def abort(self, request_id: str) -> None:
        active = False
        async with self._lock:
            if request_id in self._aborting:
                return
            for index, pending in enumerate(self._pending):
                if pending.request.request_id == request_id:
                    self._pending.pop(index)
                    if not pending.future.done():
                        pending.future.cancel()
                    self._update_drained_locked()
                    return
            pending = self._active.get(request_id)
            if pending is not None:
                active = True
                self._aborting.add(request_id)
                if not pending.future.done():
                    pending.future.cancel()
        if active:
            try:
                await self._backend.abort(request_id)
            finally:
                async with self._lock:
                    self._aborting.discard(request_id)

    async def drain(self, timeout_seconds: float | None = None) -> None:
        async with self._lock:
            self._accepting = False
            self._capacity_changed.set()
            self._update_drained_locked()
        if timeout_seconds is None:
            await self._drained.wait()
            return
        try:
            await asyncio.wait_for(self._drained.wait(), timeout_seconds)
        except asyncio.TimeoutError:
            await self._abort_all(timeout_seconds)

    async def shutdown(self, timeout_seconds: float | None = None) -> None:
        await self.drain(timeout_seconds=timeout_seconds)
        try:
            if timeout_seconds is None:
                await self._backend.shutdown()
            else:
                await asyncio.wait_for(
                    self._backend.shutdown(),
                    timeout=timeout_seconds,
                )
        except asyncio.TimeoutError as exc:
            raise InferenceShutdownTimeout(
                f"inference backend shutdown exceeded {timeout_seconds}s"
            ) from exc

    def _contains_request_id(self, request_id: str) -> bool:
        return request_id in self._active or any(
            pending.request.request_id == request_id
            for pending in self._pending
        )

    def _dispatch_locked(self) -> None:
        while (
            self._pending
            and len(self._active) < self._max_inflight_requests
        ):
            pending = self._pop_next_pending()
            request_id = pending.request.request_id
            self._active[request_id] = pending
            task = asyncio.create_task(
                self._execute(pending),
                name=f"inference:{request_id}",
            )
            self._executions[request_id] = task

    def _pop_next_pending(self) -> _PendingRequest:
        now = time.monotonic()
        starved = [
            pending
            for pending in self._pending
            if now - pending.enqueued_at >= self._starvation_timeout_seconds
        ]
        if starved:
            selected = min(starved, key=lambda pending: pending.enqueued_at)
        else:
            selected = min(
                self._pending,
                key=lambda pending: (
                    self._priorities[pending.request.kind],
                    pending.enqueued_at,
                ),
            )
        self._pending.remove(selected)
        return selected

    async def _execute(self, pending: _PendingRequest) -> None:
        request_id = pending.request.request_id
        try:
            result = await self._backend.generate(pending.request)
            if result.request_id != request_id:
                raise InferenceRoutingError(
                    f"backend returned {result.request_id!r} for {request_id!r}"
                )
            if not pending.future.done():
                pending.future.set_result(result)
        except Exception as exc:
            if not pending.future.done():
                pending.future.set_exception(exc)
        finally:
            async with self._lock:
                self._active.pop(request_id, None)
                self._executions.pop(request_id, None)
                self._dispatch_locked()
                self._update_drained_locked()
                self._capacity_changed.set()

    async def _abort_all(self, timeout_seconds: float) -> None:
        async with self._lock:
            pending = list(self._pending)
            self._pending.clear()
            active_ids = list(self._active)
            self._aborting.update(active_ids)
            executions = list(
                dict.fromkeys(
                    self._executions[item]
                    for item in active_ids
                    if item in self._executions
                )
            )
            for item in pending:
                if not item.future.done():
                    item.future.cancel()
            for item in self._active.values():
                if not item.future.done():
                    item.future.cancel()
            self._update_drained_locked()
        aborts = [asyncio.create_task(self._backend.abort(item)) for item in active_ids]
        still_running: set[asyncio.Task] = set()
        if aborts:
            _, still_running = await asyncio.wait(aborts, timeout=timeout_seconds)
            for task in still_running:
                task.cancel()
        async with self._lock:
            self._aborting.difference_update(active_ids)
        for task in executions:
            if not task.done():
                task.cancel()
        stubborn_executions: set[asyncio.Task] = set()
        if executions:
            _, stubborn_executions = await asyncio.wait(
                executions,
                timeout=timeout_seconds,
            )
        if still_running or stubborn_executions:
            raise InferenceDrainTimeout(
                "inference drain could not stop requests: "
                + ", ".join(active_ids)
            )
        await self._drained.wait()

    def _update_drained_locked(self) -> None:
        if not self._pending and not self._active:
            self._drained.set()
        else:
            self._drained.clear()
