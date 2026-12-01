"""Agent-owned access to shared or standalone asynchronous vLLM inference."""

from __future__ import annotations

import asyncio
from concurrent.futures import Future
import itertools
import threading
from typing import Any, Callable, Mapping, Sequence, Union

from muse.configuration import get_model_runtime_config

from muse.rollout_runtime.contracts import InferenceKind
from muse.rollout_runtime.inference import (
    InferenceBackend,
    InferenceBroker,
    InferenceRequest,
)
from muse.rollout_runtime.runtime_config import AsyncRolloutRuntimeConfig
from muse.type_contracts import (
    AwaitableInferenceRef,
    ChatMessage,
    ConfigMapping,
    InferenceBridgeRef,
    InferenceOutputRef,
    InferenceOptionValue,
    InferenceResultRef,
    MUSEAgentRef,
    PromptRef,
    RequestMetadata,
    SamplingParamsRef,
)


AgentMessageInput = Union[
    Any,
    ChatMessage,
    Sequence[ChatMessage],
    Sequence[Sequence[ChatMessage]],
]
ChoiceInput = Union[Any, Sequence[str], Sequence[Sequence[str]]]


def _require_sync_context() -> None:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return
    raise RuntimeError(
        "synchronous Agent inference cannot run inside an async event loop; "
        "await async_generate instead"
    )


class SyncAgentInferenceAdapter:
    """Bridge a legacy synchronous state machine to Agent async methods.

    This adapter is intentionally internal.  It prevents compatibility code
    from calling Agent's deployment-facing synchronous API while still letting
    a worker thread submit requests to the shared async Broker.
    """

    def __init__(self, agent: MUSEAgentRef) -> None:
        self.agent = agent
        self.runtime = agent.inference_runtime

    def inference(
        self,
        messages: AgentMessageInput,
        sampling_params: SamplingParamsRef = None,
        **kwargs: InferenceOptionValue,
    ) -> InferenceResultRef:
        return self.runtime.run_sync(
            self.agent.async_inference(
                messages,
                sampling_params=sampling_params,
                **kwargs,
            )
        )

    def batch_inference(
        self,
        messages: AgentMessageInput,
        sampling_params: SamplingParamsRef = None,
        **kwargs: InferenceOptionValue,
    ) -> InferenceResultRef:
        return self.runtime.run_sync(
            self.agent.async_batch_inference(
                messages,
                sampling_params=sampling_params,
                **kwargs,
            )
        )

    def batch_choice_logprobs(
        self,
        messages: AgentMessageInput,
        choices: ChoiceInput,
        sampling_params: SamplingParamsRef = None,
        assistant_prefill: str | None = None,
    ) -> InferenceResultRef:
        return self.runtime.run_sync(
            self.agent.async_batch_choice_logprobs(
                messages,
                choices=choices,
                sampling_params=sampling_params,
                assistant_prefill=assistant_prefill,
            )
        )


class _AsyncLoopThread:
    def __init__(self) -> None:
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(
            target=self._run,
            name="muse-agent-inference-loop",
            daemon=True,
        )
        self.thread.start()

    def _run(self) -> None:
        asyncio.set_event_loop(self.loop)
        try:
            self.loop.run_forever()
        finally:
            self.loop.close()

    def submit(
        self,
        coroutine: AwaitableInferenceRef,
    ) -> Future[InferenceResultRef]:
        return asyncio.run_coroutine_threadsafe(coroutine, self.loop)

    def close(self) -> None:
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.thread.join(timeout=5)


class StandaloneAsyncVLLMRuntime:
    """Lazy InferenceBroker + AsyncLLMEngine for standalone Agent use."""

    def __init__(
        self,
        config: ConfigMapping,
        *,
        backend_factory: Callable[[ConfigMapping], InferenceBackend] | None = None,
    ) -> None:
        self.config = dict(config)
        self.runtime_config = AsyncRolloutRuntimeConfig.from_config(config)
        if backend_factory is None:
            from muse.rollout_runtime.vllm_backend import VLLMAsyncBackend

            backend_factory = VLLMAsyncBackend.from_config
        self._backend_factory = backend_factory
        self._loop = _AsyncLoopThread()
        self._broker: InferenceBroker | None = None
        self._ids = itertools.count()
        self._closed = False

    async def _ensure_broker(self) -> InferenceBroker:
        if self._broker is None:
            agent_config = dict(self.config.get("agent", {}))
            runtime_cfg = get_model_runtime_config(self.config)
            rollout_cfg = self.config.get("training", {}).get("rollout", {})
            if not isinstance(rollout_cfg, Mapping):
                rollout_cfg = {}
            agent_config["max_num_seqs"] = self.runtime_config.vllm_max_num_seqs
            agent_config["max_model_len"] = int(
                runtime_cfg.get(
                    "max_model_len", agent_config.get("max_model_len", 32768)
                )
            )
            max_batched_tokens = runtime_cfg.get(
                "max_num_batched_tokens",
                agent_config.get(
                    "max_num_batched_tokens",
                    rollout_cfg.get("max_num_batched_tokens"),
                ),
            )
            if max_batched_tokens is not None:
                agent_config["max_num_batched_tokens"] = int(max_batched_tokens)
            enforce_eager = runtime_cfg.get(
                "enforce_eager",
                agent_config.get(
                    "enforce_eager",
                    rollout_cfg.get("enforce_eager"),
                ),
            )
            if enforce_eager is not None:
                agent_config["enforce_eager"] = bool(enforce_eager)
            self._broker = InferenceBroker(
                self._backend_factory(agent_config),
                max_inflight_requests=self.runtime_config.max_inflight_requests,
            )
        return self._broker

    async def _submit_request(
        self,
        request: InferenceRequest,
    ) -> InferenceOutputRef:
        broker = await self._ensure_broker()
        result = await broker.submit(request)
        return result.output

    def _build_requests(
        self,
        prompts: Sequence[PromptRef],
        sampling_params: SamplingParamsRef,
        kind: InferenceKind,
        metadata: Sequence[RequestMetadata] | None,
    ) -> list[InferenceRequest]:
        if isinstance(prompts, (str, bytes, bytearray)):
            raise TypeError("prompts must be a batch of prompts, not a string")
        request_metadata = (
            [{} for _ in prompts] if metadata is None else list(metadata)
        )
        if len(request_metadata) != len(prompts):
            raise ValueError("metadata length must match prompts length")
        return [
            InferenceRequest(
                request_id=f"agent:{next(self._ids)}",
                rollout_uid=f"agent:{index}",
                kind=kind,
                prompt=prompt,
                sampling_params=sampling_params,
                deadline_seconds=self.runtime_config.inference_timeout_seconds,
                metadata=request_metadata[index],
            )
            for index, prompt in enumerate(prompts)
        ]

    async def _await_owner(
        self,
        coroutine: AwaitableInferenceRef,
    ) -> InferenceResultRef:
        if asyncio.get_running_loop() is self._loop.loop:
            return await coroutine
        owner_future = self._loop.submit(coroutine)
        try:
            return await asyncio.wrap_future(owner_future)
        except asyncio.CancelledError:
            owner_future.cancel()
            raise

    async def async_generate(
        self,
        prompts: Sequence[PromptRef],
        sampling_params: SamplingParamsRef,
        *,
        kind: InferenceKind = InferenceKind.SUPERVISION_GENERATION,
        metadata: Sequence[RequestMetadata] | None = None,
    ) -> list[InferenceOutputRef]:
        if self._closed:
            raise RuntimeError("standalone Agent inference runtime is closed")
        ordered: list[InferenceOutputRef] = [None] * len(prompts)
        async for index, output in self.iter_completed(
            prompts,
            sampling_params,
            kind=kind,
            metadata=metadata,
        ):
            ordered[index] = output
        return ordered

    async def iter_completed(
        self,
        prompts: Sequence[PromptRef],
        sampling_params: SamplingParamsRef,
        *,
        kind: InferenceKind = InferenceKind.SUPERVISION_GENERATION,
        metadata: Sequence[RequestMetadata] | None = None,
    ):
        if self._closed:
            raise RuntimeError("standalone Agent inference runtime is closed")
        requests = self._build_requests(
            prompts,
            sampling_params,
            InferenceKind(kind),
            metadata,
        )

        async def submit_one(index: int, request: InferenceRequest):
            output = await self._await_owner(self._submit_request(request))
            return index, output

        tasks = [
            asyncio.create_task(submit_one(index, request))
            for index, request in enumerate(requests)
        ]
        try:
            for completed in asyncio.as_completed(tasks):
                yield await completed
        finally:
            for task in tasks:
                if not task.done():
                    task.cancel()
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)

    def generate(
        self,
        prompts: Sequence[PromptRef],
        sampling_params: SamplingParamsRef,
        *,
        kind: InferenceKind = InferenceKind.SUPERVISION_GENERATION,
        metadata: Sequence[RequestMetadata] | None = None,
    ) -> list[InferenceOutputRef]:
        _require_sync_context()
        if self._closed:
            raise RuntimeError("standalone Agent inference runtime is closed")
        return self._loop.submit(
            self.async_generate(
                prompts,
                sampling_params,
                kind=InferenceKind(kind),
                metadata=metadata,
            )
        ).result()

    def run_sync(self, coroutine: AwaitableInferenceRef) -> InferenceResultRef:
        _require_sync_context()
        if self._closed:
            raise RuntimeError("standalone Agent inference runtime is closed")
        return self._loop.submit(coroutine).result()

    def offload(self) -> None:
        if self._broker is None:
            return
        broker = self._broker
        self._broker = None
        self._loop.submit(
            broker.shutdown(
                timeout_seconds=self.runtime_config.inference_timeout_seconds
            )
        ).result(timeout=self.runtime_config.inference_timeout_seconds * 3)

    def reload(self, model_path: str | None = None) -> None:
        if model_path is not None:
            self.config.setdefault("agent", {})["model_path"] = str(model_path)
        self.offload()

    def close(self) -> None:
        if self._closed:
            return
        try:
            self.offload()
        finally:
            self._closed = True
            self._loop.close()


class AgentInferenceRuntime:
    """Select an Engine-owned shared bridge or a lazy standalone runtime."""

    def __init__(
        self,
        *,
        standalone_factory: Callable[[], InferenceBridgeRef],
    ) -> None:
        self._standalone_factory = standalone_factory
        self._bridge: InferenceBridgeRef | None = None
        self._owns_bridge = False

    def attach_bridge(self, bridge: InferenceBridgeRef) -> None:
        if self._owns_bridge and self._bridge is not None:
            self._bridge.close()
        self._bridge = bridge
        self._owns_bridge = False

    def _ensure_bridge(self) -> InferenceBridgeRef:
        if self._bridge is None:
            self._bridge = self._standalone_factory()
            self._owns_bridge = True
        return self._bridge

    def generate(
        self,
        prompts: Sequence[PromptRef],
        sampling_params: SamplingParamsRef,
        **options: InferenceOptionValue,
    ) -> list[InferenceOutputRef]:
        _require_sync_context()
        return self._ensure_bridge().generate(
            prompts,
            sampling_params,
            **options,
        )

    async def async_generate(
        self,
        prompts: Sequence[PromptRef],
        sampling_params: SamplingParamsRef,
        **options: InferenceOptionValue,
    ) -> list[InferenceOutputRef]:
        return await self._ensure_bridge().async_generate(
            prompts,
            sampling_params,
            **options,
        )

    async def iter_completed(
        self,
        prompts: Sequence[PromptRef],
        sampling_params: SamplingParamsRef,
        **options: InferenceOptionValue,
    ):
        async for item in self._ensure_bridge().iter_completed(
            prompts,
            sampling_params,
            **options,
        ):
            yield item

    def run_sync(self, coroutine: AwaitableInferenceRef) -> InferenceResultRef:
        _require_sync_context()
        return self._ensure_bridge().run_sync(coroutine)

    def offload(self) -> None:
        if self._bridge is not None:
            self._bridge.offload()

    def reload(self, model_path: str | None = None) -> None:
        if self._bridge is not None:
            self._bridge.reload(model_path)

    def close(self) -> None:
        if self._owns_bridge and self._bridge is not None:
            self._bridge.close()
        self._bridge = None
        self._owns_bridge = False
