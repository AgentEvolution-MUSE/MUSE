"""vLLM 0.17.1 asynchronous inference backend.

The vLLM import is deliberately delayed until ``from_config`` so the generic
rollout runtime remains importable on CPU-only development machines.
"""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import Mapping, Sequence
from typing import Any

from muse.rollout_runtime.contracts import InferenceKind
from muse.rollout_runtime.choice_logprobs import add_choice_logprob
from muse.rollout_runtime.inference import InferenceRequest, InferenceResult
from muse.rollout_runtime.generation_details import generation_details
from muse.rollout_runtime.prompt_builder import normalize_token_ids


class VLLMDependencyError(RuntimeError):
    pass


class VLLMIncompleteOutputError(RuntimeError):
    pass


class VLLMAsyncBackend:
    def __init__(self, engine: Any) -> None:
        self._engine = engine

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> "VLLMAsyncBackend":
        try:
            from vllm import AsyncEngineArgs, AsyncLLMEngine
        except (ImportError, ModuleNotFoundError) as exc:
            raise VLLMDependencyError(
                "vLLM 0.17.1 is required for the vllm_async backend"
            ) from exc

        model = config.get("model") or config.get("model_path")
        if not model:
            raise ValueError("vLLM async config requires model or model_path")
        engine_kwargs: dict[str, Any] = {
            "model": str(model),
            "tensor_parallel_size": int(config.get("tensor_parallel_size", 1)),
            "trust_remote_code": bool(config.get("trust_remote_code", True)),
            "gpu_memory_utilization": float(
                config.get("gpu_memory_utilization", config.get("gpu_util", 0.85))
            ),
            "max_num_seqs": int(config.get("max_num_seqs", 64)),
            "max_model_len": int(config.get("max_model_len", 32768)),
            "enable_prefix_caching": bool(config.get("enable_prefix_caching", True)),
            "disable_log_stats": bool(config.get("disable_log_stats", True)),
            "disable_custom_all_reduce": bool(
                config.get("disable_custom_all_reduce", True)
            ),
            "enforce_eager": bool(config.get("enforce_eager", False)),
            "scheduling_policy": str(
                config.get("scheduling_policy", "priority")
            ),
            "async_scheduling": bool(config.get("async_scheduling", True)),
        }
        if config.get("max_num_batched_tokens") is not None:
            engine_kwargs["max_num_batched_tokens"] = int(
                config["max_num_batched_tokens"]
            )
        engine_args = AsyncEngineArgs(**engine_kwargs)
        return cls(AsyncLLMEngine.from_engine_args(engine_args))

    async def generate(self, request: InferenceRequest) -> InferenceResult:
        prompt = self._normalize_prompt(request.prompt)
        sampling_params = request.sampling_params
        priority = int(
            request.metadata.get("priority", 0)
        )
        stream = self._engine.generate(
            prompt,
            sampling_params,
            request.request_id,
            priority=priority,
        )
        if inspect.isawaitable(stream):
            stream = await stream

        final_output = None
        async for output in stream:
            if str(getattr(output, "request_id", "")) != request.request_id:
                raise RuntimeError(
                    f"vLLM returned request {getattr(output, 'request_id', None)!r} "
                    f"for {request.request_id!r}"
                )
            if bool(getattr(output, "finished", False)):
                final_output = output

        if final_output is None:
            raise VLLMIncompleteOutputError(
                f"vLLM request {request.request_id} ended without finished output"
            )
        completions = getattr(final_output, "outputs", None)
        if not completions:
            raise VLLMIncompleteOutputError(
                f"vLLM request {request.request_id} returned no completion"
            )
        output: Any = getattr(completions[0], "text", "")
        choice_token_labels = request.metadata.get("choice_token_labels")
        if request.kind is InferenceKind.LOGPROB and choice_token_labels:
            token_logprobs = getattr(completions[0], "logprobs", None) or []
            first_token = token_logprobs[0] if token_logprobs else {}
            output = {}
            for raw_token_id, logprob_value in first_token.items():
                token_id = int(raw_token_id)
                label = choice_token_labels.get(token_id)
                if label is None:
                    label = choice_token_labels.get(str(token_id))
                if label is None:
                    continue
                score = getattr(logprob_value, "logprob", logprob_value)
                add_choice_logprob(output, str(label), score)
        elif request.metadata.get("return_generation_details"):
            output = generation_details(output, completions[0])
        return InferenceResult(
            request_id=request.request_id,
            output=output,
            raw_output=(final_output),
        )

    async def abort(self, request_id: str) -> None:
        result = self._engine.abort(request_id)
        if inspect.isawaitable(result):
            await result

    async def shutdown(self) -> None:
        shutdown = self._engine.shutdown
        if inspect.iscoroutinefunction(shutdown):
            result = await shutdown()
        else:
            result = await asyncio.to_thread(shutdown)
        if inspect.isawaitable(result):
            await result

    @staticmethod
    def _normalize_prompt(prompt: Any) -> Any:
        if isinstance(prompt, str):
            return prompt
        if isinstance(prompt, Mapping):
            if not ({"prompt_token_ids", "input_ids"} & set(prompt)):
                return prompt
            normalized = dict(prompt)
            normalized.pop("input_ids", None)
            normalized["prompt_token_ids"] = list(normalize_token_ids(prompt))
            return normalized
        if isinstance(prompt, Sequence) and not isinstance(
            prompt,
            (str, bytes, bytearray),
        ):
            return {"prompt_token_ids": list(normalize_token_ids(prompt))}
        raise TypeError(
            "vLLM async prompt must be text, a prompt mapping, or integer token IDs"
        )
