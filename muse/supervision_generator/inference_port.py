"""Native asynchronous inference boundary for Supervision Generation."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import AsyncIterator, Mapping, Sequence

from muse.type_contracts import (
    ChatMessage,
    InferenceOptionValue,
    MUSEAgentRef,
    SamplingParamsRef,
)


@dataclass(frozen=True)
class SupervisionGenerationRequest:
    """One logical SG request submitted independently to the Broker."""

    messages: Sequence[ChatMessage]
    sampling_params: SamplingParamsRef = None
    options: Mapping[str, InferenceOptionValue] = field(default_factory=dict)


class SupervisionInferencePort:
    """Expose only Agent's native async inference APIs to SG services."""

    def __init__(self, agent: MUSEAgentRef) -> None:
        self.agent = agent

    async def generate(
        self,
        messages: Sequence[ChatMessage],
        sampling_params: SamplingParamsRef = None,
        **options: InferenceOptionValue,
    ) -> str:
        result = await self.agent.async_inference(
            messages,
            sampling_params=sampling_params,
            **options,
        )
        return str(result or "")

    async def choice_logprobs(
        self,
        messages: Sequence[ChatMessage],
        *,
        choices: Sequence[str],
        sampling_params: SamplingParamsRef = None,
        assistant_prefill: str | None = None,
    ) -> dict[str, float]:
        results = await self.agent.async_batch_choice_logprobs(
            [list(messages)],
            list(choices),
            sampling_params=sampling_params,
            assistant_prefill=assistant_prefill,
        )
        if (
            not isinstance(results, list)
            or len(results) != 1
            or not isinstance(results[0], Mapping)
        ):
            return {}
        normalized: dict[str, float] = {}
        for label, value in results[0].items():
            try:
                normalized[str(label)] = float(value)
            except (TypeError, ValueError):
                return {}
        return normalized

    async def iter_completed(
        self,
        requests: Sequence[SupervisionGenerationRequest],
    ) -> AsyncIterator[tuple[int, str]]:
        async def run_one(
            index: int,
            request: SupervisionGenerationRequest,
        ) -> tuple[int, str]:
            output = await self.generate(
                request.messages,
                sampling_params=request.sampling_params,
                **dict(request.options),
            )
            return index, output

        tasks = [
            asyncio.create_task(run_one(index, request))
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
