"""Independent asynchronous execution for SG judge requests."""

from __future__ import annotations

import time
from typing import Sequence

from muse.supervision_generator.batch_judge import JudgeRequest, JudgeResult
from muse.supervision_generator.inference_port import SupervisionInferencePort
from muse.supervision_generator.inference_port import SupervisionGenerationRequest
from muse.type_contracts import SamplingParamsRef


class AsyncJudgeRunner:
    """Submit each judge request separately and parse it when completed."""

    def __init__(self, inference: SupervisionInferencePort) -> None:
        self.inference = inference
        self.metrics: dict[str, object] = {
            "request_count": 0,
            "batch_count": 0,
            "oom_backoff_count": 0,
            "parse_failure_count": 0,
            "inference_failure_count": 0,
            "min_effective_batch_size": None,
            "elapsed_seconds": 0.0,
        }

    async def run(
        self,
        requests: Sequence[JudgeRequest],
        *,
        sampling_params: SamplingParamsRef,
        enable_thinking: bool = False,
    ) -> list[JudgeResult]:
        request_ids = [request.request_id for request in requests]
        if len(request_ids) != len(set(request_ids)):
            raise ValueError("JudgeRequest.request_id must be unique")
        started = time.perf_counter()
        self.metrics["request_count"] = int(
            self.metrics["request_count"]
        ) + len(requests)
        self.metrics["batch_count"] = int(self.metrics["batch_count"]) + len(
            requests
        )
        if requests:
            self.metrics["min_effective_batch_size"] = 1

        def parse_one(index: int, raw_output: str) -> JudgeResult:
            request = requests[index]
            try:
                parsed = request.parser(raw_output)
                if parsed is None:
                    raise ValueError("parser returned None")
                result = JudgeResult(
                    request_id=request.request_id,
                    raw_output=raw_output,
                    parsed=parsed,
                    metadata=request.metadata,
                )
            except Exception as error:
                self.metrics["parse_failure_count"] = int(
                    self.metrics["parse_failure_count"]
                ) + 1
                result = JudgeResult(
                    request_id=request.request_id,
                    raw_output=raw_output,
                    error=f"parse_failed: {error}",
                    metadata=request.metadata,
                )
            return result

        inference_requests = [
            SupervisionGenerationRequest(
                messages=request.messages,
                sampling_params=sampling_params,
                options={"enable_thinking": enable_thinking},
            )
            for request in requests
        ]
        ordered: list[JudgeResult | None] = [None] * len(requests)
        try:
            async for index, raw_output in self.inference.iter_completed(
                inference_requests
            ):
                ordered[index] = parse_one(index, str(raw_output or ""))
        except Exception as error:
            # The port normally isolates individual Broker requests. If its
            # completion stream itself fails, retain already completed results
            # and mark only unresolved requests as inference failures.
            for index, result in enumerate(ordered):
                if result is not None:
                    continue
                request = requests[index]
                ordered[index] = JudgeResult(
                    request_id=request.request_id,
                    raw_output="",
                    error=f"inference_failed: {error}",
                    metadata=request.metadata,
                )
                self.metrics["inference_failure_count"] = int(
                    self.metrics["inference_failure_count"]
                ) + 1
        finally:
            self.metrics["elapsed_seconds"] = float(
                self.metrics["elapsed_seconds"]
            ) + (time.perf_counter() - started)
        return [result for result in ordered if result is not None]

    def metrics_snapshot(self) -> dict[str, object]:
        snapshot = dict(self.metrics)
        elapsed = float(snapshot["elapsed_seconds"])
        snapshot["requests_per_second"] = (
            float(snapshot["request_count"]) / elapsed if elapsed > 0 else 0.0
        )
        return snapshot
