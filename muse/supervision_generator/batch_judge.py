from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence


class JudgeOutput(str):
    """Text-compatible inference output retaining a per-request failure."""

    error: Optional[str]

    def __new__(cls, text: str = "", *, error: Optional[str] = None):
        result = super().__new__(cls, text)
        result.error = error
        return result


@dataclass(frozen=True)
class JudgeRequest:
    request_id: str
    messages: List[Dict[str, str]]
    parser: Callable[[str], Any]
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class JudgeResult:
    request_id: str
    raw_output: str
    parsed: Any = None
    error: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


class BatchJudgeRunner:
    """Run independent judge prompts in batches with deterministic OOM backoff."""

    _OOM_MARKERS = (
        "cuda out of memory",
        "out of memory",
        "kv cache",
        "no available memory",
    )

    def __init__(
        self,
        batch_inference_fn: Callable[..., List[str]],
        *,
        min_batch_size: int = 1,
        oom_backoff: bool = True,
    ) -> None:
        if min_batch_size < 1:
            raise ValueError("min_batch_size must be >= 1")
        self.batch_inference_fn = batch_inference_fn
        self.min_batch_size = min_batch_size
        self.oom_backoff = oom_backoff
        self.metrics: Dict[str, Any] = {
            "request_count": 0,
            "batch_count": 0,
            "oom_backoff_count": 0,
            "parse_failure_count": 0,
            "inference_failure_count": 0,
            "min_effective_batch_size": None,
            "elapsed_seconds": 0.0,
        }

    @classmethod
    def _is_oom(cls, exc: BaseException) -> bool:
        message = str(exc).lower()
        return any(marker in message for marker in cls._OOM_MARKERS)

    def run(
        self,
        requests: Sequence[JudgeRequest],
        *,
        sampling_params: Any,
        batch_size: int,
        enable_thinking: bool = False,
        progress_desc: Optional[str] = None,
    ) -> List[JudgeResult]:
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        request_ids = [request.request_id for request in requests]
        if len(request_ids) != len(set(request_ids)):
            raise ValueError("JudgeRequest.request_id must be unique")

        started = time.perf_counter()
        progress_owner = getattr(
            self.batch_inference_fn,
            "__self__",
            self.batch_inference_fn,
        )
        begin_progress = getattr(progress_owner, "begin_progress", None)
        advance_progress = getattr(progress_owner, "advance_progress", None)
        if progress_desc and callable(begin_progress):
            begin_progress(progress_desc, len(requests), "judge")

        def mark_finished(amount: int) -> None:
            if progress_desc and callable(advance_progress):
                advance_progress(amount)

        self.metrics["request_count"] += len(requests)
        results: List[JudgeResult] = []
        cursor = 0
        current_batch_size = max(self.min_batch_size, batch_size)
        while cursor < len(requests):
            chunk = list(requests[cursor : cursor + current_batch_size])
            try:
                outputs = self.batch_inference_fn(
                    [request.messages for request in chunk],
                    sampling_params=sampling_params,
                    enable_thinking=enable_thinking,
                )
            except Exception as exc:
                if (
                    self.oom_backoff
                    and self._is_oom(exc)
                    and current_batch_size > self.min_batch_size
                ):
                    self.metrics["oom_backoff_count"] += 1
                    current_batch_size = max(
                        self.min_batch_size, current_batch_size // 2
                    )
                    continue
                self.metrics["inference_failure_count"] += len(chunk)
                results.extend(
                    JudgeResult(
                        request_id=request.request_id,
                        raw_output="",
                        error=f"inference_failed: {exc}",
                        metadata=request.metadata,
                    )
                    for request in chunk
                )
                cursor += len(chunk)
                mark_finished(len(chunk))
                continue

            self.metrics["batch_count"] += 1
            effective = len(chunk)
            previous_min = self.metrics["min_effective_batch_size"]
            self.metrics["min_effective_batch_size"] = (
                effective
                if previous_min is None
                else min(previous_min, effective)
            )
            output_list = outputs if isinstance(outputs, list) else []
            for index, request in enumerate(chunk):
                if index >= len(output_list):
                    self.metrics["inference_failure_count"] += 1
                    results.append(
                        JudgeResult(
                            request_id=request.request_id,
                            raw_output="",
                            error="missing_output",
                            metadata=request.metadata,
                        )
                    )
                    continue
                output = output_list[index]
                if isinstance(output, JudgeOutput) and output.error is not None:
                    self.metrics["inference_failure_count"] += 1
                    results.append(
                        JudgeResult(
                            request_id=request.request_id,
                            raw_output=str(output),
                            error=output.error,
                            metadata=request.metadata,
                        )
                    )
                    continue
                raw_output = str(output or "")
                try:
                    parsed = request.parser(raw_output)
                    if parsed is None:
                        raise ValueError("parser returned None")
                    results.append(
                        JudgeResult(
                            request_id=request.request_id,
                            raw_output=raw_output,
                            parsed=parsed,
                            metadata=request.metadata,
                        )
                    )
                except Exception as exc:
                    self.metrics["parse_failure_count"] += 1
                    results.append(
                        JudgeResult(
                            request_id=request.request_id,
                            raw_output=raw_output,
                            error=f"parse_failed: {exc}",
                            metadata=request.metadata,
                        )
                    )
            cursor += len(chunk)
            mark_finished(len(chunk))
        self.metrics["elapsed_seconds"] += time.perf_counter() - started
        return results

    def metrics_snapshot(self) -> Dict[str, Any]:
        snapshot = dict(self.metrics)
        elapsed = float(snapshot["elapsed_seconds"])
        snapshot["requests_per_second"] = (
            float(snapshot["request_count"]) / elapsed if elapsed > 0 else 0.0
        )
        return snapshot
