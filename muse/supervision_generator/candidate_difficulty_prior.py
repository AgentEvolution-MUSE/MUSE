from __future__ import annotations

import asyncio
import json
from statistics import mean
from typing import Any, Callable, Dict, Sequence

from vllm import SamplingParams

from muse.legacy.schema.task import TaskObjective
from muse.supervision_generator.batch_judge import BatchJudgeRunner, JudgeRequest
from muse.supervision_generator.prompts import QUERY_DIFFICULTY_PRIOR_SYSTEM_PROMPT


_FEATURES = (
    "hidden_runtime_information",
    "cross_app_dynamic_dependency",
    "aggregation_or_computation",
    "conditional_reasoning",
    "procedural_leakage",
    "fixed_answer_hint",
    "estimated_independent_difficulty",
)


def _parse_prior(raw_text: str) -> Dict[str, int]:
    payload = json.loads(str(raw_text or "").strip())
    if not isinstance(payload, dict) or set(payload) != set(_FEATURES):
        raise ValueError("invalid_contract_fields")
    parsed: Dict[str, int] = {}
    for field in _FEATURES:
        value = payload[field]
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"invalid_{field}")
        if value not in {0, 1, 2}:
            raise ValueError(f"out_of_range_{field}")
        parsed[field] = value
    return parsed


def _score_prior(features: Dict[str, int]) -> float:
    positive = (
        features["hidden_runtime_information"]
        + 1.25 * features["cross_app_dynamic_dependency"]
        + 0.75 * features["aggregation_or_computation"]
        + 0.50 * features["conditional_reasoning"]
        + features["estimated_independent_difficulty"]
    )
    penalty = (
        features["procedural_leakage"]
        + features["fixed_answer_hint"]
    )
    return max(0.0, min(1.0, (positive - penalty) / 9.0))


class QueryDifficultyPriorRunner:
    """Attach a non-filtering, query-only difficulty prior to candidates."""

    def __init__(self, *, batch_size: int = 32) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.batch_size = batch_size

    @staticmethod
    def _messages(query: str):
        return [
            {
                "role": "system",
                "content": QUERY_DIFFICULTY_PRIOR_SYSTEM_PROMPT,
            },
            {"role": "user", "content": f"Candidate Query:\n{query}"},
        ]

    def attach(
        self,
        candidates: Sequence[TaskObjective],
        batch_inference_fn: Callable,
    ) -> Dict[str, Any]:
        values = list(candidates)
        requests = [
            JudgeRequest(
                request_id=f"{index}:{candidate.task.task_id}",
                messages=self._messages(str(candidate.task.query or "")),
                parser=_parse_prior,
                metadata={"candidate_index": index},
            )
            for index, candidate in enumerate(values)
        ]
        runner = BatchJudgeRunner(
            batch_inference_fn,
            min_batch_size=1,
            oom_backoff=True,
        )
        results = runner.run(
            requests,
            sampling_params=SamplingParams(
                temperature=0.0,
                max_tokens=256,
                stop=["<|im_end|>"],
            ),
            batch_size=self.batch_size,
            enable_thinking=False,
        )
        scores = []
        for result in results:
            index = int(result.metadata["candidate_index"])
            candidate = values[index]
            features = (
                dict(result.parsed)
                if isinstance(result.parsed, dict)
                else {field: 0 for field in _FEATURES}
            )
            score = _score_prior(features)
            metadata = dict(candidate.task.metadata or {})
            metadata["query_difficulty_prior"] = {
                **features,
                "score": score,
                "error": result.error,
            }
            candidate.task.metadata = metadata
            scores.append(score)

        metrics = runner.metrics_snapshot()
        return {
            "enabled": True,
            "candidate_count": len(values),
            "mean_score": mean(scores) if scores else 0.0,
            "min_score": min(scores) if scores else 0.0,
            "max_score": max(scores) if scores else 0.0,
            **metrics,
        }

    async def async_attach(
        self,
        candidates: Sequence[TaskObjective],
        inference,
    ) -> Dict[str, Any]:
        """Attach priors through independent async Broker requests."""
        values = list(candidates)
        sampling_params = SamplingParams(
            temperature=0.0,
            max_tokens=256,
            stop=["<|im_end|>"],
        )

        async def classify(index: int, candidate: TaskObjective):
            try:
                raw = await inference.generate(
                    self._messages(str(candidate.task.query or "")),
                    sampling_params=sampling_params,
                    enable_thinking=False,
                )
                return index, _parse_prior(raw), None
            except Exception as error:
                return index, {field: 0 for field in _FEATURES}, type(error).__name__

        pending = [
            asyncio.create_task(classify(index, candidate))
            for index, candidate in enumerate(values)
        ]
        ordered = [None] * len(values)
        try:
            for completed in asyncio.as_completed(pending):
                index, features, error = await completed
                ordered[index] = (features, error)
        finally:
            for task in pending:
                if not task.done():
                    task.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)

        scores = []
        error_count = 0
        for candidate, result in zip(values, ordered):
            features, error = result or ({field: 0 for field in _FEATURES}, "missing_result")
            score = _score_prior(features)
            metadata = dict(candidate.task.metadata or {})
            metadata["query_difficulty_prior"] = {
                **features,
                "score": score,
                "error": error,
            }
            candidate.task.metadata = metadata
            scores.append(score)
            error_count += int(error is not None)

        return {
            "enabled": True,
            "candidate_count": len(values),
            "mean_score": mean(scores) if scores else 0.0,
            "min_score": min(scores) if scores else 0.0,
            "max_score": max(scores) if scores else 0.0,
            "request_count": len(values),
            "valid_count": len(values) - error_count,
            "error_count": error_count,
        }
