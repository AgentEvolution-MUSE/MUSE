"""Rollout-facing outcome-judge prompt and parsing service.

This module is dependency-light: callers inject the SamplingParams factory so
importing judge contracts does not initialize vLLM.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
import re
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, TypeAlias, Union

from loguru import logger

from muse.supervision_generator.batch_judge import BatchJudgeRunner, JudgeOutput, JudgeRequest

from muse.supervision_generator.outcome_choice_judge import (
    OUTCOME_CHOICES,
    OutcomeChoiceConfig,
    OutcomeChoiceResult,
    build_outcome_choice_messages,
    score_outcome_choice_logprobs,
)
from muse.supervision_generator.supervision_generation_quality_config import (
    JudgeBatchingConfig,
)
from muse.supervision_generator.inference_port import SupervisionInferencePort
from muse.type_contracts import JsonValue, SamplingParamsRef


JudgeValue: TypeAlias = Union[
    Any,
    JsonValue,
    JudgeRequest,
    OutcomeChoiceResult,
]
JudgeRecord: TypeAlias = Dict[str, JudgeValue]
JudgeMapping: TypeAlias = Mapping[str, JudgeValue]


class OutcomeJudgeResult(tuple):
    """A compatible (success, score) pair with explicit judge validity."""

    judge_valid: bool
    judge_error: str | None

    def __new__(
        cls,
        success: bool,
        score: float,
        *,
        judge_valid: bool = True,
        judge_error: str | None = None,
    ):
        result = super().__new__(cls, (success, score))
        result.judge_valid = judge_valid
        result.judge_error = judge_error
        return result

    def __getnewargs__(self) -> tuple[bool, float]:
        return self[0], self[1]

    @classmethod
    def invalid(cls, error: str) -> "OutcomeJudgeResult":
        return cls(False, 0.0, judge_valid=False, judge_error=error)

    @classmethod
    def from_choice(cls, result: OutcomeChoiceResult | None) -> "OutcomeJudgeResult":
        if result is None or not result.valid:
            return cls.invalid("invalid_choice_logprobs")
        return cls(result.success, result.reward)


@dataclass(frozen=True)
class OutcomeJudgeSettings:
    use_extended_prompt: bool
    success_threshold: float
    judge_max_tokens: int
    direct_system_prompt: str
    extended_system_prompt: str
    extended_user_prompt: str
    choice: OutcomeChoiceConfig
    batching: JudgeBatchingConfig = field(default_factory=JudgeBatchingConfig)


class TaskOutcomeJudge:
    """Build and parse direct/choice outcome-judge requests."""

    def __init__(
        self,
        settings: OutcomeJudgeSettings,
        *,
        sampling_params_factory: Callable[..., SamplingParamsRef],
    ) -> None:
        self.settings = settings
        self._sampling_params_factory = sampling_params_factory
        self.last_choice_result: OutcomeChoiceResult | None = None
        self.last_choice_diagnostics: Dict[str, JudgeRecord] = {}
        self.last_batch_metrics: Dict[str, JudgeRecord] = {}

    @property
    def choice_config(self) -> OutcomeChoiceConfig:
        return self.settings.choice

    def choice_enabled(self) -> bool:
        return self.choice_config.method == "choice_logits"

    @staticmethod
    def messages_text(messages: Sequence[JudgeMapping]) -> str:
        return "\n".join(
            f"[{str(message.get('role', 'user')).upper()}] "
            f"{str(message.get('content', ''))}"
            for message in messages
            if isinstance(message, Mapping)
            and str(message.get("content", "")).strip()
        )

    def build_choice_judge_chat_messages(
        self,
        query: str,
        ground_truth: str,
        ground_truth_traj: Optional[List[JudgeRecord]],
        messages: List[JudgeRecord],
    ) -> tuple[List[Dict[str, str]], SamplingParamsRef]:
        chat_messages = build_outcome_choice_messages(
            query=query,
            ground_truth=ground_truth,
            ground_truth_traj=self.messages_text(ground_truth_traj or []),
            trajectory=self.messages_text(messages),
            assistant_prefill=self.choice_config.assistant_prefill,
        )
        return chat_messages, self._sampling_params_factory(
            temperature=0.0,
            max_tokens=1,
            logprobs=len(OUTCOME_CHOICES),
        )

    def build_judge_chat_messages(
        self,
        query: str,
        ground_truth: str,
        ground_truth_traj: Optional[List[JudgeRecord]],
        messages: List[JudgeRecord],
    ) -> tuple[List[Dict[str, str]], SamplingParamsRef]:
        conversation = self.messages_text(messages)
        reference_trajectory = self.messages_text(ground_truth_traj or [])
        if self.settings.use_extended_prompt:
            reference = ground_truth or "(empty)"
            if reference_trajectory.strip():
                reference += (
                    "\n\nReference trajectory:\n" + reference_trajectory
                )
            user_prompt = self.settings.extended_user_prompt.format(
                task=query or "(empty)",
                reference=reference,
                trajs=conversation or "(no conversation)",
            )
            system_prompt = self.settings.extended_system_prompt
        else:
            parts = [
                "You are given a task and the full conversation between the agent and the environment.",
                "",
                "Task (query):",
                query or "(empty)",
                "",
                "Reference solution (ground_truth, may be empty):",
                ground_truth or "(empty)",
                "",
                "Conversation:",
                conversation or "(no conversation)",
                "",
                "Now judge whether the agent successfully completed the task.",
                'Respond ONLY with a JSON object: {"success": true/false, "score": float between 0 and 1}.',
            ]
            if reference_trajectory.strip():
                insert_at = (
                    parts.index(
                        "",
                        parts.index(
                            "Reference solution (ground_truth, may be empty):"
                        )
                        + 1,
                    )
                    + 1
                )
                parts[insert_at:insert_at] = [
                    "Reference ground-truth trajectory (a high-quality successful example):",
                    reference_trajectory,
                    "",
                ]
            user_prompt = "\n".join(parts)
            system_prompt = self.settings.direct_system_prompt
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ], self._sampling_params_factory(
            temperature=0.0,
            max_tokens=self.settings.judge_max_tokens,
        )

    def parse_extended_judge_score(
        self,
        raw_text: str,
        success_threshold: float | None = None,
    ) -> tuple[bool, float] | None:
        if not raw_text:
            return None
        threshold = (
            self.settings.success_threshold
            if success_threshold is None
            else float(success_threshold)
        )

        def from_100(value: float) -> tuple[bool, float]:
            score = max(0.0, min(100.0, value)) / 100.0
            return score >= threshold, score

        reward_match = re.search(
            r"<reward>\s*([+-]?(?:100(?:\.0+)?|\d{1,2}(?:\.\d+)?))\s*</reward>",
            raw_text,
            re.IGNORECASE,
        )
        if reward_match:
            return from_100(float(reward_match.group(1)))
        for pattern in (
            r"\b(?:final\s+)?(?:reward|score)\s*[:=]\s*([+-]?(?:100|\d{1,2})(?:\.\d+)?)(?:\s*/\s*100)?\b",
            r"\b([+-]?(?:100|\d{1,2})(?:\.\d+)?)\s*/\s*100\b",
        ):
            matches = re.findall(pattern, raw_text, re.IGNORECASE)
            if matches:
                return from_100(float(matches[-1]))
        tail_match = re.search(r"\b(100|\d{1,2})(?:\.\d+)?\s*$", raw_text)
        return from_100(float(tail_match.group(0))) if tail_match else None

    def parse_judge_raw_text(
        self,
        raw_text: str,
        success_threshold: float | None = None,
    ) -> OutcomeJudgeResult:
        if isinstance(raw_text, JudgeOutput) and raw_text.error is not None:
            return OutcomeJudgeResult.invalid(raw_text.error)
        try:
            result = self.parse_batch_output(raw_text)
        except (TypeError, ValueError) as error:
            return OutcomeJudgeResult.invalid(f"parse_failed: {error}")
        success, score = result
        if success_threshold is not None:
            success = score >= float(success_threshold)
        return OutcomeJudgeResult(success, score)

    def score_choice_judge_logprobs(
        self,
        choice_logprobs: Dict[str, float],
    ) -> OutcomeChoiceResult:
        if not self.choice_enabled():
            raise ValueError(
                "choice judge response received while method is direct"
            )
        result = score_outcome_choice_logprobs(
            choice_logprobs,
            self.choice_config,
        )
        self.last_choice_result = result
        return result

    @staticmethod
    def choice_logprob_fn(inference_fn: Callable) -> Optional[Callable]:
        owner = getattr(inference_fn, "__self__", None)
        candidate = getattr(owner, "batch_choice_logprobs", None)
        return candidate if callable(candidate) else None

    def score_choice_single(
        self,
        *,
        query: str,
        ground_truth: str,
        ground_truth_traj: Optional[List[JudgeRecord]],
        messages: List[JudgeRecord],
        inference_fn: Callable,
    ) -> OutcomeChoiceResult | None:
        choice_fn = self.choice_logprob_fn(inference_fn)
        if choice_fn is None:
            logger.error(
                f"[TaskOutcomeJudge] batch_choice_logprobs unavailable; "
                "failing closed"
            )
            self.last_choice_result = None
            return None
        chat_messages, sampling_params = (
            self.build_choice_judge_chat_messages(
                query,
                ground_truth,
                ground_truth_traj,
                messages,
            )
        )
        outputs = choice_fn(
            [chat_messages],
            choices=[choice.label for choice in OUTCOME_CHOICES],
            sampling_params=sampling_params,
            assistant_prefill=self.choice_config.assistant_prefill,
        )
        result = score_outcome_choice_logprobs(
            outputs[0] if outputs else {},
            self.choice_config,
        )
        self.last_choice_result = result
        return result

    def judge_single(
        self,
        *,
        query: str,
        ground_truth: str,
        ground_truth_traj: Optional[List[JudgeRecord]],
        messages: List[JudgeRecord],
        inference_fn: Callable,
    ) -> OutcomeJudgeResult:
        if self.choice_enabled():
            try:
                result = self.score_choice_single(
                    query=query,
                    ground_truth=ground_truth,
                    ground_truth_traj=ground_truth_traj,
                    messages=messages,
                    inference_fn=inference_fn,
                )
            except (TimeoutError, ConnectionError) as exc:
                return OutcomeJudgeResult.invalid(f"inference_failed: {exc}")
            return OutcomeJudgeResult.from_choice(result)
        chat_messages, sampling_params = self.build_judge_chat_messages(
            query,
            ground_truth,
            ground_truth_traj,
            messages,
        )
        try:
            raw_text = inference_fn(
                chat_messages,
                sampling_params=sampling_params,
                enable_thinking=False,
            )
        except Exception as exc:
            logger.error(f"[TaskOutcomeJudge] Judge failed: {exc}")
            return OutcomeJudgeResult.invalid(f"inference_failed: {exc}")
        return self.parse_judge_raw_text(raw_text)

    async def async_judge_single(
        self,
        *,
        query: str,
        ground_truth: str,
        ground_truth_traj: Optional[List[JudgeRecord]],
        messages: List[JudgeRecord],
        inference: SupervisionInferencePort,
    ) -> OutcomeJudgeResult:
        """Judge one trajectory without a Python-side inference batch."""
        if self.choice_enabled():
            chat_messages, sampling_params = self.build_choice_judge_chat_messages(
                query, ground_truth, ground_truth_traj, messages,
            )
            try:
                logprobs = await inference.choice_logprobs(
                    chat_messages,
                    choices=[choice.label for choice in OUTCOME_CHOICES],
                    sampling_params=sampling_params,
                    assistant_prefill=self.choice_config.assistant_prefill,
                )
            except Exception as exc:
                logger.error(f"[TaskOutcomeJudge] Async judge failed: {exc}")
                return OutcomeJudgeResult.invalid(f"inference_failed: {exc}")
            result = self.score_choice_judge_logprobs(logprobs)
            return OutcomeJudgeResult.from_choice(result)

        chat_messages, sampling_params = self.build_judge_chat_messages(
            query, ground_truth, ground_truth_traj, messages,
        )
        try:
            raw_text = await inference.generate(
                chat_messages,
                sampling_params=sampling_params,
                enable_thinking=False,
            )
        except Exception as exc:
            logger.error(f"[TaskOutcomeJudge] Async judge failed: {exc}")
            return OutcomeJudgeResult.invalid(f"inference_failed: {exc}")
        return self.parse_judge_raw_text(raw_text)

    def parse_batch_output(self, raw_text: str) -> OutcomeJudgeResult:
        text = str(raw_text or "").strip()
        if not text:
            raise ValueError("empty judge output")
        if self.settings.use_extended_prompt:
            result = self.parse_extended_judge_score(text)
            if result is None:
                raise ValueError("missing extended reward score")
            return OutcomeJudgeResult(*result)
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            match = re.search(r"\{[\s\S]*\}", text)
            if not match:
                raise ValueError("missing JSON object")
            parsed = json.loads(match.group(0))
        if not isinstance(parsed, dict) or "score" not in parsed:
            raise ValueError("missing judge score")
        if not isinstance(parsed.get("success"), bool):
            raise ValueError("missing or invalid judge success")
        score = float(parsed["score"])
        if not math.isfinite(score):
            raise ValueError("non-finite judge score")
        score = max(0.0, min(1.0, score))
        return OutcomeJudgeResult(parsed["success"], score)

    def batch_judge_outcomes(
        self,
        items: List[JudgeRecord],
        batch_inference_fn: Callable,
        *,
        metric_name: str,
        progress_desc: Optional[str] = None,
    ) -> Dict[str, OutcomeJudgeResult]:
        if not items:
            return {}
        batching = self.settings.batching
        if self.choice_enabled():
            choice_fn = self.choice_logprob_fn(batch_inference_fn)
            if choice_fn is None:
                return {
                    str(item["request_id"]): OutcomeJudgeResult.invalid(
                        "choice_logprobs_unavailable"
                    )
                    for item in items
                }
            requests = [
                self.build_choice_judge_chat_messages(
                    item["query"],
                    item["ground_truth"],
                    item.get("ground_truth_traj"),
                    item["messages"],
                )
                for item in items
            ]
            outputs: List[Dict[str, float]] = []
            labels = [choice.label for choice in OUTCOME_CHOICES]
            batch_size = batching.outcome_batch_size if batching.enabled else 1
            for start in range(0, len(requests), batch_size):
                batch = requests[start : start + batch_size]
                try:
                    batch_outputs = choice_fn(
                        [request[0] for request in batch],
                        choices=labels,
                        sampling_params=batch[0][1],
                        assistant_prefill=self.choice_config.assistant_prefill,
                    )
                except (TimeoutError, ConnectionError):
                    batch_outputs = []
                # Pad within each chunk so a missing output cannot shift the
                # next chunk's judgement onto the wrong request.
                outputs.extend(
                    list(batch_outputs[:len(batch)])
                    + [{} for _ in range(max(0, len(batch) - len(batch_outputs)))]
                )
            if len(outputs) < len(items):
                outputs.extend({} for _ in range(len(items) - len(outputs)))
            results: Dict[str, OutcomeJudgeResult] = {}
            for item, logprobs in zip(items, outputs):
                request_id = str(item["request_id"])
                result = score_outcome_choice_logprobs(
                    logprobs,
                    self.choice_config,
                )
                self.last_choice_diagnostics[request_id] = result.diagnostics()
                results[request_id] = OutcomeJudgeResult.from_choice(result)
            diagnostics = [
                self.last_choice_diagnostics[str(item["request_id"])]
                for item in items
            ]
            self.last_batch_metrics[metric_name] = {
                "method": "choice_logits",
                "request_count": len(items),
                "valid_count": sum(item.get("valid", False) for item in diagnostics),
                "success_count": sum(item.get("success", False) for item in diagnostics),
                "choice_coverage_mean": sum(item.get("choice_coverage", 0.0) for item in diagnostics) / max(len(items), 1),
                "completion_probability_mean": sum(item.get("completion_probability", 0.0) for item in diagnostics) / max(len(items), 1),
                "choice_entropy_mean": sum(item.get("entropy", 0.0) for item in diagnostics) / max(len(items), 1),
            }
            return results

        requests: List[JudgeRequest] = []
        sampling_params = None
        for item in items:
            messages, sampling_params = self.build_judge_chat_messages(
                item["query"],
                item["ground_truth"],
                item.get("ground_truth_traj"),
                item["messages"],
            )
            requests.append(
                JudgeRequest(
                    request_id=str(item["request_id"]),
                    messages=messages,
                    parser=self.parse_batch_output,
                )
            )
        runner = BatchJudgeRunner(
            batch_inference_fn,
            min_batch_size=batching.min_batch_size,
            oom_backoff=batching.oom_backoff,
        )
        results = runner.run(
            requests,
            sampling_params=sampling_params,
            batch_size=batching.outcome_batch_size if batching.enabled else 1,
            enable_thinking=False,
            progress_desc=progress_desc,
        )
        self.last_batch_metrics[metric_name] = runner.metrics_snapshot()
        return {
            result.request_id: (
                result.parsed
                if result.error is None and isinstance(result.parsed, tuple)
                else OutcomeJudgeResult.invalid(result.error or "missing_judge_result")
            )
            for result in results
        }
