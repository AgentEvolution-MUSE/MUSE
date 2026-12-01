"""Potential-based step reward calculator.

This module implements a prefix-only value judge:

    V_0 = configured initial potential, normally 0
    V_t = judge(query, steps[:t]) for t in 1..T-1
    V_T = terminal outcome anchor
    r_t = V_{t+1} - V_t

Unlike the legacy PRM, each non-terminal prefix is judged without future steps.
This avoids assigning credit to routine early actions merely because later
actions happened to recover or complete the task.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import math
import re
import time
import hashlib
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from muse.model_weight_trainer.potential_visibility import compact_action_thinking, summarize_action_visibility
from muse.model_weight_trainer.scoring_retention import retain_request_outputs
from muse.type_contracts import DatasetRef, MUSEAgentRef, TokenizerRef
from muse.utils.terminal_style import progress_colour

try:  # Keep helper tests importable in lightweight environments.
    import torch
except ModuleNotFoundError:  # pragma: no cover - exercised only outside train env
    torch = None

try:
    from loguru import logger
except ModuleNotFoundError:  # pragma: no cover
    import logging

    logger = logging.getLogger(__name__)

try:
    from vllm import SamplingParams
except ModuleNotFoundError:  # pragma: no cover
    SamplingParams = None

try:
    from tqdm import tqdm
except ModuleNotFoundError:  # pragma: no cover
    tqdm = None




try:
    from muse.model_weight_trainer.step_reward_calculator import (
        _explicit_success_from_reward_score,
        infer_outcome_success,
    )
except Exception:  # pragma: no cover - path import used by local tests

    def _explicit_success_from_reward_score(reward_score: object) -> Optional[bool]:
        if not isinstance(reward_score, dict):
            return None
        for key in ("is_success", "success"):
            if key in reward_score and reward_score[key] is not None:
                return bool(reward_score[key])
        if reward_score.get("success_rate") is not None:
            try:
                return float(reward_score["success_rate"]) >= 1.0
            except (TypeError, ValueError):
                return None
        return None

    def infer_outcome_success(
        raw_score: float,
        *,
        task_id: Optional[str] = None,
        explicit_success: Optional[bool] = None,
        synthetic_threshold: float = 0.6,
    ) -> bool:
        if explicit_success is not None:
            return bool(explicit_success)
        if not math.isfinite(raw_score):
            return False
        if str(task_id or "").startswith("synth_"):
            return raw_score >= synthetic_threshold
        return raw_score >= 1.0


@dataclass(frozen=True)
class PotentialBin:
    label: str
    value: float
    description: str


DEFAULT_POTENTIAL_BINS: Tuple[PotentialBin, ...] = (
    PotentialBin("A", 0.0, "damaged/off-track state; success now unlikely"),
    PotentialBin("B", 0.2, "high-risk state; target/parameters/recovery unresolved"),
    PotentialBin("C", 0.4, "partially on-track but materially incomplete or unverified"),
    PotentialBin("D", 0.6, "mostly on-track; important evidence exists but task is not fully established"),
    PotentialBin("E", 0.8, "visible evidence suggests the task would likely pass if submitted now"),
    PotentialBin("F", 1.0, "direct external verification confirms exact task success"),
)


@dataclass
class PrefixRequest:
    global_index: int
    prefix_count: int
    messages: List[Dict[str, str]]
    task_id: Optional[str] = None
    query: Optional[str] = None
    query_hash: Optional[str] = None
    request_kind: str = "prefix"
    initial_key: Optional[str] = None


class _WeightedAsyncLimiter:
    """Bound concurrent work by its sequence count rather than task count."""

    def __init__(self, capacity: int) -> None:
        self.capacity = max(int(capacity), 1)
        self.available = self.capacity
        self._condition = asyncio.Condition()

    async def acquire(self, weight: int) -> None:
        normalized = int(weight)
        if normalized <= 0 or normalized > self.capacity:
            raise ValueError(
                f"weight must be in [1, {self.capacity}], got {normalized}"
            )
        async with self._condition:
            await self._condition.wait_for(lambda: self.available >= normalized)
            self.available -= normalized

    async def release(self, weight: int) -> None:
        normalized = int(weight)
        async with self._condition:
            self.available = min(self.capacity, self.available + normalized)
            self._condition.notify_all()


def _trim(text: str, max_chars: int) -> str:
    text = str(text or "")
    return text if len(text) <= max_chars else text[:max_chars] + "\n..."


def normalize_query_for_key(query: str) -> str:
    return re.sub(r"\s+", " ", str(query or "")).strip()


def short_hash(text: str, length: int = 12) -> str:
    return hashlib.sha1(str(text or "").encode("utf-8")).hexdigest()[:length]


def build_initial_key(task_id: Optional[str], query: str) -> str:
    normalized = normalize_query_for_key(query)
    return f"{str(task_id or '')}::{short_hash(normalized)}"


def build_prefix_potential_prompt(
    query: str,
    prefix_steps: Sequence[Dict[str, str]],
    *,
    method: str,
    bins: Sequence[PotentialBin] = DEFAULT_POTENTIAL_BINS,
    max_step_chars: int = 2000,
    max_thinking_chars: int = 512,
    layout: str = "legacy",
    environment_type: str = "appworld",
) -> List[Dict[str, str]]:
    """Build a state-potential prompt, defaulting to prefix-only scoring.

    ``prefix_steps`` must contain only the visible history. Callers are
    responsible for slicing ``steps[:t]``; this function never receives future
    steps and therefore cannot leak them to the judge.
    """
    method = str(method or "choice_logits").lower()
    if method != "choice_logits":
        raise ValueError("MUSE prefix scoring requires choice_logits")
    layout = str(layout or "legacy").lower()
    if layout not in {"legacy", "cache_friendly"}:
        raise ValueError(
            "potential prompt layout must be 'legacy' or 'cache_friendly'"
        )
    sys_msg = (
        "You are a prefix-only state-potential estimator for tool-using or "
        "multi-step agent trajectories. Estimate the current state's "
        "evidence-backed exact-task success potential: the probability that "
        "continuing from this concrete visible state will complete the exact "
        "TASK. This is not accumulated effort or completed-work percentage. "
        "Use only the TASK and VISIBLE PREFIX. Do not assume future "
        "discoveries, undo operations, retries, hidden validation, hidden "
        "repairs, or future tool calls that are not already supported by the "
        "visible state."
    )

    visible_prefix_header = (
        f"### VISIBLE PREFIX ({len(prefix_steps)} executed steps)"
        if layout == "legacy"
        else "### VISIBLE PREFIX"
    )
    parts = ["### TASK", str(query or ""), "", visible_prefix_header]
    if not prefix_steps:
        parts.append(
            "(No steps have been executed yet. Score the query-only prior: "
            "how solvable the exact task is before any agent action.)"
        )
    for step_idx, step in enumerate(prefix_steps):
        block = [
            f">>> PREFIX-STEP {step_idx} <<<",
            "<|ACTION|>",
            _trim(compact_action_thinking(step.get("action", ""), max_thinking_chars), max_step_chars),
            "<|END|>",
        ]
        obs = step.get("observation")
        if obs:
            block += ["<|OBSERVATION|>", _trim(obs, max_step_chars), "<|END|>"]
        parts.append("\n".join(block))

    if layout == "cache_friendly":
        parts += [
            "",
            "### PREFIX SUMMARY",
            f"Executed steps: {len(prefix_steps)}",
        ]

    parts += [
        "",
        "### SCORING RULE",
        "Potential is the current visible state's recoverable success potential, not accumulated effort or completed-work percentage.",
        (("Score only the visible prefix. Do not use or assume hidden future steps.")),
        "Do not assume future discoveries, undo operations, retries, hidden validation, or hidden repairs will succeed unless visible evidence already supports them.",
        "Potential should rise only when visible evidence reduces task risk: clearer target identification, correct parameters, safe useful state changes, verified coverage, or verified final satisfaction.",
        "Routine setup such as reading generic API docs, login attempts, schema lookup, pagination, or printing debug values should be near-flat unless it directly resolves task-critical uncertainty.",
        "Use the full 0..1 scale and avoid early saturation. A longer prefix is not automatically better.",
        "The latest step may lower potential; it must lower potential when new evidence makes the current state less likely to succeed, even if the agent learned something.",
        "A recoverable mistake can still lower potential; do not keep the score flat just because a future agent might repair it.",
        (("Judge the state after the prefix, not the agent's intentions.")),
        "Core dimensions: Verified task satisfaction; State correctness; State damage and recovery cost; Plan validity; Remaining completion risk.",
        "State damage includes wrong object changes, wrong parameters, partial bulk edits, failed mutations, repeated failed calls, stale credentials, or actions that make recovery harder.",
        "Agent thoughts and self-claims are not evidence. Trust observations, tool results, verified state changes, and final evaluation signals over the agent's narration.",
        "Completion/submission rule: supervisor.complete_task, final answer calls, and 'I am done' statements are submission markers, not correctness evidence.",
        "They should not increase potential by themselves. Score them by the independently visible state before submission and by any observation returned.",
        "For prefixes before submission, assign high potential only if visible evidence already verifies the task requirements.",
        "Do not wait for supervisor.complete_task or final answer calls: if the visible pre-submission state already satisfies the task, assign 0.8-0.95 according to remaining risk.",
        "Use E when the current visible state would likely pass the task evaluator if submitted now: required objects or answer are identified, required state changes or computed answer are correct, and only minor verification/submission risk remains.",
        "Use F only for direct external verification of exact task success, never for self-claims, planned submissions, or supervisor.complete_task by itself.",
        "For prefixes after submission, still do not trust the submission text; correctness is external and later anchored by outcome.",
        "Do not give 0.8 or higher to bulk updates unless observations verify complete coverage and correct final values for every required target item.",
        "Cap at 0.6 for claimed completion, bulk edits, or final submissions when the observation only shows a call was made but does not verify task-level correctness.",
        "If an action mutates state but the observation is missing, partial, or only echoes success for one call, keep potential at or below 0.6 until coverage is verified.",
        "0.0-0.1: damaged/off-track current state; success from here is unlikely.",
        "0.2-0.3: high-risk current state; key target, parameters, or recovery path unresolved.",
        "0.4-0.5: partially on-track but materially incomplete; important target coverage, parameters, or verification are missing.",
        "0.6-0.7: mostly on-track; correct plan and important evidence exist, but required state/answer is not fully established.",
        "0.8-0.95: visible evidence suggests the task would likely pass if submitted now; minor verification/submission risk remains.",
        "1.0: direct external visible evidence verifies exact task success.",
        "Cap at 0.4 if the prefix has not identified the task-critical objects/arguments.",
        "Cap at 0.6 if no task-critical state change, verified computed answer, or independently visible task satisfaction exists yet.",
        "Lower the score for wrong arguments, wrong state changes, repeated failed calls, or detours whose results are not used.",
    ]


    parts += [
        "",
        (("Choose exactly one option. Reply with one letter only after the assistant prefix.")),
    ]
    for bin_item in bins:
        parts.append(
            f"{bin_item.label}: {bin_item.value:.1f} - {bin_item.description}"
        )
    parts.append("ANSWER LETTER:")

    return [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": "\n".join(parts)},
    ]




def _softmax(logits: Sequence[float]) -> List[float]:
    if not logits:
        return []
    finite_logits = [x for x in logits if math.isfinite(x)]
    if not finite_logits:
        return [1.0 / len(logits)] * len(logits)
    max_logit = max(finite_logits)
    exps = [math.exp(x - max_logit) if math.isfinite(x) else 0.0 for x in logits]
    total = sum(exps)
    if total <= 0:
        return [1.0 / len(logits)] * len(logits)
    return [x / total for x in exps]


def choice_distribution_from_logprobs(
    choice_logprobs: Dict[str, float],
    *,
    bins: Sequence[PotentialBin] = DEFAULT_POTENTIAL_BINS,
    missing_logprob: float = -20.0,
    prob_floor: float = 0.0,
    logit_temperature: float = 1.0,
    aggregation: str = "expectation",
) -> Tuple[Optional[float], Dict[str, Any]]:
    """Compute E[V] and diagnostics from fixed-choice first-token logprobs.

    vLLM logprobs are normally top-k next-token logprobs, so not every requested
    label is guaranteed to be present. Missing labels are kept in the choice set
    with a very low logprob instead of being dropped, otherwise the softmax would
    be renormalized over only the returned labels and become overconfident.
    """
    if aggregation != "expectation":
        raise ValueError(f"Unknown potential_choice_aggregation={aggregation!r}")
    normalized = {
        str(label).strip().upper(): float(score)
        for label, score in (choice_logprobs or {}).items()
        if str(label).strip()
    }
    labels = [bin_item.label.upper() for bin_item in bins]
    if not labels or not any(label in normalized for label in labels):
        return None, {
            "choice_coverage": 0.0,
            "choice_entropy": 0.0,
            "choice_max_prob": 0.0,
        }

    temperature = max(float(logit_temperature), 1e-6)
    logits = [
        normalized.get(label, float(missing_logprob)) / temperature
        for label in labels
    ]
    values = [float(bin_item.value) for bin_item in bins]
    probs = _softmax(logits)

    if prob_floor > 0.0:
        floored = [prob if prob >= prob_floor else 0.0 for prob in probs]
        total = sum(floored)
        if total > 0.0:
            probs = [prob / total for prob in floored]

    expected = sum(prob * value for prob, value in zip(probs, values))
    entropy = -sum(prob * math.log(max(prob, 1e-12)) for prob in probs)
    max_entropy = math.log(max(len(probs), 1))
    stats = {
        "choice_coverage": sum(1 for label in labels if label in normalized) / max(len(labels), 1),
        "choice_entropy": entropy / max(max_entropy, 1e-12),
        "choice_max_prob": max(probs) if probs else 0.0,
        "choice_kept_prob_mass": sum(
            prob for prob in probs if prob_floor <= 0.0 or prob >= prob_floor
        ),
    }
    selected = max(range(len(labels)), key=lambda i: normalized.get(labels[i], float(missing_logprob)))
    stats["choice_selected_label"] = labels[selected]
    stats["choice_aggregation"] = aggregation
    stats["choice_probabilities"] = dict(zip(labels, probs))
    return expected, stats


def expected_value_from_choice_logprobs(
    choice_logprobs: Dict[str, float],
    *,
    bins: Sequence[PotentialBin] = DEFAULT_POTENTIAL_BINS,
    missing_logprob: float = -20.0,
    prob_floor: float = 0.0,
) -> Optional[float]:
    """Compute E[V] from logits/logprobs over option labels only."""
    value, _ = choice_distribution_from_logprobs(
        choice_logprobs,
        bins=bins,
        missing_logprob=missing_logprob,
        prob_floor=prob_floor,
    )
    return value


def transform_potential_value(
    value: float,
    *,
    potential_transform: str = "linear",
    transform_eps: float = 1e-6,
) -> float:
    """Map a raw [0, 1] potential score onto the reward potential surface."""
    mode = str(potential_transform or "linear").lower()
    clipped = min(max(float(value), 0.0), 1.0)
    if mode == "linear":
        return clipped
    eps = min(max(float(transform_eps), 1e-12), 0.5 - 1e-12)
    if mode == "log":
        return math.log(max(clipped, eps))
    if mode == "logit":
        bounded = min(max(clipped, eps), 1.0 - eps)
        return math.log(bounded / (1.0 - bounded))
    raise ValueError(f"Unknown potential_transform={potential_transform!r}")


def transform_potential_sequence(
    values: Sequence[float],
    *,
    potential_transform: str = "linear",
    transform_eps: float = 1e-6,
) -> List[float]:
    return [
        transform_potential_value(
            value,
            potential_transform=potential_transform,
            transform_eps=transform_eps,
        )
        for value in values
    ]


def is_submission_step(step: Dict[str, str]) -> bool:
    """Return true for final submission markers, not API-doc lookups."""
    action = str((step or {}).get("action", "")).lower()
    if "show_api_doc" in action or "show_api_descriptions" in action:
        return False
    patterns = (
        "supervisor.complete_task",
        "complete_task(",
        "final_answer(",
        "submit_answer(",
        "i am done",
    )
    return any(pattern in action for pattern in patterns)


def submission_observation_has_error(step: Dict[str, str]) -> bool:
    observation = str((step or {}).get("observation", "")).lower()
    error_markers = (
        "execution failed",
        "traceback",
        "exception",
        "error",
        "failed",
        "not complete",
    )
    return any(marker in observation for marker in error_markers)


def _is_submission_without_observed_error(step: Dict[str, str]) -> bool:
    """Share the native terminal-policy predicate; absence of error is not success."""
    return is_submission_step(step) and not submission_observation_has_error(step)




def resolve_submission_terminal_potential(
    *,
    steps: Sequence[Dict[str, str]],
    terminal: float,
    previous: float,
    policy: str = "judge",
) -> float:
    """Adjust judged terminal potential for submission-only final steps."""
    mode = str(policy or "judge").lower()
    if mode == "judge" or not steps:
        return terminal
    last_step = steps[-1]
    if not _is_submission_without_observed_error(last_step):
        return terminal
    if mode == "neutral":
        return previous
    if mode == "nonnegative":
        return max(float(terminal), float(previous))
    return terminal


def compute_delta_rewards(
    prefix_potentials: Sequence[float],
    terminal_outcome: float,
    *,
    initial_potential: float = 0.0,
    clip_delta: Optional[float] = None,
    potential_transform: str = "linear",
    transform_eps: float = 1e-6,
    terminal_residual_mode: str = "none",
    terminal_residual_window: int = 1,
    terminal_residual_final_weight: float = 1.0,
    terminal_residual_only_negative: bool = True,
) -> List[float]:
    potentials = [float(initial_potential)]
    potentials.extend(float(x) for x in prefix_potentials)
    potentials.append(float(terminal_outcome))
    reward_potentials = transform_potential_sequence(
        potentials,
        potential_transform=potential_transform,
        transform_eps=transform_eps,
    )
    deltas = [
        cur - prev
        for prev, cur in zip(reward_potentials[:-1], reward_potentials[1:])
    ]

    mode = str(terminal_residual_mode or "none").lower()
    residual = deltas[-1] if deltas else 0.0
    should_redistribute = (
        mode == "suffix"
        and len(deltas) > 1
        and int(terminal_residual_window) > 1
        and (not terminal_residual_only_negative or residual < 0.0)
    )
    if should_redistribute:
        window = min(max(int(terminal_residual_window), 1), len(deltas))
        final_weight = min(max(float(terminal_residual_final_weight), 0.0), 1.0)
        start = len(deltas) - window
        deltas[-1] = 0.0
        if window == 1:
            deltas[-1] += residual
        else:
            shared_weight = (1.0 - final_weight) / float(window - 1)
            for idx in range(start, len(deltas) - 1):
                deltas[idx] += residual * shared_weight
            deltas[-1] += residual * final_weight

    if clip_delta is not None and clip_delta > 0:
        deltas = [min(max(delta, -clip_delta), clip_delta) for delta in deltas]
    return deltas


class PotentialStepRewardCalculator:
    """Prefix-potential process reward calculator.

    Config keys live under ``training.algorithm.potential_config``. Legacy
    ``training.algorithm.prm_config`` values are still read for compatibility,
    with ``potential_config`` taking precedence:

    - ``step_reward_calculator``: ``"potential"`` selects this class.
    - ``potential_method``: ``"choice_logits"`` (prefix expectation).
    - ``potential_batch_size``: vLLM prompt batch size.
    - ``potential_initial``: fixed V_0 fallback, default 0.0.
    - ``potential_initial_mode``: ``"fixed"`` or ``"judge"``.
    - ``potential_score_scale``: multiplier applied to deltas.
    - ``potential_clip_delta``: optional absolute delta clip.
    - ``potential_transform``: ``linear`` or ``log`` surface before differencing.
    - ``potential_transform_eps``: floor used by log/logit transforms.
    - ``potential_anchor_mode``: ``success`` or ``score`` for outcome anchors.
    - ``potential_terminal_anchor``: ``outcome`` or ``judge``.
    """

    def __init__(
        self,
        config: Dict[str, Any],
        tokenizer: TokenizerRef | None = None,
        run_dir: str | Path = ".",
        agent: MUSEAgentRef | None = None,
    ):
        self.config = config
        self.agent = agent
        self.tokenizer = tokenizer
        self.run_dir = Path(run_dir)

        train_cfg = config.get("training", config)
        algo_cfg = train_cfg.get("algorithm", config.get("algorithm", {}))
        prm_cfg = dict(algo_cfg.get("prm_config", {}) or {})
        prm_cfg.update(algo_cfg.get("potential_config", {}) or {})
        agent_cfg = config.get("agent", {})

        from muse.model_weight_trainer.potential_config import validate_potential_signal_options

        self.environment_type = str(config.get("env", {}).get("type", "appworld")).lower()
        self.choice_aggregation, self.scoring_scope = validate_potential_signal_options(
            prm_cfg,
        )
        self.strict_scoring = bool(prm_cfg.get("potential_strict_scoring", False))
        self.strict_scoring_required = (
            self.strict_scoring
        )
        from muse.model_weight_trainer.potential_scoring_recovery import recovery_options
        self.scoring_max_attempts, self.scoring_failure_policy = recovery_options(prm_cfg)
        if self.strict_scoring_required and not algo_cfg.get("use_step_reward", False):
            raise ValueError("Strict potential scoring requires use_step_reward=true")

        self.method = str(prm_cfg.get("potential_method", "choice_logits")).lower()
        self.recover_choice_scores = self.strict_scoring_required
        self.batch_size = int(
            prm_cfg.get(
                "potential_batch_size",
                agent_cfg.get("vllm_batch_size", agent_cfg.get("batch_size", 16)),
            )
        )
        self.batch_size = max(self.batch_size, 1)
        self.max_inflight_batches = max(
            1,
            int(prm_cfg.get("potential_max_inflight_batches", 4)),
        )
        self.prompt_layout = str(
            prm_cfg.get("potential_prompt_layout", "legacy")
        ).lower()
        if self.prompt_layout not in {"legacy", "cache_friendly"}:
            raise ValueError(
                "potential_prompt_layout must be 'legacy' or 'cache_friendly'"
            )
        self.scheduling = str(
            prm_cfg.get("potential_scheduling", "legacy_fixed_batch")
        ).lower()
        if self.scheduling not in {
            "legacy_fixed_batch",
            "trajectory_affinity",
            "rolling_wavefront",
        }:
            raise ValueError(
                "potential_scheduling must be 'legacy_fixed_batch' or "
                "'trajectory_affinity' or 'rolling_wavefront'"
            )
        self.max_active_trajectories = max(
            1,
            int(prm_cfg.get("potential_max_active_trajectories", 4)),
        )
        self.max_active_sequences = max(
            1,
            int(prm_cfg.get("potential_max_active_sequences", 64)),
        )
        self.wavefront_batch_size = max(
            1,
            min(
                int(
                    prm_cfg.get(
                        "potential_wavefront_batch_size",
                        self.max_active_sequences,
                    )
                ),
                self.max_active_sequences,
                self.max_active_trajectories,
            ),
        )
        self.max_prefixes_per_chunk = max(
            1,
            min(
                int(prm_cfg.get("potential_max_prefixes_per_chunk", 32)),
                self.max_active_sequences,
            ),
        )
        self.initial_potential = float(prm_cfg.get("potential_initial", 0.0))
        fallback_enabled = (
            self.recover_choice_scores and self.scoring_failure_policy == 'previous'
        )
        if fallback_enabled and (not math.isfinite(self.initial_potential) or not 0 <= self.initial_potential <= 1):
            raise ValueError("Scoring fallback requires finite potential_initial in [0, 1]")
        self.initial_mode = str(
            prm_cfg.get("potential_initial_mode", "fixed")
        ).lower()
        if self.initial_mode not in {"fixed", "judge"}:
            logger.warning(
                f'[PotentialStepReward] Unknown potential_initial_mode={self.initial_mode!r}; using fixed.',
            )
            self.initial_mode = "fixed"
        self.score_scale = float(prm_cfg.get("potential_score_scale", 1.0))
        clip = prm_cfg.get("potential_clip_delta", None)
        self.clip_delta = None if clip is None else float(clip)
        self.potential_transform = str(
            prm_cfg.get("potential_transform", "linear")
        ).lower()
        if self.potential_transform not in {"linear", "log", "logit"}:
            logger.warning(
                f'[PotentialStepReward] Unknown potential_transform={self.potential_transform!r}; using linear.',
            )
            self.potential_transform = "linear"
        self.potential_transform_eps = float(
            prm_cfg.get("potential_transform_eps", 1e-6)
        )
        self.anchor_mode = str(prm_cfg.get("potential_anchor_mode", "score")).lower()
        self.terminal_anchor = str(
            prm_cfg.get("potential_terminal_anchor", "outcome")
        ).lower()
        if self.terminal_anchor not in {"outcome", "judge"}:
            logger.warning(
                f'[PotentialStepReward] Unknown potential_terminal_anchor={self.terminal_anchor!r}; using outcome.',
            )
            self.terminal_anchor = "outcome"
        self.submission_delta_policy = str(
            prm_cfg.get("potential_submission_delta_policy", "judge")
        ).lower()
        if self.submission_delta_policy not in {"judge", "neutral", "nonnegative"}:
            logger.warning(
                f'[PotentialStepReward] Unknown potential_submission_delta_policy={self.submission_delta_policy!r}; using judge.',
            )
            self.submission_delta_policy = "judge"
        self.synthetic_success_threshold = float(
            prm_cfg.get("synthetic_success_threshold", 0.6)
        )
        self.max_step_chars = int(prm_cfg.get("potential_max_step_chars", 2000))
        self.max_thinking_chars = int(prm_cfg.get("potential_max_thinking_chars", 512))
        self.dump_enabled = bool(prm_cfg.get("dump_judge_outputs", False))
        self.dump_include_steps = bool(prm_cfg.get("dump_include_steps", False))
        self.choice_prob_floor = float(prm_cfg.get("potential_choice_prob_floor", 0.0))
        self.choice_missing_logprob = float(prm_cfg.get("potential_choice_missing_logprob", -20.0))
        self.choice_logit_temperature = float(
            prm_cfg.get("potential_choice_logit_temperature", 1.0)
        )
        self.choice_prefill = str(prm_cfg.get("potential_choice_prefill", "Potential bin: "))
        self.terminal_residual_mode = str(
            prm_cfg.get("potential_terminal_residual_mode", "none")
        ).lower()
        self.terminal_residual_window = int(
            prm_cfg.get("potential_terminal_residual_window", 4)
        )
        self.terminal_residual_final_weight = float(
            prm_cfg.get("potential_terminal_residual_final_weight", 0.25)
        )
        self.terminal_residual_only_negative = bool(
            prm_cfg.get("potential_terminal_residual_only_negative", True)
        )
        self.dump_dir = self.run_dir / "potential_step_reward_debug"
        if self.dump_enabled:
            self.dump_dir.mkdir(parents=True, exist_ok=True)
        self.compute_call_index = 0
        self.last_metrics: Dict[str, float] = {}

        if SamplingParams is not None:
            self.sampling_params = SamplingParams(
                temperature=0.0,
                max_tokens=1,
                logprobs=max(len(DEFAULT_POTENTIAL_BINS), 1),
            )
        else:
            self.sampling_params = None

        self.last_step_judgements = None
        self.last_step_potentials = None
        self.last_step_transformed_potentials = None
        self.last_step_deltas = None
        self.last_step_delta_confidences = None
        self.last_step_mask = None
        self._last_score_stats: Dict[str, float] = {}

    def set_agent(self, agent: MUSEAgentRef) -> None:
        """Update the Agent used by this calculator."""
        self.agent = agent

    def _iter_batches(self, items: Sequence[Any]) -> Iterable[Sequence[Any]]:
        for start in range(0, len(items), self.batch_size):
            yield items[start : start + self.batch_size]

    def _iter_trajectory_chunks(
        self,
        requests: Sequence[PrefixRequest],
    ) -> Iterable[Sequence[PrefixRequest]]:
        by_trajectory: Dict[int, List[PrefixRequest]] = defaultdict(list)
        for request in requests:
            by_trajectory[int(request.global_index)].append(request)
        for global_index in sorted(by_trajectory):
            trajectory_requests = sorted(
                by_trajectory[global_index],
                key=lambda request: int(request.prefix_count),
            )
            for start in range(0, len(trajectory_requests), self.max_prefixes_per_chunk):
                yield trajectory_requests[start : start + self.max_prefixes_per_chunk]

    def _group_requests_by_trajectory(
        self,
        requests: Sequence[PrefixRequest],
    ) -> Dict[int, List[PrefixRequest]]:
        grouped: Dict[int, List[PrefixRequest]] = defaultdict(list)
        for request in requests:
            grouped[int(request.global_index)].append(request)
        return {
            trajectory_id: sorted(
                trajectory_requests,
                key=lambda request: int(request.prefix_count),
            )
            for trajectory_id, trajectory_requests in sorted(grouped.items())
        }

    def _resolve_terminal_outcome(
        self,
        raw_score: float,
        *,
        task_id: Optional[str],
        reward_score: object,
    ) -> float:
        if self.anchor_mode == "score":
            if not math.isfinite(raw_score):
                return 0.0
            return min(max(float(raw_score), 0.0), 1.0)
        explicit_success = _explicit_success_from_reward_score(reward_score)
        return 1.0 if infer_outcome_success(
            raw_score,
            task_id=task_id,
            explicit_success=explicit_success,
            synthetic_threshold=self.synthetic_success_threshold,
        ) else 0.0

    def _build_requests(
        self,
        prompts_text: Sequence[str],
        all_steps_data: Sequence[Sequence[Dict[str, str]]],
        active_indices: Sequence[int],
        task_ids: Optional[Sequence[Any]] = None,
    ) -> List[PrefixRequest]:
        requests: List[PrefixRequest] = []
        for global_idx in active_indices:
            steps = all_steps_data[global_idx]
            query = prompts_text[global_idx]
            task_id = (
                str(task_ids[global_idx])
                if task_ids is not None and global_idx < len(task_ids)
                else None
            )
            query_hash = short_hash(normalize_query_for_key(query))
            initial_key = build_initial_key(task_id, query)
            # Score V_1..V_{T-1} by default; V_T is either outcome-anchored
            # for backward compatibility or judged from the full prefix.
            # Optionally also judge V_0 from the query-only empty prefix to
            # avoid granting a large default reward to routine first-step setup.
            start = 0 if self.initial_mode == "judge" else 1
            stop = len(steps) + 1 if self.terminal_anchor == "judge" else max(len(steps), 1)
            counts = (
                (range(start, stop))
            )
            for prefix_count in counts:
                messages = build_prefix_potential_prompt(
                    prompts_text[global_idx],
                    steps[:prefix_count],
                    method=self.method,
                    max_step_chars=self.max_step_chars,
                    max_thinking_chars=self.max_thinking_chars,
                    layout=self.prompt_layout,
                    environment_type=self.environment_type,
                )
                if prefix_count == 0:
                    request_kind = "initial"
                elif prefix_count == len(steps) and self.terminal_anchor == "judge":
                    request_kind = "terminal"
                else:
                    request_kind = "prefix"
                requests.append(
                    PrefixRequest(
                        global_index=global_idx,
                        prefix_count=prefix_count,
                        messages=messages,
                        task_id=task_id,
                        query=query,
                        query_hash=query_hash,
                        request_kind=request_kind,
                        initial_key=initial_key if prefix_count == 0 else None,
                    )
                )
        return requests


    async def _call_choice_logprob_judge(
        self, requests: Sequence[PrefixRequest], *, validate_outputs=True, format_correction=False,
    ) -> List[Dict[str, float]]:
        agent_obj = self.agent
        fn = getattr(agent_obj, "async_batch_choice_logprobs", None)
        if not callable(fn):
            raise RuntimeError(
                "potential_method='choice_logits' requires "
                "Agent.async_batch_choice_logprobs; synchronous judging is "
                "deployment-only"
            )
        signature = inspect.signature(fn)
        supports_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in signature.parameters.values())
        if "choices" in signature.parameters or supports_kwargs:
            kwargs = {
                "choices": [bin_item.label for bin_item in DEFAULT_POTENTIAL_BINS],
                "sampling_params": self.sampling_params,
            }
            if ("assistant_prefill" in signature.parameters or supports_kwargs) and self.choice_prefill:
                kwargs["assistant_prefill"] = self.choice_prefill
            if format_correction and (
                {"max_input_tokens", "allow_prompt_truncation"} <= signature.parameters.keys()
                or "strict_max_input_tokens" in signature.parameters or supports_kwargs
            ):
                cfg = getattr(self.agent, "config", self.config)
                agent_cfg = cfg.get("agent", {})
                limit = int(agent_cfg.get("judge_max_input_tokens", agent_cfg.get("max_input_tokens", 30720)))
                model_limit = cfg.get("model_runtime", {}).get("max_model_len")
                if model_limit is not None:
                    limit = min(limit, int(model_limit) - 1)
                if limit <= 0:
                    raise ValueError("Choice scoring has no input budget after reserving output tokens")
                if {"max_input_tokens", "allow_prompt_truncation"} <= signature.parameters.keys():
                    kwargs.update(max_input_tokens=limit, allow_prompt_truncation=False)
                else:
                    kwargs["strict_max_input_tokens"] = limit
            outputs = await fn([request.messages for request in requests], **kwargs)
        else:
            outputs = await fn(
                [request.messages for request in requests],
                self.sampling_params,
            )
        outputs = (list(outputs or []) if validate_outputs else
                   list(outputs) if isinstance(outputs, (list, tuple)) else [])
        if self.strict_scoring_required and validate_outputs:
            expected = {item.label for item in DEFAULT_POTENTIAL_BINS}
            if len(outputs) != len(requests) or any(
                not isinstance(scores, dict) or set(scores) != expected
                or any(isinstance(value, bool) or not isinstance(value, (int, float))
                       or not math.isfinite(value) for value in scores.values())
                for scores in outputs
            ):
                raise RuntimeError("Strict potential scoring requires complete finite A-F logprobs for every prefix")
        return outputs

    async def score_prefix_requests(
        self, requests: Sequence[PrefixRequest], *, trajectory_steps=None,
    ) -> Tuple[Dict[Tuple[int, int], float], List[Dict[str, Any]]]:
        scores: Dict[Tuple[int, int], float] = {}
        records: List[Dict[str, Any]] = []
        score_stats = defaultdict(int)
        score_stats["requests"] = len(requests)
        if self.recover_choice_scores:
            self._last_score_stats = {}
            for name in ("attempts", "retries", "recovered", "exhausted", "invalid_outputs", "filled_positions", "fill_rate"):
                score_stats[f"scoring_{name}"] = 0
        if self.scheduling == "trajectory_affinity":
            request_batches = list(self._iter_trajectory_chunks(requests))
        elif self.scheduling == "rolling_wavefront":
            request_batches = []
        else:
            request_batches = list(self._iter_batches(list(requests)))
        batch_semaphore = asyncio.Semaphore(self.max_inflight_batches)
        trajectory_semaphore = asyncio.Semaphore(self.max_active_trajectories)
        sequence_limiter = _WeightedAsyncLimiter(self.max_active_sequences)

        async def invoke_uncached_batch(batch: Sequence[PrefixRequest]):
            if self.recover_choice_scores:
                from muse.model_weight_trainer.potential_scoring_recovery import score_choice_batch
                return await score_choice_batch(self, batch, score_stats)
            return await self._call_choice_logprob_judge(batch)

        async def invoke_batch(batch: Sequence[PrefixRequest]):
            if getattr(self, '_retained_scoring_results', None) is None:
                return await invoke_uncached_batch(batch)
            from muse.model_weight_trainer.scoring_retention import retained_call, gather_scoring_calls

            async def score_one(request):
                async def acquire():
                    output = await invoke_uncached_batch([request])
                    if len(output) != 1:
                        raise RuntimeError('Potential scoring output count mismatch')
                    return output[0]

                return await retained_call(self, 'prefix', request, acquire)

            return await gather_scoring_calls(score_one(request) for request in batch)

        async def score_legacy_batch(batch: Sequence[PrefixRequest]):
            async with batch_semaphore:
                outputs = await invoke_batch(batch)
            return batch, outputs

        async def score_trajectory_chunk(
            batch: Sequence[PrefixRequest],
            predecessor: asyncio.Task | None,
        ):
            if predecessor is not None:
                await predecessor
            async with trajectory_semaphore:
                await sequence_limiter.acquire(len(batch))
                try:
                    outputs = await invoke_batch(batch)
                finally:
                    await sequence_limiter.release(len(batch))
            return batch, outputs

        tasks = []
        completed_batches = []
        progress = None
        if self.scheduling == "trajectory_affinity":
            predecessor_by_trajectory: Dict[int, asyncio.Task] = {}
            for batch in request_batches:
                trajectory_id = int(batch[0].global_index)
                task = asyncio.create_task(
                    score_trajectory_chunk(
                        batch,
                        predecessor_by_trajectory.get(trajectory_id),
                    )
                )
                predecessor_by_trajectory[trajectory_id] = task
                tasks.append(task)
        elif self.scheduling == "rolling_wavefront":
            pending = self._group_requests_by_trajectory(requests)
            if tqdm is not None and pending:
                progress = tqdm(
                    total=len(requests),
                    desc="Computing potential rewards",
                    unit="prefix",
                    colour=progress_colour("reward"),
                )
            try:
                while pending:
                    batch = [
                        pending[trajectory_id].pop(0)
                        for trajectory_id in list(pending)[: self.wavefront_batch_size]
                    ]
                    for trajectory_id in list(pending):
                        if not pending[trajectory_id]:
                            del pending[trajectory_id]
                    completed_batches.append((batch, await invoke_batch(batch)))
                    if progress is not None:
                        progress.update(len(batch))
            except BaseException:
                if progress is not None:
                    progress.close()
                    progress = None
                raise
        else:
            tasks = [
                asyncio.create_task(score_legacy_batch(batch))
                for batch in request_batches
            ]
        if self.scheduling != "rolling_wavefront":
            progress = (
                tqdm(
                    total=len(tasks),
                    desc="Computing potential rewards",
                    unit="batch",
                    colour=progress_colour("reward"),
                )
                if tqdm is not None and tasks
                else None
            )
        try:
            if self.scheduling == "rolling_wavefront":
                completed = completed_batches
            else:
                completed = asyncio.as_completed(tasks)
            for future in completed:
                if self.scheduling == "rolling_wavefront":
                    batch, outputs = future
                else:
                    batch, outputs = await future
                if progress is not None and self.scheduling != "rolling_wavefront":
                    progress.update(1)
                if self.strict_scoring_required and len(outputs) != len(batch):
                    raise RuntimeError("Potential scoring output count mismatch")
                score_stats["batches"] += 1
                score_stats["batch_items"] += len(batch)
                if len(outputs) != len(batch):
                    score_stats["output_count_mismatches"] += abs(len(outputs) - len(batch))
                    outputs = outputs[: len(batch)] + [{}] * max(0, len(batch) - len(outputs))
                for request, output in zip(batch, outputs):
                    recovery = output if self.recover_choice_scores else {}
                    if recovery:
                        output = recovery["choice_logprobs"]
                    score, choice_stats = choice_distribution_from_logprobs(
                        output or {},
                        missing_logprob=self.choice_missing_logprob,
                        prob_floor=self.choice_prob_floor,
                        logit_temperature=self.choice_logit_temperature,
                        aggregation=self.choice_aggregation,
                    )
                    if score is None:
                        score_stats["invalid_scores"] += 1
                        score = None if recovery.get("score_filled") else self.initial_potential
                    else:
                        score_stats["valid_scores"] += 1
                        score_stats["choice_coverage_sum"] += choice_stats.get("choice_coverage", 0.0)
                        score_stats["choice_entropy_sum"] += choice_stats.get("choice_entropy", 0.0)
                        score_stats["choice_max_prob_sum"] += choice_stats.get("choice_max_prob", 0.0)
                    scores[(request.global_index, request.prefix_count)] = score
                    records.append({
                        "global_index": request.global_index,
                        "prefix_count": request.prefix_count,
                        "request_kind": request.request_kind,
                        "task_id": request.task_id,
                        "query": request.query,
                        "query_hash": request.query_hash,
                        "initial_key": request.initial_key,
                        "method": self.method,
                        "choice_logprobs": output,
                        "choice_stats": choice_stats,
                        "potential": score,
                        **{key: value for key, value in recovery.items() if key.startswith("score_")},
                    })
        finally:
            if progress is not None:
                progress.close()
            for task in tasks:
                if not task.done():
                    task.cancel()
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
        records.sort(
            key=lambda record: (
                int(record.get("global_index", -1)),
                int(record.get("prefix_count", -1)),
            )
        )
        if self.recover_choice_scores:
            from muse.model_weight_trainer.potential_scoring_recovery import resolve_scalar_fallbacks
            resolve_scalar_fallbacks(self, scores, records, score_stats, trajectory_steps)
        self._last_score_stats = {
            **{key: float(value) for key, value in score_stats.items() if key.startswith("scoring_")},
            "requests": float(score_stats["requests"]),
            "batches": float(score_stats["batches"]),
            "avg_batch_size": (
                float(score_stats["batch_items"]) / max(float(score_stats["batches"]), 1.0)
            ),
            "valid_scores": float(score_stats["valid_scores"]),
            "invalid_scores": float(score_stats["invalid_scores"]),
            "valid_score_rate": (
                float(score_stats["valid_scores"]) / max(float(score_stats["requests"]), 1.0)
            ),
            "output_count_mismatches": float(score_stats["output_count_mismatches"]),
            "choice_coverage": (
                float(score_stats["choice_coverage_sum"]) / max(float(score_stats["valid_scores"]), 1.0)
            ),
            "choice_entropy": (
                float(score_stats["choice_entropy_sum"]) / max(float(score_stats["valid_scores"]), 1.0)
            ),
            "choice_max_prob": (
                float(score_stats["choice_max_prob_sum"]) / max(float(score_stats["valid_scores"]), 1.0)
            ),
        }
        return scores, records

    def compute_step_rewards(self, dataset: DatasetRef):
        coroutine = self.async_compute_step_rewards(dataset)
        runtime = getattr(self.agent, "inference_runtime", None)
        if runtime is not None:
            return runtime.run_sync(coroutine)
        import asyncio

        return asyncio.run(coroutine)

    async def async_compute_step_rewards(self, dataset: DatasetRef):
        for name in (
            "last_step_judgements", "last_step_potentials", "last_step_transformed_potentials",
            "last_step_deltas", "last_step_delta_confidences", "last_step_mask",
        ):
            setattr(self, name, None)
        self.last_metrics = {}
        if torch is None:
            raise RuntimeError("torch is required for compute_step_rewards")
        self.compute_call_index += 1
        call_id = self.compute_call_index

        responses = dataset.batch["responses"]
        total_samples = len(dataset)
        rewards = torch.zeros_like(responses, dtype=torch.float32)

        all_steps_data = dataset.non_tensor_batch.get("steps")
        all_step_ids = dataset.batch.get("step_ids")
        if all_steps_data is None or all_step_ids is None:
            if self.strict_scoring_required:
                raise ValueError("Strict potential scoring requires trajectory steps and step_ids")
            logger.warning(f"[PotentialStepReward] Missing steps or step_ids. Skipping.")
            return rewards

        if "outcome_rewards" in dataset.batch:
            outcome_scores = dataset.batch["outcome_rewards"].sum(dim=-1)
        elif "token_level_scores" in dataset.batch:
            outcome_scores = dataset.batch["token_level_scores"].sum(dim=-1)
        else:
            raw_scores = [
                score.get("outcome", 0.0)
                for score in dataset.non_tensor_batch.get("reward_scores", [])
            ]
            outcome_scores = torch.tensor(raw_scores, device=responses.device, dtype=torch.float32)

        response_loss_mask = None
        if "loss_mask" in dataset.batch:
            response_len = responses.shape[-1]
            response_loss_mask = dataset.batch["loss_mask"][:, -response_len:].bool()

        prompts_text = self.tokenizer.batch_decode(
            dataset.batch["prompts"], skip_special_tokens=True
        )
        task_ids = dataset.non_tensor_batch.get("task_ids")
        rollout_uids = dataset.non_tensor_batch.get("rollout_uids")
        reward_scores = dataset.non_tensor_batch.get("reward_scores")
        step_text_sources = dataset.non_tensor_batch.get("step_text_sources")
        step_text_count_mismatches = dataset.non_tensor_batch.get(
            "step_text_count_mismatches"
        )
        step_text_observation_nonempty_rates = dataset.non_tensor_batch.get(
            "step_text_observation_nonempty_rates"
        )

        if self.strict_scoring_required:
            if (len(all_steps_data) != total_samples or all_step_ids.ndim != 2
                    or all_step_ids.shape[0] != total_samples
                    or all_step_ids.shape[1] < responses.shape[1]):
                raise ValueError("Potential trajectory steps/step_ids alignment mismatch")
        signal_mask = dataset.batch.get("response_mask", torch.ones_like(responses)).bool()
        attention = dataset.batch.get("attention_mask")
        if attention is not None:
            signal_mask = signal_mask & attention[:, -responses.shape[1]:].bool()
        if response_loss_mask is not None:
            signal_mask = signal_mask & response_loss_mask
        if self.strict_scoring_required:
            signal_mask = signal_mask & (all_step_ids[:, :responses.shape[1]] >= 0)
            for idx in range(total_samples):
                ids = all_step_ids[idx, :responses.shape[1]][signal_mask[idx]]
                if ids.numel() and (not all_steps_data[idx] or int(ids.max()) >= len(all_steps_data[idx])):
                    raise ValueError("Potential action step_ids do not align with visible trajectory steps")
        stats = defaultdict(int)
        active_indices = []
        for idx in range(total_samples):
            if self.strict_scoring_required and not signal_mask[idx].any():
                continue
            if response_loss_mask is not None and not response_loss_mask[idx].any():
                continue
            if idx >= len(all_steps_data) or len(all_steps_data[idx]) == 0:
                continue
            active_indices.append(idx)
            source = (
                str(step_text_sources[idx])
                if step_text_sources is not None and idx < len(step_text_sources)
                else "unknown"
            )
            if source in ("messages", "message_token_spans"):
                stats["step_text_messages_source"] += 1
            elif source == "response_ids_fallback":
                stats["step_text_response_ids_fallback"] += 1
            else:
                stats["step_text_unknown_source"] += 1
            mismatch = (
                int(step_text_count_mismatches[idx])
                if step_text_count_mismatches is not None
                and idx < len(step_text_count_mismatches)
                else 0
            )
            obs_rate = (
                float(step_text_observation_nonempty_rates[idx])
                if step_text_observation_nonempty_rates is not None
                and idx < len(step_text_observation_nonempty_rates)
                else 0.0
            )
            stats["step_text_count_mismatch_trajectories"] += int(mismatch != 0)
            stats["step_text_observation_nonempty_rate_sum"] += obs_rate

        requests = self._build_requests(
            prompts_text,
            all_steps_data,
            active_indices,
            task_ids=task_ids,
        )
        if self.recover_choice_scores:
            prefix_scores, score_records = await self.score_prefix_requests(requests, trajectory_steps=all_steps_data)
        else:
            prefix_scores, score_records = await self.score_prefix_requests(requests)

        if self.strict_scoring_required:
            expected_keys = (
                ({(r.global_index, r.prefix_count) for r in requests})
            )
            if set(prefix_scores) != expected_keys or any(not math.isfinite(value) for value in prefix_scores.values()):
                raise RuntimeError("Potential scoring returned incomplete or non-finite scores")

        max_step_count = max((len(steps) for steps in all_steps_data), default=0)
        step_potentials = torch.full(
            (total_samples, max_step_count + 1),
            float("nan"),
            dtype=torch.float32,
            device=responses.device,
        )
        step_transformed_potentials = torch.full(
            (total_samples, max_step_count + 1),
            float("nan"),
            dtype=torch.float32,
            device=responses.device,
        )
        step_deltas = torch.zeros(
            (total_samples, max_step_count),
            dtype=torch.float32,
            device=responses.device,
        )
        step_delta_confidences = torch.zeros(
            (total_samples, max_step_count),
            dtype=torch.float32,
            device=responses.device,
        )
        step_mask = torch.zeros(
            (total_samples, max_step_count),
            dtype=torch.bool,
            device=responses.device,
        )

        dump_records: List[Dict[str, Any]] = []
        for idx in active_indices:
            steps = all_steps_data[idx]
            raw_score = float(outcome_scores[idx].item())
            task_id = str(task_ids[idx]) if task_ids is not None else None
            query = prompts_text[idx]
            query_hash = short_hash(normalize_query_for_key(query))
            initial_key = build_initial_key(task_id, query)
            reward_score = (
                reward_scores[idx]
                if reward_scores is not None and idx < len(reward_scores)
                else None
            )
            terminal_outcome = self._resolve_terminal_outcome(
                raw_score,
                task_id=task_id,
                reward_score=reward_score,
            )
            terminal = (
                prefix_scores.get((idx, len(steps)), terminal_outcome)
                if self.terminal_anchor == "judge"
                else terminal_outcome
            )
            initial = (
                prefix_scores.get((idx, 0), self.initial_potential)
                if self.initial_mode == "judge"
                else self.initial_potential
            )
            prefix_values = [
                prefix_scores.get((idx, prefix_count), initial)
                for prefix_count in range(1, len(steps))
            ]
            previous_terminal = prefix_values[-1] if prefix_values else initial
            terminal_before_submission_policy = terminal
            if self.terminal_anchor == "judge":
                terminal = resolve_submission_terminal_potential(
                    steps=steps,
                    terminal=terminal,
                    previous=previous_terminal,
                    policy=self.submission_delta_policy,
                )
            deltas = compute_delta_rewards(
                prefix_values,
                terminal,
                initial_potential=initial,
                clip_delta=self.clip_delta,
                potential_transform=self.potential_transform,
                transform_eps=self.potential_transform_eps,
                terminal_residual_mode=self.terminal_residual_mode,
                terminal_residual_window=self.terminal_residual_window,
                terminal_residual_final_weight=self.terminal_residual_final_weight,
                terminal_residual_only_negative=self.terminal_residual_only_negative,
            )
            potentials = [initial] + prefix_values + [terminal]
            transformed_potentials = transform_potential_sequence(
                potentials,
                potential_transform=self.potential_transform,
                transform_eps=self.potential_transform_eps,
            )
            step_potentials[idx, : len(potentials)] = torch.tensor(
                potentials, device=responses.device, dtype=torch.float32
            )
            step_transformed_potentials[idx, : len(transformed_potentials)] = torch.tensor(
                transformed_potentials, device=responses.device, dtype=torch.float32
            )
            step_deltas[idx, : len(deltas)] = torch.tensor(
                deltas, device=responses.device, dtype=torch.float32
            )
            step_delta_confidences[idx, : len(deltas)] = 1.0
            step_mask[idx, : len(steps)] = True

            step_ids = all_step_ids[idx]
            trainable_mask = (
                signal_mask[idx] if self.strict_scoring_required else
                response_loss_mask[idx] if response_loss_mask is not None else None
            )
            token_indices = []
            mapped = 0
            for step_idx, delta in enumerate(deltas):
                matches = (step_ids == step_idx).nonzero(as_tuple=True)[0]
                bounded = matches[matches < rewards.shape[1]]
                if trainable_mask is not None and len(bounded) > 0:
                    bounded = bounded[trainable_mask[bounded]]
                if len(bounded) == 0:
                    token_indices.append(None)
                    continue
                token_idx = int(bounded[-1].item())
                token_indices.append(token_idx)
                rewards[idx, token_idx] = float(delta) * self.score_scale
                mapped += 1

            stats["trajectories"] += 1
            stats["steps"] += len(steps)
            stats["mapped_steps"] += mapped
            stats["initial_potential_sum"] += initial
            stats["terminal_potential_sum"] += terminal
            for value in prefix_values:
                stats["prefix_potential_sum"] += value
                stats["prefix_potential_count"] += 1
            for delta in deltas:
                abs_delta = abs(float(delta))
                stats["delta_abs_sum"] += abs_delta
                stats["delta_count"] += 1
                if delta > 1e-6:
                    stats["positive_deltas"] += 1
                elif delta < -1e-6:
                    stats["negative_deltas"] += 1
                else:
                    stats["zero_deltas"] += 1
            if self.dump_enabled:
                dump_records.append({
                    "call_id": call_id,
                    "timestamp": time.time(),
                    "global_index": idx,
                    "task_id": task_id,
                    "query": query,
                    "query_hash": query_hash,
                    "initial_key": initial_key,
                    "initial_mode": self.initial_mode,
                    "rollout_uid": (
                        str(rollout_uids[idx])
                        if rollout_uids is not None and idx < len(rollout_uids)
                        else None
                    ),
                    "method": self.method,
                    "potential_transform": self.potential_transform,
                    "potential_transform_eps": self.potential_transform_eps,
                    "terminal_anchor": self.terminal_anchor,
                    "submission_delta_policy": self.submission_delta_policy,
                    "outcome_score": raw_score,
                    "terminal_outcome_anchor": terminal_outcome,
                    "terminal_before_submission_policy": terminal_before_submission_policy,
                    "initial_potential": initial,
                    "terminal_potential": terminal,
                    "step_text_source": (
                        str(step_text_sources[idx])
                        if step_text_sources is not None and idx < len(step_text_sources)
                        else "unknown"
                    ),
                    "step_text_count_mismatch": (
                        int(step_text_count_mismatches[idx])
                        if step_text_count_mismatches is not None
                        and idx < len(step_text_count_mismatches)
                        else 0
                    ),
                    "step_text_observation_nonempty_rate": (
                        float(step_text_observation_nonempty_rates[idx])
                        if step_text_observation_nonempty_rates is not None
                        and idx < len(step_text_observation_nonempty_rates)
                        else 0.0
                    ),
                    "potentials": potentials,
                    "transformed_potentials": transformed_potentials,
                    "deltas": deltas,
                    "mapped_steps": mapped,
                    "token_indices": token_indices,
                    "action_visibility": summarize_action_visibility(
                        steps,
                        max_step_chars=self.max_step_chars,
                        max_thinking_chars=self.max_thinking_chars,
                    ),
                    "steps": steps if self.dump_include_steps else None,
                })

        if self.dump_enabled:
            dump_path = self.dump_dir / f"potential_call_{call_id:04d}.jsonl"
            with dump_path.open("a", encoding="utf-8") as f:
                for record in dump_records:
                    if record.get("steps") is None:
                        record.pop("steps", None)
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
                for record in score_records:
                    f.write(json.dumps({"call_id": call_id, **record}, ensure_ascii=False) + "\n")

        self.last_step_potentials = step_potentials
        self.last_step_transformed_potentials = step_transformed_potentials
        self.last_step_deltas = step_deltas
        self.last_step_delta_confidences = step_delta_confidences
        self.last_step_mask = step_mask
        score_stats = self._last_score_stats
        self.last_metrics = {
            "potential_call_index": float(call_id),
            "potential_strict_scoring": float(self.strict_scoring_required),
            "potential_method_choice_logits": float(self.method == "choice_logits"),
            "potential_initial_mode_judge": float(self.initial_mode == "judge"),
            "potential_terminal_anchor_judge": float(self.terminal_anchor == "judge"),
            "potential_submission_delta_policy_neutral": float(
                self.submission_delta_policy == "neutral"
            ),
            "potential_submission_delta_policy_nonnegative": float(
                self.submission_delta_policy == "nonnegative"
            ),
            "potential_transform_log": float(self.potential_transform == "log"),
            "potential_transform_logit": float(self.potential_transform == "logit"),
            "potential_transform_eps": float(self.potential_transform_eps),
            "potential_trajectory_count": float(stats["trajectories"]),
            "potential_prompt_count": float(score_stats.get("requests", len(requests))),
            "potential_prompt_batch_count": float(score_stats.get("batches", 0.0)),
            "potential_prompt_avg_batch_size": float(score_stats.get("avg_batch_size", 0.0)),
            "potential_score_valid_rate": float(score_stats.get("valid_score_rate", 0.0)),
            "potential_score_invalid_count": float(score_stats.get("invalid_scores", 0.0)),
            "potential_output_count_mismatches": float(
                score_stats.get("output_count_mismatches", 0.0)
            ),
            "potential_prompts_per_trajectory": (
                float(score_stats.get("requests", len(requests))) / max(float(stats["trajectories"]), 1.0)
            ),
            "potential_mapped_step_rate": (
                float(stats["mapped_steps"]) / max(float(stats["steps"]), 1.0)
            ),
            "potential_step_text_messages_source_rate": (
                float(stats["step_text_messages_source"])
                / max(float(stats["trajectories"]), 1.0)
            ),
            "potential_step_text_fallback_rate": (
                float(stats["step_text_response_ids_fallback"])
                / max(float(stats["trajectories"]), 1.0)
            ),
            "potential_step_text_unknown_source_rate": (
                float(stats["step_text_unknown_source"])
                / max(float(stats["trajectories"]), 1.0)
            ),
            "potential_step_text_count_mismatch_rate": (
                float(stats["step_text_count_mismatch_trajectories"])
                / max(float(stats["trajectories"]), 1.0)
            ),
            "potential_step_text_observation_nonempty_rate": (
                float(stats["step_text_observation_nonempty_rate_sum"])
                / max(float(stats["trajectories"]), 1.0)
            ),
            "potential_terminal_mean": (
                float(stats["terminal_potential_sum"]) / max(float(stats["trajectories"]), 1.0)
            ),
            "potential_initial_mean": (
                float(stats["initial_potential_sum"]) / max(float(stats["trajectories"]), 1.0)
            ),
            "potential_prefix_mean": (
                float(stats["prefix_potential_sum"]) / max(float(stats["prefix_potential_count"]), 1.0)
            ),
            "potential_delta_abs_mean": (
                float(stats["delta_abs_sum"]) / max(float(stats["delta_count"]), 1.0)
            ),
            "potential_delta_positive_rate": (
                float(stats["positive_deltas"]) / max(float(stats["delta_count"]), 1.0)
            ),
            "potential_delta_negative_rate": (
                float(stats["negative_deltas"]) / max(float(stats["delta_count"]), 1.0)
            ),
            "potential_delta_zero_rate": (
                float(stats["zero_deltas"]) / max(float(stats["delta_count"]), 1.0)
            ),
        }
        self.last_metrics.update({f"potential_{key}": float(value) for key, value in score_stats.items()
                                  if key.startswith("scoring_")})
        logger.info(
            f"[PotentialStepReward] call={call_id} method={self.method} trajectories={stats['trajectories']} prompts={len(requests)} mapped_step_rate={self.last_metrics['potential_mapped_step_rate']:.3f}",
        )
        return rewards
