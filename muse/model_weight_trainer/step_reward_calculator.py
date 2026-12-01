import torch
from typing import List, Dict, Tuple, Optional, Callable
from loguru import logger
from verl import DataProto
import re
import json
import time
import inspect
from pathlib import Path
from collections import defaultdict
from transformers import Qwen2Tokenizer, AutoTokenizer
from vllm import SamplingParams
import math
from tqdm import tqdm
from dataclasses import dataclass, asdict
import ast

THRESHOLD = 0

sys_msg_1003_relative = f"""You are an expert *process reward evaluator*, specializing in **attributional analysis** of multi-step solution trajectories.

**INPUT STRUCTURE:** The single message you receive always contains three labelled sections:
  1.  **TASK DESCRIPTION**   - The user's original request.
  2.  **SOLUTION TRAJECTORY** - A strictly numbered list of assistant steps. Each step describes an `ACTION` taken (and optionally an `OBSERVATION`).
  3.  **GROUP-RELATIVE OUTCOME ADVANTAGE** - The trajectory's std-floor-adjusted outcome relative to other trajectories sampled for the same task. Positive means relatively better, negative means relatively worse, and near zero means uncertain direction.

**YOUR TASK (STEP-LEVEL ATTRIBUTION):** Determine the local causal quality of every step.
Judge **each step independently** from its ACTION/OBSERVATION and how later steps use (or fail to use) its result. The relative advantage supplies trajectory context and later controls the net reward budget, but it must not override local evidence for a GOOD/NEUTRAL/BAD label.

Use a **marginal-contribution and outcome-potential standard**: compare the trajectory immediately before and after the step. A step is not GOOD merely because it was valid, successful, or later mentioned. It must add evidence-supported progress toward a plausible successful final state by changing task state, reducing a material uncertainty, selecting the correct target/action, or establishing a necessary condition for a later task-specific action.

**EVALUATION RULES:**

* Mark a step as **GOOD** only if it makes concrete, task-specific progress:
  it increases evidence-supported progress toward a plausible successful final state; resolves a material uncertainty; selects or parameterizes the next action correctly; obtains information that is actually used to identify the target object or choose the next API/action; establishes a required credential/session/precondition for a later task-specific operation; makes a correct external or internal state change; repairs an earlier blocker and directly unlocks progress; or finalizes when the preceding trajectory evidence already supports completion.
* Mark a step as **NEUTRAL** when it is valid and harmless but mainly generic scaffolding whose result is not yet task-discriminating: authentication, credential retrieval, listing available tools/APIs, reading a schema, ordinary pagination/data fetching, printing or inspecting values, confirming an expected state, or other setup. These steps are not automatically GOOD, but promote them to GOOD when the trajectory shows their result was necessary to choose the correct target/action, avoid a concrete error, or enable a later task-specific state change.
* Mark a step as **BAD** if it causes an error, uses a wrong API/argument, repeats work without new information, retrieves information that is unused, follows a wrong direction, undoes progress, changes the target state incorrectly, or finalizes an incorrect/incomplete task.
* A GOOD step may appear in a low-scoring trajectory, and a BAD step may appear in a high-scoring trajectory. Do not force a label to agree with the final score.

**GUARDRAILS:**
* Do **not** label all steps the same unless every step independently meets the same criterion.
* A successful tool/API call is not automatically GOOD.
* “Needed later”, “retrieved successfully”, or “checked the API” alone is insufficient evidence for GOOD; the trajectory must show what decision, target, parameter, or later state change depended on it.
* **Unused or later-discarded outputs** generally indicate **BAD** unless the step's value is still demonstrable elsewhere.
* **Finalization** that submits an incorrect or incomplete outcome must be **BAD**.
* On a failed trajectory, a final answer, final submission, or complete_task call should be **BAD or NEUTRAL**, never GOOD merely because it attempted to finish.
* Keep analyses **concise** and **text-bound** (no external assumptions).

**FOCUS:** Judge based on **objective contribution to task completion**, not effort or intent.

**OUTPUT FORMAT:** Reply with strict JSONL, one JSON object per line.
Each line must contain exactly these keys:
`{{"step_id": N, "reasoning": "<short reason>", "judgement": "GOOD"}}`
or
`{{"step_id": N, "reasoning": "<short reason>", "judgement": "NEUTRAL"}}`
or
`{{"step_id": N, "reasoning": "<short reason>", "judgement": "BAD"}}`
where `N` is the zero-based step index.

Do not write analysis paragraphs, markdown bullets, section headers, code fences, or summary text. The `reasoning` value must be a short evidence phrase, not a multi-sentence analysis. Output one JSON object per step and nothing else."""

sys_msg_1003_absolute = f"""You are an expert *process reward evaluator*, specializing in **attributional analysis** of multi-step solution trajectories.

**INPUT STRUCTURE:** The single message you receive always contains three labelled sections:
  1.  **TASK DESCRIPTION**   - The user's original request.
  2.  **SOLUTION TRAJECTORY** - A strictly numbered list of assistant steps. Each step describes an `ACTION` taken (and optionally an `OBSERVATION`).
  3.  **OUTCOME BACKGROUND** - Whether the trajectory actually completed the task, using the rollout's explicit success tag when available. This is background only for interpreting downstream evidence; it must not change the local GOOD/NEUTRAL/BAD definition.

**YOUR TASK (STEP-LEVEL ATTRIBUTION):** Determine the local causal quality of every step.
Judge **each step independently** from its ACTION/OBSERVATION and how later steps use (or fail to use) its result. The absolute outcome is **not** the criterion for the label. It is used later by the trainer to choose the sign of the process-reward budget, after your local labels have already been parsed.

Your labels must answer only this local question: **did this step itself causally improve, preserve, or damage progress toward the task?** Do not infer GOOD because the trajectory succeeded, and do not infer BAD because the trajectory failed.

Use a **marginal-contribution and outcome-potential standard**: compare the trajectory immediately before and after the step. A step is not GOOD merely because it was valid, successful, or later mentioned. It must add evidence-supported progress toward a plausible successful final state by changing task state, reducing a material uncertainty, selecting the correct target/action, or establishing a necessary condition for a later task-specific action.

**EVALUATION RULES:**

* Mark a step as **GOOD** only if it makes concrete, task-specific progress:
  it increases evidence-supported progress toward a plausible successful final state; resolves a material uncertainty; selects or parameterizes the next action correctly; obtains information that is actually used to identify the target object or choose the next API/action; establishes a required credential/session/precondition for a later task-specific operation; makes a correct external or internal state change; repairs an earlier blocker and directly unlocks progress; or finalizes when the preceding trajectory evidence already supports completion.
* Mark a step as **NEUTRAL** when it is valid and harmless but mainly generic scaffolding whose result is not yet task-discriminating: authentication, credential retrieval, listing available tools/APIs, reading a schema, ordinary pagination/data fetching, printing or inspecting values, confirming an expected state, or other setup. These steps are not automatically GOOD, but promote them to GOOD when the trajectory shows their result was necessary to choose the correct target/action, avoid a concrete error, or enable a later task-specific state change.
* Mark a step as **BAD** if it causes an error, uses a wrong API/argument, repeats work without new information, retrieves information that is unused, follows a wrong direction, undoes progress, changes the target state incorrectly, or finalizes an incorrect/incomplete task.
* A GOOD step may appear in a failed trajectory, and a BAD step may appear in a successful trajectory. Do not force a label to agree with the final outcome.
* The final success/failure label is handled by the trainer, not by this judge. Your output should remain a local attribution map.

**GUARDRAILS:**
* Do **not** label all steps the same unless every step independently meets the same criterion.
* A successful tool/API call is not automatically GOOD.
* “Needed later”, “retrieved successfully”, or “checked the API” alone is insufficient evidence for GOOD; the trajectory must show what decision, target, parameter, or later state change depended on it.
* **Unused or later-discarded outputs** generally indicate **BAD** unless the step's value is still demonstrable elsewhere.
* **Finalization** that submits an incorrect or incomplete outcome must be **BAD**.
* On a failed trajectory, a final answer, final submission, or complete_task call should be **BAD or NEUTRAL**, never GOOD merely because it attempted to finish.
* Keep analyses **concise** and **text-bound** (no external assumptions).

**FOCUS:** Judge based on **objective contribution to task completion**, not effort or intent.

**OUTPUT FORMAT:** Reply with strict JSONL, one JSON object per line.
Each line must contain exactly these keys:
`{{"step_id": N, "reasoning": "<short reason>", "judgement": "GOOD"}}`
or
`{{"step_id": N, "reasoning": "<short reason>", "judgement": "NEUTRAL"}}`
or
`{{"step_id": N, "reasoning": "<short reason>", "judgement": "BAD"}}`
where `N` is the zero-based step index.

Do not write analysis paragraphs, markdown bullets, section headers, code fences, or summary text. The `reasoning` value must be a short evidence phrase, not a multi-sentence analysis. Output one JSON object per step and nothing else."""

sys_msg_1003_value_delta_relative = f"""You are an expert *process reward evaluator*, specializing in **marginal value-delta analysis** of multi-step solution trajectories.

**INPUT STRUCTURE:** The single message you receive always contains three labelled sections:
  1.  **TASK DESCRIPTION**   - The user's original request.
  2.  **SOLUTION TRAJECTORY** - A strictly numbered list of assistant steps. Each step describes an `ACTION` taken (and optionally an `OBSERVATION`).
  3.  **GROUP-RELATIVE OUTCOME ADVANTAGE** - The trajectory's std-floor-adjusted outcome relative to other trajectories sampled for the same task. This is trajectory context only; do not force local labels to match it.

**YOUR TASK (STEP-LEVEL VALUE DELTA):** Judge each step by the marginal change from immediately **before** the step to immediately **after** the step.

Ask these questions for every step:
1. Did this step move the trajectory closer to correct task completion?
2. Did this step reduce material uncertainty about the target object, API, parameter, state, credential, constraint, or next action?
3. Did this step eliminate an incorrect branch or narrow the action space toward a correct branch?
4. Did later steps actually use the information, state, or precondition produced by this step?

Estimate a numeric value delta:
* Positive delta: the step increases the chance of eventual success by changing the task state correctly, identifying the correct target/action/API/parameter, reducing material uncertainty used later, establishing a necessary precondition for a later task-specific operation, ruling out a concrete wrong branch, repairing a blocker, or correctly finalizing when completion is already supported.
* Near-zero delta: the step is harmless but does not materially change success probability, does not reduce a decision-relevant uncertainty, merely repeats known information, or performs setup/inspection whose result is not used.
* Negative delta: the step decreases the chance of success by causing an error without useful information, selecting the wrong target/API/parameter, changing state incorrectly, increasing confusion, repeating work without new information, following an incorrect branch, using retrieved information incorrectly, or finalizing an incomplete/incorrect task.

**GUARDRAILS:**
* Routine-looking steps can be GOOD when they reduce material uncertainty or enable a later correct task-specific action.
* A successful API call is not automatically GOOD; it must improve success probability or reduce useful uncertainty.
* Information gain must be material and used. If retrieved information is ignored, repeated, or irrelevant to later decisions, do not mark it GOOD.
* Do not infer GOOD merely because the whole trajectory scored well, and do not infer BAD merely because the whole trajectory scored poorly.
* Keep analyses concise and text-bound. Do not rely on external assumptions.

**OUTPUT FORMAT:** Reply with strict JSONL, one JSON object per line.
Each line must contain exactly these keys:
`{{"step_id": N, "delta": D, "confidence": C, "reasoning": "<short reason>"}}`
where `N` is the zero-based step index, `D` is a numeric value in [-1, 1], and `C` is a numeric confidence in [0, 1].

Do not write analysis paragraphs, markdown bullets, section headers, code fences, or summary text. The `reasoning` value must be a short evidence phrase, not a multi-sentence analysis. Output one JSON object per step and nothing else."""

sys_msg_1003_value_delta_absolute = f"""You are an expert *process reward evaluator*, specializing in **marginal value-delta analysis** of multi-step solution trajectories.

**INPUT STRUCTURE:** The single message you receive always contains three labelled sections:
  1.  **TASK DESCRIPTION**   - The user's original request.
  2.  **SOLUTION TRAJECTORY** - A strictly numbered list of assistant steps. Each step describes an `ACTION` taken (and optionally an `OBSERVATION`).
  3.  **OUTCOME BACKGROUND** - Whether the trajectory actually completed the task, using the rollout's explicit success tag when available. This is background only; it must not force local labels.

**YOUR TASK (STEP-LEVEL VALUE DELTA):** Judge each step by the marginal change from immediately **before** the step to immediately **after** the step.

Ask these questions for every step:
1. Did this step move the trajectory closer to correct task completion?
2. Did this step reduce material uncertainty about the target object, API, parameter, state, credential, constraint, or next action?
3. Did this step eliminate an incorrect branch or narrow the action space toward a correct branch?
4. Did later steps actually use the information, state, or precondition produced by this step?

Estimate a numeric value delta:
* Positive delta: the step increases the chance of eventual success by changing the task state correctly, identifying the correct target/action/API/parameter, reducing material uncertainty used later, establishing a necessary precondition for a later task-specific operation, ruling out a concrete wrong branch, repairing a blocker, or correctly finalizing when completion is already supported.
* Near-zero delta: the step is harmless but does not materially change success probability, does not reduce a decision-relevant uncertainty, merely repeats known information, or performs setup/inspection whose result is not used.
* Negative delta: the step decreases the chance of success by causing an error without useful information, selecting the wrong target/API/parameter, changing state incorrectly, increasing confusion, repeating work without new information, following an incorrect branch, using retrieved information incorrectly, or finalizing an incomplete/incorrect task.

**GUARDRAILS:**
* Routine-looking steps can be GOOD when they reduce material uncertainty or enable a later correct task-specific action.
* A successful API call is not automatically GOOD; it must improve success probability or reduce useful uncertainty.
* Information gain must be material and used. If retrieved information is ignored, repeated, or irrelevant to later decisions, do not mark it GOOD.
* A GOOD step may appear in a failed trajectory, and a BAD step may appear in a successful trajectory. Do not force local labels to match the final outcome.
* Keep analyses concise and text-bound. Do not rely on external assumptions.

**OUTPUT FORMAT:** Reply with strict JSONL, one JSON object per line.
Each line must contain exactly these keys:
`{{"step_id": N, "delta": D, "confidence": C, "reasoning": "<short reason>"}}`
where `N` is the zero-based step index, `D` is a numeric value in [-1, 1], and `C` is a numeric confidence in [0, 1].

Do not write analysis paragraphs, markdown bullets, section headers, code fences, or summary text. The `reasoning` value must be a short evidence phrase, not a multi-sentence analysis. Output one JSON object per step and nothing else."""

# Backward-compatible name used by older imports/tests.
sys_msg_1003 = sys_msg_1003_relative

def rescale_score(score: float, threshold: float = THRESHOLD) -> float:
    """
    Rescales the input score based on the specified threshold.
    If the threshold is 0.5, the score is returned as is.
    If the threshold is 0, the score is rescaled to range from -1 to 1.

    Args:
        score (float): The input score to be rescaled.
        threshold (float): The threshold value for rescaling. Default is 0.

    Returns:
        float: The rescaled score.
    """
    if threshold == 0.5:
        return score
    elif threshold == 0:
        return (score - 0.5) * 2
    else:
        raise ValueError("Threshold must be either 0 or 0.5.")

def compute_group_relative_outcome_advantages(
    outcome_scores: torch.Tensor,
    group_ids: torch.Tensor,
    *,
    active_mask: Optional[torch.Tensor] = None,
    std_floor: float = 0.05,
    normalize_by_std: bool = True,
    epsilon: float = 1e-6,
) -> torch.Tensor:
    """Center trajectory outcomes within each GRPO group.

    This helper is shared by the PRM prompt path and the final VISA advantage
    path. Keeping one implementation prevents the judge from seeing an
    absolute success/failure direction while PPO later trains with a different,
    group-relative direction.

    Args:
        outcome_scores: ``(B,)`` scalar outcome after all trajectory-level
            transformations, including optional outcome squaring and the
            existing step-count penalty.
        group_ids: ``(B,)`` GRPO group identifier.
        active_mask: optional ``(B,)`` mask. Replay dummies are inactive and do
            not affect group mean/std.
        std_floor: smooth floor in ``sqrt(std^2 + floor^2)``.
        normalize_by_std: when false, return mean-centered outcomes.

    Returns:
        ``(B,)`` group-relative outcome advantages. Inactive rows remain zero.
    """
    if outcome_scores.ndim != 1 or group_ids.ndim != 1:
        raise ValueError("outcome_scores and group_ids must both have shape (B,)")
    if outcome_scores.shape[0] != group_ids.shape[0]:
        raise ValueError("outcome_scores and group_ids must have the same batch size")

    result = torch.zeros_like(outcome_scores)
    if active_mask is None:
        active_mask = torch.ones_like(outcome_scores, dtype=torch.bool)
    else:
        active_mask = active_mask.to(device=outcome_scores.device, dtype=torch.bool)

    floor = max(float(std_floor), 0.0)
    for gid in torch.unique(group_ids):
        group_mask = (group_ids == gid) & active_mask
        values = outcome_scores[group_mask]
        if values.numel() == 0:
            continue

        centered = values - values.mean()
        if normalize_by_std and values.numel() > 1:
            std = values.std(unbiased=False)
            if floor > 0:
                denom = torch.sqrt(std.square() + floor ** 2 + epsilon)
            else:
                denom = std + epsilon
            centered = centered / denom
        result[group_mask] = centered

    return result


def infer_outcome_success(
    raw_score: float,
    *,
    task_id: Optional[str] = None,
    explicit_success: Optional[bool] = None,
    synthetic_threshold: float = 0.6,
) -> bool:
    """Resolve the trajectory outcome using the rollout's actual semantics.

    ``explicit_success`` is authoritative. Rollout managers pass their
    ``success`` result into ``Reward.success_rate``, so current training samples
    normally reach this function with an explicit label. Score thresholds are
    retained only for old replay/debug samples that do not contain that field:

    * synthetic tasks (``synth_*``): score >= ``synthetic_threshold``;
    * original environment tasks: score >= 1.0.

    A single threshold such as 0.5 is incorrect here: an original task may have
    a positive partial score without completing the task.
    """
    if explicit_success is not None:
        return bool(explicit_success)
    if not math.isfinite(raw_score):
        return False
    if str(task_id or "").startswith("synth_"):
        return raw_score >= synthetic_threshold
    return raw_score >= 1.0


def _explicit_success_from_reward_score(reward_score: object) -> Optional[bool]:
    """Read the success tag preserved by ``LinearCMT.set_reward``.

    New samples store it as ``success_rate`` (exactly 0.0 or 1.0). The other
    names support replay files produced by older or external data paths.
    """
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

@dataclass
class StepEvaluationParseResult:
    """Structured result of parsing one judge response.

    ``labels`` is position-aligned with the trajectory steps and therefore always
    has length ``num_steps``. Valid labels are the strings ``GOOD``, ``NEUTRAL``,
    and ``BAD``. A missing judgment is represented by ``None`` and must produce
    zero reward for that step. ``NEUTRAL`` and ``None`` are intentionally
    distinct: the former is a valid judge decision, while the latter is a parse
    failure. Keeping missing labels explicit is important because compacting the
    parsed labels would shift every later judgment to the wrong trajectory step.

    ``label_sources`` has the same shape as ``labels``. It is used only for
    diagnostics, so the training reward remains unchanged:
      - ``strict``: exact ``Step N Judgment: GOOD|NEUTRAL|BAD`` format.
      - ``section_explicit``: label from a per-step ``Judgment:`` line.
      - ``section_terminal``: label recovered from a GOOD/BAD token near the end
        of that step's Markdown section.
      - ``None``: no valid label was parsed for this step.
    """

    labels: List[Optional[str]]
    label_sources: List[Optional[str]]
    parsed_count: int
    coverage: float
    missing_indices: List[int]
    duplicate_indices: List[int]
    out_of_range_indices: List[int]
    parse_mode: str


@dataclass
class StepDeltaParseResult(StepEvaluationParseResult):
    """Parsed value-delta records from the PRM judge.

    ``deltas`` and ``confidences`` are position-aligned with ``labels``. Missing
    records use ``None``. Valid deltas are clamped to [-1, 1] and confidences to
    [0, 1] before allocation code sees them.
    """

    deltas: List[Optional[float]]
    confidences: List[Optional[float]]


def _normalize_jsonish_text(response: str) -> str:
    """Remove common wrappers around model-produced JSONL.

    Qwen sometimes wraps a perfectly usable JSONL answer in ```json fences, or
    adds a short sentence before the first object. The parser below extracts
    objects by braces, so this helper only strips obvious fence tokens instead
    of trying to rewrite arbitrary prose.
    """
    text = response or ""
    text = re.sub(r"```(?:json|jsonl)?", "", text, flags=re.I)
    text = text.replace("```", "")
    return text.strip()


def _iter_jsonish_objects(response: str) -> List[str]:
    """Extract top-level JSON/Python-dict object strings from noisy text.

    A simple line-based JSONL parser is too brittle for the actual judge:
    outputs may be fenced, may contain single quotes, or may include a short
    prefix before the records. This scanner returns balanced ``{...}`` blocks
    while respecting quoted strings, so braces inside the reasoning text do not
    split an object.
    """
    text = _normalize_jsonish_text(response)
    objects: List[str] = []
    start: Optional[int] = None
    depth = 0
    quote: Optional[str] = None
    escape = False

    for idx, ch in enumerate(text):
        if quote is not None:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == quote:
                quote = None
            continue

        if ch in {"'", '"'}:
            quote = ch
            continue
        if ch == "{":
            if depth == 0:
                start = idx
            depth += 1
            continue
        if ch == "}" and depth > 0:
            depth -= 1
            if depth == 0 and start is not None:
                objects.append(text[start:idx + 1])
                start = None

    return objects


def _loads_jsonish_object(obj_text: str) -> Optional[dict]:
    """Parse one JSON-ish object.

    First try strict JSON. If the judge used Python-style single quotes, fall
    back to ``ast.literal_eval``. We intentionally do not evaluate arbitrary
    expressions; both paths only accept literal object syntax.
    """
    try:
        obj = json.loads(obj_text)
    except json.JSONDecodeError:
        try:
            obj = ast.literal_eval(obj_text)
        except (SyntaxError, ValueError):
            return None
    return obj if isinstance(obj, dict) else None


def _parse_step_index(value: object) -> Optional[int]:
    """Normalize ``step_id`` variants such as ``3`` or ``"Step 3"``."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str):
        match = re.search(r"\d+", value)
        if match:
            return int(match.group(0))
    return None


def _parse_judgement_value(value: object) -> Optional[str]:
    """Normalize a valid three-way step judgment."""
    if not isinstance(value, str):
        return None
    label = value.strip().upper()
    return label if label in {"GOOD", "NEUTRAL", "BAD"} else None


def _parse_clamped_float(value: object, *, lower: float, upper: float) -> Optional[float]:
    """Parse a finite scalar and clamp it into the requested range."""
    if isinstance(value, bool) or value is None:
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(parsed):
        return None
    return min(max(parsed, lower), upper)


def _label_from_delta(delta: float, neutral_threshold: float) -> str:
    """Map a continuous value delta to the legacy three-way label."""
    threshold = max(float(neutral_threshold), 0.0)
    if delta > threshold:
        return "GOOD"
    if delta < -threshold:
        return "BAD"
    return "NEUTRAL"


def _parse_jsonl_evaluation_result(
    response: str,
    num_steps: int,
    min_coverage: float,
) -> StepEvaluationParseResult:
    """Parse JSONL step judgments.

    Expected record shape:
      ``{"step_id": 0, "judgement": "GOOD", "reasoning": "..."}``

    The parser also accepts ``judgment``/``label`` and ``step``/``id`` as
    backward-compatible key aliases. Records outside ``0..num_steps-1`` are
    ignored; duplicate in-range records use the last judgment, matching the
    old numbered-line parser's correction behavior.
    """
    parsed: Dict[int, str] = {}
    duplicates: set[int] = set()
    out_of_range: List[int] = []
    label_sources: Dict[int, str] = {}
    objects = _iter_jsonish_objects(response)

    # If the answer is a JSON array rather than JSONL, accept it as a practical
    # fallback. JSONL remains preferred because it survives truncation better.
    if not objects:
        normalized = _normalize_jsonish_text(response)
        try:
            top_level = json.loads(normalized)
        except json.JSONDecodeError:
            try:
                top_level = ast.literal_eval(normalized)
            except (SyntaxError, ValueError):
                top_level = None
        if isinstance(top_level, list):
            objects = [repr(item) for item in top_level if isinstance(item, dict)]

    for obj_text in objects:
        obj = _loads_jsonish_object(obj_text)
        if obj is None:
            continue

        step_idx = None
        for key in ("step_id", "step", "id", "step_index"):
            if key in obj:
                step_idx = _parse_step_index(obj[key])
                break

        label = None
        for key in ("judgement", "judgment", "label", "verdict"):
            if key in obj:
                label = _parse_judgement_value(obj[key])
                break

        if step_idx is None or label is None:
            continue
        if not 0 <= step_idx < num_steps:
            out_of_range.append(step_idx)
            continue
        if step_idx in parsed:
            duplicates.add(step_idx)
        parsed[step_idx] = label
        label_sources[step_idx] = "jsonl"

    labels: List[Optional[str]] = [None] * num_steps
    sources: List[Optional[str]] = [None] * num_steps
    for step_idx, label in parsed.items():
        labels[step_idx] = label
        sources[step_idx] = label_sources[step_idx]

    parsed_count = len(parsed)
    coverage = parsed_count / max(num_steps, 1)
    missing_indices = [idx for idx, label in enumerate(labels) if label is None]
    if coverage < min_coverage:
        raise ValueError(
            "JSONL step judgment coverage below threshold: "
            f"parsed={parsed_count}/{num_steps} ({coverage:.3f}), "
            f"required={min_coverage:.3f}"
        )

    return StepEvaluationParseResult(
        labels=labels,
        label_sources=sources,
        parsed_count=parsed_count,
        coverage=coverage,
        missing_indices=missing_indices,
        duplicate_indices=sorted(duplicates),
        out_of_range_indices=out_of_range,
        parse_mode="jsonl",
    )


def parse_batch_delta_evaluation_result(
    response: str,
    num_steps: int,
    min_coverage: float = 0.8,
    neutral_threshold: float = 0.05,
) -> StepDeltaParseResult:
    """Parse JSONL value-delta step judgments.

    Expected record shape:
      ``{"step_id": 0, "delta": 0.4, "confidence": 0.8}``

    ``value_delta`` is accepted as an alias for ``delta``. Confidence is
    optional and defaults to 1.0. Deltas are clamped to [-1, 1], confidence to
    [0, 1], and labels are derived with ``neutral_threshold`` for existing
    diagnostics and fallback code paths.
    """
    if num_steps < 0:
        raise ValueError(f"num_steps must be non-negative, got {num_steps}")
    if not 0.0 <= min_coverage <= 1.0:
        raise ValueError(f"min_coverage must be in [0, 1], got {min_coverage}")
    if num_steps == 0:
        return StepDeltaParseResult([], [], 0, 1.0, [], [], [], "jsonl_delta", [], [])

    parsed_deltas: Dict[int, float] = {}
    parsed_confidences: Dict[int, float] = {}
    duplicates: set[int] = set()
    out_of_range: List[int] = []
    objects = _iter_jsonish_objects(response)

    if not objects:
        normalized = _normalize_jsonish_text(response)
        try:
            top_level = json.loads(normalized)
        except json.JSONDecodeError:
            try:
                top_level = ast.literal_eval(normalized)
            except (SyntaxError, ValueError):
                top_level = None
        if isinstance(top_level, list):
            objects = [repr(item) for item in top_level if isinstance(item, dict)]

    for obj_text in objects:
        obj = _loads_jsonish_object(obj_text)
        if obj is None:
            continue

        step_idx = None
        for key in ("step_id", "step", "id", "step_index"):
            if key in obj:
                step_idx = _parse_step_index(obj[key])
                break

        delta = None
        for key in ("delta", "value_delta", "score", "step_delta"):
            if key in obj:
                delta = _parse_clamped_float(obj[key], lower=-1.0, upper=1.0)
                break
        if step_idx is None or delta is None:
            continue
        if not 0 <= step_idx < num_steps:
            out_of_range.append(step_idx)
            continue
        if step_idx in parsed_deltas:
            duplicates.add(step_idx)

        confidence = 1.0
        for key in ("confidence", "conf"):
            if key in obj:
                parsed_conf = _parse_clamped_float(obj[key], lower=0.0, upper=1.0)
                confidence = 1.0 if parsed_conf is None else parsed_conf
                break

        parsed_deltas[step_idx] = delta
        parsed_confidences[step_idx] = confidence

    labels: List[Optional[str]] = [None] * num_steps
    sources: List[Optional[str]] = [None] * num_steps
    deltas: List[Optional[float]] = [None] * num_steps
    confidences: List[Optional[float]] = [None] * num_steps
    for step_idx, delta in parsed_deltas.items():
        labels[step_idx] = _label_from_delta(delta, neutral_threshold)
        sources[step_idx] = "jsonl_delta"
        deltas[step_idx] = delta
        confidences[step_idx] = parsed_confidences[step_idx]

    parsed_count = len(parsed_deltas)
    coverage = parsed_count / max(num_steps, 1)
    missing_indices = [idx for idx, delta in enumerate(deltas) if delta is None]
    if coverage < min_coverage:
        raise ValueError(
            "JSONL step delta coverage below threshold: "
            f"parsed={parsed_count}/{num_steps} ({coverage:.3f}), "
            f"required={min_coverage:.3f}"
        )

    return StepDeltaParseResult(
        labels=labels,
        label_sources=sources,
        parsed_count=parsed_count,
        coverage=coverage,
        missing_indices=missing_indices,
        duplicate_indices=sorted(duplicates),
        out_of_range_indices=out_of_range,
        parse_mode="jsonl_delta",
        deltas=deltas,
        confidences=confidences,
    )


def parse_batch_evaluation_result(
    response: str,
    num_steps: int,
    min_coverage: float = 0.8,
    parse_mode: str = "jsonl",
    allow_section_explicit: bool = True,
    allow_section_terminal: bool = False,
) -> StepEvaluationParseResult:
    """Parse strict, numbered step judgments without positional guessing.

    The preferred format is ``Step N Judgment: GOOD|BAD``. The fallback behavior
    is intentionally configurable because more labels are not always better for
    RL:

      - ``parse_mode="jsonl"`` accepts one JSON object per step. This is the
        preferred path for new runs.
      - ``parse_mode="strict"`` accepts only exact numbered judgments.
      - ``parse_mode="section_explicit"`` additionally accepts Markdown step
        sections only when the section contains an explicit ``Judgment:`` /
        ``Verdict:`` / ``Label:`` line.
      - ``parse_mode="section_terminal"`` also accepts a bare GOOD/BAD token near
        the end of each step section. This maximizes parse coverage, but it is
        noisier because explanatory text can end with optimistic labels.

    We never use a response-level list of GOOD/BAD tokens, because that can
    silently assign a judgment to the wrong step.

    Partial output is accepted when at least ``min_coverage`` of the expected
    steps has a valid numbered judgment. Missing steps stay as ``None`` and later
    receive zero reward. This preserves useful labels when the judge omits a
    small number of steps, which commonly happens for the final
    ``complete_task`` action.

    Duplicate in-range step numbers use the last judgment. This is deterministic
    and matches normal text correction behavior, while the duplicate indices are
    retained for monitoring. Out-of-range numbers are ignored rather than being
    allowed to affect coverage or reward mapping.

    Args:
        response: Raw post-thinking judge answer.
        num_steps: Number of steps in the trajectory, with valid indices
            ``0 .. num_steps - 1``.
        min_coverage: Minimum fraction of expected steps that must be parsed.
        parse_mode: Highest-risk parser path to allow. See the mode list above.
        allow_section_explicit: Backward-compatible switch for explicit section
            labels. Set to ``False`` for strict-only parsing.
        allow_section_terminal: Backward-compatible switch for terminal section
            labels. Defaults to ``False`` because this fallback is the noisiest.

    Returns:
        A position-aligned :class:`StepEvaluationParseResult`.

    Raises:
        ValueError: If arguments are invalid or valid numbered coverage is below
            ``min_coverage``.
    """
    if num_steps < 0:
        raise ValueError(f"num_steps must be non-negative, got {num_steps}")
    if not 0.0 <= min_coverage <= 1.0:
        raise ValueError(f"min_coverage must be in [0, 1], got {min_coverage}")
    allowed_parse_modes = {"jsonl", "strict", "section_explicit", "section_terminal"}
    if parse_mode not in allowed_parse_modes:
        raise ValueError(
            f"parse_mode must be one of {sorted(allowed_parse_modes)}, got {parse_mode!r}"
        )
    allow_section_explicit = allow_section_explicit and parse_mode in {
        "section_explicit",
        "section_terminal",
    }
    allow_section_terminal = allow_section_terminal and parse_mode == "section_terminal"
    if num_steps == 0:
        return StepEvaluationParseResult([], [], 0, 1.0, [], [], [], "empty")

    if parse_mode == "jsonl":
        try:
            return _parse_jsonl_evaluation_result(
                response,
                num_steps,
                min_coverage,
            )
        except ValueError as jsonl_error:
            # Keep a narrow compatibility fallback so old debug runs and any
            # stale judge prompt do not become all-zero. This fallback still
            # requires exact numbered lines unless the caller explicitly enables
            # section modes below.
            try:
                return parse_batch_evaluation_result(
                    response,
                    num_steps,
                    min_coverage=min_coverage,
                    parse_mode="strict",
                    allow_section_explicit=False,
                    allow_section_terminal=False,
                )
            except ValueError as strict_error:
                raise ValueError(
                    f"{jsonl_error}; strict fallback also failed: {strict_error}"
                )
    def _finalize(
        parsed: Dict[int, str],
        duplicates: set[int],
        out_of_range: List[int],
        mode: str,
        label_sources_by_step: Optional[Dict[int, str]] = None,
    ) -> StepEvaluationParseResult:
        """Build the aligned parse result and enforce the coverage threshold."""
        labels: List[Optional[str]] = [None] * num_steps
        label_sources: List[Optional[str]] = [None] * num_steps
        label_sources_by_step = label_sources_by_step or {}
        for step_idx, label in parsed.items():
            labels[step_idx] = label
            label_sources[step_idx] = label_sources_by_step.get(step_idx, mode)

        parsed_count = len(parsed)
        coverage = parsed_count / num_steps
        missing_indices = [idx for idx, label in enumerate(labels) if label is None]
        if coverage < min_coverage:
            raise ValueError(
                "Numbered step judgment coverage below threshold: "
                f"parsed={parsed_count}/{num_steps} ({coverage:.3f}), "
                f"required={min_coverage:.3f}, mode={mode}"
            )

        return StepEvaluationParseResult(
            labels=labels,
            label_sources=label_sources,
            parsed_count=parsed_count,
            coverage=coverage,
            missing_indices=missing_indices,
            duplicate_indices=sorted(duplicates),
            out_of_range_indices=out_of_range,
            parse_mode=mode,
        )

    numbered: Dict[int, str] = {}
    duplicate_indices: set[int] = set()
    out_of_range_indices: List[int] = []
    pattern = r"Step\s+(\d+)\s+Judgment:\s*(GOOD|NEUTRAL|BAD)\b"

    for match in re.finditer(pattern, response or "", flags=re.I):
        step_idx = int(match.group(1))
        label = match.group(2).upper()
        if not 0 <= step_idx < num_steps:
            out_of_range_indices.append(step_idx)
            continue
        if step_idx in numbered:
            duplicate_indices.add(step_idx)
        numbered[step_idx] = label

    try:
        return _finalize(
            numbered,
            duplicate_indices,
            out_of_range_indices,
            "strict",
            {step_idx: "strict" for step_idx in numbered},
        )
    except ValueError as strict_error:
        if not allow_section_explicit and not allow_section_terminal:
            raise strict_error

        # Strict parsing failed. Try a controlled fallback for the common model
        # style:
        #
        #   **Step 4**: explanation ...
        #   - Judgment: GOOD
        #
        # The key safety property is that the GOOD/BAD token is searched only
        # within the section headed by the same step number. We never use a
        # response-level list of GOOD/BAD tokens, because that is the failure mode
        # that caused label shifts before.
        section_labels: Dict[int, str] = {}
        section_label_sources: Dict[int, str] = {}
        section_duplicates: set[int] = set()
        section_out_of_range: List[int] = []
        section_heads = list(
            re.finditer(
                r"(?:^|\n)\s*(?:[-*]\s*)?(?:\*\*)?Step\s+(\d+)"
                r"(?:\*\*)?\s*[:\-]",
                response or "",
                flags=re.I,
            )
        )
        local_judgment_pattern = re.compile(
            r"(?:^|\n)\s*(?:[-*]\s*)?"
            r"(?:Judg(?:e)?ment|Verdict|Label)\s*[:\-]\s*(GOOD|NEUTRAL|BAD)\b",
            flags=re.I,
        )
        any_label_pattern = re.compile(r"\b(GOOD|NEUTRAL|BAD)\b", flags=re.I)

        for i, heading in enumerate(section_heads):
            step_idx = int(heading.group(1))
            if not 0 <= step_idx < num_steps:
                section_out_of_range.append(step_idx)
                continue

            section_start = heading.end()
            section_end = section_heads[i + 1].start() if i + 1 < len(section_heads) else len(response or "")
            section_text = (response or "")[section_start:section_end]

            label_match = None
            label_source = None
            if allow_section_explicit:
                # First prefer explicit per-section judgment lines. This covers
                # Markdown bullet output like "- Judgment: GOOD". It is less
                # strict than ``Step N Judgment`` but still anchored to a local
                # judgment field, so it is much safer than a bare GOOD/BAD word.
                local_matches = list(local_judgment_pattern.finditer(section_text))
                label_match = local_matches[-1] if local_matches else None
                label_source = "section_explicit" if label_match is not None else None

            if label_match is None and allow_section_terminal:
                # Some Qwen outputs put the label as the final sentence in the
                # section: "**Step 0**: ... This was necessary. GOOD."  Accept
                # only the last GOOD/BAD token and only when it is near the end of
                # this step's section. This avoids grabbing early explanatory
                # phrases such as "GOOD or BAD based on...".
                label_candidates = list(any_label_pattern.finditer(section_text))
                if label_candidates:
                    candidate = label_candidates[-1]
                    trailing_text = section_text[candidate.end():].strip()
                    if len(trailing_text) <= 120:
                        label_match = candidate
                        label_source = "section_terminal"

            if label_match is None:
                continue

            if step_idx in section_labels:
                section_duplicates.add(step_idx)
            section_labels[step_idx] = label_match.group(1).upper()
            section_label_sources[step_idx] = label_source or "section"

        try:
            return _finalize(
                section_labels,
                section_duplicates,
                section_out_of_range,
                "section",
                section_label_sources,
            )
        except ValueError as section_error:
            raise ValueError(f"{strict_error}; section fallback also failed: {section_error}")

def build_batch_reward_evaluation_prompt(
    query: str,
    steps: list[dict],
    overall_adv: float,
    outcome_success: Optional[bool] = None,
    outcome_success_source: str = "unknown",
    outcome_score: Optional[float] = None,
    trajectory_direction_mode: str = "group_relative",
    judge_prompt_style: str = "attribution",
    max_step_chars: int = 2000,
) -> list[dict]:
    """
    Constructs a structured prompt for evaluating the reward of a batch of steps in a given task.

    Args:
        query (str): The original request or task description.
        steps (list[dict]): A list of dictionaries, each representing a step in the solution trajectory.
        overall_adv (float): Group-relative trajectory advantage, supplied only as retrospective evidence. It does not select a different GOOD/NEUTRAL/BAD rule.
        outcome_success: Absolute success/failure label when available.
        outcome_success_source: Where the absolute label came from.
        outcome_score: Raw/processed scalar outcome shown for diagnostics.
        trajectory_direction_mode: Chooses the prompt's trajectory context:
            ``group_relative`` keeps the old relative-advantage context;
            ``absolute_outcome`` shows absolute success/failure context while
            still reporting relative advantage as confidence evidence.
        judge_prompt_style: Chooses the step-labeling rubric:
            ``attribution`` uses the existing causal attribution prompt;
            ``value_delta`` asks whether the step moved closer to success,
            reduced uncertainty, or pruned wrong branches.
        max_step_chars (int, optional): The maximum number of characters allowed for each step. Defaults to 2000.

    Returns:
        list[dict]: A list of dictionaries, each containing a 'role' and 'content' key, representing the system and user messages.
    """
    direction_mode = str(trajectory_direction_mode or "group_relative").lower()
    prompt_style = str(judge_prompt_style or "attribution").lower()
    if prompt_style == "value_delta":
        sys_msg = (
            sys_msg_1003_value_delta_absolute
            if direction_mode == "absolute_outcome"
            else sys_msg_1003_value_delta_relative
        )
    else:
        if direction_mode == "absolute_outcome":
            sys_msg = sys_msg_1003_absolute
        else:
            sys_msg = sys_msg_1003_relative
    def _trim(s: str) -> str:
        if not s: return ""
        return s if len(s) <= max_step_chars else s[:max_step_chars] + "\n…"

    user_parts = [
        "### TASK DESCRIPTION",
        query,
        "",
        f"### SOLUTION TRAJECTORY  (total {len(steps)} steps)",
    ]

    for i, st in enumerate(steps):
        block = [
            f">>> EVAL-STEP {i} <<<",
            "<|ACTION|>",
            _trim(st.get("action","")),
            "<|END|>",
        ]
        obs = st.get("observation")
        if obs:
            block += ["<|OBSERVATION|>", _trim(obs), "<|END|>"]
        user_parts.append("\n".join(block))

    user_parts += ["", "---"]
    if direction_mode == "absolute_outcome":
        status = (
            "SUCCESS" if outcome_success is True
            else "FAILURE" if outcome_success is False
            else "UNKNOWN"
        )
        score_text = (
            f"{float(outcome_score):+.4f}"
            if outcome_score is not None and math.isfinite(float(outcome_score))
            else "unknown"
        )
        user_parts += [
            (
                f"**OUTCOME BACKGROUND ONLY {status} "
                f"(source={outcome_success_source}, score={score_text})**"
            ),
            f"**GROUP-RELATIVE CONFIDENCE {overall_adv:+.4f} (trainer-only budget magnitude; do not use as a local label rule)**",
        ]
    else:
        user_parts += [
            f"**GROUP-RELATIVE OUTCOME ADVANTAGE {overall_adv:+.4f} (std-floor adjusted)**",
        ]
    if prompt_style == "value_delta":
        reminder_lines = [
            "Evaluation reminder:",
            "• Judge the value delta from immediately before the step to immediately after it.",
            "• GOOD means the step increased success probability, reduced material uncertainty, or pruned a wrong branch.",
            "• NEUTRAL means success probability and decision-relevant uncertainty were roughly unchanged.",
            "• BAD means the step decreased success probability, increased confusion, chose a wrong branch, or damaged state.",
            "• Setup/inspection can be GOOD only when later steps use it to choose a target/API/action/parameter or enable a task-specific state change.",
            "• Information that is ignored, repeated, or irrelevant is not GOOD.",
            "• Outcome/background fields are trainer context; do not force local labels to match the final outcome.",
        ]
        examples = [
            "{\"step_id\": 0, \"delta\": 0.35, \"confidence\": 0.80, \"reasoning\": \"login enabled later requested update\"}",
            "{\"step_id\": 1, \"delta\": 0.55, \"confidence\": 0.85, \"reasoning\": \"schema identified correct update argument\"}",
            "{\"step_id\": 2, \"delta\": -0.70, \"confidence\": 0.90, \"reasoning\": \"wrong parameter caused API error\"}",
        ]
    else:
        reminder_lines = [
            "Evaluation reminder:",
            "• Apply the same marginal-contribution rule regardless of final success/failure.",
            "• Outcome/background fields are for the trainer; do not let them force local labels.",
            "• GOOD requires outcome-potential gain: concrete evidence-supported progress toward a plausible successful final state.",
            "• Setup or inspection is not automatically GOOD: login, credentials, tool/API/spec/schema lookup, listing, fetching, printing, and confirmation need downstream relevance.",
            "• Promote setup/inspection to GOOD when it identifies the target, selects the next API/action, avoids a concrete error, or enables a later task-specific state change.",
            "• A successful or later-used call is not automatically GOOD.",
            "• Errors, wrong state changes, repetition, unused output, and incorrect finalization are BAD.",
            "• In failed trajectories, final answer/submission/complete_task steps are BAD or NEUTRAL, not GOOD for merely finishing.",
        ]
        examples = [
            "{\"step_id\": 0, \"reasoning\": \"login enabled later requested update\", \"judgement\": \"GOOD\"}",
            "{\"step_id\": 1, \"reasoning\": \"updated the requested alarm to correct time\", \"judgement\": \"GOOD\"}",
            "{\"step_id\": 2, \"reasoning\": \"used wrong argument and caused API error\", \"judgement\": \"BAD\"}",
        ]

    user_parts += reminder_lines + [
        "",
        "REQUIRED OUTPUT FORMAT:",
        f"Output exactly {len(steps)} JSONL records, one for every trajectory step.",
        f"The step indices must be continuous from 0 through {max(len(steps) - 1, 0)}.",
        "Do not omit the final step, including a final complete_task or submission step.",
        (
            "Each line must be one standalone JSON object with keys in this exact order: "
            "step_id, delta, confidence, reasoning."
            if prompt_style == "value_delta"
            else "Each line must be one standalone JSON object with keys in this exact order: step_id, reasoning, judgement."
        ),
        (
            "Use numeric delta in [-1, 1] and numeric confidence in [0, 1]."
            if prompt_style == "value_delta"
            else "Use judgement value exactly \"GOOD\", \"NEUTRAL\", or \"BAD\"."
        ),
        "The reasoning value must be one short evidence phrase, no longer than 12 words.",
        "Do not output separate analysis lines, markdown, bullets, section titles, code fences, or blank lines.",
        "",
        "Example for a three-step trajectory:",
        *examples,
        "",
        # Keep the format instruction at the absolute end of the user message.
        # Long trajectories can push earlier system/user constraints far away
        # from the generation boundary. Qwen then tends to enter its familiar
        # "The user wants me to..." analysis pattern and may spend the entire
        # token budget repeatedly recounting steps without emitting any JSON.
        "FINAL OUTPUT CONTRACT - START THE ANSWER IMMEDIATELY:",
        f"Your answer must contain exactly {len(steps)} non-empty lines.",
        "The very first character of your answer must be `{`.",
        f"Line K must be the JSON object for step_id K, for K=0 through {max(len(steps) - 1, 0)}.",
        "Every line must end after the closing `}` of that one JSON object.",
        "Do not explain the task, recount the trajectory, verify the step count, or repeat any record.",
        "Do not write any text before the first JSON object or after the final JSON object.",
        "BEGIN JSONL NOW.",
    ]

    return [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": "\n".join(user_parts)},
    ]

class StepRewardCalculator:
    """
    Step-wise Reward Calculator (Process Reward Model / Self-Correction).

    This class applies the evolving model itself as a verifier to attribute scores to individual trajectory steps based on the final outcome.

    Workflow:
    1. Extract: Extract query, step text, and outcome reward from DataProto.
    2. Context: Treat the outcome as retrospective evidence without changing GOOD/NEUTRAL/BAD definitions through success/failure branches.
    3. Construct: Build local causal-quality attribution prompts to judge whether each step advances the task.
    4. Inference: Generate in batches through the agent batch_inference interface.
    5. Map: Parse GOOD/NEUTRAL/BAD judgments and map scores to the token-level reward tensor through step_ids.
    """
    def __init__(
        self,
        config: Dict,
        agent=None,
        tokenizer=None,
        run_dir: str | Path = ".",
    ):
        self.config = config
        self.agent = agent
        if tokenizer is not None:
            self.tokenizer = tokenizer
        else:
            model_path = self.config.get('agent', {}).get('model_path')
            self.tokenizer: Qwen2Tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token


        # Read PRM reward hyperparameters
        # GOOD: positive incentive; BAD: penalty
        # MUSEModelWeightTrainer receives the complete experiment config, while a few
        # legacy callers pass the training section directly. Support both
        # layouts so PRM settings cannot silently fall back to defaults.
        train_cfg: Dict = config.get('training', config)
        algo_cfg: Dict = train_cfg.get('algorithm', config.get('algorithm', {}))
        prm_cfg = algo_cfg.get("prm_config", {})
        self.good_reward = prm_cfg.get('prm_good_reward', 0.2)
        self.bad_reward = prm_cfg.get('prm_bad_reward', -0.2)
        self.format_penality = algo_cfg.get('format_penality', -0.5)
        # This is only a compatibility fallback for old samples without the
        # rollout success tag. Current synthetic-task labels come directly from
        # TaskFilter's LLM judge through Reward.success_rate.
        self.synthetic_success_threshold = float(
            prm_cfg.get("synthetic_success_threshold", 0.6)
        )
        self.trajectory_direction_mode = str(
            prm_cfg.get("trajectory_direction_mode", "group_relative")
        ).lower()
        allowed_direction_modes = {"group_relative", "absolute_outcome"}
        if self.trajectory_direction_mode not in allowed_direction_modes:
            raise ValueError(
                "algorithm.prm_config.trajectory_direction_mode must be one of "
                f"{sorted(allowed_direction_modes)}, got {self.trajectory_direction_mode!r}"
            )
        self.judge_prompt_style = str(
            prm_cfg.get("judge_prompt_style", "attribution")
        ).lower()
        allowed_prompt_styles = {"attribution", "value_delta"}
        if self.judge_prompt_style not in allowed_prompt_styles:
            raise ValueError(
                "algorithm.prm_config.judge_prompt_style must be one of "
                f"{sorted(allowed_prompt_styles)}, got {self.judge_prompt_style!r}"
            )

        # PRM judging should be reproducible and format-stable. Do not inherit
        # the agent's reflection temperature, which is intentionally creative.
        self.prm_temperature = float(prm_cfg.get("judge_temperature", 0.0))
        self.prm_max_tokens = int(
            prm_cfg.get("judge_max_tokens", config.get("agent", {}).get("max_tokens", 4096))
        )
        # A judge response does not need to be discarded merely because it omits
        # one label. We accept sufficiently complete numbered output and map only
        # the labels that are actually present. The remaining steps receive zero
        # reward, never an inferred label from neighboring text.
        self.min_parse_coverage = float(prm_cfg.get("min_parse_coverage", 0.8))
        if not 0.0 <= self.min_parse_coverage <= 1.0:
            raise ValueError(
                "algorithm.prm_config.min_parse_coverage must be in [0, 1], "
                f"got {self.min_parse_coverage}"
            )
        self.delta_neutral_threshold = float(
            prm_cfg.get("delta_neutral_threshold", 0.05)
        )
        if not 0.0 <= self.delta_neutral_threshold <= 1.0:
            raise ValueError(
                "algorithm.prm_config.delta_neutral_threshold must be in [0, 1], "
                f"got {self.delta_neutral_threshold}"
            )
        self.parse_mode = str(prm_cfg.get("parse_mode", "jsonl"))
        allowed_parse_modes = {"jsonl", "strict", "section_explicit", "section_terminal"}
        if self.parse_mode not in allowed_parse_modes:
            raise ValueError(
                "algorithm.prm_config.parse_mode must be one of "
                f"{sorted(allowed_parse_modes)}, got {self.parse_mode!r}"
            )
        # These two booleans are mostly for ablation convenience. ``parse_mode``
        # is the main knob:
        #   jsonl             -> exact structured {"step_id", "judgement"} records
        #   strict            -> exact "Step N Judgment" only
        #   section_explicit  -> also accept local "Judgment: GOOD/BAD" fields
        #   section_terminal  -> also accept a bare final GOOD/BAD token
        self.allow_section_explicit = bool(
            prm_cfg.get("allow_section_explicit", self.parse_mode != "strict")
        )
        self.allow_section_terminal = bool(
            prm_cfg.get("allow_section_terminal", self.parse_mode == "section_terminal")
        )
        # Optional trajectory-level safety gate for an over-optimistic PRM.
        # Gate only a failed trajectory whose parsed labels are mostly GOOD;
        # successful trajectories and informative failures remain trainable.
        self.quality_gate_enabled = bool(prm_cfg.get("quality_gate_enabled", False))
        self.max_failed_trajectory_good_ratio = float(
            prm_cfg.get("max_failed_trajectory_good_ratio", 0.6)
        )
        if not 0.0 <= self.max_failed_trajectory_good_ratio <= 1.0:
            raise ValueError(
                "algorithm.prm_config.max_failed_trajectory_good_ratio must "
                f"be in [0, 1], got {self.max_failed_trajectory_good_ratio}"
            )
        self.prm_sampling_params = SamplingParams(
            temperature=self.prm_temperature,
            max_tokens=self.prm_max_tokens,
            skip_special_tokens=False,
        )

        # Each compute_step_rewards call gets one JSONL file. Keeping raw model
        # output beside parse/mapping metadata makes failures inspectable after
        # a long run without flooding the training log.
        self.dump_enabled = bool(prm_cfg.get("dump_judge_outputs", False))
        self.dump_include_steps = bool(prm_cfg.get("dump_include_steps", False))
        self.dump_dir = Path(run_dir) / "step_reward_debug"
        if self.dump_enabled:
            self.dump_dir.mkdir(parents=True, exist_ok=True)
        self.compute_call_index = 0
        self.last_metrics: Dict[str, float] = {}
        # Step-aligned three-way labels from the latest PRM call:
        #   2 = GOOD, 1 = NEUTRAL, 0 = BAD, -1 = missing/unmapped/gated.
        # Shape is (B, K_max), independent of response-token positions. Keep
        # this separate from legacy sparse ``step_rewards`` because NEUTRAL has
        # zero legacy reward and would otherwise be indistinguishable from a
        # missing judgment.
        self.last_step_judgements: Optional[torch.Tensor] = None
        self.last_step_mask: Optional[torch.Tensor] = None
        self.last_step_deltas: Optional[torch.Tensor] = None
        self.last_step_delta_confidences: Optional[torch.Tensor] = None

        self.eval_batch_size = config.get('evaluation', {}).get('batch_size', 32)

        logger.info(
            f"[StepRewardCalculator] Init with GOOD={self.good_reward}, "
            f"BAD={self.bad_reward}, judge_temperature={self.prm_temperature}, "
            f"judge_max_tokens={self.prm_max_tokens}, "
            f"min_parse_coverage={self.min_parse_coverage}, "
            f"delta_neutral_threshold={self.delta_neutral_threshold}, "
            f"parse_mode={self.parse_mode}, "
            f"allow_section_explicit={self.allow_section_explicit}, "
            f"allow_section_terminal={self.allow_section_terminal}, "
            f"quality_gate_enabled={self.quality_gate_enabled}, "
            f"judge_prompt_style={self.judge_prompt_style}, "
            f"trajectory_direction_mode={self.trajectory_direction_mode}, "
            f"max_failed_trajectory_good_ratio={self.max_failed_trajectory_good_ratio}, "
            f"dump_dir={self.dump_dir}"
        )

    def _run_agent_async_batch(
        self,
        messages: List[List[Dict[str, str]]],
        sampling_params: Optional[SamplingParams] = None,
        **kwargs,
    ) -> List[str]:
        """Use Agent's async API at the synchronous Trainer boundary."""
        async_fn = getattr(self.agent, "async_batch_inference", None)
        runtime = getattr(self.agent, "inference_runtime", None)
        if not callable(async_fn) or runtime is None:
            raise RuntimeError(
                "Step reward inference requires Agent.async_batch_inference; "
                "the synchronous Agent API is deployment-only"
            )
        return list(
            runtime.run_sync(
                async_fn(
                    messages,
                    sampling_params=sampling_params,
                    **kwargs,
                )
            )
            or []
        )

    def _write_dump_records(self, dump_file: Path, records: List[Dict]) -> None:
        """Append JSONL diagnostics without allowing I/O errors to stop RL."""
        if not self.dump_enabled or not records:
            return
        try:
            with open(dump_file, "a", encoding="utf-8") as f:
                for record in records:
                    f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        except Exception as e:
            logger.warning(f"[PRM] Failed to dump judge outputs to {dump_file}: {e}")

    @staticmethod
    def _extract_judge_answer(raw_text: str) -> tuple[str, str | None]:
        """Extract the post-thinking answer and identify truncated thinking."""
        text = (raw_text or "").strip()
        if "</think>" in text:
            return text.split("</think>")[-1].strip(), None
        if "<think>" in text:
            # No closing tag means generation likely hit max_tokens before the
            # formatted judgments were produced. Do not parse reasoning text as
            # labels because it may mention GOOD/BAD hypothetically.
            return "", "unclosed_think"
        return text, None



    def compute_step_rewards(self, dataset: DataProto) -> torch.Tensor:
        """
        Compute dense step-level rewards with automatic batching for large datasets.
        """
        self.last_metrics = {}
        self.last_step_judgements = None
        self.last_step_mask = None
        self.last_step_deltas = None
        self.last_step_delta_confidences = None
        if not callable(getattr(self.agent, "async_batch_inference", None)):
            logger.error(f"Agent async inference is NOT set! Skipping PRM.")
            return torch.zeros_like(dataset.batch['responses'], dtype=torch.float32)

        total_responses_ids: torch.Tensor = dataset.batch['responses']
        total_samples = len(dataset)
        final_reward_tensor: torch.Tensor = torch.zeros_like(total_responses_ids, dtype=torch.float32)
        all_steps_data = dataset.non_tensor_batch.get('steps')
        max_step_count = max(
            (len(steps) for steps in all_steps_data),
            default=0,
        ) if all_steps_data is not None else 0
        final_judgement_tensor = torch.full(
            (total_samples, max_step_count),
            fill_value=-1,
            dtype=torch.int8,
            device=total_responses_ids.device,
        )
        final_step_mask = torch.zeros(
            (total_samples, max_step_count),
            dtype=torch.bool,
            device=total_responses_ids.device,
        )
        final_delta_tensor = torch.zeros(
            (total_samples, max_step_count),
            dtype=torch.float32,
            device=total_responses_ids.device,
        )
        final_delta_confidence_tensor = torch.zeros(
            (total_samples, max_step_count),
            dtype=torch.float32,
            device=total_responses_ids.device,
        )
        if all_steps_data is not None:
            for sample_idx, steps in enumerate(all_steps_data):
                final_step_mask[sample_idx, :len(steps)] = True
        self.last_step_judgements = final_judgement_tensor
        self.last_step_mask = final_step_mask
        self.last_step_deltas = final_delta_tensor
        self.last_step_delta_confidences = final_delta_confidence_tensor

        self.compute_call_index += 1
        call_id = self.compute_call_index
        dump_file = self.dump_dir / f"prm_call_{call_id:04d}.jsonl"

        # Counters describe the full path from judge generation to token-level
        # reward. They distinguish parsing failures from mapping failures and
        # from valid but homogeneous GOOD/BAD labels.
        stats = defaultdict(int)
        stats["total_trajectories"] = total_samples
        group_labels = defaultdict(list)

        device = total_responses_ids.device

        # outcome_rewards already contains the configured step-count penalty.
        # token_level_scores may additionally contain step/format rewards and
        # therefore must not define trajectory direction when outcome exists.
        if "outcome_rewards" in dataset.batch:
            all_outcome_scores = dataset.batch["outcome_rewards"].sum(dim=-1)
        elif "token_level_scores" in dataset.batch:
            all_outcome_scores = dataset.batch["token_level_scores"].sum(dim=-1)
        else:
            raw_scores = [s.get('outcome', 0.0) for s in dataset.non_tensor_batch["reward_scores"]]
            all_outcome_scores = torch.tensor(raw_scores, device=device, dtype=torch.float32)

        all_step_ids = dataset.batch.get('step_ids')
        all_step_text_sources = dataset.non_tensor_batch.get('step_text_sources')
        all_step_text_count_mismatches = dataset.non_tensor_batch.get('step_text_count_mismatches')
        all_step_text_observation_nonempty_rates = dataset.non_tensor_batch.get(
            'step_text_observation_nonempty_rates'
        )
        all_response_loss_mask = None
        if 'loss_mask' in dataset.batch:
            # ``loss_mask`` is stored over prompt+response.  The PRM reward tensor
            # is response-only, so slice the tail to align with
            # dataset.batch['responses'] / final_reward_tensor.
            response_len = total_responses_ids.shape[-1]
            all_response_loss_mask = dataset.batch['loss_mask'][:, -response_len:].bool()
        all_task_ids = dataset.non_tensor_batch.get('task_ids')
        all_rollout_uids = dataset.non_tensor_batch.get('rollout_uids')
        all_reward_scores = dataset.non_tensor_batch.get('reward_scores')
        all_group_ids = dataset.batch.get('group_ids')

        all_relative_outcomes = dataset.batch.get(
            "group_relative_outcome_advantages"
        )
        if all_relative_outcomes is None:
            if all_group_ids is None:
                logger.warning(
                    f"[PRM] Missing group_ids; relative outcome context defaults to zero."
                )
                all_relative_outcomes = torch.zeros_like(all_outcome_scores)
            else:
                train_cfg = self.config.get('training', self.config)
                algo_cfg = train_cfg.get(
                    'algorithm', self.config.get('algorithm', {})
                )
                response_mask = dataset.batch.get('response_mask')
                if all_response_loss_mask is not None:
                    # Shape-only replay/dummy rows can still contain response
                    # tokens, but they have no actor-loss tokens. Excluding
                    # them keeps the group-relative outcome direction aligned
                    # with trajectories that can actually update the policy.
                    active_mask = all_response_loss_mask.any(dim=-1)
                else:
                    active_mask = (
                        response_mask.bool().any(dim=-1)
                        if response_mask is not None else None
                    )
                all_relative_outcomes = compute_group_relative_outcome_advantages(
                    all_outcome_scores,
                    all_group_ids,
                    active_mask=active_mask,
                    std_floor=algo_cfg.get('std_floor', 0.05),
                    normalize_by_std=algo_cfg.get(
                        'norm_adv_by_std_in_grpo', True
                    ),
                )

        # Absolute success is retained only for backward-compatible metrics.
        # Prompt direction, budget direction, and the optional quality gate use
        # all_relative_outcomes instead.
        all_outcome_successes = []
        all_outcome_success_sources = []
        absolute_outcome_directions = torch.zeros(
            total_samples,
            device=device,
            dtype=torch.float32,
        )
        for sample_idx in range(total_samples):
            task_id = str(all_task_ids[sample_idx]) if all_task_ids is not None else None
            reward_score = (
                all_reward_scores[sample_idx]
                if all_reward_scores is not None and sample_idx < len(all_reward_scores)
                else None
            )
            explicit_success = _explicit_success_from_reward_score(reward_score)
            raw_score = float(all_outcome_scores[sample_idx].item())
            outcome_success = infer_outcome_success(
                raw_score,
                task_id=task_id,
                explicit_success=explicit_success,
                synthetic_threshold=self.synthetic_success_threshold,
            )
            all_outcome_successes.append(outcome_success)
            absolute_outcome_directions[sample_idx] = 1.0 if outcome_success else -1.0
            if explicit_success is not None:
                all_outcome_success_sources.append("reward_success_tag")
                stats["outcome_success_from_tag"] += 1
            elif str(task_id or "").startswith("synth_"):
                all_outcome_success_sources.append("synthetic_score_fallback")
                stats["outcome_success_from_synthetic_fallback"] += 1
            else:
                all_outcome_success_sources.append("original_score_fallback")
                stats["outcome_success_from_original_fallback"] += 1
        # Trainer-side step attribution can choose whether the trajectory sign
        # comes from group-relative ranking or absolute success/failure. Store
        # this on the same DataProto so the prompt context and PPO allocation
        # cannot silently disagree.
        dataset.batch["absolute_outcome_directions"] = absolute_outcome_directions

        if all_step_ids is None or all_steps_data is None:
            logger.warning(f"[PRM] Missing 'step_ids' or 'steps'. Skipping.")
            return final_reward_tensor

        logger.info(f"[PRM] Starting evaluation for {total_samples} samples (Batch Size: {self.eval_batch_size})...")

        for start_idx in tqdm(range(0, total_samples, self.eval_batch_size), desc="Computing Step rewards", unit="batch"):
            end_idx = min(start_idx + self.eval_batch_size, total_samples)

            # 1. Slice a mini-batch
            batch_prompts_ids = dataset.batch['prompts'][start_idx:end_idx]
            batch_outcome_scores = all_outcome_scores[start_idx:end_idx]
            batch_steps_data = all_steps_data[start_idx:end_idx]
            batch_step_ids = all_step_ids[start_idx:end_idx]
            batch_response_loss_mask = (
                all_response_loss_mask[start_idx:end_idx]
                if all_response_loss_mask is not None else None
            )

            # 2. Decode queries
            batch_prompts_text = self.tokenizer.batch_decode(batch_prompts_ids, skip_special_tokens=True)

            # 3. Construct prompts
            current_batch_messages = []
            current_request_mapping = []

            # --- Change 1: bound iteration by the actual length ---
            # Base the iteration count strictly on the prompt length to avoid IndexError when batch_steps_data is shorter
            actual_num_samples = len(batch_prompts_text)

            for i in range(actual_num_samples):
                query = batch_prompts_text[i]

                # --- Change 2: defensive access ---
                # Check that index i is within step-data bounds to resolve index-offset errors such as "Error: 25"
                if i >= len(batch_steps_data) or i >= len(batch_step_ids):
                    logger.warning(f"Skipping malformed sample at relative idx {i} due to data mismatch.")
                    current_batch_messages.append(None)
                    current_request_mapping.append([])
                    continue

                sample_steps = batch_steps_data[i]
                sample_step_ids = batch_step_ids[i]
                sample_response_loss_mask = (
                    batch_response_loss_mask[i]
                    if batch_response_loss_mask is not None and i < len(batch_response_loss_mask)
                    else None
                )
                if sample_response_loss_mask is not None and not sample_response_loss_mask.any():
                    # This row is only present to preserve batch/group shape
                    # (for replay padding or dummy samples). It cannot carry
                    # actor gradients, so skip PRM judging instead of letting
                    # it lower token-backed metrics or bias label statistics.
                    current_batch_messages.append(None)
                    current_request_mapping.append([])
                    stats["inactive_loss_mask_trajectories"] += 1
                    continue
                stats["trajectories_with_steps"] += int(len(sample_steps) > 0)
                stats["expected_steps"] += len(sample_steps)

                global_idx = start_idx + i
                step_text_source = (
                    str(all_step_text_sources[global_idx])
                    if all_step_text_sources is not None and global_idx < len(all_step_text_sources)
                    else "unknown"
                )
                step_text_mismatch = (
                    int(all_step_text_count_mismatches[global_idx])
                    if all_step_text_count_mismatches is not None
                    and global_idx < len(all_step_text_count_mismatches)
                    else 0
                )
                step_text_obs_rate = (
                    float(all_step_text_observation_nonempty_rates[global_idx])
                    if all_step_text_observation_nonempty_rates is not None
                    and global_idx < len(all_step_text_observation_nonempty_rates)
                    else 0.0
                )
                if step_text_source in ("messages", "message_token_spans"):
                    stats["step_text_messages_source"] += 1
                elif step_text_source == "response_ids_fallback":
                    stats["step_text_response_ids_fallback"] += 1
                else:
                    stats["step_text_unknown_source"] += 1
                stats["step_text_count_mismatch_trajectories"] += int(step_text_mismatch != 0)
                stats["step_text_observation_nonempty_rate_sum"] += step_text_obs_rate

                outcome_success = all_outcome_successes[global_idx]
                relative_outcome = float(all_relative_outcomes[global_idx].item())
                if outcome_success:
                    stats["success_trajectories"] += 1
                else:
                    stats["failed_trajectories"] += 1
                if relative_outcome > 0:
                    stats["relative_positive_trajectories"] += 1
                elif relative_outcome < 0:
                    stats["relative_negative_trajectories"] += 1
                else:
                    stats["relative_neutral_trajectories"] += 1
                if outcome_success and relative_outcome < 0:
                    stats["success_relative_negative_trajectories"] += 1
                if (not outcome_success) and relative_outcome > 0:
                    stats["failed_relative_positive_trajectories"] += 1
                if relative_outcome != 0:
                    relative_sign = 1 if relative_outcome > 0 else -1
                    absolute_sign = 1 if outcome_success else -1
                    if relative_sign != absolute_sign:
                        stats["relative_absolute_sign_mismatches"] += 1

                messages = build_batch_reward_evaluation_prompt(
                    query=query,
                    steps=sample_steps,
                    overall_adv=relative_outcome,
                    outcome_success=outcome_success,
                    outcome_success_source=all_outcome_success_sources[global_idx],
                    outcome_score=float(batch_outcome_scores[i].item()),
                    trajectory_direction_mode=self.trajectory_direction_mode,
                    judge_prompt_style=self.judge_prompt_style,
                )
                current_batch_messages.append(messages)

                # Find Token Indices
                step_end_indices = []
                for k in range(len(sample_steps)):
                    matches = (sample_step_ids == k).nonzero(as_tuple=True)[0]
                    if len(matches) > 0:
                        # Prefer the last trainable token of the assistant
                        # action.  When the token parser fails to recover the
                        # user/env role header, observation tokens can be tagged
                        # with the previous step id; those tokens have
                        # response_loss_mask=0 and must not become PRM
                        # endpoints.
                        bounded_matches = matches[matches < final_reward_tensor.shape[1]]
                        if sample_response_loss_mask is not None and len(bounded_matches) > 0:
                            trainable_matches = bounded_matches[
                                sample_response_loss_mask[bounded_matches]
                            ]
                        else:
                            trainable_matches = bounded_matches

                        if len(trainable_matches) > 0:
                            step_end_indices.append(trainable_matches[-1].item())
                            stats["step_token_trainable_endpoint_mappings"] += 1
                        else:
                            step_end_indices.append(None)
                            stats["step_token_no_trainable_endpoint"] += 1
                    else:
                        step_end_indices.append(None)
                current_request_mapping.append(step_end_indices)

            # 4. Run inference (vLLM)
            # Filter invalid samples previously marked None
            valid_messages = [m for m in current_batch_messages if m is not None]
            if not valid_messages: continue

            try:
                # Use an assistant "{" prefill when the Agent supports it.
                # The prefix is continued by the chat template and restored in
                # the returned text by the Agent, so the existing JSONL parser
                # still receives a complete first object. This option is passed
                # only by PRM; normal rollout/evaluation inference is unchanged.
                inference_signature = inspect.signature(
                    self.agent.async_batch_inference
                )
                inference_kwargs = {}
                if "remove_thinking" in inference_signature.parameters:
                    inference_kwargs["remove_thinking"] = True
                if "assistant_prefill" in inference_signature.parameters:
                    inference_kwargs["assistant_prefill"] = "{"
                raw_generated_texts = self._run_agent_async_batch(
                    valid_messages,
                    self.prm_sampling_params,
                    **inference_kwargs,
                )
                raw_generated_texts = list(raw_generated_texts or [])
                if len(raw_generated_texts) != len(valid_messages):
                    logger.warning(
                        f"[PRM] Judge returned {len(raw_generated_texts)} outputs "
                        f"for {len(valid_messages)} prompts; missing outputs will be empty."
                    )
                    stats["output_count_mismatches"] += abs(
                        len(valid_messages) - len(raw_generated_texts)
                    )
                    raw_generated_texts = (
                        raw_generated_texts[:len(valid_messages)]
                        + [""] * max(0, len(valid_messages) - len(raw_generated_texts))
                    )

                # --- Change 3: realign generated results ---
                # After filtering invalid samples, place generated results back into the full batch list in order
                generated_texts_ptr = 0
                generated_texts = []
                for m in current_batch_messages:
                    if m is None:
                        generated_texts.append(None)
                    else:
                        generated_texts.append(raw_generated_texts[generated_texts_ptr])
                        generated_texts_ptr += 1

            except Exception as e:
                logger.error(f"[PRM] Batch {start_idx}-{end_idx} inference failed: {e}")
                stats["inference_failed_trajectories"] += len(valid_messages)
                self._write_dump_records(dump_file, [{
                    "call_id": call_id,
                    "batch_start": start_idx,
                    "batch_end": end_idx,
                    "status": "batch_inference_error",
                    "error": repr(e),
                }])
                continue

            # 5. Parse and populate the global tensor
            for i, (raw_text_output, token_indices) in enumerate(zip(generated_texts, current_request_mapping)):
                global_idx = start_idx + i
                num_steps = len(token_indices)
                text_output, extraction_error = self._extract_judge_answer(raw_text_output or "")

                task_id = str(all_task_ids[global_idx]) if all_task_ids is not None else None
                rollout_uid = str(all_rollout_uids[global_idx]) if all_rollout_uids is not None else None
                group_id = (
                    int(all_group_ids[global_idx].item())
                    if all_group_ids is not None else None
                )
                raw_flags = (
                    re.findall(r"\b(GOOD|NEUTRAL|BAD)\b", text_output.upper())
                    if text_output else []
                )
                json_object_count = len(_iter_jsonish_objects(text_output or ""))
                stats["json_objects"] += json_object_count
                numbered_steps = [
                    int(x) for x in re.findall(
                        r"Step\s+(\d+)\s+Judgment:\s*(?:GOOD|NEUTRAL|BAD)",
                        text_output or "",
                        flags=re.I,
                    )
                ]
                dump_record = {
                    "call_id": call_id,
                    "timestamp": time.time(),
                    "global_index": global_idx,
                    "task_id": task_id,
                    "rollout_uid": rollout_uid,
                    "group_id": group_id,
                    "outcome_score": float(batch_outcome_scores[i].item()),
                    "group_relative_outcome": float(
                        all_relative_outcomes[global_idx].item()
                    ),
                    "outcome_success": all_outcome_successes[global_idx],
                    "outcome_success_source": all_outcome_success_sources[global_idx],
                    "num_steps": num_steps,
                    "raw_label_count": len(raw_flags),
                    "json_object_count": json_object_count,
                    "numbered_step_indices": numbered_steps,
                    "raw_output_chars": len(raw_text_output or ""),
                    "parsed_output_chars": len(text_output or ""),
                    "raw_judge_output": raw_text_output or "",
                    "parsed_judge_output": text_output or "",
                }
                if all_step_text_sources is not None and global_idx < len(all_step_text_sources):
                    dump_record["step_text_source"] = str(all_step_text_sources[global_idx])
                if (
                    all_step_text_count_mismatches is not None
                    and global_idx < len(all_step_text_count_mismatches)
                ):
                    dump_record["step_text_count_mismatch"] = int(
                        all_step_text_count_mismatches[global_idx]
                    )
                if (
                    all_step_text_observation_nonempty_rates is not None
                    and global_idx < len(all_step_text_observation_nonempty_rates)
                ):
                    dump_record["step_text_observation_nonempty_rate"] = float(
                        all_step_text_observation_nonempty_rates[global_idx]
                    )
                if self.dump_include_steps:
                    dump_record["steps"] = batch_steps_data[i]

                if not text_output:
                    stats["empty_outputs"] += 1
                    if extraction_error == "unclosed_think":
                        stats["unclosed_think_outputs"] += 1
                        dump_record["status"] = "unclosed_think"
                    else:
                        dump_record["status"] = "empty_output"
                    self._write_dump_records(dump_file, [dump_record])
                    continue

                try:
                    if self.judge_prompt_style == "value_delta":
                        parse_result = parse_batch_delta_evaluation_result(
                            text_output,
                            num_steps,
                            min_coverage=self.min_parse_coverage,
                            neutral_threshold=self.delta_neutral_threshold,
                        )
                    else:
                        parse_result = parse_batch_evaluation_result(
                            text_output,
                            num_steps,
                            min_coverage=self.min_parse_coverage,
                            parse_mode=self.parse_mode,
                            allow_section_explicit=self.allow_section_explicit,
                            allow_section_terminal=self.allow_section_terminal,
                        )
                except Exception as e:
                    stats["parse_failures"] += 1
                    # These counters remain useful for historical dashboards,
                    # but acceptance is determined only by structured records
                    # or strict numbered judgments, not by arbitrary GOOD/BAD
                    # words in analysis.
                    parsed_shape_count = (
                        json_object_count
                        if self.parse_mode == "jsonl"
                        else len(numbered_steps)
                    )
                    if 0 < parsed_shape_count < num_steps:
                        stats["partial_parse_failures"] += 1
                    elif parsed_shape_count == 0:
                        stats["no_label_failures"] += 1
                    logger.warning(
                        f"Parse error at idx {global_idx}: {e}. "
                        "Leaving all step rewards at zero for this trajectory."
                    )
                    dump_record["status"] = "parse_error"
                    dump_record["error"] = repr(e)
                    self._write_dump_records(dump_file, [dump_record])
                    continue

                step_flags = parse_result.labels  # length == num_steps; missing entries are None
                label_sources = parse_result.label_sources  # same shape as step_flags; diagnostics only
                outcome_success = all_outcome_successes[global_idx]
                relative_outcome = float(all_relative_outcomes[global_idx].item())
                stats["parse_successes"] += 1
                stats["parsed_steps"] += parse_result.parsed_count
                stats["missing_judgments"] += len(parse_result.missing_indices)
                stats["duplicate_judgments"] += len(parse_result.duplicate_indices)
                stats["out_of_range_judgments"] += len(parse_result.out_of_range_indices)
                if outcome_success:
                    stats["success_parse_successes"] += 1
                else:
                    stats["failed_parse_successes"] += 1
                if relative_outcome > 0:
                    stats["relative_positive_parse_successes"] += 1
                elif relative_outcome < 0:
                    stats["relative_negative_parse_successes"] += 1
                else:
                    stats["relative_neutral_parse_successes"] += 1
                if parse_result.parse_mode == "strict":
                    stats["strict_parse_successes"] += 1
                elif parse_result.parse_mode == "jsonl":
                    stats["jsonl_parse_successes"] += 1
                elif parse_result.parse_mode == "section":
                    stats["section_parse_successes"] += 1
                if parse_result.missing_indices:
                    stats["partial_parse_successes"] += 1

                # None means "judge did not provide a valid numbered label".
                # NEUTRAL is a successfully parsed decision with zero local
                # reward, so it must remain separate from a missing judgment.
                valid_step_flags = [flag for flag in step_flags if flag is not None]
                good_count = sum(flag == "GOOD" for flag in valid_step_flags)
                neutral_count = sum(flag == "NEUTRAL" for flag in valid_step_flags)
                bad_count = sum(flag == "BAD" for flag in valid_step_flags)
                stats["good_labels"] += good_count
                stats["neutral_labels"] += neutral_count
                stats["bad_labels"] += bad_count
                if outcome_success:
                    stats["success_good_labels"] += good_count
                    stats["success_neutral_labels"] += neutral_count
                    stats["success_bad_labels"] += bad_count
                else:
                    stats["failed_good_labels"] += good_count
                    stats["failed_neutral_labels"] += neutral_count
                    stats["failed_bad_labels"] += bad_count
                if relative_outcome > 0:
                    stats["relative_positive_good_labels"] += good_count
                    stats["relative_positive_neutral_labels"] += neutral_count
                    stats["relative_positive_bad_labels"] += bad_count
                elif relative_outcome < 0:
                    stats["relative_negative_good_labels"] += good_count
                    stats["relative_negative_neutral_labels"] += neutral_count
                    stats["relative_negative_bad_labels"] += bad_count

                # Split label statistics by parser path. This answers whether
                # the robust fallback is introducing a systematically more
                # optimistic signal than exact ``Step N Judgment`` parsing.
                for flag, source in zip(step_flags, label_sources):
                    if flag is None or source is None:
                        continue
                    stats[f"{source}_labels"] += 1
                    if flag == "GOOD":
                        stats[f"{source}_good_labels"] += 1
                    elif flag == "NEUTRAL":
                        stats[f"{source}_neutral_labels"] += 1
                    elif flag == "BAD":
                        stats[f"{source}_bad_labels"] += 1

                # Per-trajectory GOOD ratio is more informative than global
                # label ratio for diagnosing over-optimistic PRM behavior. A
                # failed trajectory with many GOOD steps can still produce a
                # strong dense learning signal even when the final outcome is 0.
                traj_good_ratio = None
                trajectory_quality_gated = False
                decisive_count = good_count + bad_count
                if valid_step_flags:
                    # Optimism gates should not become easier to pass merely
                    # because the judge emitted many NEUTRAL labels. Measure the
                    # GOOD share among directional labels only.
                    traj_good_ratio = (
                        good_count / decisive_count
                        if decisive_count > 0 else None
                    )
                if traj_good_ratio is not None:
                    if outcome_success:
                        stats["success_good_ratio_sum"] += traj_good_ratio
                        if traj_good_ratio < 0.4:
                            stats["success_low_good_trajectories"] += 1
                    else:
                        stats["failed_good_ratio_sum"] += traj_good_ratio
                        if traj_good_ratio > 0.6:
                            stats["failed_high_good_trajectories"] += 1
                        if bad_count == 0 and good_count > 0:
                            stats["failed_all_good_trajectories"] += 1

                    # The legacy gate, when explicitly enabled, follows the
                    # same group-relative direction as the budget allocator. A
                    # relatively negative trajectory with implausibly
                    # optimistic labels receives no dense PRM supervision.
                    trajectory_quality_gated = bool(
                        self.quality_gate_enabled
                        and relative_outcome < 0
                        and traj_good_ratio > self.max_failed_trajectory_good_ratio
                    )
                    if trajectory_quality_gated:
                        stats["quality_gated_trajectories"] += 1
                        stats["quality_gated_labels"] += len(valid_step_flags)
                if valid_step_flags and len(set(valid_step_flags)) == 1:
                    stats["homogeneous_trajectories"] += 1
                if group_id is not None:
                    group_labels[group_id].extend(valid_step_flags)

                # Fill Tensor
                mapped_steps = 0
                mapped_nonzero_steps = 0
                if not trajectory_quality_gated:
                    for step_idx, label in enumerate(step_flags):
                        # Preserve positional alignment. A missing judgment is
                        # not shifted or imputed; the initialized value stays 0.
                        if label is None:
                            continue

                        # The primary representation is step-aligned and does
                        # not depend on finding a token endpoint.
                        if step_idx < final_judgement_tensor.shape[1]:
                            final_judgement_tensor[global_idx, step_idx] = (
                                2 if label == "GOOD"
                                else 1 if label == "NEUTRAL"
                                else 0
                            )
                            if isinstance(parse_result, StepDeltaParseResult):
                                delta = parse_result.deltas[step_idx]
                                confidence = parse_result.confidences[step_idx]
                                if delta is not None:
                                    final_delta_tensor[global_idx, step_idx] = float(delta)
                                    final_delta_confidence_tensor[
                                        global_idx, step_idx
                                    ] = float(confidence if confidence is not None else 1.0)

                        # Keep the old sparse endpoint tensor only for legacy
                        # schemes and diagnostics.
                        token_idx = (
                            token_indices[step_idx]
                            if step_idx < len(token_indices)
                            else None
                        )
                        if token_idx is not None and token_idx < final_reward_tensor.shape[1]:
                            score = (
                                self.good_reward
                                if label == "GOOD"
                                else self.bad_reward
                                if label == "BAD"
                                else 0.0
                            )
                            final_reward_tensor[global_idx, token_idx] = score
                            # A NEUTRAL label is successfully mapped but carries
                            # no sparse endpoint reward by design.
                            if label == "NEUTRAL":
                                stats["mapped_neutral_steps"] += 1
                            else:
                                mapped_nonzero_steps += 1
                            mapped_steps += 1

                stats["mapped_steps"] += mapped_steps
                stats["mapped_nonzero_steps"] += mapped_nonzero_steps
                if not trajectory_quality_gated:
                    stats["missing_step_token_mappings"] += max(
                        0, parse_result.parsed_count - mapped_steps
                    )
                if mapped_steps > 0:
                    stats["mapped_trajectories"] += 1
                if mapped_nonzero_steps > 0:
                    stats["nonzero_trajectories"] += 1
                elif not trajectory_quality_gated:
                    stats["zero_after_parse_trajectories"] += 1

                dump_record.update({
                    "status": (
                        "parsed_quality_gated"
                        if trajectory_quality_gated
                        else "parsed_partial"
                        if parse_result.missing_indices
                        else "parsed"
                    ),
                    "parsed_labels": [
                        "MISSING" if flag is None else flag
                        for flag in step_flags
                    ],
                    "parsed_label_sources": [
                        "MISSING" if source is None else source
                        for source in label_sources
                    ],
                    "parse_coverage": parse_result.coverage,
                    "parse_mode": parse_result.parse_mode,
                    "missing_step_indices": parse_result.missing_indices,
                    "duplicate_step_indices": parse_result.duplicate_indices,
                    "out_of_range_step_indices": parse_result.out_of_range_indices,
                    "good_count": good_count,
                    "neutral_count": neutral_count,
                    "bad_count": bad_count,
                    "trajectory_good_ratio": traj_good_ratio,
                    "quality_gate_applied": trajectory_quality_gated,
                    "mapped_steps": mapped_steps,
                    "mapped_nonzero_steps": mapped_nonzero_steps,
                    "token_indices": token_indices,
                })
                self._write_dump_records(dump_file, [dump_record])

        labelled_groups = [labels for labels in group_labels.values() if labels]
        homogeneous_groups = sum(
            1 for labels in labelled_groups if all(x == labels[0] for x in labels)
        )
        denominator = max(stats["trajectories_with_steps"], 1)
        parsed_label_total = max(
            stats["good_labels"] + stats["neutral_labels"] + stats["bad_labels"],
            1,
        )
        decisive_label_total = max(stats["good_labels"] + stats["bad_labels"], 1)
        expected_steps = max(stats["expected_steps"], 1)

        def _ratio(numerator: float, denominator_value: float) -> float:
            """Safe scalar ratio for monitoring-only metrics."""
            return float(numerator) / max(float(denominator_value), 1.0)

        success_label_total = (
            stats["success_good_labels"]
            + stats["success_neutral_labels"]
            + stats["success_bad_labels"]
        )
        failed_label_total = (
            stats["failed_good_labels"]
            + stats["failed_neutral_labels"]
            + stats["failed_bad_labels"]
        )
        relative_positive_label_total = (
            stats["relative_positive_good_labels"]
            + stats["relative_positive_neutral_labels"]
            + stats["relative_positive_bad_labels"]
        )
        relative_negative_label_total = (
            stats["relative_negative_good_labels"]
            + stats["relative_negative_neutral_labels"]
            + stats["relative_negative_bad_labels"]
        )
        strict_label_total = (
            stats["strict_good_labels"]
            + stats["strict_neutral_labels"]
            + stats["strict_bad_labels"]
        )
        section_explicit_label_total = (
            stats["section_explicit_good_labels"]
            + stats["section_explicit_neutral_labels"]
            + stats["section_explicit_bad_labels"]
        )
        section_terminal_label_total = (
            stats["section_terminal_good_labels"]
            + stats["section_terminal_neutral_labels"]
            + stats["section_terminal_bad_labels"]
        )
        section_label_total = section_explicit_label_total + section_terminal_label_total
        section_good_total = (
            stats["section_explicit_good_labels"] + stats["section_terminal_good_labels"]
        )
        jsonl_label_total = (
            stats["jsonl_good_labels"]
            + stats["jsonl_neutral_labels"]
            + stats["jsonl_bad_labels"]
        )
        self.last_metrics = {
            "call_index": float(call_id),
            "total_trajectories": float(total_samples),
            "mean_steps_per_trajectory": stats["expected_steps"] / max(total_samples, 1),
            "inactive_loss_mask_trajectory_rate": (
                stats["inactive_loss_mask_trajectories"] / max(total_samples, 1)
            ),
            "parse_success_rate": stats["parse_successes"] / denominator,
            "parse_failure_rate": stats["parse_failures"] / denominator,
            "partial_parse_success_rate": stats["partial_parse_successes"] / denominator,
            "jsonl_parse_success_rate": stats["jsonl_parse_successes"] / denominator,
            "strict_parse_success_rate": stats["strict_parse_successes"] / denominator,
            "section_parse_success_rate": stats["section_parse_successes"] / denominator,
            "empty_output_rate": stats["empty_outputs"] / denominator,
            "unclosed_think_rate": stats["unclosed_think_outputs"] / denominator,
            "partial_parse_failure_rate": stats["partial_parse_failures"] / denominator,
            "no_label_failure_rate": stats["no_label_failures"] / denominator,
            "inference_failure_rate": stats["inference_failed_trajectories"] / denominator,
            "mapped_trajectory_rate": stats["mapped_trajectories"] / denominator,
            "nonzero_trajectory_rate": stats["nonzero_trajectories"] / denominator,
            "mapped_step_rate": stats["mapped_steps"] / expected_steps,
            "json_object_coverage": stats["json_objects"] / expected_steps,
            "step_text_messages_source_rate": (
                stats["step_text_messages_source"] / denominator
            ),
            "step_text_fallback_rate": (
                stats["step_text_response_ids_fallback"] / denominator
            ),
            "step_text_unknown_source_rate": (
                stats["step_text_unknown_source"] / denominator
            ),
            "step_text_count_mismatch_rate": (
                stats["step_text_count_mismatch_trajectories"] / denominator
            ),
            "step_text_observation_nonempty_rate": (
                stats["step_text_observation_nonempty_rate_sum"] / denominator
            ),
            "step_token_trainable_endpoint_rate": (
                stats["step_token_trainable_endpoint_mappings"] / expected_steps
            ),
            "step_token_no_trainable_endpoint_rate": (
                stats["step_token_no_trainable_endpoint"] / expected_steps
            ),
            "strict_numbered_step_coverage": stats["parsed_steps"] / expected_steps,
            "missing_judgment_rate": stats["missing_judgments"] / expected_steps,
            "duplicate_judgment_rate": stats["duplicate_judgments"] / expected_steps,
            "out_of_range_judgment_rate": stats["out_of_range_judgments"] / expected_steps,
            "good_label_ratio": stats["good_labels"] / parsed_label_total,
            "neutral_label_ratio": stats["neutral_labels"] / parsed_label_total,
            "bad_label_ratio": stats["bad_labels"] / parsed_label_total,
            "decisive_good_label_ratio": stats["good_labels"] / decisive_label_total,
            # Outcome-conditioned PRM optimism diagnostics. If failed
            # trajectories have a high GOOD ratio, the dense step reward can push
            # the policy toward plausible-looking but unsuccessful behavior,
            # increasing KL without improving Test_SR.
            "success_trajectory_rate": stats["success_trajectories"] / denominator,
            "failed_trajectory_rate": stats["failed_trajectories"] / denominator,
            "relative_positive_trajectory_rate": (
                stats["relative_positive_trajectories"] / denominator
            ),
            "relative_negative_trajectory_rate": (
                stats["relative_negative_trajectories"] / denominator
            ),
            "relative_neutral_trajectory_rate": (
                stats["relative_neutral_trajectories"] / denominator
            ),
            "failed_relative_positive_trajectory_rate": _ratio(
                stats["failed_relative_positive_trajectories"],
                stats["failed_trajectories"],
            ),
            "success_relative_negative_trajectory_rate": _ratio(
                stats["success_relative_negative_trajectories"],
                stats["success_trajectories"],
            ),
            "relative_absolute_sign_mismatch_rate": _ratio(
                stats["relative_absolute_sign_mismatches"],
                stats["relative_positive_trajectories"]
                + stats["relative_negative_trajectories"],
            ),
            "relative_positive_good_label_ratio": _ratio(
                stats["relative_positive_good_labels"],
                relative_positive_label_total,
            ),
            "relative_positive_neutral_label_ratio": _ratio(
                stats["relative_positive_neutral_labels"],
                relative_positive_label_total,
            ),
            "relative_negative_good_label_ratio": _ratio(
                stats["relative_negative_good_labels"],
                relative_negative_label_total,
            ),
            "relative_negative_neutral_label_ratio": _ratio(
                stats["relative_negative_neutral_labels"],
                relative_negative_label_total,
            ),
            "success_parse_success_rate": _ratio(
                stats["success_parse_successes"], stats["success_trajectories"]
            ),
            "failed_parse_success_rate": _ratio(
                stats["failed_parse_successes"], stats["failed_trajectories"]
            ),
            "success_good_label_ratio": _ratio(stats["success_good_labels"], success_label_total),
            "success_neutral_label_ratio": _ratio(
                stats["success_neutral_labels"], success_label_total
            ),
            "failed_good_label_ratio": _ratio(stats["failed_good_labels"], failed_label_total),
            "failed_neutral_label_ratio": _ratio(
                stats["failed_neutral_labels"], failed_label_total
            ),
            "success_mean_trajectory_good_ratio": _ratio(
                stats["success_good_ratio_sum"], stats["success_parse_successes"]
            ),
            "failed_mean_trajectory_good_ratio": _ratio(
                stats["failed_good_ratio_sum"], stats["failed_parse_successes"]
            ),
            "failed_high_good_trajectory_rate": _ratio(
                stats["failed_high_good_trajectories"], stats["failed_parse_successes"]
            ),
            "failed_all_good_trajectory_rate": _ratio(
                stats["failed_all_good_trajectories"], stats["failed_parse_successes"]
            ),
            "success_low_good_trajectory_rate": _ratio(
                stats["success_low_good_trajectories"], stats["success_parse_successes"]
            ),
            # Parser-path diagnostics. Section terminal labels are the least
            # strict fallback; comparing their GOOD ratio with strict labels
            # shows whether robustness is adding biased positive supervision.
            "strict_good_label_ratio": _ratio(stats["strict_good_labels"], strict_label_total),
            "strict_neutral_label_ratio": _ratio(
                stats["strict_neutral_labels"], strict_label_total
            ),
            "jsonl_good_label_ratio": _ratio(stats["jsonl_good_labels"], jsonl_label_total),
            "jsonl_neutral_label_ratio": _ratio(
                stats["jsonl_neutral_labels"], jsonl_label_total
            ),
            "section_good_label_ratio": _ratio(section_good_total, section_label_total),
            "section_neutral_label_ratio": _ratio(
                stats["section_explicit_neutral_labels"]
                + stats["section_terminal_neutral_labels"],
                section_label_total,
            ),
            "section_explicit_good_label_ratio": _ratio(
                stats["section_explicit_good_labels"], section_explicit_label_total
            ),
            "section_terminal_good_label_ratio": _ratio(
                stats["section_terminal_good_labels"], section_terminal_label_total
            ),
            "jsonl_label_rate": stats["jsonl_labels"] / parsed_label_total,
            "strict_label_rate": stats["strict_labels"] / parsed_label_total,
            "section_explicit_label_rate": stats["section_explicit_labels"] / parsed_label_total,
            "section_terminal_label_rate": stats["section_terminal_labels"] / parsed_label_total,
            "homogeneous_trajectory_rate": stats["homogeneous_trajectories"] / max(stats["parse_successes"], 1),
            "homogeneous_group_rate": homogeneous_groups / max(len(labelled_groups), 1),
            "zero_after_parse_rate": stats["zero_after_parse_trajectories"] / max(stats["parse_successes"], 1),
            # Gate coverage reports actual removed supervision. The existing
            # failed_high_good metric remains a raw judge-quality diagnostic.
            "quality_gated_trajectory_rate": _ratio(
                stats["quality_gated_trajectories"], stats["parse_successes"]
            ),
            "failed_quality_gated_trajectory_rate": _ratio(
                stats["quality_gated_trajectories"],
                stats["relative_negative_parse_successes"],
            ),
            "quality_gated_label_rate": _ratio(
                stats["quality_gated_labels"], parsed_label_total
            ),
            "judge_temperature": self.prm_temperature,
            "judge_max_tokens": float(self.prm_max_tokens),
            "min_parse_coverage": self.min_parse_coverage,
            "delta_neutral_threshold": self.delta_neutral_threshold,
            "judge_prompt_style_value_delta": float(
                self.judge_prompt_style == "value_delta"
            ),
        }

        self.last_metrics["quality_gate_triggered"] = float(
            stats["quality_gated_trajectories"] > 0
        )
        if stats["quality_gated_trajectories"] > 0:
            logger.warning(
                f"[PRM Quality Gate] call={call_id} zeroed step rewards for {stats['quality_gated_trajectories']} relative-negative "
                f"trajectories ({self.last_metrics['quality_gated_trajectory_rate']:.3f} of parsed, {self.last_metrics['failed_quality_gated_trajectory_rate']:.3f} of parsed relative-negative trajectories); "
                f"trajectory GOOD-ratio threshold={self.max_failed_trajectory_good_ratio:.3f}."
            )

        logger.info(
            f"[PRM Metrics] call={call_id} parse_success={self.last_metrics['parse_success_rate']:.3f} mapped_traj={self.last_metrics['mapped_trajectory_rate']:.3f} mapped_step={self.last_metrics['mapped_step_rate']:.3f} strict_coverage={self.last_metrics['strict_numbered_step_coverage']:.3f} partial_success={self.last_metrics['partial_parse_success_rate']:.3f} section_success={self.last_metrics['section_parse_success_rate']:.3f} nonzero_traj={self.last_metrics['nonzero_trajectory_rate']:.3f} good_ratio={self.last_metrics['good_label_ratio']:.3f} neutral_ratio={self.last_metrics['neutral_label_ratio']:.3f} bad_ratio={self.last_metrics['bad_label_ratio']:.3f} decisive_good_ratio={self.last_metrics['decisive_good_label_ratio']:.3f} failed_good_ratio={self.last_metrics['failed_good_label_ratio']:.3f} failed_high_good={self.last_metrics['failed_high_good_trajectory_rate']:.3f} inactive_loss_mask={self.last_metrics['inactive_loss_mask_trajectory_rate']:.3f} quality_gated={self.last_metrics['quality_gated_trajectory_rate']:.3f} failed_quality_gated={self.last_metrics['failed_quality_gated_trajectory_rate']:.3f} strict_good_ratio={self.last_metrics['strict_good_label_ratio']:.3f} section_terminal_good_ratio={self.last_metrics['section_terminal_good_label_ratio']:.3f} homogeneous_traj={self.last_metrics['homogeneous_trajectory_rate']:.3f} homogeneous_group={self.last_metrics['homogeneous_group_rate']:.3f} dump={dump_file}",
        )

        logger.info(f"[PRM] Evaluation Completed.")
        self.last_step_judgements = final_judgement_tensor
        self.last_step_mask = final_step_mask
        self.last_step_deltas = final_delta_tensor
        self.last_step_delta_confidences = final_delta_confidence_tensor
        return final_reward_tensor


    def compute_step_format_reward(self, dataset: DataProto) -> torch.Tensor:
        """
        Compute step-level format rewards.
        Check whether each step contains a valid Python code block without syntax errors.
        """
        total_responses_ids: torch.Tensor = dataset.batch['responses']
        total_samples = len(dataset)
        final_format_tensor: torch.Tensor = torch.zeros_like(total_responses_ids, dtype=torch.float32)

        all_step_ids = dataset.batch.get('step_ids')
        all_steps_data = dataset.non_tensor_batch.get('steps')

        if all_step_ids is None or all_steps_data is None:
            logger.warning(f"[Format Reward] Missing 'step_ids' or 'steps'. Skipping.")
            return final_format_tensor

        logger.info(f"[Format Reward] Evaluating syntax and format for {total_samples} samples...")

        for i in range(total_samples):
            if i >= len(all_steps_data) or i >= len(all_step_ids):
                continue

            sample_steps = all_steps_data[i]
            sample_step_ids = all_step_ids[i]

            # Find Token Indices
            step_end_indices = []
            for k in range(len(sample_steps)):
                matches = (sample_step_ids == k).nonzero(as_tuple=True)[0]
                if len(matches) > 0:
                    step_end_indices.append(matches[-1].item())
                else:
                    step_end_indices.append(None)

            for step_idx, st in enumerate(sample_steps):
                if step_idx >= len(step_end_indices): break

                token_idx = step_end_indices[step_idx]
                if token_idx is not None and token_idx < final_format_tensor.shape[1]:
                    action_str = st.get("action", "")

                    # Match ```python ... ``` or ``` ... ```
                    blocks = re.findall(r"```(?:python)?\s*\n?(.*?)\n?\s*```", action_str, re.DOTALL)
                    is_good = False

                    if blocks:
                        is_good = True
                        for code in blocks:
                            try:
                                ast.parse(code)
                            except Exception:
                                is_good = False
                                break

                    score = 0 if is_good else self.format_penality
                    final_format_tensor[i, token_idx] = score

        return final_format_tensor
