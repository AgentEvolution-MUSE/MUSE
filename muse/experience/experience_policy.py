"""Pure policy helpers shared by experience verification and retrieval."""

from dataclasses import dataclass
from typing import Dict, Iterable, Mapping, Optional, Sequence, Tuple


ACTIVE_UTILITY_STATUS = "active"
PROBATION_UTILITY_STATUS = "probation"
QUARANTINED_UTILITY_STATUS = "quarantined"


@dataclass(frozen=True)
class TaskDeltaUtilitySignals:
    """Task-relative utility observations for one training rollout phase."""

    signals: Dict[str, float]
    global_delta: float
    common_task_ids: Tuple[str, ...]
    insufficient_history: bool


@dataclass(frozen=True)
class SyntheticExperienceAdmission:
    """Outcome-aligned admission result for one synthetic Experience."""

    accepted: bool
    reason: str
    metrics: Dict[str, float | int]


def compute_task_delta_utility_signals(
    current_scores: Mapping[str, float],
    previous_scores: Mapping[str, float],
    *,
    min_common_tasks: int = 2,
) -> TaskDeltaUtilitySignals:
    """Remove the common model shift from per-task score changes."""
    common_task_ids = tuple(sorted(set(current_scores) & set(previous_scores)))
    if len(common_task_ids) < max(1, int(min_common_tasks)):
        return TaskDeltaUtilitySignals(
            signals={},
            global_delta=0.0,
            common_task_ids=common_task_ids,
            insufficient_history=True,
        )

    task_deltas = {
        task_id: float(current_scores[task_id]) - float(previous_scores[task_id])
        for task_id in common_task_ids
    }
    global_delta = sum(task_deltas.values()) / len(task_deltas)
    signals = {
        task_id: max(-1.0, min(1.0, delta - global_delta))
        for task_id, delta in task_deltas.items()
    }
    return TaskDeltaUtilitySignals(
        signals=signals,
        global_delta=global_delta,
        common_task_ids=common_task_ids,
        insufficient_history=False,
    )


def _ensure_retrieval_fields(experience: Dict) -> None:
    experience.setdefault("training_retrieval_count", 0)
    experience.setdefault("test_retrieval_count", 0)
    experience.setdefault("raw_training_emission_count", 0)
    experience.setdefault("retrieval_count", 0)
    experience.setdefault("frequency", 0.0)


def recompute_experience_frequencies(experiences: Sequence[Dict]) -> int:
    """Recompute historical retrieval shares over the current Experience Bank."""
    for experience in experiences:
        _ensure_retrieval_fields(experience)
    total_retrievals = sum(
        max(0, int(experience.get("retrieval_count", 0)))
        for experience in experiences
    )
    for experience in experiences:
        experience["frequency"] = (
            max(0, int(experience.get("retrieval_count", 0))) / total_retrievals
            if total_retrievals > 0
            else 0.0
        )
    return total_retrievals


def record_dynamic_experience_retrievals(
    experiences: Sequence[Dict],
    emitted_by_tid: Mapping[str, Iterable[str]],
    *,
    scope: str,
    raw_emitted_by_tid: Optional[Mapping[str, Iterable[str]]] = None,
) -> int:
    """Record logical dynamic retrievals, deduplicated per task id."""
    if scope not in {
        "training_dynamic",
        "test_dynamic",
        "static_verification",
    }:
        raise ValueError(f"Unsupported experience retrieval scope: {scope}")

    for experience in experiences:
        _ensure_retrieval_fields(experience)
    if scope == "static_verification":
        recompute_experience_frequencies(experiences)
        return 0

    experience_by_id = {
        str(experience.get("experience_id")): experience
        for experience in experiences
        if experience.get("experience_id")
    }
    updated = 0
    for task_id, emitted_ids in emitted_by_tid.items():
        logical_ids = {
            str(experience_id) for experience_id in emitted_ids if experience_id
        }
        raw_ids = [
            str(experience_id)
            for experience_id in (
                (raw_emitted_by_tid or {}).get(task_id, emitted_ids)
            )
            if experience_id
        ]
        for experience_id in logical_ids:
            experience = experience_by_id.get(experience_id)
            if experience is None:
                continue
            if scope == "training_dynamic":
                experience["training_retrieval_count"] += 1
                experience["raw_training_emission_count"] += raw_ids.count(experience_id)
            else:
                experience["test_retrieval_count"] += 1
            experience["retrieval_count"] += 1
            updated += 1

    recompute_experience_frequencies(experiences)
    return updated


def collect_dynamic_experience_ids_by_tid(
    rollout_results: Mapping[str, Iterable[Dict]],
    *,
    deduplicate: bool = True,
) -> Dict[str, Tuple[str, ...]]:
    """Collect actually emitted dynamic Experience IDs grouped by task id."""
    emitted_by_tid: Dict[str, Tuple[str, ...]] = {}
    for task_id, results in rollout_results.items():
        emitted_ids = []
        for result in results or ():
            if not isinstance(result, dict):
                continue
            symbolic_delivery = result.get("symbolic_delivery") or {}
            if symbolic_delivery.get("context_mode") != "dynamic":
                continue
            emitted_ids.extend(
                str(experience_id)
                for experience_id in (result.get("injected_experience_ids") or [])
                if experience_id
            )
        if emitted_ids:
            if deduplicate:
                emitted_ids = sorted(set(emitted_ids))
            emitted_by_tid[str(task_id)] = tuple(emitted_ids)
    return emitted_by_tid


def next_utility_lifecycle_state(
    experience: Dict,
    *,
    updated_score: float,
    utility_threshold: float,
    negative_updates_for_quarantine: int,
    utility_signal: Optional[float] = None,
) -> Tuple[str, int]:
    """Advance one streaming utility observation through the lifecycle."""
    if utility_signal is not None and float(utility_signal) >= 0.0:
        status = (
            ACTIVE_UTILITY_STATUS
            if float(updated_score) >= float(utility_threshold)
            else PROBATION_UTILITY_STATUS
        )
        return status, 0

    if float(updated_score) >= float(utility_threshold):
        return ACTIVE_UTILITY_STATUS, 0

    negative_streak = max(
        0,
        int(experience.get("negative_update_streak", 0)),
    ) + 1
    required_updates = max(1, int(negative_updates_for_quarantine))
    if negative_streak >= required_updates:
        return QUARANTINED_UTILITY_STATUS, negative_streak
    return PROBATION_UTILITY_STATUS, negative_streak


def eligible_experience_indices(
    experiences: Sequence[Dict],
    min_inject_score: float = 0.0,
) -> Tuple[list[int], int]:
    """Return original indices eligible for retrieval and the filtered count."""
    indices = []
    for index, experience in enumerate(experiences):
        utility_status = experience.get("utility_status")
        if utility_status == QUARANTINED_UTILITY_STATUS:
            continue
        if (
            utility_status == PROBATION_UTILITY_STATUS
            or float(experience.get("score", 0.0)) >= float(min_inject_score)
        ):
            indices.append(index)
    return indices, len(experiences) - len(indices)


def should_prune_experience(
    experience: Dict,
    *,
    prune_threshold: float,
) -> bool:
    """Prune confirmed or legacy harmful experiences, but retain probation."""
    return (
        float(experience.get("score", 0.0)) < float(prune_threshold)
        and experience.get("utility_status") != PROBATION_UTILITY_STATUS
    )


def evaluate_experience_candidate(
    ctrl_avg: float,
    test_avg: float,
    ctrl_avg_steps: float,
    test_avg_steps: float,
    cna_threshold: float,
    efficiency_tie_threshold: float,
) -> Tuple[str, Optional[float]]:
    """Classify an experience candidate and return its initial utility, if accepted."""
    if ctrl_avg >= 0.99 and test_avg >= 0.99:
        if test_avg_steps < ctrl_avg_steps * 0.8:
            return "high_efficiency", 0.5
        return "tie_without_efficiency", None

    if (
        abs(test_avg - ctrl_avg) <= efficiency_tie_threshold
        and max(ctrl_avg, test_avg) > 0
    ):
        if test_avg_steps < ctrl_avg_steps * 0.85:
            return "efficiency_tiebreak", 0.2
        return "tie_without_efficiency", None

    if test_avg > ctrl_avg + cna_threshold:
        if ctrl_avg >= 1.0 - 1e-5:
            return "score_gain", 1.0
        return "score_gain", (test_avg - ctrl_avg) / (1.0 - ctrl_avg)

    return "reject", None


def evaluate_synthetic_experience_admission(
    base_decision: str,
    control_scores: Sequence[float],
    test_scores: Sequence[float],
    *,
    synthetic_success_threshold: float = 0.6,
    strict_completion_threshold: float = 1.0,
) -> SyntheticExperienceAdmission:
    """Guard global admission with local-success and strict-completion evidence."""
    control = tuple(float(score) for score in control_scores)
    test = tuple(float(score) for score in test_scores)
    local_threshold = float(synthetic_success_threshold)
    strict_threshold = float(strict_completion_threshold)

    control_local_count = sum(score >= local_threshold for score in control)
    test_local_count = sum(score >= local_threshold for score in test)
    control_strict_count = sum(score >= strict_threshold for score in control)
    test_strict_count = sum(score >= strict_threshold for score in test)
    control_average = sum(control) / len(control) if control else 0.0
    test_average = sum(test) / len(test) if test else 0.0
    score_delta = test_average - control_average
    metrics: Dict[str, float | int] = {
        "synthetic_success_threshold": local_threshold,
        "strict_completion_threshold": strict_threshold,
        "control_score_count": len(control),
        "test_score_count": len(test),
        "control_average": control_average,
        "test_average": test_average,
        "score_delta": score_delta,
        "control_local_success_count": control_local_count,
        "test_local_success_count": test_local_count,
        "control_local_success_rate": (
            control_local_count / len(control) if control else 0.0
        ),
        "test_local_success_rate": (
            test_local_count / len(test) if test else 0.0
        ),
        "control_strict_completion_count": control_strict_count,
        "test_strict_completion_count": test_strict_count,
        "control_strict_completion_rate": (
            control_strict_count / len(control) if control else 0.0
        ),
        "test_strict_completion_rate": (
            test_strict_count / len(test) if test else 0.0
        ),
    }

    def result(accepted: bool, reason: str) -> SyntheticExperienceAdmission:
        return SyntheticExperienceAdmission(accepted, reason, metrics)

    if not control or not test:
        return result(False, "synthetic_incomplete_ab")

    if score_delta < 0.0:
        return result(False, "synthetic_score_regression")
    if score_delta == 0.0:
        return result(False, "synthetic_requires_outcome_gain")

    if metrics["test_local_success_rate"] < metrics["control_local_success_rate"]:
        return result(False, "synthetic_local_success_regression")
    if (
        metrics["test_strict_completion_rate"]
        < metrics["control_strict_completion_rate"]
    ):
        return result(False, "synthetic_strict_completion_regression")
    if (
        test_local_count <= control_local_count
        and test_strict_count <= control_strict_count
    ):
        return result(False, "synthetic_requires_success_or_strict_gain")
    return result(True, "synthetic_outcome_aligned")


def build_experience_rerank_document(experience: Dict) -> str:
    """Build the cross-encoder document without changing stored experience schema."""
    return (
        f"Applicable Scenario: {experience.get('when_to_use', '')}\n"
        f"Experience Content: {experience.get('content', '')}"
    )
