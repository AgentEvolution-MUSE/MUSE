"""Tracking-only aggregation helpers for training rollouts."""

from __future__ import annotations

from typing import Any, Dict, Mapping, Sequence, Union


MetricValue = Union[int, float]


def _task_is_synthetic(task: Any) -> bool:
    task_id = str(getattr(task, "task_id", "") or "")
    metadata = getattr(task, "metadata", None) or {}
    query = str(getattr(task, "query", "") or "").strip()
    return bool(
        task_id.startswith("synth_")
        or metadata.get("is_synthetic")
        or (metadata.get("source_task_id") is not None and query)
    )


def build_rollout_source_metrics(
    results: Sequence[Mapping[str, Any]],
    sampled_tasks: Sequence[Any],
) -> Dict[str, MetricValue]:
    """Build rollout-weighted original/synthetic metrics for SwanLab."""
    source_by_task_id = {
        str(getattr(task, "task_id", "") or ""): _task_is_synthetic(task)
        for task in sampled_tasks
    }
    scores = {"original": [], "synthetic": []}
    successes = {"original": 0, "synthetic": 0}
    synthetic_strict_successes = 0
    synthetic_choice_count = 0
    synthetic_completion_probabilities = []
    synthetic_soft_scores = []

    for result in results:
        task_id = str(result.get("task_id", "") or "")
        is_synthetic = source_by_task_id.get(task_id, task_id.startswith("synth_"))
        source = "synthetic" if is_synthetic else "original"
        scores[source].append(float(result.get("score", 0.0) or 0.0))
        successes[source] += int(bool(result.get("success", False)))
        if source == "synthetic":
            diagnostics = result.get("outcome_choice")
            if isinstance(diagnostics, Mapping):
                try:
                    completion_probability = float(
                        diagnostics.get("completion_probability", 0.0)
                    )
                    soft_score = float(diagnostics.get("soft_score", 0.0))
                except (TypeError, ValueError):
                    pass
                else:
                    synthetic_choice_count += 1
                    synthetic_completion_probabilities.append(
                        completion_probability
                    )
                    synthetic_soft_scores.append(soft_score)
                synthetic_strict_successes += int(
                    bool(
                        diagnostics.get(
                            "strict_success",
                            diagnostics.get(
                                "synthetic_strict_success",
                                result.get("success", False),
                            ),
                        )
                    )
                )
            else:
                synthetic_strict_successes += int(
                    bool(result.get("success", False))
                )

    original_count = len(scores["original"])
    synthetic_count = len(scores["synthetic"])
    total_count = original_count + synthetic_count

    return {
        "Middle/Train_Rollout_Original_Score_Mean": (
            sum(scores["original"]) / original_count if original_count else 0.0
        ),
        "Middle/Train_Rollout_Synthetic_Score_Mean": (
            sum(scores["synthetic"]) / synthetic_count if synthetic_count else 0.0
        ),
        "Middle/Train_Rollout_Original_SR": (
            successes["original"] / original_count if original_count else 0.0
        ),
        "Middle/Train_Rollout_Synthetic_SR": (
            successes["synthetic"] / synthetic_count if synthetic_count else 0.0
        ),
        "Middle/Train_Rollout_Synthetic_Strict_SR": (
            synthetic_strict_successes / synthetic_count
            if synthetic_count
            else 0.0
        ),
        "Middle/Train_Rollout_Synthetic_PF_Mean": (
            sum(synthetic_completion_probabilities) / synthetic_choice_count
            if synthetic_choice_count
            else 0.0
        ),
        "Middle/Train_Rollout_Synthetic_Soft_Score_Mean": (
            sum(synthetic_soft_scores) / synthetic_choice_count
            if synthetic_choice_count
            else 0.0
        ),
        "Middle/Train_Rollout_Original_Count": original_count,
        "Middle/Train_Rollout_Synthetic_Count": synthetic_count,
        "Middle/Train_Rollout_Synthetic_Ratio": (
            synthetic_count / total_count if total_count else 0.0
        ),
    }
