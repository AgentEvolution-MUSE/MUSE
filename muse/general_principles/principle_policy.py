"""Dependency-free policies for Principle static A/B verification."""

from __future__ import annotations

import math
import random
from typing import Any, Mapping, Sequence


def _rounded(value: float) -> float:
    return round(float(value), 6)


def _average(values: Sequence[float]) -> float | None:
    floats = [float(value) for value in values]
    return sum(floats) / len(floats) if floats else None


def _flatten(scores_by_task: Mapping[str, Sequence[float]]) -> list[float]:
    return [
        float(value)
        for task_id in sorted(scores_by_task)
        for value in scores_by_task[task_id]
    ]


def _vector_rows(value: Any, *, expected_rows: int) -> list[list[float]]:
    """Return a finite, rectangular, non-empty two-dimensional embedding."""
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "tolist"):
        value = value.tolist()
    if not isinstance(value, (list, tuple)) or len(value) != expected_rows:
        raise ValueError("embedding row count does not match retrieval inputs")
    rows: list[list[float]] = []
    dimension = None
    for row in value:
        if not isinstance(row, (list, tuple)) or not row:
            raise ValueError("embedding output must contain non-empty vector rows")
        converted = [float(component) for component in row]
        if not all(math.isfinite(component) for component in converted):
            raise ValueError("embedding output contains non-finite values")
        if dimension is None:
            dimension = len(converted)
        elif len(converted) != dimension:
            raise ValueError("embedding output contains ragged vector rows")
        rows.append(converted)
    return rows


def _cosine(left: Sequence[float], right: Sequence[float]) -> float:
    numerator = sum(float(a) * float(b) for a, b in zip(left, right))
    left_norm = math.sqrt(sum(float(value) ** 2 for value in left))
    right_norm = math.sqrt(sum(float(value) ** 2 for value in right))
    if left_norm <= 0.0 or right_norm <= 0.0:
        return 0.0
    return numerator / (left_norm * right_norm)


def _task_query(task: Any) -> str:
    return str(getattr(task, "query", "") or "").strip()


def _task_environment_id(task: Any) -> str:
    metadata = getattr(task, "metadata", None) or {}
    return str(metadata.get("source_task_id") or getattr(task, "task_id", ""))


def _task_family(task: Any) -> str:
    metadata = getattr(task, "metadata", None) or {}
    return str(
        metadata.get("task_family")
        or metadata.get("source_family")
        or metadata.get("app_family")
        or _task_environment_id(task)
    )


def select_principle_candidates(
    candidates: Sequence[Mapping[str, Any]],
    *,
    max_candidates: int,
) -> tuple[list[Mapping[str, Any]], dict[str, Any]]:
    """Select the bounded v5 verification set by source Experience priority."""
    ranked = sorted(
        candidates,
        key=lambda item: (
            -float(item.get("source_experience_score", 0.0) or 0.0),
            -float(item.get("source_experience_frequency", 0.0) or 0.0),
            str(item.get("source_experience_id", "")),
            str(item.get("principle_id", "")),
        ),
    )
    limit = max(0, int(max_candidates))
    selected = ranked[:limit]
    deferred = ranked[limit:]
    selected_ids = {
        str(item.get("principle_id", "")) for item in selected
    }
    return selected, {
        "selection_mode": "source_experience_priority",
        "max_candidates": limit,
        "proposed_candidate_count": len(ranked),
        "selected_candidate_count": len(selected),
        "deferred_candidate_count": len(deferred),
        "selected_principle_ids": [
            str(item.get("principle_id", "")) for item in selected
        ],
        "deferred_principle_ids": [
            str(item.get("principle_id", "")) for item in deferred
        ],
        "priority": [
            {
                "principle_id": item.get("principle_id"),
                "source_experience_id": item.get("source_experience_id"),
                "source_experience_score": float(
                    item.get("source_experience_score", 0.0) or 0.0
                ),
                "source_experience_frequency": float(
                    item.get("source_experience_frequency", 0.0) or 0.0
                ),
                "selected": str(item.get("principle_id", "")) in selected_ids,
            }
            for item in ranked
        ],
    }


def build_principle_judge_pool(
    candidate: Mapping[str, Any],
    tasks: Sequence[Any],
    embed_model: Any,
) -> tuple[list[Any], dict[str, Any]]:
    """Return every eligible non-source training task for v5 Judge review."""
    source_task_id = str(candidate.get("source_task_id") or "")
    retrieval_text = str(
        candidate.get("retrieval_text")
        or candidate.get("trigger")
        or candidate.get("text")
        or ""
    ).strip()
    all_rows = [
        (
            task,
            str(getattr(task, "task_id", "") or ""),
            _task_query(task),
            _task_environment_id(task),
        )
        for task in tasks
    ]
    source_environment_id = next(
        (
            environment_id
            for _task, task_id, _query, environment_id in all_rows
            if task_id == source_task_id
        ),
        source_task_id,
    )

    eligible_rows: list[tuple[Any, str, str, str]] = []
    seen_task_ids: set[str] = set()
    excluded_source_count = 0
    duplicate_count = 0
    query_missing_count = 0
    invalid_task_id_count = 0
    for task, task_id, query, environment_id in all_rows:
        is_source = bool(
            source_task_id
            and (
                task_id in {source_task_id, source_environment_id}
                or environment_id in {source_task_id, source_environment_id}
            )
        )
        if is_source:
            excluded_source_count += 1
            continue
        if not task_id:
            invalid_task_id_count += 1
            continue
        if task_id in seen_task_ids:
            duplicate_count += 1
            continue
        seen_task_ids.add(task_id)
        if not query:
            query_missing_count += 1
            continue
        eligible_rows.append((task, task_id, query, environment_id))

    report = {
        "selection_mode": "exhaustive_applicability_judge",
        "principle_id": candidate.get("principle_id"),
        "retrieval_text": retrieval_text,
        "candidate_task_count": len(tasks),
        "query_available_task_count": sum(bool(row[2]) for row in all_rows),
        "source_environment_id": source_environment_id,
        "excluded_source_task_count": excluded_source_count,
        "duplicate_task_count": duplicate_count,
        "query_missing_task_count": query_missing_count,
        "invalid_task_id_count": invalid_task_id_count,
        "judge_task_count": len(eligible_rows),
        "embedding_status": "unavailable",
        "judge_tasks": [],
        "decision": (
            "ready_for_applicability_judge"
            if eligible_rows
            else "empty_judge_pool"
        ),
    }

    similarities: list[float | None] = [None] * len(eligible_rows)
    if retrieval_text and eligible_rows and embed_model is not None:
        try:
            vectors = _vector_rows(
                embed_model.encode(
                    [retrieval_text]
                    + [query for _task, _task_id, query, _env in eligible_rows],
                    convert_to_tensor=True,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                ),
                expected_rows=len(eligible_rows) + 1,
            )
            similarities = [
                _rounded(_cosine(vectors[0], vector))
                for vector in vectors[1:]
            ]
            report["embedding_status"] = "ready"
        except Exception as error:
            report.update(
                {
                    "embedding_status": "error",
                    "error_type": type(error).__name__,
                    "error": repr(error),
                }
            )

    report["judge_tasks"] = [
        {
            "task_id": task_id,
            "environment_id": environment_id,
            "family": _task_family(task),
            "similarity": similarity,
        }
        for (task, task_id, _query, environment_id), similarity in zip(
            eligible_rows,
            similarities,
        )
    ]
    return [row[0] for row in eligible_rows], report


def _normalized_family(value: Any, task: Any) -> str:
    family = str(value or _task_family(task) or "").strip().lower()
    return " ".join(family.split()) or str(
        getattr(task, "task_id", "") or "unknown"
    )


def _finite_optional_float(value: Any) -> float | None:
    try:
        converted = float(value)
    except (TypeError, ValueError):
        return None
    return converted if math.isfinite(converted) else None


def select_principle_verification_cohorts(
    tasks: Sequence[Any],
    judgments: Mapping[str, Mapping[str, Any]],
    *,
    similarities_by_task: Mapping[str, float | None],
    applicable_max_tasks: int,
    safety_max_tasks: int,
    safety_hard_negative_tasks: int,
    min_applicable_tasks: int,
    min_applicable_families: int,
    min_safety_tasks: int,
) -> tuple[list[Any], list[Any], dict[str, Any]]:
    """Select deterministic v5 benefit and safety cohorts from all judgments."""
    valid_rows: list[dict[str, Any]] = []
    uncertain_task_ids: list[str] = []
    for task in tasks:
        task_id = str(getattr(task, "task_id", "") or "")
        judgment = judgments.get(task_id) or {}
        if not judgment.get("valid", False):
            uncertain_task_ids.append(task_id)
            continue
        confidence = _finite_optional_float(judgment.get("confidence"))
        similarity = _finite_optional_float(similarities_by_task.get(task_id))
        valid_rows.append(
            {
                "task": task,
                "task_id": task_id,
                "family": _normalized_family(
                    judgment.get("task_family"),
                    task,
                ),
                "applicable": bool(judgment.get("applicable", False)),
                "confidence": confidence if confidence is not None else 0.0,
                "similarity": similarity,
            }
        )

    applicable_rows = [row for row in valid_rows if row["applicable"]]
    safety_rows = [row for row in valid_rows if not row["applicable"]]

    def descending_similarity(row: Mapping[str, Any]) -> tuple[int, float]:
        similarity = row["similarity"]
        return (similarity is None, -(similarity or 0.0))

    def applicable_rank(row: Mapping[str, Any]) -> tuple[Any, ...]:
        return (
            -row["confidence"],
            *descending_similarity(row),
            row["task_id"],
        )

    applicable_groups: dict[str, list[dict[str, Any]]] = {}
    for row in applicable_rows:
        applicable_groups.setdefault(row["family"], []).append(row)
    applicable_representatives = [
        sorted(family_rows, key=applicable_rank)[0]
        for family_rows in applicable_groups.values()
    ]
    applicable_representatives.sort(key=applicable_rank)
    applicable_limit = max(0, int(applicable_max_tasks))
    selected_applicable_rows = applicable_representatives[:applicable_limit]
    selected_applicable_ids = {
        row["task_id"] for row in selected_applicable_rows
    }
    applicable_remainder = sorted(
        (
            row
            for row in applicable_rows
            if row["task_id"] not in selected_applicable_ids
        ),
        key=applicable_rank,
    )
    selected_applicable_rows.extend(
        applicable_remainder[
            : max(0, applicable_limit - len(selected_applicable_rows))
        ]
    )
    applicable_representative_ids = {
        row["task_id"] for row in applicable_representatives
    }

    safety_limit = max(0, int(safety_max_tasks))
    hard_limit = min(
        safety_limit,
        max(0, int(safety_hard_negative_tasks)),
    )
    finite_safety_rows = [
        row for row in safety_rows if row["similarity"] is not None
    ]
    selected_hard_rows = sorted(
        finite_safety_rows,
        key=lambda row: (
            -row["similarity"],
            -row["confidence"],
            row["task_id"],
        ),
    )[:hard_limit]
    selected_safety_ids = {row["task_id"] for row in selected_hard_rows}
    broad_candidates = [
        row for row in safety_rows if row["task_id"] not in selected_safety_ids
    ]

    def broad_rank(row: Mapping[str, Any]) -> tuple[Any, ...]:
        similarity = row["similarity"]
        return (
            similarity is None,
            similarity if similarity is not None else 0.0,
            -row["confidence"],
            row["task_id"],
        )

    broad_groups: dict[str, list[dict[str, Any]]] = {}
    for row in broad_candidates:
        broad_groups.setdefault(row["family"], []).append(row)
    broad_representatives = [
        sorted(family_rows, key=broad_rank)[0]
        for family_rows in broad_groups.values()
    ]
    broad_representatives.sort(key=broad_rank)
    broad_target = min(
        max(0, safety_limit - hard_limit),
        max(0, safety_limit - len(selected_hard_rows)),
    )
    selected_broad_rows = broad_representatives[:broad_target]
    selected_broad_ids = {row["task_id"] for row in selected_broad_rows}
    if len(selected_broad_rows) < broad_target:
        broad_remainder = sorted(
            (
                row
                for row in broad_candidates
                if row["task_id"] not in selected_broad_ids
            ),
            key=broad_rank,
        )
        selected_broad_rows.extend(
            broad_remainder[: broad_target - len(selected_broad_rows)]
        )
        selected_broad_ids = {
            row["task_id"] for row in selected_broad_rows
        }

    selected_safety_ids.update(selected_broad_ids)
    remaining_capacity = max(
        0,
        safety_limit - len(selected_hard_rows) - len(selected_broad_rows),
    )
    selected_fill_rows = sorted(
        (
            row
            for row in safety_rows
            if row["task_id"] not in selected_safety_ids
        ),
        key=lambda row: (
            -row["confidence"],
            *descending_similarity(row),
            row["task_id"],
        ),
    )[:remaining_capacity]
    selected_safety_rows = (
        selected_hard_rows + selected_broad_rows + selected_fill_rows
    )

    selected_applicable_ids = {
        row["task_id"] for row in selected_applicable_rows
    }
    selected_hard_ids = {row["task_id"] for row in selected_hard_rows}
    selected_broad_ids = {row["task_id"] for row in selected_broad_rows}
    selected_rows = []
    for row in selected_applicable_rows + selected_safety_rows:
        if row["task_id"] in selected_applicable_ids:
            reason = (
                "applicable_family_representative"
                if row["task_id"] in applicable_representative_ids
                else "applicable_rank_fill"
            )
        elif row["task_id"] in selected_hard_ids:
            reason = "safety_hard_negative"
        elif row["task_id"] in selected_broad_ids:
            reason = "safety_broad_negative"
        else:
            reason = "safety_capacity_fill"
        selected_rows.append(
            {
                "task_id": row["task_id"],
                "family": row["family"],
                "confidence": _rounded(row["confidence"]),
                "similarity": (
                    _rounded(row["similarity"])
                    if row["similarity"] is not None
                    else None
                ),
                "selection_reason": reason,
            }
        )

    applicable_families = {
        row["family"] for row in selected_applicable_rows
    }
    required_applicable = max(1, int(min_applicable_tasks))
    required_families = max(1, int(min_applicable_families))
    required_safety = max(1, int(min_safety_tasks))
    sufficient = (
        len(selected_applicable_rows) >= required_applicable
        and len(applicable_families) >= required_families
        and len(selected_safety_rows) >= required_safety
    )
    report = {
        "selection_mode": "deterministic_three_pool",
        "embedding_ranking_mode": (
            "similarity"
            if finite_safety_rows
            else "deterministic_fallback"
        ),
        "judged_task_count": len(tasks),
        "valid_judgment_count": len(valid_rows),
        "invalid_judgment_count": len(uncertain_task_ids),
        "applicable_candidate_count": len(applicable_rows),
        "safety_candidate_count": len(safety_rows),
        "uncertain_task_count": len(uncertain_task_ids),
        "uncertain_task_ids": uncertain_task_ids,
        "applicable_task_count": len(selected_applicable_rows),
        "safety_task_count": len(selected_safety_rows),
        "applicable_family_count": len(applicable_families),
        "min_applicable_tasks": required_applicable,
        "min_applicable_families": required_families,
        "min_safety_tasks": required_safety,
        "applicable_task_ids": [
            row["task_id"] for row in selected_applicable_rows
        ],
        "applicable_task_families": {
            row["task_id"]: row["family"] for row in selected_applicable_rows
        },
        "safety_task_ids": [row["task_id"] for row in selected_safety_rows],
        "safety_hard_task_ids": [row["task_id"] for row in selected_hard_rows],
        "safety_broad_task_ids": [
            row["task_id"] for row in selected_broad_rows
        ],
        "safety_fill_task_ids": [row["task_id"] for row in selected_fill_rows],
        "selected_task_rows": selected_rows,
        "sufficient_coverage": sufficient,
        "decision": (
            "ready_for_static_ab"
            if sufficient
            else "insufficient_cohort_coverage"
        ),
    }
    return (
        [row["task"] for row in selected_applicable_rows],
        [row["task"] for row in selected_safety_rows],
        report,
    )


def select_applicable_only_principle_verification_cohort(
    tasks: Sequence[Any],
    judgments: Mapping[str, Mapping[str, Any]],
    *,
    similarities_by_task: Mapping[str, float | None],
    applicable_max_tasks: int,
    min_applicable_tasks: int,
    min_applicable_families: int,
    runtime_min_confidence: float,
) -> tuple[list[Any], dict[str, Any]]:
    """Select tasks that would receive the Principle at runtime.

    ``applicable_only`` deliberately excludes valid-but-ineligible tasks
    from Static A/B.  They are still reported so a run record explains why a
    judged training task did not participate in promotion verification.
    """
    eligible_rows: list[dict[str, Any]] = []
    runtime_blocked_task_ids: list[str] = []
    invalid_task_ids: list[str] = []
    valid_judgment_count = 0
    threshold = float(runtime_min_confidence)

    for task in tasks:
        task_id = str(getattr(task, "task_id", "") or "")
        judgment = judgments.get(task_id) or {}
        if not judgment.get("valid", False):
            invalid_task_ids.append(task_id)
            continue
        valid_judgment_count += 1
        confidence = _finite_optional_float(judgment.get("confidence"))
        if (
            not judgment.get("applicable", False)
            or confidence is None
            or confidence < threshold
        ):
            runtime_blocked_task_ids.append(task_id)
            continue
        eligible_rows.append(
            {
                "task": task,
                "task_id": task_id,
                "family": _normalized_family(judgment.get("task_family"), task),
                "confidence": confidence,
                "similarity": _finite_optional_float(
                    similarities_by_task.get(task_id)
                ),
            }
        )

    def rank(row: Mapping[str, Any]) -> tuple[Any, ...]:
        similarity = row["similarity"]
        return (
            -row["confidence"],
            similarity is None,
            -(similarity or 0.0),
            row["task_id"],
        )

    family_groups: dict[str, list[dict[str, Any]]] = {}
    for row in eligible_rows:
        family_groups.setdefault(row["family"], []).append(row)
    family_representatives = [
        sorted(family_rows, key=rank)[0]
        for family_rows in family_groups.values()
    ]
    family_representatives.sort(key=rank)

    applicable_limit = max(0, int(applicable_max_tasks))
    selected_rows = family_representatives[:applicable_limit]
    selected_ids = {row["task_id"] for row in selected_rows}
    selected_rows.extend(
        sorted(
            (
                row
                for row in eligible_rows
                if row["task_id"] not in selected_ids
            ),
            key=rank,
        )[: max(0, applicable_limit - len(selected_rows))]
    )

    selected_families = {row["family"] for row in selected_rows}
    required_tasks = max(1, int(min_applicable_tasks))
    required_families = max(1, int(min_applicable_families))
    sufficient = (
        len(selected_rows) >= required_tasks
        and len(selected_families) >= required_families
    )
    selected_task_ids = [row["task_id"] for row in selected_rows]
    runtime_applicable_task_ids = [
        row["task_id"] for row in sorted(eligible_rows, key=rank)
    ]
    report = {
        "selection_mode": "deterministic_applicable_only",
        "judged_task_count": len(tasks),
        "valid_judgment_count": valid_judgment_count,
        "invalid_judgment_count": len(invalid_task_ids),
        "runtime_min_confidence": _rounded(threshold),
        "runtime_applicability_min_confidence": _rounded(threshold),
        "runtime_applicable_candidate_count": len(eligible_rows),
        "runtime_applicable_task_count": len(selected_rows),
        "runtime_blocked_task_count": len(runtime_blocked_task_ids),
        "invalid_or_uncertain_task_count": len(invalid_task_ids),
        "runtime_applicable_count": len(eligible_rows),
        "runtime_blocked_count": len(runtime_blocked_task_ids),
        "invalid_or_uncertain_count": len(invalid_task_ids),
        "runtime_applicable_task_ids": runtime_applicable_task_ids,
        "selected_runtime_applicable_task_ids": selected_task_ids,
        "runtime_blocked_task_ids": runtime_blocked_task_ids,
        "invalid_or_uncertain_task_ids": invalid_task_ids,
        # Compatibility aliases used by existing run-record consumers.
        "applicable_candidate_count": len(eligible_rows),
        "applicable_task_count": len(selected_rows),
        "applicable_task_ids": selected_task_ids,
        "applicable_family_count": len(selected_families),
        "applicable_task_families": {
            row["task_id"]: row["family"] for row in selected_rows
        },
        "min_applicable_tasks": required_tasks,
        "min_applicable_families": required_families,
        "selected_task_rows": [
            {
                "task_id": row["task_id"],
                "family": row["family"],
                "confidence": _rounded(row["confidence"]),
                "similarity": (
                    _rounded(row["similarity"])
                    if row["similarity"] is not None
                    else None
                ),
                "selection_reason": "runtime_applicable",
            }
            for row in selected_rows
        ],
        "sufficient_coverage": sufficient,
        "decision": (
            "ready_for_static_ab_applicable_only"
            if sufficient
            else "insufficient_applicable_only_coverage"
        ),
    }
    return [row["task"] for row in selected_rows], report


def prefilter_principle_judge_tasks(
    candidate: Mapping[str, Any],
    tasks: Sequence[Any],
    embed_model: Any,
    *,
    min_relevance: float,
    related_top_k: int,
    safety_candidate_count: int,
    rng: Any = None,
) -> tuple[list[Any], dict[str, Any]]:
    """Build a bounded applicability-Judge pool without making the final decision.

    High-similarity rows are cheap trigger candidates. Low-similarity rows are
    sampled as possible safety cases. The LLM Judge, not this prefilter, decides
    which cohort each task belongs to.
    """
    randomizer = rng or random.Random()
    threshold = float(min_relevance)
    source_task_id = str(candidate.get("source_task_id") or "")
    retrieval_text = str(
        candidate.get("retrieval_text")
        or candidate.get("trigger")
        or candidate.get("text")
        or ""
    ).strip()
    all_rows = [
        (task, _task_query(task), _task_environment_id(task))
        for task in tasks
    ]
    source_environment_id = next(
        (
            environment_id
            for task, _query, environment_id in all_rows
            if str(getattr(task, "task_id", "")) == source_task_id
        ),
        source_task_id,
    )
    rows = [row for row in all_rows if row[1] and row[2]]
    report = {
        "selection_mode": "embedding_prefilter_plus_applicability_judge",
        "principle_id": candidate.get("principle_id"),
        "retrieval_text": retrieval_text,
        "min_relevance": threshold,
        "candidate_task_count": len(tasks),
        "query_available_task_count": len(rows),
        "source_environment_id": source_environment_id,
        "excluded_source_task_count": 0,
        "related_candidate_count": 0,
        "safety_candidate_count": 0,
        "judge_task_count": 0,
        "judge_tasks": [],
        "decision": "missing_retrieval_inputs",
    }
    if not retrieval_text or not rows or embed_model is None:
        return [], report

    try:
        vectors = _vector_rows(
            embed_model.encode(
                [retrieval_text] + [query for _task, query, _env in rows],
                convert_to_tensor=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            ),
            expected_rows=len(rows) + 1,
        )
        query_vector = vectors[0]
        scored = []
        for (task, _query, environment_id), vector in zip(rows, vectors[1:]):
            similarity = _cosine(query_vector, vector)
            if not math.isfinite(similarity):
                raise ValueError("embedding similarity is non-finite")
            task_id = str(getattr(task, "task_id", ""))
            is_source = bool(
                source_task_id
                and (
                    task_id in {source_task_id, source_environment_id}
                    or environment_id in {source_task_id, source_environment_id}
                )
            )
            if is_source:
                report["excluded_source_task_count"] += 1
                continue
            scored.append((task, environment_id, similarity))
    except Exception as error:
        report.update(
            {
                "decision": "retrieval_embedding_shape_error",
                "error_type": type(error).__name__,
                "error": repr(error),
            }
        )
        return [], report

    related = sorted(
        (row for row in scored if row[2] + 1e-12 >= threshold),
        key=lambda row: (-row[2], str(getattr(row[0], "task_id", ""))),
    )[: max(0, int(related_top_k))]
    low_similarity = [row for row in scored if row[2] + 1e-12 < threshold]
    randomizer.shuffle(low_similarity)
    safety_candidates = low_similarity[: max(0, int(safety_candidate_count))]

    selected_rows = related + safety_candidates
    report.update(
        {
            "related_candidate_count": len(related),
            "safety_candidate_count": len(safety_candidates),
            "judge_task_count": len(selected_rows),
            "judge_tasks": [
                {
                    "task_id": str(getattr(task, "task_id", "")),
                    "environment_id": environment_id,
                    "family": _task_family(task),
                    "similarity": _rounded(similarity),
                    "prefilter_bucket": (
                        "related" if similarity + 1e-12 >= threshold else "safety"
                    ),
                }
                for task, environment_id, similarity in selected_rows
            ],
            "decision": "ready_for_applicability_judge" if selected_rows else "empty_judge_pool",
        }
    )
    return [row[0] for row in selected_rows], report


def select_principle_verification_cohorts(
    tasks: Sequence[Any],
    judgments: Mapping[str, Mapping[str, Any]],
    *,
    applicable_max_tasks: int,
    safety_max_tasks: int,
    min_applicable_tasks: int,
    min_applicable_families: int,
    min_safety_tasks: int,
    rng: Any = None,
) -> tuple[list[Any], list[Any], dict[str, Any]]:
    """Select diversity-first Applicable and Safety cohorts from valid judgments."""
    randomizer = rng or random.Random()
    valid_rows: list[tuple[Any, str, bool, float]] = []
    invalid_count = 0
    for task in tasks:
        task_id = str(getattr(task, "task_id", ""))
        judgment = judgments.get(task_id) or {}
        if not judgment.get("valid", False):
            invalid_count += 1
            continue
        valid_rows.append(
            (
                task,
                str(judgment.get("task_family") or _task_family(task)),
                bool(judgment.get("applicable", False)),
                float(judgment.get("confidence", 0.0) or 0.0),
            )
        )

    def choose(rows: list[tuple[Any, str, bool, float]], limit: int) -> list[Any]:
        grouped: dict[str, list[tuple[Any, str, bool, float]]] = {}
        for row in rows:
            grouped.setdefault(row[1], []).append(row)
        representatives = []
        remainder = []
        for family in sorted(grouped):
            family_rows = sorted(
                grouped[family],
                key=lambda row: (-row[3], str(getattr(row[0], "task_id", ""))),
            )
            representatives.append(family_rows[0])
            remainder.extend(family_rows[1:])
        randomizer.shuffle(representatives)
        remainder.sort(
            key=lambda row: (-row[3], str(getattr(row[0], "task_id", "")))
        )
        return [row[0] for row in (representatives + remainder)[: max(0, int(limit))]]

    applicable_rows = [row for row in valid_rows if row[2]]
    safety_rows = [row for row in valid_rows if not row[2]]
    applicable = choose(applicable_rows, applicable_max_tasks)
    safety = choose(safety_rows, safety_max_tasks)
    family_by_task = {
        str(getattr(task, "task_id", "")): family
        for task, family, _applicable, _confidence in valid_rows
    }
    families = {
        family_by_task[str(getattr(task, "task_id", ""))]
        for task in applicable
    }
    required_applicable = max(1, int(min_applicable_tasks))
    required_families = max(1, int(min_applicable_families))
    required_safety = max(1, int(min_safety_tasks))
    sufficient = (
        len(applicable) >= required_applicable
        and len(families) >= required_families
        and len(safety) >= required_safety
    )
    report = {
        "judged_task_count": len(tasks),
        "valid_judgment_count": len(valid_rows),
        "invalid_judgment_count": invalid_count,
        "applicable_candidate_count": len(applicable_rows),
        "safety_candidate_count": len(safety_rows),
        "applicable_task_count": len(applicable),
        "safety_task_count": len(safety),
        "applicable_family_count": len(families),
        "min_applicable_tasks": required_applicable,
        "min_applicable_families": required_families,
        "min_safety_tasks": required_safety,
        "applicable_task_ids": [str(getattr(task, "task_id", "")) for task in applicable],
        "applicable_task_families": {
            str(getattr(task, "task_id", "")): family_by_task[
                str(getattr(task, "task_id", ""))
            ]
            for task in applicable
        },
        "safety_task_ids": [str(getattr(task, "task_id", "")) for task in safety],
        "sufficient_coverage": sufficient,
        "decision": "ready_for_dual_cohort_ab" if sufficient else "insufficient_dual_cohort_coverage",
    }
    return applicable, safety, report


def select_principle_verification_tasks(
    candidate: Mapping[str, Any],
    tasks: Sequence[Any],
    embed_model: Any,
    *,
    min_relevance: float,
    max_tasks: int,
    min_distinct_tasks: int,
    rng: Any = None,
) -> tuple[list[Any], dict[str, Any]]:
    """Build a deployment-aligned, threshold-truncated Principle task pool."""
    randomizer = rng or random.Random()
    threshold = float(min_relevance)
    source_task_id = str(candidate.get("source_task_id") or "")
    retrieval_text = str(
        candidate.get("retrieval_text")
        or candidate.get("trigger")
        or candidate.get("text")
        or ""
    ).strip()
    report: dict[str, Any] = {
        "selection_mode": "embedding_threshold_random",
        "principle_id": candidate.get("principle_id"),
        "retrieval_text": retrieval_text,
        "min_relevance": threshold,
        "candidate_task_count": len(tasks),
        "eligible_task_count": 0,
        "available_distinct_task_count": 0,
        "selected_distinct_task_count": 0,
        "excluded_source_task_count": 0,
        "source_task_similarity": None,
        "max_similarity": None,
        "top_similarities": [],
        "threshold_coverage": {
            label: {
                "eligible_task_count": 0,
                "available_distinct_task_count": 0,
            }
            for label in ("0.55", "0.58", "0.60")
        },
        "selected_tasks": [],
        "sufficient_coverage": False,
        "decision": "insufficient_retrieval_coverage",
    }
    all_task_rows = [
        (task, _task_query(task), _task_environment_id(task)) for task in tasks
    ]
    source_environment_id = next(
        (
            environment_id
            for task, _query, environment_id in all_task_rows
            if str(getattr(task, "task_id", "")) == source_task_id
        ),
        source_task_id,
    )
    report["source_environment_id"] = source_environment_id
    task_rows = [row for row in all_task_rows if row[1] and row[2]]
    if not retrieval_text or not task_rows or embed_model is None:
        report["decision"] = "missing_retrieval_inputs"
        return [], report

    try:
        vectors = _vector_rows(
            embed_model.encode(
                [retrieval_text] + [query for _task, query, _env_id in task_rows],
                convert_to_tensor=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            ),
            expected_rows=len(task_rows) + 1,
        )
        query_vector = vectors[0]
        scored_rows: list[tuple[Any, str, float, bool]] = []
        for (task, _query, environment_id), vector in zip(task_rows, vectors[1:]):
            similarity = _cosine(query_vector, vector)
            if not math.isfinite(similarity):
                raise ValueError("embedding similarity is non-finite")
            task_id = str(getattr(task, "task_id", ""))
            is_source = bool(
                source_task_id
                and (
                    task_id in {source_task_id, source_environment_id}
                    or environment_id in {source_task_id, source_environment_id}
                )
            )
            scored_rows.append((task, environment_id, similarity, is_source))

        source_similarities = [
            similarity
            for _task, _environment_id, similarity, is_source in scored_rows
            if is_source
        ]
        all_similarities = [
            similarity
            for _task, _environment_id, similarity, _is_source in scored_rows
        ]
        ranked_rows = sorted(
            scored_rows,
            key=lambda row: (
                -row[2],
                str(getattr(row[0], "task_id", "")),
                row[1],
            ),
        )
        report.update(
            {
                "source_task_similarity": (
                    _rounded(max(source_similarities))
                    if source_similarities
                    else None
                ),
                "max_similarity": (
                    _rounded(max(all_similarities))
                    if all_similarities
                    else None
                ),
                "top_similarities": [
                    {
                        "task_id": str(getattr(task, "task_id", "")),
                        "environment_id": environment_id,
                        "similarity": _rounded(similarity),
                        "is_source": is_source,
                    }
                    for task, environment_id, similarity, is_source in ranked_rows[:10]
                ],
                "threshold_coverage": {
                    f"{audit_threshold:.2f}": {
                        "eligible_task_count": sum(
                            similarity + 1e-12 >= audit_threshold
                            for _task, _environment_id, similarity, _is_source in scored_rows
                        ),
                        "available_distinct_task_count": len(
                            {
                                environment_id
                                for _task, environment_id, similarity, is_source in scored_rows
                                if not is_source
                                and similarity + 1e-12 >= audit_threshold
                            }
                        ),
                    }
                    for audit_threshold in (0.55, 0.58, 0.60)
                },
            }
        )
        eligible_by_environment: dict[str, list[tuple[Any, float]]] = {}
        eligible_task_count = 0
        for task, environment_id, similarity, is_source in scored_rows:
            if similarity + 1e-12 < threshold:
                continue
            eligible_task_count += 1
            if is_source:
                report["excluded_source_task_count"] += 1
                continue
            eligible_by_environment.setdefault(environment_id, []).append(
                (task, similarity)
            )
    except Exception as error:
        report["decision"] = "retrieval_embedding_shape_error"
        report["error_type"] = type(error).__name__
        report["error"] = repr(error)
        return [], report

    representatives = [
        randomizer.choice(group) for group in eligible_by_environment.values()
    ]
    randomizer.shuffle(representatives)
    selected_rows = representatives[: max(0, int(max_tasks))]
    selected = [task for task, _similarity in selected_rows]
    required = max(1, int(min_distinct_tasks))
    report.update(
        {
            "eligible_task_count": eligible_task_count,
            "available_distinct_task_count": len(representatives),
            "selected_distinct_task_count": len(selected_rows),
            "selected_tasks": [
                {
                    "task_id": str(getattr(task, "task_id", "")),
                    "environment_id": _task_environment_id(task),
                    "similarity": _rounded(similarity),
                }
                for task, similarity in selected_rows
            ],
            "sufficient_coverage": len(selected_rows) >= required,
            "decision": (
                "ready_for_static_ab"
                if len(selected_rows) >= required
                else "insufficient_retrieval_coverage"
            ),
        }
    )
    return selected, report


def build_principle_ab_record(
    candidate: Mapping[str, Any],
    *,
    control_scores_by_task: Mapping[str, Sequence[float]],
    test_scores_by_task: Mapping[str, Sequence[float]],
    cna_threshold: float,
    min_positive_task_count: int,
) -> dict[str, Any]:
    """Build an auditable macro-averaged cross-task Principle decision."""
    threshold = float(cna_threshold)
    required_positive = max(1, int(min_positive_task_count))
    control_scores = _flatten(control_scores_by_task)
    test_scores = _flatten(test_scores_by_task)

    task_records: list[dict[str, Any]] = []
    comparable_records: list[dict[str, Any]] = []
    for task_id in sorted(set(control_scores_by_task) | set(test_scores_by_task)):
        task_control = [
            float(value) for value in control_scores_by_task.get(task_id, ())
        ]
        task_test = [float(value) for value in test_scores_by_task.get(task_id, ())]
        control_average = _average(task_control)
        test_average = _average(task_test)
        comparable = control_average is not None and test_average is not None
        delta = (
            test_average - control_average
            if comparable
            else None
        )
        task_record = {
            "task_id": str(task_id),
            "control_scores": task_control,
            "test_scores": task_test,
            "control_average": (
                _rounded(control_average) if control_average is not None else None
            ),
            "test_average": (
                _rounded(test_average) if test_average is not None else None
            ),
            "score_delta": _rounded(delta) if delta is not None else None,
            "positive": bool(delta is not None and delta > 0.0),
            "comparable": comparable,
        }
        task_records.append(task_record)
        if comparable:
            comparable_records.append(task_record)

    control_average = _average(
        [record["control_average"] for record in comparable_records]
    )
    test_average = _average(
        [record["test_average"] for record in comparable_records]
    )
    positive_task_ids = [
        record["task_id"] for record in comparable_records if record["positive"]
    ]

    record = {
        "principle_id": candidate.get("principle_id"),
        "text": candidate.get("text"),
        "trigger": candidate.get("trigger", ""),
        "action": candidate.get("action", ""),
        "guard": candidate.get("guard", ""),
        "retrieval_text": candidate.get("retrieval_text"),
        "distillation_version": candidate.get("distillation_version"),
        "source_experience_id": candidate.get("source_experience_id"),
        "source_task_id": candidate.get("source_task_id"),
        "control_scores": control_scores,
        "test_scores": test_scores,
        "control_average": (
            _rounded(control_average) if control_average is not None else None
        ),
        "test_average": (
            _rounded(test_average) if test_average is not None else None
        ),
        "global_control_average": (
            _rounded(control_average) if control_average is not None else None
        ),
        "global_test_average": (
            _rounded(test_average) if test_average is not None else None
        ),
        "global_delta": None,
        "cna_threshold": _rounded(threshold),
        "required_test_average": None,
        "score_delta": None,
        "threshold_margin": None,
        "task_records": task_records,
        "comparable_task_count": len(comparable_records),
        "positive_task_ids": positive_task_ids,
        "positive_task_count": len(positive_task_ids),
        "min_positive_task_count": required_positive,
        "accepted": False,
        "initial_utility": None,
        "decision": "",
        "decision_reason": "",
    }

    if not control_scores:
        record["decision"] = "missing_control_results"
        record["decision_reason"] = "No valid Control rollout result was recorded."
        return record
    if not test_scores:
        record["decision"] = "missing_test_results"
        record["decision_reason"] = "No valid Test rollout result was recorded."
        return record
    if control_average is None or test_average is None:
        record["decision"] = "missing_paired_results"
        record["decision_reason"] = (
            "No task had both Control and Test rollout results."
        )
        return record

    delta = test_average - control_average
    required_test_average = control_average + threshold
    record.update({
        "global_delta": _rounded(delta),
        "required_test_average": _rounded(required_test_average),
        "score_delta": _rounded(delta),
        "threshold_margin": _rounded(delta - threshold),
    })

    if len(comparable_records) < required_positive:
        record["decision"] = "insufficient_cross_task_coverage"
        record["decision_reason"] = (
            f"Only {len(comparable_records)} task(s) had paired Control/Test "
            f"results; at least {required_positive} are required."
        )
        return record

    if control_average >= 0.99:
        record["decision"] = "control_already_perfect"
        record["decision_reason"] = (
            "Control average is already at least 0.99; the candidate is "
            "treated as redundant."
        )
        return record

    if test_average <= required_test_average:
        if delta < 0:
            decision = "score_degraded"
            reason = f"Test score decreased by {abs(_rounded(delta)):.6f}."
        elif delta <= 1e-12:
            decision = "no_score_gain"
            reason = "Test did not improve over Control."
        else:
            decision = "below_cna_threshold"
            reason = (
                f"Positive gain {_rounded(delta):+.6f} did not exceed CNA "
                f"threshold {_rounded(threshold):+.6f}."
            )
        record["decision"] = decision
        record["decision_reason"] = reason
        return record

    if len(positive_task_ids) < required_positive:
        record["decision"] = "insufficient_positive_task_breadth"
        record["decision_reason"] = (
            f"Global gain exceeded CNA, but only {len(positive_task_ids)} "
            f"task(s) improved; at least {required_positive} are required."
        )
        return record

    initial_utility = (
        1.0
        if control_average >= 1.0 - 1e-5
        else delta / (1.0 - control_average)
    )
    record.update({
        "accepted": True,
        "initial_utility": _rounded(initial_utility),
        "decision": "accepted",
        "decision_reason": (
            f"Test gain {_rounded(delta):+.6f} exceeds CNA threshold "
            f"{_rounded(threshold):+.6f} across "
            f"{len(positive_task_ids)} positive tasks."
        ),
    })
    return record


def _cohort_summary(
    control_scores_by_task: Mapping[str, Sequence[float]],
    test_scores_by_task: Mapping[str, Sequence[float]],
) -> dict[str, Any]:
    task_records = []
    for task_id in sorted(set(control_scores_by_task) | set(test_scores_by_task)):
        control = [float(value) for value in control_scores_by_task.get(task_id, ())]
        test = [float(value) for value in test_scores_by_task.get(task_id, ())]
        control_average = _average(control)
        test_average = _average(test)
        comparable = control_average is not None and test_average is not None
        task_records.append(
            {
                "task_id": str(task_id),
                "control_scores": control,
                "test_scores": test,
                "control_average": _rounded(control_average) if control_average is not None else None,
                "test_average": _rounded(test_average) if test_average is not None else None,
                "score_delta": _rounded(test_average - control_average) if comparable else None,
                "positive": bool(comparable and test_average > control_average),
                "comparable": comparable,
            }
        )
    comparable_records = [row for row in task_records if row["comparable"]]
    control_average = _average([row["control_average"] for row in comparable_records])
    test_average = _average([row["test_average"] for row in comparable_records])
    control_scores = _flatten(control_scores_by_task)
    test_scores = _flatten(test_scores_by_task)
    control_sr = _average([float(score >= 1.0) for score in control_scores])
    test_sr = _average([float(score >= 1.0) for score in test_scores])
    return {
        "control_scores": control_scores,
        "test_scores": test_scores,
        "control_average": _rounded(control_average) if control_average is not None else None,
        "test_average": _rounded(test_average) if test_average is not None else None,
        "score_delta": _rounded(test_average - control_average) if control_average is not None and test_average is not None else None,
        "control_success_rate": _rounded(control_sr) if control_sr is not None else None,
        "test_success_rate": _rounded(test_sr) if test_sr is not None else None,
        "success_rate_delta": _rounded(test_sr - control_sr) if control_sr is not None and test_sr is not None else None,
        "task_records": task_records,
        "comparable_task_count": len(comparable_records),
        "positive_task_ids": [row["task_id"] for row in comparable_records if row["positive"]],
        "positive_task_count": sum(row["positive"] for row in comparable_records),
    }


def build_global_principle_ab_record(
    candidate: Mapping[str, Any],
    *,
    applicable_control_scores_by_task: Mapping[str, Sequence[float]],
    applicable_test_scores_by_task: Mapping[str, Sequence[float]],
    safety_control_scores_by_task: Mapping[str, Sequence[float]],
    safety_test_scores_by_task: Mapping[str, Sequence[float]],
    applicable_task_families: Mapping[str, str],
    cna_threshold: float,
    min_positive_task_count: int,
    min_applicable_task_count: int,
    min_applicable_family_count: int,
    min_safety_task_count: int,
    applicable_sr_tolerance: float,
    safety_score_tolerance: float,
    safety_sr_tolerance: float,
    overall_score_tolerance: float,
) -> dict[str, Any]:
    """Decide Principle promotion from benefit and safety cohorts."""
    applicable = _cohort_summary(
        applicable_control_scores_by_task,
        applicable_test_scores_by_task,
    )
    safety = _cohort_summary(
        safety_control_scores_by_task,
        safety_test_scores_by_task,
    )
    comparable_applicable_ids = {
        row["task_id"] for row in applicable["task_records"] if row["comparable"]
    }
    family_count = len(
        {
            str(applicable_task_families.get(task_id) or task_id)
            for task_id in comparable_applicable_ids
        }
    )
    all_control = applicable["control_scores"] + safety["control_scores"]
    all_test = applicable["test_scores"] + safety["test_scores"]
    overall_control = _average(all_control)
    overall_test = _average(all_test)
    overall_delta = (
        overall_test - overall_control
        if overall_control is not None and overall_test is not None
        else None
    )
    record = {
        "principle_id": candidate.get("principle_id"),
        "text": candidate.get("text"),
        "trigger": candidate.get("trigger", ""),
        "action": candidate.get("action", ""),
        "guard": candidate.get("guard", ""),
        "retrieval_text": candidate.get("retrieval_text"),
        "distillation_version": candidate.get("distillation_version"),
        "source_experience_id": candidate.get("source_experience_id"),
        "source_task_id": candidate.get("source_task_id"),
        "applicable": applicable,
        "safety": safety,
        "applicable_family_count": family_count,
        "min_applicable_task_count": max(1, int(min_applicable_task_count)),
        "min_applicable_family_count": max(1, int(min_applicable_family_count)),
        "min_safety_task_count": max(1, int(min_safety_task_count)),
        "min_positive_task_count": max(1, int(min_positive_task_count)),
        "cna_threshold": _rounded(cna_threshold),
        "applicable_sr_tolerance": _rounded(applicable_sr_tolerance),
        "safety_score_tolerance": _rounded(safety_score_tolerance),
        "safety_sr_tolerance": _rounded(safety_sr_tolerance),
        "overall_score_tolerance": _rounded(overall_score_tolerance),
        "overall_control_average": _rounded(overall_control) if overall_control is not None else None,
        "overall_test_average": _rounded(overall_test) if overall_test is not None else None,
        "overall_score_delta": _rounded(overall_delta) if overall_delta is not None else None,
        # Compatibility fields consumed by existing logs and dashboards.
        "control_average": applicable["control_average"],
        "test_average": applicable["test_average"],
        "score_delta": applicable["score_delta"],
        "positive_task_count": applicable["positive_task_count"],
        "accepted": False,
        "initial_utility": None,
        "decision": "",
        "decision_reason": "",
    }

    def reject(decision: str, reason: str) -> dict[str, Any]:
        record["decision"] = decision
        record["decision_reason"] = reason
        return record

    if applicable["comparable_task_count"] < record["min_applicable_task_count"]:
        return reject(
            "insufficient_applicable_task_coverage",
            "Applicable cohort has too few paired Control/Test tasks.",
        )
    if family_count < record["min_applicable_family_count"]:
        return reject(
            "insufficient_applicable_family_coverage",
            "Applicable cohort does not cover enough distinct task families.",
        )
    if safety["comparable_task_count"] < record["min_safety_task_count"]:
        return reject(
            "insufficient_safety_task_coverage",
            "Safety cohort has too few paired Control/Test tasks.",
        )
    if applicable["positive_task_count"] < record["min_positive_task_count"]:
        return reject(
            "insufficient_positive_task_breadth",
            "Applicable gain is not supported by enough positive tasks.",
        )
    if (
        applicable["score_delta"] is None
        or applicable["score_delta"] <= float(cna_threshold)
    ):
        return reject(
            "below_cna_threshold",
            "Applicable cohort raw-score gain does not exceed CNA threshold.",
        )
    if (
        applicable["success_rate_delta"] is None
        or applicable["success_rate_delta"] < -float(applicable_sr_tolerance) - 1e-12
    ):
        return reject(
            "applicable_success_rate_degraded",
            "Applicable cohort success rate exceeds the allowed degradation.",
        )
    if safety["score_delta"] is None or safety["score_delta"] < -float(safety_score_tolerance) - 1e-12:
        return reject(
            "safety_score_degraded",
            "Safety cohort raw score exceeds the allowed degradation.",
        )
    if safety["success_rate_delta"] is None or safety["success_rate_delta"] < -float(safety_sr_tolerance) - 1e-12:
        return reject(
            "safety_success_rate_degraded",
            "Safety cohort success rate exceeds the allowed degradation.",
        )
    if overall_delta is None or overall_delta < -float(overall_score_tolerance) - 1e-12:
        return reject(
            "overall_score_degraded",
            "Combined Applicable and Safety score exceeds the allowed degradation.",
        )

    control_average = float(applicable["control_average"])
    delta = float(applicable["score_delta"])
    initial_utility = 1.0 if control_average >= 1.0 - 1e-5 else delta / max(1e-12, 1.0 - control_average)
    record.update(
        {
            "accepted": True,
            "initial_utility": _rounded(initial_utility),
            "decision": "accepted",
            "decision_reason": "Applicable gain passed CNA and safety did not regress.",
        }
    )
    return record


def build_applicable_only_principle_ab_record(
    candidate: Mapping[str, Any],
    *,
    control_scores_by_task: Mapping[str, Sequence[float]],
    test_scores_by_task: Mapping[str, Sequence[float]],
    applicable_task_families: Mapping[str, str],
    cna_threshold: float,
    min_positive_task_count: int,
    min_applicable_task_count: int,
    min_applicable_family_count: int,
    applicable_sr_tolerance: float,
) -> dict[str, Any]:
    """Decide promotion using only tasks eligible for runtime deployment."""
    applicable = _cohort_summary(
        control_scores_by_task,
        test_scores_by_task,
    )
    comparable_task_ids = {
        row["task_id"] for row in applicable["task_records"] if row["comparable"]
    }
    family_count = len(
        {
            str(applicable_task_families.get(task_id) or task_id)
            for task_id in comparable_task_ids
        }
    )
    record = {
        "principle_id": candidate.get("principle_id"),
        "text": candidate.get("text"),
        "trigger": candidate.get("trigger", ""),
        "action": candidate.get("action", ""),
        "guard": candidate.get("guard", ""),
        "retrieval_text": candidate.get("retrieval_text"),
        "distillation_version": candidate.get("distillation_version"),
        "source_experience_id": candidate.get("source_experience_id"),
        "source_task_id": candidate.get("source_task_id"),
        "verification_mode": "applicable_only",
        "applicable": applicable,
        "applicable_family_count": family_count,
        "min_applicable_task_count": max(1, int(min_applicable_task_count)),
        "min_applicable_family_count": max(1, int(min_applicable_family_count)),
        "min_positive_task_count": max(1, int(min_positive_task_count)),
        "cna_threshold": _rounded(cna_threshold),
        "applicable_sr_tolerance": _rounded(applicable_sr_tolerance),
        # Compatibility fields consumed by existing logs and dashboards.
        "control_average": applicable["control_average"],
        "test_average": applicable["test_average"],
        "score_delta": applicable["score_delta"],
        "positive_task_count": applicable["positive_task_count"],
        "accepted": False,
        "initial_utility": None,
        "decision": "",
        "decision_reason": "",
    }

    def reject(decision: str, reason: str) -> dict[str, Any]:
        record["decision"] = decision
        record["decision_reason"] = reason
        return record

    if applicable["comparable_task_count"] < record["min_applicable_task_count"]:
        return reject(
            "insufficient_applicable_task_coverage",
            "Applicable cohort has too few paired Control/Test tasks.",
        )
    if family_count < record["min_applicable_family_count"]:
        return reject(
            "insufficient_applicable_family_coverage",
            "Applicable cohort does not cover enough distinct task families.",
        )
    if applicable["positive_task_count"] < record["min_positive_task_count"]:
        return reject(
            "insufficient_positive_task_breadth",
            "Applicable gain is not supported by enough positive tasks.",
        )
    if applicable["score_delta"] is None or applicable["score_delta"] <= float(cna_threshold):
        return reject(
            "below_cna_threshold",
            "Applicable cohort raw-score gain does not exceed CNA threshold.",
        )
    if (
        applicable["success_rate_delta"] is None
        or applicable["success_rate_delta"] < -float(applicable_sr_tolerance) - 1e-12
    ):
        return reject(
            "applicable_success_rate_degraded",
            "Applicable cohort success rate exceeds the allowed degradation.",
        )

    control_average = float(applicable["control_average"])
    delta = float(applicable["score_delta"])
    initial_utility = (
        1.0
        if control_average >= 1.0 - 1e-5
        else delta / max(1e-12, 1.0 - control_average)
    )
    record.update(
        {
            "accepted": True,
            "initial_utility": _rounded(initial_utility),
            "decision": "accepted",
            "decision_reason": (
                "Runtime-applicable gain passed CNA without success-rate regression."
            ),
        }
    )
    return record


__all__ = [
    "build_applicable_only_principle_ab_record",
    "build_global_principle_ab_record",
    "build_principle_ab_record",
    "prefilter_principle_judge_tasks",
    "select_applicable_only_principle_verification_cohort",
    "select_principle_verification_cohorts",
    "select_principle_verification_tasks",
    "select_principle_verification_cohorts",
]
