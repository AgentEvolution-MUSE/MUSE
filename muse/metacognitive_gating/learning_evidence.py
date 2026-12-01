"""Bounded observations for routing, without changing asset admission policy."""

from collections.abc import Mapping
import math
import re


SOURCE_LIMIT = 12
TEXT_LIMIT = 1200


def _text(value, limit=TEXT_LIMIT):
    text = str(value or "").strip()
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _number(value, default=0.0):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def _count(value):
    return max(0, int(_number(value)))


def _family(task_id):
    return re.sub(r"_\d+$", "", str(task_id))


def _static_ab_gain(experience):
    metadata = experience.get("metadata") or {}
    ab = metadata.get("static_ab") or {} if isinstance(metadata, Mapping) else {}
    if not isinstance(ab, Mapping):
        return None
    control = _number(ab.get("control_score"), None)
    test = _number(ab.get("test_score"), None)
    count = _count(ab.get("verification_count"))
    if control is None or test is None or count == 0:
        return None
    basis = ab.get("acceptance_basis")
    if basis not in {"outcome_gain", "synthetic_outcome_gain"} or test <= control:
        return None
    return {"acceptance_basis": basis, "control_score": control,
            "test_score": test, "verification_count": count}


def collect_training_usage_contexts(rollout_results, task_pool, *, previous_contexts=None):
    """Bound actual training exposure contexts; retrieval alone is not exposure."""
    contexts = {}
    for task in task_pool:
        task_id = str(task.task_id)
        for result in rollout_results.get(task_id, ()):
            if (result.get("symbolic_delivery") or {}).get("context_mode") != "dynamic":
                continue
            query = _text(result.get("task_query") or result.get("query") or getattr(task, "query", ""))
            if not query:
                continue
            metadata = getattr(task, "metadata", None) or {}
            context = {"task_id": task_id,
                       "task_family": _text(metadata.get("task_family") or _family(task_id)),
                       "query": query}
            for eid in result.get("injected_experience_ids") or ():
                if not eid:
                    continue
                rows = contexts.setdefault(str(eid), [])
                if len(rows) < 6 and not any(row["task_id"] == task_id for row in rows):
                    rows.append(dict(context))
    for eid, previous in (previous_contexts or {}).items():
        rows = contexts.setdefault(eid, [])
        for context in previous:
            if len(rows) < 6 and not any(row["task_id"] == context["task_id"] for row in rows):
                rows.append(dict(context))
    return contexts


def build_learning_evidence(agent, config, training_task_ids=(), *, usage_contexts_by_experience=None):
    """Separate supported symbolic evidence from Principle promotion readiness."""
    experience_manager = getattr(agent, "experience_manager", None)
    principle_manager = getattr(agent, "general_principle_manager", None)
    tool_manager = getattr(agent, "functional_toolset_manager", None)
    experiences = list(getattr(experience_manager, "experiences", None) or [])
    principles = list(getattr(principle_manager, "principles", None) or [])
    tools = getattr(tool_manager, "tools", None) or {}
    threshold_config = (config or {}).get("general_principles", {})
    score_threshold = _number(getattr(principle_manager, "score_threshold",
                                      threshold_config.get("score_threshold", 0.75)), 0.75)
    freq_threshold = _number(getattr(principle_manager, "freq_threshold",
                                     threshold_config.get("freq_threshold", 0.1)), 0.1)
    training_ids = {str(task_id) for task_id in training_task_ids if str(task_id)}
    usage_contexts_by_experience = usage_contexts_by_experience or {}

    eligible = []
    supported = []
    missing_training_evidence = 0
    missing_source = 0
    missing_usage_context = 0
    for experience in experiences:
        if not isinstance(experience, Mapping):
            continue
        if experience.get("utility_status", "active") == "quarantined":
            continue
        promotion_ready = (experience.get("promotion_state") != "shadowed"
                           and _number(experience.get("score")) >= score_threshold
                           and _number(experience.get("frequency")) >= freq_threshold)
        source_id = str(experience.get("source_task_id") or "")
        if not source_id or source_id not in training_ids:
            missing_source += int(promotion_ready)
            continue
        usage_contexts = [
            {"task_id": str(ctx["task_id"]),
             "task_family": _text(ctx.get("task_family")), "query": _text(ctx.get("query"))}
            for ctx in usage_contexts_by_experience.get(str(experience.get("experience_id") or ""), [])
            if str(ctx.get("task_id", "")) in training_ids and _text(ctx.get("query"))
        ][:6]
        if promotion_ready and not usage_contexts:
            missing_usage_context += 1
        threshold_ready = promotion_ready
        promotion_ready = promotion_ready and bool(usage_contexts)
        observed_ids = experience.get("training_support_task_ids") or experience.get("training_exposure_task_ids") or []
        support_ids = list(dict.fromkeys(str(task_id) for task_id in observed_ids
                                         if str(task_id) in training_ids))
        exposure_count = _count(experience.get("training_exposure_count"))
        positive = _count(experience.get("training_positive_update_count"))
        negative = _count(experience.get("training_negative_update_count"))
        ab = _static_ab_gain(experience)
        evidence_basis = []
        if support_ids:
            evidence_basis.append("observed_training_support_task_ids")
        if positive:
            evidence_basis.append("positive_training_update")
        if ab:
            evidence_basis.append(("synthetic_static_ab_outcome_gain" if
                                   ab["acceptance_basis"] == "synthetic_outcome_gain" else
                                   "static_ab_outcome_gain"))
        if promotion_ready and not evidence_basis:
            # The actual promoter requires quality/frequency and observed usage,
            # not an additional positive-update or static-A/B counter.
            evidence_basis.append("promotion_thresholds_and_observed_training_usage")
        if not evidence_basis:
            missing_training_evidence += int(threshold_ready)
            continue
        row = {
            "experience_id": str(experience.get("experience_id") or ""),
            "source_task_id": source_id,
            "support_task_ids": support_ids[:SOURCE_LIMIT],
            "support_family_count": len({_family(task_id) for task_id in support_ids}),
            "score": _number(experience.get("score")),
            "frequency": _number(experience.get("frequency")),
            "training_exposure_count": exposure_count,
            "training_evidence_basis": evidence_basis,
            "positive_updates": positive,
            "negative_updates": negative,
            "text": _text(experience.get("content") or experience.get("text")),
            "static_ab": ab,
            "promotion_eligible": promotion_ready,
            # Exposure context describes applicability, not proof of positive utility.
            "usage_contexts": usage_contexts,
        }
        supported.append(row)
        if promotion_ready:
            eligible.append(row)
    eligible.sort(key=lambda row: (-row["score"], -row["frequency"], row["experience_id"]))
    supported.sort(key=lambda row: (-row["score"], -row["frequency"], row["experience_id"]))
    principle_summaries = [
        {"principle_id": str(item.get("principle_id") or ""),
         "source_task_id": str(item.get("source_task_id") or ""),
         "text": _text(item.get("text"))}
        for item in principles if isinstance(item, Mapping)
    ]
    visible = eligible[:SOURCE_LIMIT]

    def source_task_ids(row):
        return {row["source_task_id"], *row["support_task_ids"],
                *(ctx["task_id"] for ctx in row["usage_contexts"])}

    all_evidence_ids = {task_id for row in eligible for task_id in source_task_ids(row)}
    return {
        "symbolic_sources": supported[:SOURCE_LIMIT],
        "supported_source_count": len(supported),
        "principle_readiness": {
            "eligible_source_count": len(eligible),
            "sources": visible,
            "evidence_task_ids": sorted({task_id for row in visible for task_id in source_task_ids(row)}),
            "total_evidence_task_count": len(all_evidence_ids),
            "missing_training_evidence_count": missing_training_evidence,
            "missing_source_count": missing_source,
            "missing_usage_context_count": missing_usage_context,
            "score_threshold": score_threshold,
            "freq_threshold": freq_threshold,
            "assessment_scope": "Exp-to-Principle promotion sources: quality/frequency thresholds, training provenance, active/unshadowed state and observed training usage. Rechecked after the current rollout; distillation and static A/B admission remain required.",
        },
        "asset_banks": {"experience_count": len(experiences),
                        "principle_count": len(principles), "tool_count": len(tools)},
        "existing_principles": principle_summaries[:SOURCE_LIMIT],
    }


def summarize_verification(payload):
    """Compact stored Principle, Tool, or Experience A/B observations."""
    payload = payload if isinstance(payload, Mapping) else {}
    records = payload.get("records") or []
    records = [record for record in records if isinstance(record, Mapping)]
    accepted = _count(payload.get("accepted_count", payload.get(
        "positive_count", sum(bool(r.get("accepted")) for r in records))))
    candidates = _count(payload.get("candidate_count", len(records)))
    summaries = []
    for record in records[:SOURCE_LIMIT]:
        metadata = record.get("metadata") or {}
        ab = metadata.get("static_ab") or {} if isinstance(metadata, Mapping) else {}
        if not isinstance(ab, Mapping):
            ab = {}
        control = _number(record.get("control_average", record.get("ctrl_avg", ab.get("control_score"))), None)
        test = _number(record.get("test_average", record.get("test_avg", ab.get("test_score"))), None)
        delta = _number(record.get("score_delta"), None)
        if delta is None and control is not None and test is not None:
            delta = test - control
        summaries.append({
            "principle_id": str(record.get("principle_id") or ""),
            "tool_id": str(record.get("tool_id") or ""),
            "tool_name": _text(record.get("tool_name"), 120),
            "experience_id": str(record.get("experience_id") or ""),
            "text": _text(record.get("text") or record.get("content") or record.get("tool_name")),
            "accepted": bool(record["accepted"]) if "accepted" in record else None,
            "decision": _text(record.get("decision") or record.get("outcome") or
                              record.get("base_decision") or ab.get("acceptance_basis"), 80),
            "decision_reason": _text(record.get("decision_reason") or
                                     record.get("lifecycle_reason") or
                                     record.get("synthetic_admission_reason")),
            "control_average": control,
            "test_average": test,
            "score_delta": delta,
        })
    return {"candidate_count": candidates, "accepted_count": accepted,
            "rejected_count": max(0, candidates - accepted), "records": summaries,
            "interpretation": "Paired static A/B results only; utility is not a causal effect estimate."}
