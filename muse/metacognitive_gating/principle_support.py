"""Deployment-only Experience exposure prerequisites for Principle diagnosis.

Repeated exposure permits assessment; it does not demonstrate positive utility.
The LLM must inspect the associated actions and feedback before recommending
promotion. No Experience-bank state participates in these helpers.
"""

from collections.abc import Mapping, Sequence
from itertools import combinations

from .diagnosis_evidence import family_id, sample_cases, succeeded


def _mapping(value):
    return value if isinstance(value, Mapping) else {}


def _sequence(value):
    return value if isinstance(value, Sequence) and not isinstance(value, (str, bytes)) else ()


def _task_id(case):
    value = case.get("task_id")
    if value is None:
        return ""
    task_id = str(value).strip()
    return "" if task_id.casefold() == "unknown" else task_id


def _visible_experiences(case):
    """Match emitted IDs with their emitted bodies; hidden details never qualify."""
    delivery = _mapping(case.get("symbolic_delivery"))
    ids = {str(eid) for eid in _sequence(_mapping(delivery.get("emitted")).get("experience"))
           if eid is not None and str(eid).strip()}
    visible = set()
    for detail in _sequence(_mapping(delivery.get("details")).get("emitted")):
        if not isinstance(detail, Mapping) or detail.get("asset_type") != "experience":
            continue
        eid, text = str(detail.get("asset_id") or ""), detail.get("text")
        if eid in ids and isinstance(text, str) and text.strip():
            # Preserve the full text: normalization/truncation could merge versions.
            visible.add((eid, text))
    return visible


def build_principle_support(cases):
    """Return {experience_id: factual_summary} for repeat visible text versions.

    A candidate needs the same ID and exact text in at least two independent
    tasks. For an ID with multiple qualifying versions, retain the version with
    most distinct tasks (then families, successful tasks, and lexical text).
    Summaries contain only the visible body and deployment task/outcome facts.
    """
    versions = {}
    for case in cases:
        task_id = _task_id(case)
        if not task_id:
            continue
        for key in _visible_experiences(case):
            row = versions.setdefault(key, {"task_ids": set(), "successful_task_ids": set(),
                                             "family_ids": set()})
            row["task_ids"].add(task_id)
            row["family_ids"].add(family_id(case))
            if succeeded(case):
                row["successful_task_ids"].add(task_id)
    candidates = {}
    ranked = sorted(versions.items(), key=lambda entry: (
        -len(entry[1]["task_ids"]), -len(entry[1]["family_ids"]),
        -len(entry[1]["successful_task_ids"]), entry[0],
    ))
    for (eid, text), row in ranked:
        if len(row["task_ids"]) < 2 or eid in candidates:
            continue
        candidates[eid] = {"experience_id": eid, "text": text,
                           **{name: sorted(values) for name, values in row.items()}}
    return candidates


def _pair_quality(pair):
    different_families = family_id(pair[0]) != family_id(pair[1])
    has_success = any(succeeded(case) for case in pair)
    return (different_families and has_success, different_families, has_success)


def sample_with_principle_support(cases, limit):
    """Return (sampled_cases, candidate_index), with at most ten original cases.

    Reserve two distinct-task observations of one repeated Experience version,
    preferring different families and an available successful observation. Fill
    remaining slots with the existing balanced sampler, without repeating tasks.
    The returned index is rebuilt from the sample: every candidate actually has
    two same-version observations available to the diagnosing LLM. If no source
    can be reserved, preserve the original sampling behavior.
    """
    cases = list(cases)
    limit = min(10, max(0, int(limit)))
    candidates = build_principle_support(cases)
    if limit < 2 or not candidates:
        selected = sample_cases(cases, limit)
        return selected, build_principle_support(selected)

    best_pair, best_quality = None, None
    for eid, source in candidates.items():
        observed = [case for case in cases if _task_id(case)
                    and (eid, source["text"]) in _visible_experiences(case)]
        for pair in combinations(observed, 2):
            if _task_id(pair[0]) == _task_id(pair[1]):
                continue
            quality = _pair_quality(pair)
            if best_quality is None or quality > best_quality:
                best_pair, best_quality = pair, quality

    selected = list(best_pair)
    seen_tasks = {_task_id(case) for case in selected}
    remaining = [case for case in cases if _task_id(case) not in seen_tasks]
    while remaining and len(selected) < limit:
        batch = sample_cases(remaining, limit - len(selected))
        for case in batch:
            task_id = _task_id(case)
            if task_id not in seen_tasks:
                selected.append(case)
                seen_tasks.add(task_id)
        remaining = [case for case in remaining if _task_id(case) not in seen_tasks]
    return selected, build_principle_support(selected)
