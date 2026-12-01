"""Small, dependency-free helpers for Symbolic delivery observability."""

from __future__ import annotations

import re
from typing import Any, Iterable, Mapping, Sequence


_TOOL_CALL_RE = re.compile(r"\btool_[A-Za-z0-9_]+\s*\(")
_ASSET_TYPES = ("experience", "principle", "tool")


def _stage(record: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    value = record.get(name) or {}
    return value if isinstance(value, Mapping) else {}


def _nonempty(record: Mapping[str, Any], name: str) -> bool:
    values = _stage(record, name)
    return any(values.get(asset_type) for asset_type in _ASSET_TYPES)


def _contains_truncation(value: Any) -> bool:
    if isinstance(value, str):
        lowered = value.lower()
        return "truncat" in lowered and "tool" in lowered
    if isinstance(value, Mapping):
        return any(_contains_truncation(key) or _contains_truncation(item) for key, item in value.items())
    if isinstance(value, Iterable) and not isinstance(value, (bytes, bytearray)):
        return any(_contains_truncation(item) for item in value)
    return False


def delivery_anomalies(
    record: Mapping[str, Any],
    *,
    require_retrieved: bool = True,
) -> list[str]:
    """Classify only actionable delivery/runtime failures for one rollout."""
    if require_retrieved and not _nonempty(record, "retrieved"):
        return []

    anomalies: list[str] = []
    if _nonempty(record, "retrieved") and not _nonempty(record, "selected"):
        anomalies.append("retrieved_not_selected")
    if _nonempty(record, "selected") and not _nonempty(record, "emitted"):
        anomalies.append("selected_not_emitted")
    selected = _stage(record, "selected")
    emitted = _stage(record, "emitted")
    for asset_type in _ASSET_TYPES:
        emitted_ids = {
            str(asset_id) for asset_id in (emitted.get(asset_type) or [])
        }
        for asset_id in selected.get(asset_type) or []:
            asset_id = str(asset_id)
            if asset_id not in emitted_ids:
                anomalies.append(
                    f"selected_not_emitted:{asset_type}:{asset_id}"
                )
    if _contains_truncation(record.get("drop_reasons")) or _contains_truncation(
        record.get("metadata")
    ):
        anomalies.append("tool_definition_truncated")

    for event in record.get("tool_runtime_events", []) or []:
        if not isinstance(event, Mapping):
            continue
        raw_action = str(event.get("raw_action") or "")
        matched = list(event.get("matched_calls") or [])
        expanded = list(event.get("expanded_tools") or [])
        rejected = list(event.get("rejected_calls") or [])
        # New events distinguish local Python helpers from bank Tool calls.
        # Keep the regex fallback only for legacy records without classification.
        unmatched = bool(rejected) if "local_calls" in event else bool(_TOOL_CALL_RE.search(raw_action) and not matched)
        if unmatched:
            anomalies.append("tool_call_not_matched")
        if rejected or event.get("parse_error"):
            anomalies.append("tool_call_rejected")
        if matched and not expanded:
            anomalies.append("matched_not_expanded")

    expanded_tools = set(_stage(record, "expanded").get("tool") or [])
    succeeded_tools = set(
        _stage(record, "execution_succeeded").get("tool") or []
    )
    if expanded_tools - succeeded_tools:
        anomalies.append("expanded_execution_failed")
    return list(dict.fromkeys(anomalies))


def summarize_symbolic_delivery(
    results: Sequence[Mapping[str, Any]],
) -> dict[str, int]:
    """Aggregate rollout-level denominators for a phase summary."""
    summary = {
        "rollouts": len(results),
        "retrieved_nonempty": 0,
        "selected_nonempty": 0,
        "emitted_nonempty": 0,
        "tool_call_detected": 0,
        "tool_expanded": 0,
        "tool_executed": 0,
        "tool_execution_succeeded": 0,
        "local_function_called": 0,
        "anomaly_rollouts": 0,
    }
    for result in results:
        record = result.get("symbolic_delivery") or {}
        if not isinstance(record, Mapping):
            continue
        summary["retrieved_nonempty"] += int(_nonempty(record, "retrieved"))
        summary["selected_nonempty"] += int(_nonempty(record, "selected"))
        summary["emitted_nonempty"] += int(_nonempty(record, "emitted"))
        summary["tool_call_detected"] += int(bool(
            _stage(record, "call_detected").get("tool")
        ))
        summary["tool_expanded"] += int(bool(
            _stage(record, "expanded").get("tool")
        ))
        summary["tool_executed"] += int(bool(
            _stage(record, "executed").get("tool")
        ))
        summary["tool_execution_succeeded"] += int(bool(
            _stage(record, "execution_succeeded").get("tool")
        ))
        summary["local_function_called"] += int(any(
            event.get("local_calls") for event in record.get("tool_runtime_events", [])
            if isinstance(event, Mapping)
        ))
        summary["anomaly_rollouts"] += int(bool(delivery_anomalies(record)))
    return summary
