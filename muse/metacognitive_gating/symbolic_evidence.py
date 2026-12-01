"""Read-only Symbolic delivery evidence for Metacognitive Gating prompts."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

from muse.symbolic_integration.observability import delivery_anomalies


_ASSET_TYPES = ("experience", "principle", "tool")
_DELIVERY_STAGES = ("retrieved", "selected", "emitted")
_TOOL_RUNTIME_STAGES = (
    "defined",
    "call_detected",
    "expanded",
    "executed",
    "execution_succeeded",
)


def _truncate_with_context(text: Any, max_chars: int) -> str:
    rendered = str(text)
    max_chars = max(1, int(max_chars))
    if len(rendered) <= max_chars:
        return rendered
    marker = f"\n... [Content Truncated, Total Length: {len(rendered)}] ...\n"
    if len(marker) >= max_chars:
        return rendered[:max_chars]
    remaining = max_chars - len(marker)
    head_chars = int(remaining * 0.6)
    tail_chars = remaining - head_chars
    return rendered[:head_chars] + marker + rendered[-tail_chars:]


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _sequence(value: Any) -> Sequence[Any]:
    if isinstance(value, Sequence) and not isinstance(
        value, (str, bytes, bytearray)
    ):
        return value
    return ()


def _asset_ids(
    delivery: Mapping[str, Any],
    stage: str,
    asset_type: str,
) -> list[str]:
    values = _mapping(delivery.get(stage)).get(asset_type)
    return [str(value) for value in _sequence(values)]


def _emitted_detail_index(
    delivery: Mapping[str, Any],
) -> dict[tuple[str, str], Mapping[str, Any]]:
    emitted_details = _mapping(delivery.get("details")).get("emitted")
    index: dict[tuple[str, str], Mapping[str, Any]] = {}
    for item in _sequence(emitted_details):
        if not isinstance(item, Mapping):
            continue
        asset_type = str(item.get("asset_type") or "")
        asset_id = str(item.get("asset_id") or "")
        if asset_type in _ASSET_TYPES and asset_id:
            index[(asset_type, asset_id)] = item
    return index


def _format_emitted_asset(
    asset_type: str,
    asset_id: str,
    detail: Mapping[str, Any] | None,
    *,
    asset_max_chars: int,
) -> str:
    title = f"- {asset_type} [{asset_id}]"
    if detail is None:
        return f"{title}\n  emitted text/score detail unavailable (legacy record)"

    text = _truncate_with_context(
        detail.get("text") or "[empty emitted text]",
        asset_max_chars,
    )
    # Only content actually exposed to the acting agent belongs in diagnosis.
    # Internal asset metadata may contain training A/B scores and source tasks.
    return "\n".join([title, f"  text: {text}"])


def summarize_window_exposure(cases):
    """Count actual exposure by distinct deployment task, never by retrieval hit."""
    exposure = {kind: {} for kind in _ASSET_TYPES}
    task_ids = {str(case.get("task_id", "Unknown")) for case in cases}
    for case in cases:
        tid = str(case.get("task_id", "Unknown"))
        delivery = _mapping(case.get("symbolic_delivery"))
        for kind in _ASSET_TYPES:
            for aid in set(_asset_ids(delivery, "emitted", kind)):
                exposure[kind].setdefault(aid, set()).add(tid)
    return {"task_count": len(task_ids), "interaction_count": len(cases),
            "exposure": {kind: {aid: {"task_count": len(tids), "task_ids": sorted(tids)}
                                 for aid, tids in sorted(assets.items())}
                         for kind, assets in exposure.items()},
            "interpretation": "Window-only task-deduplicated exposure, not proof of use or causal benefit. Unknown/legacy delivery is not proof that no support existed."}


def build_symbolic_evidence(
    result: Mapping[str, object],
    *,
    max_chars: int = 6000,
    asset_max_chars: int = 2400,
) -> str:
    """Build a Gating-only view without mutating rollout or shared trajectory data."""
    delivery = result.get("symbolic_delivery")
    if not isinstance(delivery, Mapping):
        return "Symbolic exposure unavailable."

    lines = [
        "Symbolic delivery evidence (Gating-only read-only view):",
        f"context_mode: {delivery.get('context_mode', 'unknown')}",
        "Delivery stage IDs:",
    ]
    for stage in _DELIVERY_STAGES:
        stage_parts = []
        for asset_type in _ASSET_TYPES:
            asset_ids = _asset_ids(delivery, stage, asset_type)
            stage_parts.append(
                f"{asset_type}="
                + (",".join(asset_ids) if asset_ids else "none")
            )
        lines.append(f"- {stage}: " + " | ".join(stage_parts))

    emitted_by_type = {
        asset_type: _asset_ids(delivery, "emitted", asset_type)
        for asset_type in _ASSET_TYPES
    }
    emitted_count = sum(len(values) for values in emitted_by_type.values())
    if emitted_count == 0:
        lines.extend(
            [
                "No Symbolic assets were emitted for this rollout.",
                "The trajectory-driven cold-start discovery remains required.",
            ]
        )
    else:
        lines.append("Actually exposed asset blocks (emitted only):")
        detail_index = _emitted_detail_index(delivery)
        effective_asset_max_chars = min(
            max(1, int(asset_max_chars)),
            max(80, int(max_chars) // (emitted_count + 3)),
        )
        for asset_type in _ASSET_TYPES:
            for asset_id in emitted_by_type[asset_type]:
                lines.append(
                    _format_emitted_asset(
                        asset_type,
                        asset_id,
                        detail_index.get((asset_type, asset_id)),
                        asset_max_chars=effective_asset_max_chars,
                    )
                )

    lines.append("Tool runtime funnel:")
    for stage in _TOOL_RUNTIME_STAGES:
        tool_ids = _asset_ids(delivery, stage, "tool")
        lines.append(
            f"- {stage}: " + (", ".join(tool_ids) if tool_ids else "none")
        )

    # Actions already appear in the trajectory. Preserve runtime facts only;
    # duplicated raw/expanded actions used to crowd out the emitted asset bodies.
    runtime_events = []
    for event in _sequence(delivery.get("tool_runtime_events")):
        if not isinstance(event, Mapping):
            continue
        compact = {key: event[key] for key in (
            "matched_calls", "expanded_tools", "rejected_calls", "parse_error",
            "execution_succeeded", "local_calls", "tool_types",
        ) if event.get(key) not in (None, "", [], {})}
        if compact and compact not in runtime_events:
            runtime_events.append(compact)
    if runtime_events:
        lines.append(
            "Tool runtime events: "
            + _truncate_with_context(
                json.dumps(
                    runtime_events,
                    ensure_ascii=False,
                    sort_keys=True,
                    default=str,
                ),
                min(max(1, int(asset_max_chars)), 1600),
            )
        )
    else:
        lines.append("Tool runtime events: none")

    anomalies = delivery_anomalies(delivery, require_retrieved=False)
    lines.append(
        "Delivery/runtime anomalies: "
        + (", ".join(anomalies) if anomalies else "none")
    )
    return _truncate_with_context("\n".join(lines), max_chars)


__all__ = ["build_symbolic_evidence", "summarize_window_exposure"]
