"""Immutable asset preparation for strict symbolic control/test rollouts."""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Mapping, Sequence


_TYPE_TO_KEY = {
    "experience": "experiences",
    "principle": "principles",
    "tool": "tools",
}


def build_closed_book_assets() -> dict[str, list[Any]]:
    """Return an explicit static context with every Symbolic type disabled."""
    return {"experiences": [], "principles": [], "tools": []}


def build_isolated_ab_assets(
    base_assets: Mapping[str, Sequence[Any]],
    candidate_type: str,
    candidate: Any,
) -> tuple[dict[str, list[Any]], dict[str, list[Any]]]:
    """Return independent static arms whose tested type differs by one item."""
    if candidate_type not in _TYPE_TO_KEY:
        raise ValueError(f"unsupported candidate_type: {candidate_type!r}")

    tested_key = _TYPE_TO_KEY[candidate_type]
    normalized = {
        "experiences": list(base_assets.get("experiences", ())),
        "principles": list(base_assets.get("principles", ())),
        "tools": list(base_assets.get("tools", ())),
    }
    normalized[tested_key] = []

    control = deepcopy(normalized)
    test = deepcopy(normalized)
    test[tested_key] = [deepcopy(candidate)]
    return control, test


def build_replacement_ab_assets(
    base_assets: Mapping[str, Sequence[Any]],
    candidate_type: str,
    current_asset: Any,
    replacement_candidate: Any,
) -> tuple[dict[str, list[Any]], dict[str, list[Any]]]:
    """Compare the current asset with its replacement in isolated arms."""
    control, test = build_isolated_ab_assets(
        base_assets,
        candidate_type,
        replacement_candidate,
    )
    tested_key = _TYPE_TO_KEY[candidate_type]
    control[tested_key] = [deepcopy(current_asset)]
    return control, test
