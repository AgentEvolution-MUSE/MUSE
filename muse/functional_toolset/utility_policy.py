"""Pure policy boundary for Tool deployment accounting."""

from __future__ import annotations

from typing import Any, Mapping


TOOL_UTILITY_SCOPE_NONE = "none"
TOOL_UTILITY_SCOPE_TEST_DYNAMIC = "test_dynamic"
_SUPPORTED_SCOPES = {
    TOOL_UTILITY_SCOPE_NONE,
    TOOL_UTILITY_SCOPE_TEST_DYNAMIC,
}


def normalize_tool_utility_scope(scope: str | None) -> str:
    """Validate the explicit Tool utility scope and fail closed."""
    normalized = str(scope or TOOL_UTILITY_SCOPE_NONE).strip().lower()
    if normalized not in _SUPPORTED_SCOPES:
        raise ValueError(f"Unsupported Tool utility scope: {scope!r}")
    return normalized


def is_tool_deployment_result(
    result: Mapping[str, Any],
    scope: str | None,
) -> bool:
    """Return whether a rollout may mutate deployment Tool statistics."""
    normalized = normalize_tool_utility_scope(scope)
    if normalized != TOOL_UTILITY_SCOPE_TEST_DYNAMIC:
        return False
    symbolic_delivery = result.get("symbolic_delivery") or {}
    return symbolic_delivery.get("context_mode") == "dynamic"

