"""Deterministic AppWorld API roles used by Tool mining and deployment gates."""

from __future__ import annotations

from collections.abc import Sequence


_REFERENCE_APIS = {
    "apis.api_docs.show_api_doc",
    "apis.api_docs.show_api_descriptions",
    "apis.api_docs.show_app_descriptions",
}
_TERMINAL_APIS = {"apis.supervisor.complete_task"}
_AUTH_APIS = {
    "apis.supervisor.show_account_passwords",
}
_AUTH_METHODS = {"login", "logout", "authenticate", "sign_in", "sign_out"}
_ACTION_PREFIXES = (
    "add_",
    "archive_",
    "cancel_",
    "create_",
    "delete_",
    "download_",
    "edit_",
    "follow_",
    "like_",
    "move_",
    "pause_",
    "play_",
    "post_",
    "remove_",
    "rename_",
    "reply_",
    "review_",
    "save_",
    "send_",
    "set_",
    "share_",
    "start_",
    "stop_",
    "submit",
    "transfer_",
    "unfollow_",
    "unlike_",
    "update_",
    "upload_",
)

_OPERATION_ALIASES = {
    "approve": "accept",
    "accept": "accept",
    "decline": "reject",
    "reject": "reject",
    "rate": "review",
    "rating": "review",
    "review": "review",
}

_OPERATION_TERMS = {
    "accept", "add", "archive", "cancel", "create", "delete", "download",
    "edit", "follow", "like", "move", "pause", "play", "post", "reject",
    "remove", "rename", "reply", "review", "save", "send", "set", "share",
    "start", "stop", "submit", "transfer", "unfollow", "unlike", "update",
    "upload",
}


def classify_api(api_name: str) -> str:
    """Return reference, auth, read, action, or terminal for an API name."""
    normalized = str(api_name or "").strip()
    if normalized in _TERMINAL_APIS:
        return "terminal"
    if normalized in _REFERENCE_APIS:
        return "reference"
    method = normalized.rsplit(".", 1)[-1].lower()
    if normalized in _AUTH_APIS or method in _AUTH_METHODS:
        return "auth"
    if any(method == prefix.rstrip("_") or method.startswith(prefix) for prefix in _ACTION_PREFIXES):
        return "action"
    return "read"


def canonical_operation_families(text: str) -> set[str]:
    """Extract coarse mutation families from an API method or natural-language query.

    Unknown wording returns an empty set so action retrieval remains recall-preserving.
    """
    normalized = str(text or "").lower().replace("_", " ")
    families = set()
    for word in set(normalized.split()):
        token = word.strip(".,:;!?()[]{}'\"")
        canonical = _OPERATION_ALIASES.get(token, token)
        if canonical in _OPERATION_TERMS:
            families.add(canonical)
    return families


def pattern_is_tool_worthy(
    api_names: Sequence[str],
    dependencies: Sequence[Sequence[int]],
) -> tuple[bool, str]:
    """Reject terminal and independent read-only sequences before Tool synthesis."""
    roles = tuple(classify_api(name) for name in api_names)
    if "terminal" in roles:
        return False, "terminal APIs cannot be packaged as Tools"
    has_internal_dependency = any(bool(items) for items in dependencies[1:])
    if not has_internal_dependency:
        return False, "independent API calls do not form a reusable Tool workflow"
    if "action" in roles:
        return True, "dependency-preserving action workflow"
    if all(role in {"read", "reference"} for role in roles):
        return True, "dependency-preserving analytical workflow"
    return False, "unsupported API role composition"
