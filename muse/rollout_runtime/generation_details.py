"""Small, opt-in generation diagnostics; do not infer unavailable finish reasons."""

from collections.abc import Mapping
from typing import Any


def generation_details(text: str, completion: Any) -> dict[str, Any]:
    read = completion.get if isinstance(completion, Mapping) else lambda key, default=None: getattr(completion, key, default)
    token_ids = read("token_ids")
    finish_reason = read("finish_reason")
    extra_fields = read("extra_fields")
    if finish_reason is None and isinstance(extra_fields, Mapping):
        finish_reason = extra_fields.get("finish_reason")
    # verl may collapse both stop and length into stop_reason="completed".
    # Preserve that ambiguity; the judge also checks the actual token count.
    return {
        "text": text,
        "output_token_count": len(token_ids) if token_ids is not None else None,
        "finish_reason": finish_reason,
        "stop_reason": read("stop_reason"),
    }
