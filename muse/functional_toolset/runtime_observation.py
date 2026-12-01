"""Classify environment execution errors without treating null error fields as failures."""

from __future__ import annotations

import json
import re
from typing import Any


def _payload_error(value: Any) -> bool:
    if isinstance(value, dict):
        for key, child in value.items():
            if str(key).lower() in {"error", "exception", "traceback"} and child not in (None, "", False, [], {}):
                return True
            if _payload_error(child):
                return True
    elif isinstance(value, list):
        return any(_payload_error(child) for child in value)
    return False


def observation_has_execution_error(observation: str) -> bool:
    text = str(observation or "").strip()
    if not text:
        return False
    decoded_any = False
    for candidate in [text, *text.splitlines()]:
        candidate = candidate.strip()
        if not candidate or candidate[0] not in "[{":
            continue
        try:
            payload = json.loads(candidate)
        except (TypeError, ValueError):
            continue
        decoded_any = True
        if _payload_error(payload):
            return True
    lowered = text.lower()
    if any(marker in lowered for marker in ("traceback", "nameerror", "syntaxerror", "typeerror", "runtimeerror")):
        return True
    if decoded_any:
        return False
    return bool(re.search(r"(?:^|\s)(?:error|exception)\s*:\s*(?!null\b|none\b|false\b)", lowered))
