"""Action protocol for Multi-Hop Reasoning rollouts."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from enum import Enum
from typing import Tuple


class ProtocolError(ValueError):
    """Raised when a model turn does not contain one valid QA action."""


class ActionKind(str, Enum):
    SEARCH = "search"
    ANSWER = "answer"


@dataclass(frozen=True)
class ParsedAction:
    kind: ActionKind
    queries: Tuple[str, ...] = ()
    answer: str = ""


_TOOL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
_ANSWER_RE = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.DOTALL)


def parse_action(content: str, max_queries: int = 3) -> ParsedAction:
    """Parse exactly one search or final-answer action from an assistant turn."""
    if not isinstance(content, str):
        raise ProtocolError("Action content must be a string.")

    tools = _TOOL_RE.findall(content)
    answers = _ANSWER_RE.findall(content)
    if len(tools) + len(answers) != 1:
        raise ProtocolError("Emit exactly one <tool_call> or <answer> action.")

    if answers:
        answer = answers[0].strip()
        if not answer:
            raise ProtocolError("Final answer cannot be empty.")
        return ParsedAction(ActionKind.ANSWER, answer=answer)

    try:
        payload = json.loads(tools[0])
    except (TypeError, json.JSONDecodeError) as exc:
        raise ProtocolError("Tool call must contain valid JSON.") from exc
    if not isinstance(payload, dict):
        raise ProtocolError("Tool call JSON must be an object.")
    if payload.get("name") not in {"search", "web_search"}:
        raise ProtocolError("Only search/web_search is supported.")
    arguments = payload.get("arguments")
    if not isinstance(arguments, dict):
        raise ProtocolError("Search arguments must be an object.")
    query_value = arguments.get("query", arguments.get("queries"))
    if isinstance(query_value, str):
        query_value = [query_value]
    if not isinstance(query_value, list) or not query_value:
        raise ProtocolError("Search query must be a string or a non-empty list.")
    queries = tuple(str(query).strip() for query in query_value[:max_queries])
    if not queries or any(not query for query in queries):
        raise ProtocolError("Search queries cannot be empty.")
    return ParsedAction(ActionKind.SEARCH, queries=queries)
