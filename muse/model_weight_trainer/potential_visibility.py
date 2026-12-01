"""Diagnostics for how much canonical Tool-expanded code a judge can see."""

from __future__ import annotations

import ast
import re
from typing import Any, Sequence


_DEFINITION_RE = re.compile(
    r'# <tool_definition name="[^"]+">\s*(.*?)\s*# </tool_definition>',
    flags=re.DOTALL,
)


def compact_action_thinking(action: str, max_thinking_chars: int = 512) -> str:
    """Bound reasoning separately so it cannot crowd out executed code."""
    def compact(match: re.Match) -> str:
        thinking = match.group(1)
        budget = max(0, int(max_thinking_chars))
        if len(thinking) <= budget:
            return match.group(0)
        return "<think>" + thinking[:budget] + "\n[thinking truncated]</think>"

    return re.sub(r"<think>(.*?)</think>", compact, str(action or ""), flags=re.DOTALL)


def _tool_call_chars(action: str) -> int:
    try:
        tree = ast.parse(action)
    except SyntaxError:
        blocks = re.findall(r"```python\s*(.*?)```", action, flags=re.DOTALL | re.IGNORECASE)
        if not blocks:
            return 0
        try:
            tree = ast.parse("\n".join(blocks))
        except SyntaxError:
            return 0
    total = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id.startswith("tool_"):
            total += len(ast.unparse(node))
    return total


def summarize_action_visibility(
    steps: Sequence[dict[str, Any]],
    *,
    max_step_chars: int,
    max_thinking_chars: int = 512,
) -> dict[str, Any]:
    records = []
    for index, step in enumerate(steps):
        action = compact_action_thinking(step.get("action", ""), max_thinking_chars)
        definitions = _DEFINITION_RE.findall(action)
        original = len(action)
        visible = min(original, max_step_chars)
        records.append({
            "step_index": index,
            "action_original_chars": original,
            "action_visible_chars": visible,
            "action_truncated": original > max_step_chars,
            "tool_definition_chars": sum(len(value) for value in definitions),
            "tool_call_chars": _tool_call_chars(action),
        })
    truncated = sum(int(record["action_truncated"]) for record in records)
    return {
        "steps": records,
        "action_truncated_count": truncated,
        "action_truncated_rate": float(truncated / len(records)) if records else 0.0,
    }
