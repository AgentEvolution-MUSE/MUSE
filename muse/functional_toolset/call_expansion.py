"""Expand calls to UID-emitted Tool definitions before environment execution."""

from __future__ import annotations

import ast
from dataclasses import dataclass
import re
from typing import Any, Collection, Mapping


_CODE_RE = re.compile(r"```python\s*(.*?)```", flags=re.DOTALL | re.IGNORECASE)


@dataclass(frozen=True)
class ExpansionResult:
    raw_action: str
    canonical_action: str
    matched_calls: tuple[str, ...] = ()
    expanded_tools: tuple[str, ...] = ()
    rejected_calls: tuple[str, ...] = ()
    parse_error: str = ""
    local_calls: tuple[str, ...] = ()


def _tool_code(value: Any) -> str:
    if isinstance(value, str):
        return value.strip()
    return str(getattr(value, "code", "") or "").strip()


def _definitions_and_calls(code: str) -> tuple[set[str], list[str]]:
    tree = ast.parse(code)
    definitions = {node.name for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))}
    calls = [
        node.func.id
        for node in sorted(
            (item for item in ast.walk(tree) if isinstance(item, ast.Call)),
            key=lambda item: (getattr(item, "lineno", 0), getattr(item, "col_offset", 0)),
        )
        if isinstance(node.func, ast.Name) and node.func.id.startswith("tool_")
    ]
    return definitions, calls


def _validated_definition(name: str, code: str) -> tuple[bool, str]:
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, f"invalid definition for {name}: {exc}"
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    if len(functions) != 1 or functions[0].name != name:
        return False, f"definition name mismatch for {name}"
    return True, ""


class ToolCallExpander:
    """Canonicalize model output by prepending only definitions it actually calls."""

    @staticmethod
    def update_local_functions(action_text: str, known: Collection[str]) -> set[str]:
        """Track plain module-level definitions after a successful environment step.

        Conditional/dynamic definitions are deliberately not inferred. This is
        observation metadata, not an interpreter or an execution namespace.
        """
        names = set(known)
        for code in _CODE_RE.findall(action_text) or [action_text]:
            try:
                tree = ast.parse(code)
            except SyntaxError:
                continue
            for node in tree.body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    names.add(node.name)
                elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.Delete)):
                    # Type-only annotations do not change an existing binding.
                    if isinstance(node, ast.AnnAssign) and node.value is None:
                        continue
                    targets = getattr(node, 'targets', [getattr(node, 'target', None)])
                    for target in targets:
                        if target is not None:
                            names.difference_update(
                                child.id for child in ast.walk(target)
                                if isinstance(child, ast.Name)
                            )
                elif isinstance(node, (ast.Import, ast.ImportFrom)):
                    names.difference_update(alias.asname or alias.name.split('.')[0] for alias in node.names)
                elif isinstance(node, ast.ClassDef):
                    names.discard(node.name)
        return names

    def expand(self, action_text: str, available_tools: Mapping[str, Any], *, local_functions: Collection[str] = ()) -> ExpansionResult:
        raw = str(action_text or "")
        available = {str(name): _tool_code(value) for name, value in dict(available_tools or {}).items()}
        blocks = list(_CODE_RE.finditer(raw))
        code_values = [match.group(1) for match in blocks] if blocks else [raw]
        all_definitions: set[str] = set()
        calls: list[str] = []
        parse_errors: list[str] = []
        per_block_calls: list[list[str]] = []
        for code in code_values:
            try:
                definitions, block_calls = _definitions_and_calls(code)
            except SyntaxError as exc:
                definitions, block_calls = set(), []
                if "tool_" in code:
                    parse_errors.append(str(exc))
            all_definitions.update(definitions)
            calls.extend(block_calls)
            per_block_calls.append(block_calls)

        ordered_calls = tuple(dict.fromkeys(calls))
        local_names = set(local_functions) | all_definitions
        local = tuple(name for name in ordered_calls if name in local_names)
        matched = tuple(name for name in ordered_calls if name in available and name not in local_names)
        rejected = tuple(name for name in ordered_calls if name not in available and name not in local_names)
        to_expand = [name for name in matched if name not in all_definitions]
        definitions: list[str] = []
        for name in to_expand:
            valid, error = _validated_definition(name, available[name])
            if not valid:
                parse_errors.append(error)
                continue
            definitions.append(
                f'# <tool_definition name="{name}">\n{available[name]}\n# </tool_definition>'
            )
        expanded_names = tuple(
            name for name in to_expand
            if any(f'name="{name}"' in definition for definition in definitions)
        )
        if not definitions:
            return ExpansionResult(raw, raw, matched, (), rejected, "; ".join(parse_errors), local)

        prefix = "\n\n".join(definitions) + "\n\n"
        if not blocks:
            canonical = prefix + raw
        else:
            target_index = next(
                (index for index, block_calls in enumerate(per_block_calls) if any(name in expanded_names for name in block_calls)),
                0,
            )
            target = blocks[target_index]
            replacement = f"```python\n{prefix}{target.group(1).lstrip()}\n```"
            canonical = raw[:target.start()] + replacement + raw[target.end():]
        try:
            canonical_blocks = _CODE_RE.findall(canonical) or [canonical]
            for code in canonical_blocks:
                ast.parse(code)
        except SyntaxError as exc:
            return ExpansionResult(raw, raw, matched, (), rejected, f"expanded action is invalid: {exc}", local)
        return ExpansionResult(raw, canonical, matched, expanded_names, rejected, "; ".join(parse_errors), local)
