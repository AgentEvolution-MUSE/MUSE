"""Deterministic Tool synthesis from one mined rollout occurrence.

The synthesizer deliberately does not ask an LLM to recreate executable code.
It recovers the exact statements referenced by Operation IR provenance, then
performs a small, auditable AST parameterization pass.
"""

from __future__ import annotations

import ast
import copy
import keyword
import re
from dataclasses import dataclass, field
from typing import Any, Sequence

from .operation_ir import OperationGraph, SourceCodeBlock
from .operation_mining import OperationPattern, OperationPatternOccurrence


_SAFE_GLOBALS = {
    "apis",
    "all",
    "any",
    "bool",
    "dict",
    "enumerate",
    "float",
    "int",
    "len",
    "list",
    "max",
    "min",
    "next",
    "range",
    "reversed",
    "set",
    "sorted",
    "str",
    "sum",
    "tuple",
    "zip",
}
_SAFE_EXTERNAL_DATA_METHODS = {
    "endswith",
    "get",
    "items",
    "keys",
    "lower",
    "startswith",
    "strip",
    "upper",
    "values",
}
_IMPLEMENTATION_PARAMETER_RE = re.compile(
    r"^(?:page(?:_index)?_limit|max_pages?|pagination_limit)$"
)


@dataclass(frozen=True)
class ParameterizationRecord:
    parameter_name: str
    original_value: Any
    source_kind: str


@dataclass
class ToolSynthesisResult:
    ok: bool
    code: str = ""
    parameters: tuple[str, ...] = ()
    representative_rollout_uid: str = ""
    source_statement_count: int = 0
    parameterizations: tuple[ParameterizationRecord, ...] = ()
    structural_constants: tuple[tuple[str, str], ...] = ()
    reason: str = ""
    details: dict[str, Any] = field(default_factory=dict)


def _safe_identifier(value: str, fallback: str = "value") -> str:
    name = re.sub(r"[^a-zA-Z0-9_]+", "_", value).strip("_").lower()
    if not name:
        name = fallback
    if name[0].isdigit():
        name = f"{fallback}_{name}"
    if keyword.iskeyword(name):
        name = f"{name}_value"
    return name


def _attribute_name(node: ast.AST) -> str:
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
    return ".".join(reversed(parts))


def _field_hint(node: ast.AST) -> str:
    for child in ast.walk(node):
        if (
            isinstance(child, ast.Call)
            and isinstance(child.func, ast.Attribute)
            and child.func.attr == "get"
            and child.args
            and isinstance(child.args[0], ast.Constant)
            and isinstance(child.args[0].value, str)
        ):
            return _safe_identifier(child.args[0].value)
        if (
            isinstance(child, ast.Subscript)
            and isinstance(child.slice, ast.Constant)
            and isinstance(child.slice.value, str)
        ):
            return _safe_identifier(child.slice.value)
    return "value"


def _bound_names(nodes: Sequence[ast.stmt]) -> set[str]:
    bound: set[str] = set()
    for statement in nodes:
        for node in ast.walk(statement):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                bound.add(node.id)
            elif isinstance(node, (ast.comprehension, ast.Lambda)):
                targets = [node.target] if isinstance(node, ast.comprehension) else node.args.args
                for target in targets:
                    if isinstance(target, ast.Name):
                        bound.add(target.id)
                    elif isinstance(target, ast.arg):
                        bound.add(target.arg)
    return bound


def _loaded_names(nodes: Sequence[ast.stmt]) -> set[str]:
    return {
        node.id
        for statement in nodes
        for node in ast.walk(statement)
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
    }


def _external_container_names(
    nodes: Sequence[ast.stmt],
    external_names: set[str],
) -> set[str]:
    """Find external receivers used as supported mutable accumulators."""
    names: set[str] = set()
    for statement in nodes:
        for call in ast.walk(statement):
            if not (
                isinstance(call, ast.Call)
                and isinstance(call.func, ast.Attribute)
                and isinstance(call.func.value, ast.Name)
            ):
                continue
            receiver = call.func.value.id
            if receiver not in external_names:
                continue
            if call.func.attr in {"append", "extend", "update"}:
                names.add(receiver)
    return names


def _loop_state_names(nodes: Sequence[ast.stmt]) -> set[str]:
    """Find loop-condition names that are updated inside the loop body."""
    names: set[str] = set()
    for statement in nodes:
        for loop in ast.walk(statement):
            if not isinstance(loop, ast.While):
                continue
            tested = {
                node.id
                for node in ast.walk(loop.test)
                if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
            }
            updated = {
                node.id
                for child in loop.body
                for node in ast.walk(child)
                if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)
            }
            names.update(tested & updated)
    return names


def _literal_initializer(statement: ast.stmt) -> tuple[str, ast.Assign] | None:
    if isinstance(statement, ast.Assign) and len(statement.targets) == 1:
        target = statement.targets[0]
        value = statement.value
    elif isinstance(statement, ast.AnnAssign) and statement.value is not None:
        target = statement.target
        value = statement.value
    else:
        return None
    if not isinstance(target, ast.Name) or not isinstance(
        value,
        (ast.Constant, ast.List, ast.Dict, ast.Set, ast.Tuple),
    ):
        return None
    return (
        target.id,
        ast.Assign(
            targets=[ast.Name(id=target.id, ctx=ast.Store())],
            value=copy.deepcopy(value),
        ),
    )


def _prior_initializers(
    graph: OperationGraph,
    occurrence: OperationPatternOccurrence,
    names: set[str],
) -> dict[str, ast.Assign]:
    """Recover simple state initializers from source blocks before the pattern."""
    if not names or not occurrence.source_statement_refs:
        return {}
    first_ref = min(
        occurrence.source_statement_refs,
        key=lambda ref: (ref.step_index, ref.block_index, ref.lineno),
    )
    recovered: dict[str, ast.Assign] = {}
    for block in sorted(
        graph.source_code_blocks,
        key=lambda item: (item.step_index, item.block_index),
    ):
        block_key = (block.step_index, block.block_index)
        first_key = (first_ref.step_index, first_ref.block_index)
        if block_key > first_key:
            break
        if block_key == first_key:
            max_end_lineno = first_ref.lineno - 1
        else:
            max_end_lineno = None
        try:
            tree = ast.parse(block.code)
        except SyntaxError:
            continue
        for statement in tree.body:
            if (
                max_end_lineno is not None
                and getattr(statement, "end_lineno", statement.lineno)
                > max_end_lineno
            ):
                continue
            initializer = _literal_initializer(statement)
            if initializer is not None and initializer[0] in names:
                recovered[initializer[0]] = initializer[1]
    return recovered


class _DisplayStripper(ast.NodeTransformer):
    """Remove print calls recursively without discarding their expressions."""

    def visit_Expr(self, node: ast.Expr):
        node = self.generic_visit(node)
        if not (
            isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Name)
            and node.value.func.id == "print"
        ):
            return node
        if not node.value.args:
            return ast.copy_location(ast.Pass(), node)
        value: ast.expr
        if len(node.value.args) == 1:
            value = node.value.args[0]
        else:
            value = ast.Tuple(elts=list(node.value.args), ctx=ast.Load())
        return ast.copy_location(ast.Expr(value=value), node)


def _unwrap_display_statement(statement: ast.stmt) -> ast.stmt:
    return _DisplayStripper().visit(statement)


def _statement_for_ref(block: SourceCodeBlock, lineno: int, end_lineno: int) -> ast.stmt | None:
    tree = ast.parse(block.code)
    candidates = [
        node
        for node in tree.body
        if isinstance(node, ast.stmt)
        and node.lineno <= lineno
        and getattr(node, "end_lineno", node.lineno) >= end_lineno
    ]
    if not candidates:
        return None
    # A reusable function must recover a syntactically complete source
    # statement. Inner branches may contain break/continue or depend on their
    # enclosing loop, so never detach them from the top-level compound node.
    return candidates[0]


class _Parameterizer(ast.NodeTransformer):
    def __init__(
        self,
        external_names: dict[str, str],
        *,
        structural_apps: Sequence[str] = (),
    ):
        self.external_names = external_names
        self.structural_apps = {
            str(value).strip().lower()
            for value in structural_apps
            if str(value).strip()
        }
        self.records: list[ParameterizationRecord] = []
        self.structural_constants: list[tuple[str, str]] = []
        self._used_names = set(external_names.values())

    def _parameter(self, hint: str, value: Any, source_kind: str) -> ast.Name:
        base = _safe_identifier(hint)
        name = base
        suffix = 2
        while name in self._used_names:
            existing = next(
                (
                    item for item in self.records
                    if item.parameter_name == name and item.original_value == value
                ),
                None,
            )
            if existing is not None:
                return ast.Name(id=name, ctx=ast.Load())
            name = f"{base}_{suffix}"
            suffix += 1
        self._used_names.add(name)
        self.records.append(ParameterizationRecord(name, value, source_kind))
        return ast.Name(id=name, ctx=ast.Load())

    def visit_Name(self, node: ast.Name):
        if isinstance(node.ctx, ast.Load) and node.id in self.external_names:
            return ast.copy_location(
                ast.Name(id=self.external_names[node.id], ctx=ast.Load()),
                node,
            )
        return node

    def visit_Compare(self, node: ast.Compare):
        node.left = self.visit(node.left)
        hint = (
            f"{node.left.id}_limit"
            if isinstance(node.left, ast.Name)
            else _field_hint(node.left)
        )
        comparators: list[ast.expr] = []
        for comparator in node.comparators:
            structural_app_constant = (
                hint == "account_name"
                and isinstance(comparator, ast.Constant)
                and isinstance(comparator.value, str)
                and comparator.value.strip().lower() in self.structural_apps
            )
            if structural_app_constant:
                self.structural_constants.append((hint, comparator.value))
                comparators.append(comparator)
                continue
            if (
                isinstance(comparator, ast.Constant)
                and comparator.value not in (None, True, False)
            ):
                comparators.append(
                    ast.copy_location(
                        self._parameter(hint, comparator.value, "predicate_literal"),
                        comparator,
                    )
                )
            else:
                comparators.append(self.visit(comparator))
        node.comparators = comparators
        return node

    def visit_Call(self, node: ast.Call):
        api_name = _attribute_name(node.func)
        method_name = node.func.attr if isinstance(node.func, ast.Attribute) else ""
        node.func = self.visit(node.func)
        positional: list[ast.expr] = []
        for index, value in enumerate(node.args):
            should_parameterize = (
                isinstance(value, ast.Constant)
                and value.value not in (None, True, False)
                and (
                    api_name.startswith("apis.")
                    or method_name in {"startswith", "endswith"}
                )
            )
            if should_parameterize:
                hint = (
                    f"arg_{index}"
                    if api_name.startswith("apis.")
                    else f"{method_name}_value"
                )
                value = ast.copy_location(
                    self._parameter(hint, value.value, "call_literal"),
                    value,
                )
            else:
                value = self.visit(value)
            positional.append(value)
        node.args = positional
        keywords: list[ast.keyword] = []
        for item in node.keywords:
            value = item.value
            if (
                api_name.startswith("apis.")
                and isinstance(value, ast.Constant)
                and value.value not in (None, True, False)
            ):
                value = ast.copy_location(
                    self._parameter(item.arg or "value", value.value, "api_literal"),
                    value,
                )
            else:
                value = self.visit(value)
            keywords.append(ast.keyword(arg=item.arg, value=value))
        node.keywords = keywords
        return node


class OperationToolSynthesizer:
    """Package one locally successful occurrence into a reusable function."""

    @staticmethod
    def _representative(
        pattern: OperationPattern,
    ) -> OperationPatternOccurrence | None:
        if not pattern.occurrences:
            return None
        return min(
            pattern.occurrences,
            key=lambda item: (
                item.local_execution_success is not True,
                item.local_execution_success is False,
                item.task_id,
                item.rollout_uid,
            ),
        )

    def synthesize(
        self,
        pattern: OperationPattern,
        graphs: Sequence[OperationGraph],
        *,
        function_name: str,
    ) -> ToolSynthesisResult:
        occurrence = self._representative(pattern)
        if occurrence is None:
            return ToolSynthesisResult(False, reason="pattern has no occurrences")
        if occurrence.graph_index >= len(graphs):
            return ToolSynthesisResult(False, reason="representative graph is missing")
        graph = graphs[occurrence.graph_index]
        blocks = {
            (block.step_index, block.block_index): block
            for block in graph.source_code_blocks
            if isinstance(block, SourceCodeBlock)
        }
        recovered: list[tuple[int, int, ast.stmt]] = []
        seen: set[tuple[int, int, int, int]] = set()
        recovered_spans: set[tuple[int, int, int, int]] = set()
        for ref in occurrence.source_statement_refs:
            key = (ref.step_index, ref.block_index, ref.lineno, ref.end_lineno)
            if key in seen:
                continue
            seen.add(key)
            block = blocks.get((ref.step_index, ref.block_index))
            if block is None:
                return ToolSynthesisResult(
                    False,
                    representative_rollout_uid=occurrence.rollout_uid,
                    reason=f"source block {key[:2]} is missing",
                )
            try:
                statement = _statement_for_ref(block, ref.lineno, ref.end_lineno)
            except SyntaxError as exc:
                return ToolSynthesisResult(
                    False,
                    representative_rollout_uid=occurrence.rollout_uid,
                    reason=f"source block cannot be parsed: {exc}",
                )
            if statement is None:
                return ToolSynthesisResult(
                    False,
                    representative_rollout_uid=occurrence.rollout_uid,
                    reason=f"source statement {key} cannot be recovered",
                )
            recovered_span = (
                ref.step_index,
                ref.block_index,
                int(statement.lineno),
                int(getattr(statement, "end_lineno", statement.lineno)),
            )
            if recovered_span in recovered_spans:
                continue
            recovered_spans.add(recovered_span)
            recovered.append((ref.step_index, ref.block_index, copy.deepcopy(statement)))
        if not recovered:
            return ToolSynthesisResult(
                False,
                representative_rollout_uid=occurrence.rollout_uid,
                reason="occurrence has no recoverable source statements",
            )
        # When IR nodes inside a loop/conditional and the compound operation
        # itself are both selected, provenance points at both the container and
        # its child statements.  Keep the container once to avoid duplicated
        # execution in the packaged function.
        statements: list[ast.stmt] = []
        for step_index, block_index, statement in recovered:
            nested_in_selected_container = any(
                other_step == step_index
                and other_block == block_index
                and other is not statement
                and other.lineno <= statement.lineno
                and getattr(other, "end_lineno", other.lineno)
                >= getattr(statement, "end_lineno", statement.lineno)
                and (
                    other.lineno < statement.lineno
                    or getattr(other, "end_lineno", other.lineno)
                    > getattr(statement, "end_lineno", statement.lineno)
                )
                for other_step, other_block, other in recovered
            )
            if not nested_in_selected_container:
                statements.append(statement)
        statements = [
            _unwrap_display_statement(statement)
            for statement in statements
        ]

        bound = _bound_names(statements)
        external_names = _loaded_names(statements) - bound - _SAFE_GLOBALS
        container_names = _external_container_names(
            statements,
            external_names,
        )
        loop_state_names = _loop_state_names(statements)
        initializer_names = container_names | loop_state_names
        recovered_initializers = _prior_initializers(
            graph,
            occurrence,
            initializer_names,
        )
        local_initializers: dict[str, ast.Assign] = dict(recovered_initializers)
        external_names.update(loop_state_names - local_initializers.keys())
        external_names -= local_initializers.keys()
        external = sorted(external_names)
        external_calls = sorted({
            _attribute_name(call.func).split(".", 1)[0]
            for statement in statements
            for call in ast.walk(statement)
            if isinstance(call, ast.Call)
            and _attribute_name(call.func).split(".", 1)[0] in external
            and not (
                isinstance(call.func, ast.Attribute)
                and call.func.attr in _SAFE_EXTERNAL_DATA_METHODS
            )
        })
        if external_calls:
            return ToolSynthesisResult(
                False,
                representative_rollout_uid=occurrence.rollout_uid,
                source_statement_count=len(statements),
                reason=(
                    "unsupported external callable dependencies: "
                    + ", ".join(external_calls)
                ),
            )
        keyword_hints: dict[str, str] = {}
        for statement in statements:
            for call in ast.walk(statement):
                if not isinstance(call, ast.Call) or not _attribute_name(call.func).startswith("apis."):
                    continue
                for item in call.keywords:
                    if isinstance(item.value, ast.Name) and item.arg:
                        keyword_hints.setdefault(item.value.id, _safe_identifier(item.arg))
        external_map = {
            name: keyword_hints.get(name, _safe_identifier(name))
            for name in external
        }
        structural_apps = tuple(dict.fromkeys(
            parts[1]
            for api_name in pattern.api_names
            if api_name.startswith("apis.")
            and len(parts := api_name.split(".")) > 2
            and parts[1] not in {"api_docs", "supervisor"}
        ))
        parameterizer = _Parameterizer(
            external_map,
            structural_apps=structural_apps,
        )
        transformed = [
            parameterizer.visit(statement)
            for statement in statements
        ]
        transformed = [statement for statement in transformed if isinstance(statement, ast.stmt)]
        if not transformed:
            return ToolSynthesisResult(
                False,
                representative_rollout_uid=occurrence.rollout_uid,
                reason="all recovered statements are display-only",
            )

        if local_initializers:
            transformed = list(local_initializers.values()) + transformed

        last = transformed[-1]
        if isinstance(last, (ast.Assign, ast.AnnAssign)):
            target = last.targets[0] if isinstance(last, ast.Assign) else last.target
            if isinstance(target, ast.Name):
                transformed.append(ast.Return(value=ast.Name(id=target.id, ctx=ast.Load())))
        elif isinstance(last, ast.Expr):
            transformed[-1] = ast.Return(value=last.value)
        local_accumulators = sorted(
            name for name in container_names if name in local_initializers
        )
        if (
            not isinstance(transformed[-1], ast.Return)
            and local_accumulators
            and not any(
                isinstance(node, ast.Return)
                for statement in transformed
                for node in ast.walk(statement)
            )
        ):
            return_value: ast.expr
            if len(local_accumulators) == 1:
                return_value = ast.Name(
                    id=local_accumulators[0],
                    ctx=ast.Load(),
                )
            else:
                return_value = ast.Tuple(
                    elts=[
                        ast.Name(id=name, ctx=ast.Load())
                        for name in local_accumulators
                    ],
                    ctx=ast.Load(),
                )
            transformed.append(ast.Return(value=return_value))

        parameters = list(dict.fromkeys(external_map.values()))
        parameters.extend(item.parameter_name for item in parameterizer.records)
        parameters = list(dict.fromkeys(parameters))
        parameterization_by_name = {
            item.parameter_name: item
            for item in parameterizer.records
        }
        optional_parameters = [
            name for name in parameters
            if _IMPLEMENTATION_PARAMETER_RE.match(name)
        ]
        required_parameters = [
            name for name in parameters
            if name not in optional_parameters
        ]
        ordered_parameters = required_parameters + optional_parameters
        defaults: list[ast.expr] = []
        for name in optional_parameters:
            record = parameterization_by_name.get(name)
            default_value = record.original_value if record is not None else 20
            if not isinstance(default_value, (str, int, float, bool, type(None))):
                default_value = 20
            defaults.append(ast.Constant(value=default_value))
        function = ast.FunctionDef(
            name=_safe_identifier(function_name, "tool"),
            args=ast.arguments(
                posonlyargs=[],
                args=[ast.arg(arg=name) for name in ordered_parameters],
                vararg=None,
                kwonlyargs=[],
                kw_defaults=[],
                kwarg=None,
                defaults=defaults,
            ),
            body=transformed,
            decorator_list=[],
            returns=None,
            type_comment=None,
        )
        module = ast.Module(body=[function], type_ignores=[])
        ast.fix_missing_locations(module)
        return ToolSynthesisResult(
            True,
            code=ast.unparse(module),
            parameters=tuple(ordered_parameters),
            representative_rollout_uid=occurrence.rollout_uid,
            source_statement_count=len(statements),
            parameterizations=tuple(parameterizer.records),
            structural_constants=tuple(dict.fromkeys(
                parameterizer.structural_constants
            )),
            details={
                "source_task_id": occurrence.task_id,
                "source_statement_refs": [
                    {
                        "step_index": ref.step_index,
                        "block_index": ref.block_index,
                        "statement_index": ref.statement_index,
                        "lineno": ref.lineno,
                        "end_lineno": ref.end_lineno,
                    }
                    for ref in occurrence.source_statement_refs
                ],
            },
        )
