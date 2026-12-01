"""Restricted operation IR for mining reusable Tool data-flow subgraphs.

The parser deliberately models only common, high-value Python operations.  It
is not a general Python compiler: unsupported local computation remains visible
as ``OPAQUE_LOCAL`` so mining can reject rather than silently misrepresent it.
"""

from __future__ import annotations

import ast
import copy
from dataclasses import dataclass, field
from enum import Enum
import json
import re
from typing import Any, Iterable

from .api_roles import classify_api


_CODE_RE = re.compile(r"```python\s*(.*?)```", flags=re.DOTALL | re.IGNORECASE)
_EXPANDED_DEFINITION_RE = re.compile(
    r'# <tool_definition name="[^"]+">.*?# </tool_definition>\s*',
    flags=re.DOTALL,
)


class OperationKind(str, Enum):
    API_REFERENCE = "api_reference"
    API_AUTH = "api_auth"
    API_READ = "api_read"
    API_ACTION = "api_action"
    TERMINAL = "terminal"
    FILTER = "filter"
    PROJECT = "project"
    FIELD_EXTRACT = "field_extract"
    SELECT_FIRST = "select_first"
    SORT = "sort"
    ARGMIN = "argmin"
    ARGMAX = "argmax"
    COUNT = "count"
    AGGREGATE = "aggregate"
    DEDUP = "dedup"
    JOIN = "join"
    ITERATE = "iterate"
    PAGINATE = "paginate"
    VALIDATE = "validate"
    CONTAINER_APPEND = "container_append"
    CONTAINER_EXTEND = "container_extend"
    CONTAINER_UPDATE = "container_update"
    RETURN = "return"
    OPAQUE_LOCAL = "opaque_local"


_ROLE_KIND = {
    "reference": OperationKind.API_REFERENCE,
    "auth": OperationKind.API_AUTH,
    "read": OperationKind.API_READ,
    "action": OperationKind.API_ACTION,
    "terminal": OperationKind.TERMINAL,
}


@dataclass(frozen=True)
class SourceSpan:
    step_index: int
    block_index: int
    statement_index: int
    lineno: int
    end_lineno: int


@dataclass(frozen=True)
class SourceCodeBlock:
    step_index: int
    block_index: int
    code: str
    environment_output: str | None = None
    execution_success: bool | None = None
    execution_error: str | None = None


@dataclass(frozen=True)
class OperationNode:
    node_id: int
    kind: OperationKind
    semantic_key: tuple[Any, ...]
    depends_on: tuple[int, ...] = ()
    output_name: str | None = None
    api_name: str | None = None
    argument_template: tuple[tuple[str, str], ...] = ()
    source_span: SourceSpan | None = None
    response_schema: Any = None


@dataclass(frozen=True)
class OperationParseError:
    task_id: str
    rollout_uid: str
    message: str


@dataclass
class OperationGraph:
    task_id: str
    rollout_uid: str
    score: float
    success: bool
    task_query: str
    nodes: list[OperationNode] = field(default_factory=list)
    parse_errors: list[OperationParseError] = field(default_factory=list)
    source_code_blocks: list[SourceCodeBlock] = field(default_factory=list)


@dataclass(frozen=True)
class OperationSegment:
    segment_type: str
    nodes: tuple[OperationNode, ...]


def _api_name(call: ast.Call) -> str | None:
    parts: list[str] = []
    current: ast.AST = call.func
    while isinstance(current, ast.Attribute):
        parts.append(current.attr)
        current = current.value
    if isinstance(current, ast.Name):
        parts.append(current.id)
    name = ".".join(reversed(parts))
    return name if name.startswith("apis.") else None


def _target_name(target: ast.AST) -> str | None:
    if isinstance(target, ast.Name):
        return target.id
    return None


def _field_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def _fields(node: ast.AST) -> tuple[str, ...]:
    values: list[str] = []
    for child in ast.walk(node):
        if isinstance(child, ast.Call) and isinstance(child.func, ast.Attribute) and child.func.attr == "get" and child.args:
            value = _field_name(child.args[0])
            if value:
                values.append(value)
        elif isinstance(child, ast.Subscript):
            value = _field_name(child.slice)
            if value:
                values.append(value)
        elif isinstance(child, ast.Attribute) and child.attr not in {
            "get", "sort", "append", "extend", "items", "keys", "values"
        } and (
            not isinstance(child.value, ast.Name) or child.value.id not in {"apis"}
        ):
            values.append(child.attr)
    return tuple(dict.fromkeys(values))


def _predicate_key(node: ast.AST) -> tuple[Any, ...]:
    predicates = []
    for child in ast.walk(node):
        if not isinstance(child, ast.Compare):
            continue
        left_fields = _fields(child.left)
        left = left_fields[0] if left_fields else "value"
        for operator, comparator in zip(child.ops, child.comparators):
            if isinstance(comparator, ast.Constant):
                source = "constant"
            elif _fields(comparator):
                source = f"field:{_fields(comparator)[0]}"
            else:
                source = "task_input"
            predicates.append((left, type(operator).__name__.lower(), source))
    return tuple(predicates)


def _sanitized_expression(node: ast.AST) -> str:
    class Sanitizer(ast.NodeTransformer):
        def visit_Constant(self, constant: ast.Constant):
            value = constant.value
            if value is None:
                label = "<null>"
            elif isinstance(value, bool):
                label = "<bool>"
            elif isinstance(value, (int, float)):
                label = "<number>"
            else:
                label = "<str>"
            return ast.copy_location(ast.Constant(value=label), constant)

    # Clone the AST directly.  Re-parsing ``ast.unparse(node)`` in ``eval``
    # mode rejects valid call-only expressions such as a starred ``*args``.
    cloned = Sanitizer().visit(copy.deepcopy(node))
    ast.fix_missing_locations(cloned)
    return ast.unparse(cloned)


class _GraphBuilder:
    def __init__(self, graph: OperationGraph):
        self.graph = graph
        self.producers: dict[str, int] = {}
        self.control_dependencies: list[int] = []
        self.step_index = 0
        self.block_index = 0
        self.statement_index = 0

    def set_source_context(
        self,
        *,
        step_index: int,
        block_index: int,
        statement_index: int = 0,
    ) -> None:
        self.step_index = step_index
        self.block_index = block_index
        self.statement_index = statement_index

    def source_span(self, node: ast.AST) -> SourceSpan:
        lineno = int(getattr(node, "lineno", 0))
        return SourceSpan(
            step_index=self.step_index,
            block_index=self.block_index,
            statement_index=self.statement_index,
            lineno=lineno,
            end_lineno=int(getattr(node, "end_lineno", lineno)),
        )

    def dependencies(
        self,
        node: ast.AST,
        extra_dependencies: Iterable[int] = (),
    ) -> tuple[int, ...]:
        dependencies = {
            self.producers[item.id]
            for item in ast.walk(node)
            if isinstance(item, ast.Name) and item.id in self.producers
        }
        dependencies.update(self.control_dependencies)
        dependencies.update(extra_dependencies)
        return tuple(sorted(dependencies))

    def add(
        self,
        kind: OperationKind,
        semantic_key: tuple[Any, ...],
        statement: ast.AST,
        expression: ast.AST | None = None,
        output_name: str | None = None,
        api_name: str | None = None,
        argument_template: tuple[tuple[str, str], ...] = (),
        extra_dependencies: Iterable[int] = (),
    ) -> OperationNode:
        dependency_source = expression if expression is not None else statement
        node = OperationNode(
            node_id=len(self.graph.nodes),
            kind=kind,
            semantic_key=semantic_key,
            depends_on=self.dependencies(dependency_source, extra_dependencies),
            output_name=output_name,
            api_name=api_name,
            argument_template=argument_template,
            source_span=self.source_span(statement),
        )
        self.graph.nodes.append(node)
        if output_name:
            self.producers[output_name] = node.node_id
        return node

    def api(
        self,
        call: ast.Call,
        statement: ast.AST,
        output_name: str | None,
        extra_dependencies: Iterable[int] = (),
    ) -> OperationNode | None:
        name = _api_name(call)
        if not name:
            return None
        arguments = [(f"arg{i}", _sanitized_expression(value)) for i, value in enumerate(call.args)]
        arguments.extend((kw.arg or "kwargs", _sanitized_expression(kw.value)) for kw in call.keywords)
        role = classify_api(name)
        return self.add(
            _ROLE_KIND[role],
            (role, name, tuple(arguments)),
            statement,
            call,
            output_name,
            name,
            tuple(arguments),
            extra_dependencies,
        )

    @staticmethod
    def _ordered_api_calls(expression: ast.AST) -> list[ast.Call]:
        calls: list[ast.Call] = []

        def visit(node: ast.AST) -> None:
            # Post-order traversal mirrors Python expression evaluation for
            # nested calls: argument calls are observed before the parent.
            for child in ast.iter_child_nodes(node):
                visit(child)
            if isinstance(node, ast.Call) and _api_name(node):
                calls.append(node)

        visit(expression)
        return calls

    def nested_api_calls(
        self,
        expression: ast.AST,
        statement: ast.AST,
        *,
        exclude: ast.Call | None = None,
    ) -> tuple[int, ...]:
        node_ids: list[int] = []
        for call in self._ordered_api_calls(expression):
            if call is exclude:
                continue
            node = self.api(
                call,
                statement,
                f"__nested_api_value_{len(self.graph.nodes)}",
                node_ids,
            )
            if node is not None:
                node_ids.append(node.node_id)
        return tuple(node_ids)

    def assignment(self, statement: ast.Assign | ast.AnnAssign) -> None:
        target = statement.targets[0] if isinstance(statement, ast.Assign) else statement.target
        output = _target_name(target)
        value = statement.value
        # An annotation without a value has no runtime assignment to mine.
        if value is None:
            return
        # Literal initialization is scaffolding needed to render a loop or
        # accumulator, not a semantic operation to mine. Keeping it as opaque
        # would poison otherwise supported dependency closures.
        if isinstance(value, (ast.Constant, ast.List, ast.Dict, ast.Set, ast.Tuple)):
            if output:
                self.producers.pop(output, None)
            return
        if isinstance(value, ast.Call) and _api_name(value):
            nested_dependencies = self.nested_api_calls(value, statement, exclude=value)
            self.api(value, statement, output, nested_dependencies)
            return
        nested_dependencies = self.nested_api_calls(value, statement)
        if isinstance(value, ast.ListComp):
            kind = OperationKind.FILTER if any(gen.ifs for gen in value.generators) else OperationKind.PROJECT
            key = (
                (kind.value, _predicate_key(value))
                if kind is OperationKind.FILTER
                else (kind.value, *_fields(value))
            )
            self.add(kind, key, statement, value, output, extra_dependencies=nested_dependencies)
            return
        if isinstance(value, ast.Call):
            func_name = value.func.id if isinstance(value.func, ast.Name) else value.func.attr if isinstance(value.func, ast.Attribute) else ""
            mapping = {
                "sorted": OperationKind.SORT,
                "sort": OperationKind.SORT,
                "min": OperationKind.ARGMIN,
                "max": OperationKind.ARGMAX,
                "len": OperationKind.COUNT,
                "sum": OperationKind.AGGREGATE,
                "set": OperationKind.DEDUP,
                "next": OperationKind.SELECT_FIRST,
            }
            if func_name in mapping:
                kind = mapping[func_name]
                self.add(
                    kind,
                    (kind.value, *_fields(value)),
                    statement,
                    value,
                    output,
                    extra_dependencies=nested_dependencies,
                )
                return
            if isinstance(value.func, ast.Attribute) and value.func.attr == "get" and value.args:
                field_name = _field_name(value.args[0]) or "<dynamic>"
                self.add(
                    OperationKind.FIELD_EXTRACT,
                    ("field_extract", field_name),
                    statement,
                    value,
                    output,
                    extra_dependencies=nested_dependencies,
                )
                return
            self.add(
                OperationKind.OPAQUE_LOCAL,
                ("opaque_local", func_name or type(value).__name__),
                statement,
                value,
                output,
                extra_dependencies=nested_dependencies,
            )
            return
        if isinstance(value, ast.Subscript):
            if isinstance(value.slice, ast.Constant) and value.slice.value == 0:
                self.add(
                    OperationKind.SELECT_FIRST,
                    ("select_first",),
                    statement,
                    value,
                    output,
                    extra_dependencies=nested_dependencies,
                )
            elif _field_name(value.slice):
                self.add(
                    OperationKind.FIELD_EXTRACT,
                    ("field_extract", _field_name(value.slice)),
                    statement,
                    value,
                    output,
                    extra_dependencies=nested_dependencies,
                )
            else:
                self.add(
                    OperationKind.OPAQUE_LOCAL,
                    ("opaque_local", "subscript"),
                    statement,
                    value,
                    output,
                    extra_dependencies=nested_dependencies,
                )
            return
        self.add(
            OperationKind.OPAQUE_LOCAL,
            ("opaque_local", type(value).__name__),
            statement,
            value,
            output,
            extra_dependencies=nested_dependencies,
        )

    def container_mutation(self, statement: ast.Expr, call: ast.Call) -> bool:
        if not isinstance(call.func, ast.Attribute):
            return False
        operation = {
            "append": OperationKind.CONTAINER_APPEND,
            "extend": OperationKind.CONTAINER_EXTEND,
            "update": OperationKind.CONTAINER_UPDATE,
        }.get(call.func.attr)
        if operation is None or not isinstance(call.func.value, ast.Name):
            return False
        container_name = call.func.value.id
        nested_dependencies = self.nested_api_calls(call, statement)
        self.add(
            operation,
            (operation.value,),
            statement,
            call,
            container_name,
            extra_dependencies=nested_dependencies,
        )
        return True

    def _visit_controlled_children(
        self,
        control_node_id: int,
        children: Iterable[ast.stmt],
    ) -> None:
        self.control_dependencies.append(control_node_id)
        try:
            for child in children:
                self.statement(child)
        finally:
            self.control_dependencies.pop()

    def statement(self, statement: ast.stmt) -> None:
        if isinstance(statement, (ast.Assign, ast.AnnAssign)):
            self.assignment(statement)
        elif isinstance(statement, ast.Return):
            if isinstance(statement.value, ast.Call) and _api_name(statement.value):
                nested_dependencies = self.nested_api_calls(
                    statement.value,
                    statement,
                    exclude=statement.value,
                )
                output_name = f"__return_value_{len(self.graph.nodes)}"
                self.api(
                    statement.value,
                    statement,
                    output_name,
                    nested_dependencies,
                )
                synthetic = ast.copy_location(ast.Name(id=output_name, ctx=ast.Load()), statement.value)
                self.add(OperationKind.RETURN, ("return",), statement, synthetic, None)
            else:
                nested_dependencies = (
                    self.nested_api_calls(statement.value, statement)
                    if statement.value is not None
                    else ()
                )
                self.add(
                    OperationKind.RETURN,
                    ("return",),
                    statement,
                    statement.value,
                    None,
                    extra_dependencies=nested_dependencies,
                )
        elif isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Call):
            if _api_name(statement.value):
                nested_dependencies = self.nested_api_calls(
                    statement.value,
                    statement,
                    exclude=statement.value,
                )
                self.api(statement.value, statement, None, nested_dependencies)
            elif not self.container_mutation(statement, statement.value):
                self.nested_api_calls(statement.value, statement)
        elif isinstance(statement, ast.If):
            nested_dependencies = self.nested_api_calls(statement.test, statement)
            control = self.add(
                OperationKind.VALIDATE,
                ("validate", *_fields(statement.test)),
                statement,
                statement.test,
                extra_dependencies=nested_dependencies,
            )
            self._visit_controlled_children(
                control.node_id,
                [*statement.body, *statement.orelse],
            )
        elif isinstance(statement, (ast.For, ast.While)):
            expression = statement.iter if isinstance(statement, ast.For) else statement.test
            nested_dependencies = self.nested_api_calls(expression, statement)
            loop_names = {
                item.id.lower()
                for item in ast.walk(statement)
                if isinstance(item, ast.Name)
            }
            pagination_markers = {
                "page",
                "page_index",
                "page_number",
                "page_count",
                "total_pages",
                "cursor",
                "next_cursor",
                "offset",
            }
            loop_kind = (
                OperationKind.PAGINATE
                if loop_names & pagination_markers
                else OperationKind.ITERATE
            )
            control = self.add(
                loop_kind,
                (loop_kind.value, *_fields(statement)),
                statement,
                expression,
                extra_dependencies=nested_dependencies,
            )
            self._visit_controlled_children(
                control.node_id,
                [*statement.body, *statement.orelse],
            )
        elif isinstance(statement, ast.Try):
            self.add(OperationKind.OPAQUE_LOCAL, ("opaque_local", type(statement).__name__), statement)
            for child in [
                *statement.body,
                *(item for handler in statement.handlers for item in handler.body),
                *statement.orelse,
                *statement.finalbody,
            ]:
                self.statement(child)
        elif isinstance(statement, ast.With):
            self.add(OperationKind.OPAQUE_LOCAL, ("opaque_local", type(statement).__name__), statement)
            for child in statement.body:
                self.statement(child)
        elif hasattr(ast, "Match") and isinstance(statement, ast.Match):
            self.add(OperationKind.OPAQUE_LOCAL, ("opaque_local", type(statement).__name__), statement)
            for case in statement.cases:
                for child in case.body:
                    self.statement(child)
        elif isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for child in statement.body:
                self.statement(child)


def _environment_execution_outcome(
    environment_output: str | None,
) -> tuple[bool | None, str | None]:
    if environment_output is None:
        return None, None
    value = environment_output.strip()
    lowered = value.lower()
    try:
        parsed = json.loads(value)
    except (TypeError, ValueError):
        parsed = None
    if isinstance(parsed, dict) and "error" in parsed:
        error_value = parsed.get("error")
        if error_value not in (None, "", False):
            return False, str(error_value)[:1000]
    failure_markers = (
        "traceback",
        "runtimeerror",
        "exception:",
        "timed out",
        "timeout",
    )
    if any(marker in lowered for marker in failure_markers):
        return False, value[:1000]
    return True, None


def _is_execution_observation(message: Any) -> bool:
    """Recognize environment replies across supported trajectory adapters."""
    if not isinstance(message, dict):
        return False
    role = message.get("role")
    if role in {"environment", "tool"}:
        return True
    # AppWorld exposes StateMessage as a user-role message. Its
    # serialized state includes tool_calls, unlike a real user instruction.
    return role == "user" and "tool_calls" in message


def extract_operation_graph(result: dict[str, Any]) -> OperationGraph:
    """Parse API calls and selected local operations into a sanitized graph."""
    task_id = str(result.get("task_id", ""))
    rollout_uid = str(result.get("rollout_uid", ""))
    score = float(result.get("score", 0.0))
    task_query = str(
        result.get("task_query")
        or result.get("query")
        or result.get("question")
        or ""
    )
    if not task_query:
        task_query = next(
            (
                str(message.get("content", ""))
                for message in result.get("trajectory", []) or []
                if isinstance(message, dict)
                and message.get("role") == "user"
                and not _is_execution_observation(message)
                and str(message.get("content", "")).strip()
            ),
            "",
        )
    graph = OperationGraph(
        task_id=task_id,
        rollout_uid=rollout_uid,
        score=score,
        success=bool(result.get("success", score >= 1.0)),
        task_query=task_query,
    )
    builder = _GraphBuilder(graph)
    trajectory = result.get("trajectory", []) or []
    assistant_step_index = 0
    for message_index, message in enumerate(trajectory):
        if not isinstance(message, dict) or message.get("role") != "assistant":
            continue
        content = str(message.get("content", ""))
        blocks = _CODE_RE.findall(content)
        if not blocks and ("apis." in content or "return " in content):
            blocks = [content]
        environment_output = None
        if message_index + 1 < len(trajectory):
            next_message = trajectory[message_index + 1]
            if _is_execution_observation(next_message):
                environment_output = str(next_message.get("content", ""))
        execution_success, execution_error = _environment_execution_outcome(
            environment_output
        )
        for block_index, code in enumerate(blocks):
            # Runtime-expanded definitions are execution/training material, not
            # fresh trajectory evidence for mining another Tool.
            code = _EXPANDED_DEFINITION_RE.sub("", code)
            if code.strip():
                graph.source_code_blocks.append(
                    SourceCodeBlock(
                        step_index=assistant_step_index,
                        block_index=block_index,
                        code=code.strip(),
                        environment_output=environment_output,
                        execution_success=execution_success,
                        execution_error=execution_error,
                    )
                )
            try:
                tree = ast.parse(code)
            except SyntaxError as exc:
                graph.parse_errors.append(OperationParseError(task_id, rollout_uid, str(exc)))
                continue
            for statement_index, statement in enumerate(tree.body):
                builder.set_source_context(
                    step_index=assistant_step_index,
                    block_index=block_index,
                    statement_index=statement_index,
                )
                builder.statement(statement)
        assistant_step_index += 1
    return graph


def segment_operation_graph(graph: OperationGraph) -> list[OperationSegment]:
    """Split reference/auth/business phases and discard terminal protocol nodes."""
    segments: list[OperationSegment] = []
    current_type: str | None = None
    current_nodes: list[OperationNode] = []

    def flush() -> None:
        nonlocal current_type, current_nodes
        if current_type and current_nodes:
            segments.append(OperationSegment(current_type, tuple(current_nodes)))
        current_type, current_nodes = None, []

    phase_by_node: dict[int, str] = {}
    for node in graph.nodes:
        if node.kind is OperationKind.TERMINAL:
            flush()
            continue
        if node.kind is OperationKind.API_REFERENCE:
            segment_type = "reference"
        elif node.kind is OperationKind.API_AUTH:
            segment_type = "auth"
        elif node.kind in {OperationKind.API_READ, OperationKind.API_ACTION}:
            segment_type = "business"
        else:
            dependency_phases = {
                phase_by_node[item] for item in node.depends_on if item in phase_by_node
            }
            segment_type = (
                next(iter(dependency_phases))
                if len(dependency_phases) == 1
                else current_type or "business"
            )
        phase_by_node[node.node_id] = segment_type
        if current_type is not None and segment_type != current_type:
            flush()
        current_type = segment_type
        current_nodes.append(node)
    flush()
    return segments
