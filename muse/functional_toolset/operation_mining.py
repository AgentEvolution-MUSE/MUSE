"""Cross-task mining of dependency-closed operation-IR patterns."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from typing import Sequence

from .operation_ir import OperationGraph, OperationKind, OperationNode, segment_operation_graph


_ROOT_KINDS = {
    OperationKind.API_AUTH,
    OperationKind.API_READ,
    OperationKind.API_ACTION,
    OperationKind.FILTER,
    OperationKind.PROJECT,
    OperationKind.SORT,
    OperationKind.ARGMIN,
    OperationKind.ARGMAX,
    OperationKind.COUNT,
    OperationKind.AGGREGATE,
    OperationKind.DEDUP,
    OperationKind.JOIN,
    OperationKind.CONTAINER_APPEND,
    OperationKind.CONTAINER_EXTEND,
    OperationKind.CONTAINER_UPDATE,
    OperationKind.RETURN,
}
_EXCLUDED_KINDS = {
    OperationKind.API_REFERENCE,
    OperationKind.TERMINAL,
    OperationKind.OPAQUE_LOCAL,
}


@dataclass(frozen=True)
class SourceStatementRef:
    step_index: int
    block_index: int
    statement_index: int
    lineno: int
    end_lineno: int


@dataclass(frozen=True)
class OperationPatternOccurrence:
    graph_index: int
    task_id: str
    rollout_uid: str
    node_ids: tuple[int, ...]
    source_start: int
    source_stop: int
    source_statement_refs: tuple[SourceStatementRef, ...]
    local_execution_success: bool | None
    local_execution_errors: tuple[str, ...]


@dataclass
class OperationPattern:
    canonical_signature: tuple
    operation_kinds: tuple[str, ...]
    api_names: tuple[str, ...]
    tool_type: str
    occurrences: list[OperationPatternOccurrence]
    task_support: int
    mean_score: float
    source_queries: tuple[str, ...]

    @property
    def task_ids(self) -> tuple[str, ...]:
        return tuple(sorted({occurrence.task_id for occurrence in self.occurrences}))

    @property
    def local_success_rate(self) -> float | None:
        outcomes = [
            occurrence.local_execution_success
            for occurrence in self.occurrences
            if occurrence.local_execution_success is not None
        ]
        if not outcomes:
            return None
        return sum(bool(outcome) for outcome in outcomes) / len(outcomes)


def _dependency_closure(
    graph: OperationGraph,
    root_id: int,
    allowed_node_ids: set[int] | None = None,
) -> tuple[int, ...]:
    by_id = {node.node_id: node for node in graph.nodes}
    pending = [root_id]
    selected: set[int] = set()
    while pending:
        current = pending.pop()
        if current in selected or current not in by_id:
            continue
        if allowed_node_ids is not None and current not in allowed_node_ids:
            continue
        selected.add(current)
        pending.extend(by_id[current].depends_on)
    return tuple(sorted(selected))


def _tool_type(nodes: Sequence[OperationNode]) -> str:
    if any(node.kind is OperationKind.API_ACTION for node in nodes):
        return "action"
    if nodes and all(node.kind is OperationKind.API_AUTH for node in nodes):
        return "auth"
    if any(node.kind is OperationKind.API_AUTH for node in nodes) and not any(
        node.kind in {OperationKind.API_READ, OperationKind.API_ACTION} for node in nodes
    ):
        return "auth"
    return "analytical"


def canonical_operation_signature(nodes: Sequence[OperationNode]) -> tuple:
    position = {node.node_id: index for index, node in enumerate(nodes)}
    producer_names = {
        node.output_name: f"dep_{position[node.node_id]}"
        for node in nodes
        if node.output_name
    }

    def canonical_expression(expression: str) -> str:
        try:
            tree = ast.parse(expression, mode="eval")
        except SyntaxError:
            return expression

        class NameNormalizer(ast.NodeTransformer):
            def visit_Name(self, node: ast.Name):
                normalized = producer_names.get(node.id, "task_input")
                return ast.copy_location(ast.Name(id=normalized, ctx=node.ctx), node)

        normalized_tree = NameNormalizer().visit(tree)
        ast.fix_missing_locations(normalized_tree)
        return ast.unparse(normalized_tree.body)

    def canonical_semantic_key(node: OperationNode) -> tuple:
        if not node.api_name:
            return node.semantic_key
        role = node.kind.value.removeprefix("api_")
        arguments = tuple(
            (name, canonical_expression(expression))
            for name, expression in node.argument_template
        )
        return (role, node.api_name, arguments)

    return tuple(
        (
            node.kind.value,
            canonical_semantic_key(node),
            tuple(position[item] if item in position else "external" for item in node.depends_on),
        )
        for node in nodes
    )


class SemanticSignatureError(ValueError):
    """Raised when an Operation IR expression cannot be normalized safely."""

    def __init__(self, expression: object, cause: Exception):
        self.expression = expression
        self.cause = cause
        super().__init__(
            "failed to normalize semantic expression "
            f"{expression!r}: {type(cause).__name__}: {cause}"
        )


def normalize_semantic_expression(expression: str) -> str:
    """Normalize task literals while preserving a valid Python expression AST."""
    try:
        tree = ast.parse(expression, mode="eval")

        class LiteralNormalizer(ast.NodeTransformer):
            def visit_JoinedStr(self, node: ast.JoinedStr):
                values: list[ast.AST] = []
                for value in node.values:
                    if isinstance(value, ast.Constant):
                        if not isinstance(value.value, str):
                            raise ValueError(
                                "f-string text must be represented by a string Constant"
                            )
                        values.append(ast.copy_location(
                            ast.Constant(value="task_input"),
                            value,
                        ))
                    elif isinstance(value, ast.FormattedValue):
                        values.append(self.visit(value))
                    else:
                        raise ValueError(
                            "unexpected node inside JoinedStr: "
                            f"{type(value).__name__}"
                        )
                node.values = values
                return node

            def visit_Constant(self, node: ast.Constant):
                if node.value in (None, True, False):
                    return node
                return ast.copy_location(
                    ast.Name(id="task_input", ctx=ast.Load()),
                    node,
                )

        tree = LiteralNormalizer().visit(tree)
        ast.fix_missing_locations(tree)
        return ast.unparse(tree.body)
    except (SyntaxError, ValueError, TypeError, AttributeError) as exc:
        raise SemanticSignatureError(expression, exc) from exc


def semantic_operation_signature(nodes: Sequence[OperationNode]) -> tuple:
    """Return an IR signature that treats task literals as function inputs.

    Tool packaging intentionally replaces values such as a requested artist,
    date, identifier, or API argument with function parameters.  Those edits
    must not be mistaken for a change to the mined operation semantics.
    """
    signature = canonical_operation_signature(nodes)

    def normalize_value(value):
        if value == "constant":
            return "task_input"
        if isinstance(value, tuple):
            return tuple(normalize_value(item) for item in value)
        return value

    normalized = []
    for kind, semantic_key, dependencies in signature:
        if (
            isinstance(semantic_key, tuple)
            and len(semantic_key) == 3
            and isinstance(semantic_key[1], str)
            and semantic_key[1].startswith("apis.")
        ):
            role, api_name, arguments = semantic_key
            semantic_key = (
                role,
                api_name,
                tuple(
                    (name, normalize_semantic_expression(expression))
                    for name, expression in arguments
                ),
            )
        else:
            semantic_key = normalize_value(semantic_key)
        normalized.append((
            kind,
            semantic_key,
            tuple(item for item in dependencies if item != "external"),
        ))
    return tuple(normalized)


def _occurrence_source_evidence(
    graph: OperationGraph,
    nodes: Sequence[OperationNode],
) -> tuple[
    tuple[SourceStatementRef, ...],
    bool | None,
    tuple[str, ...],
]:
    refs = tuple(dict.fromkeys(
        SourceStatementRef(
            step_index=node.source_span.step_index,
            block_index=node.source_span.block_index,
            statement_index=node.source_span.statement_index,
            lineno=node.source_span.lineno,
            end_lineno=node.source_span.end_lineno,
        )
        for node in nodes
        if node.source_span is not None
    ))
    blocks_by_key = {
        (block.step_index, block.block_index): block
        for block in graph.source_code_blocks
    }
    participating_blocks = [
        blocks_by_key[(ref.step_index, ref.block_index)]
        for ref in refs
        if (ref.step_index, ref.block_index) in blocks_by_key
    ]
    errors = tuple(dict.fromkeys(
        block.execution_error
        for block in participating_blocks
        if block.execution_error
    ))
    outcomes = [
        block.execution_success
        for block in participating_blocks
        if block.execution_success is not None
    ]
    if any(outcome is False for outcome in outcomes):
        local_success: bool | None = False
    elif participating_blocks and len(outcomes) == len(participating_blocks):
        local_success = True
    else:
        local_success = None
    return refs, local_success, errors


def mine_repeated_operation_subgraphs(
    graphs: Sequence[OperationGraph],
    *,
    min_task_support: int = 2,
    min_ir_nodes: int = 2,
    max_ir_nodes: int = 5,
) -> list[OperationPattern]:
    """Mine every useful dependency closure; do not suppress short closures."""
    if min_task_support < 2:
        raise ValueError("min_task_support must be at least 2")
    if min_ir_nodes < 2 or max_ir_nodes < min_ir_nodes:
        raise ValueError("IR node bounds must satisfy 2 <= min <= max")

    occurrences_by_signature: dict[tuple, list[OperationPatternOccurrence]] = {}
    nodes_by_signature: dict[tuple, tuple[OperationNode, ...]] = {}
    for graph_index, graph in enumerate(graphs):
        by_id = {node.node_id: node for node in graph.nodes}
        for segment in segment_operation_graph(graph):
            if segment.segment_type == "reference":
                continue
            allowed_node_ids = {node.node_id for node in segment.nodes}
            for root in segment.nodes:
                if root.kind not in _ROOT_KINDS:
                    continue
                node_ids = _dependency_closure(graph, root.node_id, allowed_node_ids)
                nodes = tuple(by_id[node_id] for node_id in node_ids)
                if not min_ir_nodes <= len(nodes) <= max_ir_nodes:
                    continue
                if any(node.kind in _EXCLUDED_KINDS for node in nodes):
                    continue
                if not any(node.api_name for node in nodes):
                    continue
                signature = canonical_operation_signature(nodes)
                spans = [node.source_span for node in nodes if node.source_span]
                source_refs, local_success, local_errors = (
                    _occurrence_source_evidence(graph, nodes)
                )
                occurrence = OperationPatternOccurrence(
                    graph_index=graph_index,
                    task_id=graph.task_id,
                    rollout_uid=graph.rollout_uid,
                    node_ids=node_ids,
                    source_start=min((span.lineno for span in spans), default=0),
                    source_stop=max((span.end_lineno for span in spans), default=0),
                    source_statement_refs=source_refs,
                    local_execution_success=local_success,
                    local_execution_errors=local_errors,
                )
                occurrences_by_signature.setdefault(signature, []).append(occurrence)
                nodes_by_signature.setdefault(signature, nodes)

    patterns: list[OperationPattern] = []
    for signature, occurrences in occurrences_by_signature.items():
        task_ids = {occurrence.task_id for occurrence in occurrences}
        if len(task_ids) < min_task_support:
            continue
        nodes = nodes_by_signature[signature]
        scores = [graphs[occurrence.graph_index].score for occurrence in occurrences]
        queries = tuple(dict.fromkeys(
            graphs[occurrence.graph_index].task_query for occurrence in occurrences
            if graphs[occurrence.graph_index].task_query
        ))
        patterns.append(OperationPattern(
            canonical_signature=signature,
            operation_kinds=tuple(node.kind.value for node in nodes),
            api_names=tuple(node.api_name for node in nodes if node.api_name),
            tool_type=_tool_type(nodes),
            occurrences=list(occurrences),
            task_support=len(task_ids),
            mean_score=sum(scores) / len(scores),
            source_queries=queries,
        ))
    return sorted(
        patterns,
        key=lambda item: (-item.task_support, len(item.operation_kinds), item.operation_kinds, item.api_names),
    )
