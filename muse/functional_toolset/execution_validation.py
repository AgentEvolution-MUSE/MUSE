"""Static and fixture-execution validation for mined Tool candidates."""

from __future__ import annotations

import ast
import inspect
import pickle
from pathlib import Path
import subprocess
import sys
from typing import Any, Callable, NamedTuple, Sequence, TypeAlias, Union

from muse.functional_toolset.operation_mining import OperationPattern
from muse.type_contracts import JsonValue


FixtureValue: TypeAlias = Union[Any, JsonValue, "_FixtureAny"]
ValidationDetail: TypeAlias = Union[Any, JsonValue, FixtureValue]
NamespaceValue: TypeAlias = Union[Any, FixtureValue, Callable[..., FixtureValue]]


class ValidationResult(NamedTuple):
    ok: bool
    stage: str
    reason: str
    observed_api_names: tuple[str, ...] = ()
    details: ValidationDetail = None


def _ordered_signature_difference(
    left: Sequence[FixtureValue],
    right: Sequence[FixtureValue],
) -> list[FixtureValue]:
    """Return the ordered multiset difference ``left - right``."""
    remaining = list(right)
    difference: list[FixtureValue] = []
    for item in left:
        if item in remaining:
            remaining.remove(item)
        else:
            difference.append(item)
    return difference


def _attribute_name(node: ast.AST) -> str | None:
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
    name = ".".join(reversed(parts))
    return name if name.startswith("apis.") else None


def _api_calls(tree: ast.AST) -> list[ast.Call]:
    calls = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.Call) and _attribute_name(node.func)
    ]
    return sorted(calls, key=lambda node: (node.lineno, node.col_offset))


def _fixture(schema: FixtureValue) -> FixtureValue:
    if isinstance(schema, dict):
        return {key: _fixture(value) for key, value in schema.items()}
    if isinstance(schema, list):
        if not schema:
            return []
        item_schema = schema[0]
        if item_schema in ("str", "int", "float", "bool", "null", None):
            return [_FixtureAny()]
        return [_fixture(item_schema)]
    if schema is None:
        return _FixtureAny()
    return {
        "str": "fixture",
        "int": 1,
        "float": 1.0,
        "bool": True,
        "null": None,
    }.get(schema, {})


class _FixtureAny:
    """Permissive placeholder when a trajectory did not expose a parseable schema."""

    def get(
        self,
        key: FixtureValue,
        default: FixtureValue = None,
    ) -> "_FixtureAny":
        return self

    def __getitem__(self, key: FixtureValue) -> "_FixtureAny":
        return self

    def __getattr__(self, name: str) -> "_FixtureAny":
        return self

    def __iter__(self):
        yield self

    def __len__(self) -> int:
        return 1

    def __bool__(self) -> bool:
        return True

    def __eq__(self, other: FixtureValue) -> bool:
        return True

    def __str__(self) -> str:
        return "fixture"


class _ApiProxy:
    def __init__(
        self,
        recorder: list[str],
        schemas: Sequence[FixtureValue],
        path: str = "apis",
    ):
        self._recorder = recorder
        self._schemas = schemas
        self._path = path

    def __getattr__(self, name: str) -> "_ApiProxy":
        return _ApiProxy(self._recorder, self._schemas, f"{self._path}.{name}")

    def __call__(
        self,
        *args: FixtureValue,
        **kwargs: FixtureValue,
    ) -> FixtureValue:
        index = len(self._recorder)
        self._recorder.append(self._path)
        schema = self._schemas[index] if index < len(self._schemas) else None
        return _fixture(schema)


def _neutral_argument(parameter: inspect.Parameter) -> FixtureValue:
    if parameter.default is not inspect.Parameter.empty:
        return parameter.default
    annotation = parameter.annotation
    if annotation in (int, float):
        return annotation(1)
    if annotation is bool:
        return True
    numeric_name_markers = (
        "count",
        "index",
        "limit",
        "offset",
        "page",
        "size",
        "year",
    )
    if any(marker in parameter.name.lower() for marker in numeric_name_markers):
        return 1
    collection_markers = ("_ids", "items", "messages", "records", "songs", "transactions")
    if any(marker in parameter.name.lower() for marker in collection_markers):
        return [_FixtureAny(), _FixtureAny()]
    return "fixture"


def _calls_inside_loops(tree: ast.AST) -> set[str]:
    names: set[str] = set()
    for loop in (
        node for node in ast.walk(tree)
        if isinstance(node, (ast.For, ast.AsyncFor, ast.While))
    ):
        for call in _api_calls(loop):
            name = _attribute_name(call.func)
            if name:
                names.add(name)
    return names


def _runtime_sequence_matches(
    observed: Sequence[str],
    expected: Sequence[str],
    repeatable: set[str],
) -> bool:
    """Permit extra consecutive executions only for API calls inside loops."""
    if tuple(observed) == tuple(expected):
        return True
    compressed: list[str] = []
    for name in observed:
        if compressed and name == compressed[-1] and name in repeatable:
            continue
        compressed.append(name)
    return tuple(compressed) == tuple(expected)


def validate_pattern_tool(
    code: str,
    expected_api_names: Sequence[str],
    *,
    response_schemas: Sequence[FixtureValue] = (),
    require_fixture_execution: bool = True,
    fixture_timeout_seconds: float = 5.0,
) -> ValidationResult:
    """Require a generated function to preserve and execute the mined API sequence."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return ValidationResult(False, "syntax", str(exc))

    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    if len(functions) != 1:
        return ValidationResult(False, "static_structure", "expected exactly one top-level function")
    if any(isinstance(node, (ast.Import, ast.ImportFrom)) for node in ast.walk(tree)):
        return ValidationResult(False, "static_import", "imports are not allowed in generated tools")

    calls = _api_calls(tree)
    repeatable_api_names = _calls_inside_loops(tree)
    static_names = tuple(_attribute_name(call.func) or "" for call in calls)
    expected = tuple(expected_api_names)
    if static_names != expected:
        return ValidationResult(
            False,
            "static_api_sequence",
            f"generated API sequence {static_names!r} != mined sequence {expected!r}",
            static_names,
        )
    if "apis.supervisor.complete_task" in static_names:
        return ValidationResult(
            False,
            "static_terminal_api",
            "supervisor.complete_task cannot be packaged as a reusable Tool",
            static_names,
        )
    for call in calls:
        direct_values = [*call.args, *(keyword.value for keyword in call.keywords)]
        if any(
            isinstance(value, ast.Constant) and value.value not in (None, True, False)
            for value in direct_values
        ):
            return ValidationResult(
                False,
                "static_literals",
                "concrete literals may not be passed directly to environment APIs",
                static_names,
            )

    if not require_fixture_execution:
        return ValidationResult(True, "static", "OK", static_names)
    if fixture_timeout_seconds <= 0:
        raise ValueError("fixture_timeout_seconds must be greater than zero")

    payload = pickle.dumps({
        "code": code,
        "function_name": functions[0].name,
        "response_schemas": tuple(response_schemas),
    })
    worker_path = Path(__file__).with_name("fixture_worker.py")
    process = subprocess.Popen(
        [sys.executable, str(worker_path)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        stdout, stderr = process.communicate(
            payload,
            timeout=fixture_timeout_seconds,
        )
    except subprocess.TimeoutExpired:
        process.kill()
        process.communicate()
        return ValidationResult(
            False,
            "fixture_timeout",
            f"fixture execution exceeded {fixture_timeout_seconds:.3f}s",
            static_names,
        )
    if process.returncode != 0:
        return ValidationResult(
            False,
            "fixture_process",
            stderr.decode("utf-8", errors="replace").strip()
            or f"fixture worker exited with code {process.returncode}",
            static_names,
        )
    try:
        worker_result = pickle.loads(stdout)
    except Exception as exc:
        return ValidationResult(
            False,
            "fixture_process",
            f"invalid fixture worker result: {type(exc).__name__}: {exc}",
            static_names,
        )
    observed = tuple(worker_result.get("observed", ()))
    if not worker_result.get("ok", False):
        return ValidationResult(
            False,
            "fixture_execution",
            f"{worker_result.get('error_type', 'RuntimeError')}: "
            f"{worker_result.get('error', '')}",
            observed,
        )
    if not _runtime_sequence_matches(observed, expected, repeatable_api_names):
        return ValidationResult(
            False,
            "fixture_api_sequence",
            f"executed API sequence {tuple(observed)!r} != mined sequence {expected!r}",
            tuple(observed),
        )
    return ValidationResult(True, "fixture_execution", "OK", expected)


def validate_operation_pattern_tool(
    code: str,
    pattern: OperationPattern,
    *,
    max_code_chars: int = 1200,
    max_statements: int = 12,
) -> ValidationResult:
    """Require generated code to preserve the complete mined Operation IR."""
    if len(code) > max_code_chars:
        return ValidationResult(False, "static_size", f"tool code exceeds {max_code_chars} characters")
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return ValidationResult(False, "syntax", str(exc))
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    if len(functions) != 1:
        return ValidationResult(False, "static_structure", "expected exactly one top-level function")
    statement_count = sum(isinstance(node, ast.stmt) for node in ast.walk(functions[0])) - 1
    if statement_count > max_statements:
        return ValidationResult(False, "static_size", f"tool has {statement_count} statements; maximum is {max_statements}")

    # Lazy imports preserve the standalone compatibility of this module's
    # legacy tests while the production package uses the richer IR validator.
    from .operation_ir import extract_operation_graph
    from .operation_mining import (
        SemanticSignatureError,
        normalize_semantic_expression,
        semantic_operation_signature,
    )

    graph = extract_operation_graph({
        "task_id": "generated-tool",
        "rollout_uid": "generated-tool",
        "score": 1.0,
        "success": True,
        "trajectory": [{"role": "assistant", "content": f"```python\n{code}\n```"}],
    })
    observed_nodes = list(graph.nodes)
    expected_signature = tuple(getattr(pattern, "canonical_signature", ()))
    expected_kinds = tuple(part[0] for part in expected_signature)
    if (
        observed_nodes
        and observed_nodes[-1].kind.value == "return"
        and (not expected_kinds or expected_kinds[-1] != "return")
    ):
        # REPL trajectories normally expose the computed value via print or a
        # later step. A reusable function needs a packaging return; this does
        # not change the mined operation semantics.
        observed_nodes.pop()
    observed_api_names = tuple(node.api_name for node in graph.nodes if node.api_name)
    try:
        observed_signature = semantic_operation_signature(observed_nodes)
    except SemanticSignatureError as exc:
        return ValidationResult(
            False,
            "semantic_ast",
            str(exc),
            observed_api_names,
        )
    # Patterns persist their canonical signature rather than source nodes.
    # Apply the same literal-to-input equivalence to that serialized form.
    def normalize_expected(value):
        if value == "constant":
            return "task_input"
        if isinstance(value, str):
            try:
                expression = ast.parse(value, mode="eval")
            except SyntaxError:
                return value
            if (
                isinstance(expression.body, ast.Constant)
                and expression.body.value not in (None, True, False)
            ):
                return "task_input"
            return value
        if isinstance(value, tuple):
            return tuple(normalize_expected(item) for item in value)
        if isinstance(value, list):
            return tuple(normalize_expected(item) for item in value)
        return value

    try:
        normalized_expected_signature = []
        for kind, semantic_key, dependencies in expected_signature:
            if (
                isinstance(semantic_key, (tuple, list))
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
                semantic_key = normalize_expected(semantic_key)
            normalized_expected_signature.append((
                normalize_expected(kind),
                semantic_key,
                tuple(
                    item
                    for item in normalize_expected(dependencies)
                    if item != "external"
                ),
            ))
        expected_signature = tuple(normalized_expected_signature)
    except SemanticSignatureError as exc:
        return ValidationResult(
            False,
            "semantic_ast",
            str(exc),
            observed_api_names,
        )
    matched_indices: list[int] = []
    cursor = 0
    for expected_node in expected_signature:
        matched = next(
            (
                index
                for index in range(cursor, len(observed_signature))
                if observed_signature[index][:2] == expected_node[:2]
            ),
            None,
        )
        if matched is None:
            break
        matched_indices.append(matched)
        cursor = matched + 1
    complete_match = len(matched_indices) == len(expected_signature)
    dependency_mismatches = [
        {
            "node": expected_signature[expected_index][:2],
            "expected_dependencies": expected_signature[expected_index][2],
            "observed_dependencies": observed_signature[observed_index][2],
        }
        for expected_index, observed_index in enumerate(matched_indices)
        if expected_signature[expected_index][2]
        != observed_signature[observed_index][2]
    ]
    matched_index_set = set(matched_indices)
    extra_indices = [
        index
        for index in range(len(observed_signature))
        if index not in matched_index_set
    ]
    unsafe_extra_indices = [
        index
        for index in extra_indices
        if index < len(observed_nodes) and observed_nodes[index].api_name
    ]
    if not complete_match or dependency_mismatches or unsafe_extra_indices:
        matched_expected = expected_signature[:len(matched_indices)]
        missing_nodes = _ordered_signature_difference(
            expected_signature,
            matched_expected,
        )
        extra_nodes = [observed_signature[index] for index in extra_indices]
        return ValidationResult(
            False,
            "static_operation_ir",
            "generated operation graph does not match the mined pattern",
            observed_api_names,
            {
                "expected_signature": expected_signature,
                "observed_signature": observed_signature,
                "missing_nodes": missing_nodes,
                "extra_nodes": extra_nodes,
                "unsafe_extra_api_nodes": [
                    observed_signature[index]
                    for index in unsafe_extra_indices
                ],
                "dependency_mismatches": dependency_mismatches,
            },
        )
    return ValidationResult(True, "static_operation_ir", "OK", observed_api_names)
