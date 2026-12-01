from __future__ import annotations

import ast
import json
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, TypeAlias, Union

from muse.supervision_generator.task_composition import (
    CompositionAnalysis,
    TaskCompositionAnalyzer,
)
from muse.type_contracts import JsonValue


TaskContractValue: TypeAlias = Union[Any, JsonValue, CompositionAnalysis, ast.AST]
TaskContractRecord: TypeAlias = Dict[str, TaskContractValue]
TaskContractMapping: TypeAlias = Mapping[str, TaskContractValue]


TASK_CONTRACT_SYSTEM_PROMPT = """You are a strict AppWorld task-contract auditor.
Compare the canonical user query with the projected business program and API
actions from the executable reference. The program preserves assignments,
selection logic, loops, conditions, and local transformations so runtime IDs
and values can be traced to earlier business results.
Audit user-visible business goals and business mutations. Authentication,
credential lookup, API documentation, and task submission are allowed runtime
infrastructure and have already been removed from the business projection.
Never infer them back into the query. Audit leaked implementation steps only in
the canonical_query field, never in canonical_reference_business_actions or
successful_replay_business_actions. Reject genuinely hidden business
prerequisites, missing user goals, leaked solution steps in the canonical
query, and business mutations not authorized by the query. Also reject any
amount, recipient, payer, contact, group, expense, note, file, or dynamic
record that the projected business actions select without the canonical query
supplying it or defining a selection rule.
Reject non-user-specified IDs, contacts, amounts, and other dynamic business
values unless the projected program derives them from preceding business
results. When the query says all, each, or every, require the program to cover
the complete selected collection rather than only one indexed item. Require
debt, payment, and transfer direction to agree with the semantic direction of
the fields and actions used by the program.
Do not judge whether the task is generally useful or whether the final outcome
alone looks successful.
Respond with one JSON object only."""

_API_PATTERN = re.compile(
    r"\bapis\.([A-Za-z_][A-Za-z0-9_]*)\.([A-Za-z_][A-Za-z0-9_]*)\b"
)
_SUPPORT_DOMAINS = frozenset({"supervisor", "api_docs"})
_SUPPORT_METHODS = frozenset(
    {
        "authenticate",
        "login",
        "logout",
        "sign_in",
        "sign_out",
        "show_account_passwords",
        "show_api_descriptions",
        "show_api_doc",
        "show_app_descriptions",
    }
)
_AUTH_CALL_KEYWORDS = frozenset(
    {
        "access_token",
        "auth_token",
        "authentication_token",
        "bearer_token",
        "session",
        "session_id",
        "session_token",
        "token",
    }
)
_CONTRACT_LIST_FIELDS = (
    "missing_query_goals",
    "unauthorized_state_changes",
    "presupposed_dynamic_state",
    "leaked_solution_steps",
    "unjustified_business_bindings",
)
_CONTRACT_FIELDS = frozenset(
    {
        "standalone",
        "aligned",
        "score",
        *_CONTRACT_LIST_FIELDS,
        "reason",
    }
)
_CONTRACT_SIGNATURE_FIELDS = (
    "standalone",
    "aligned",
    "score",
    *_CONTRACT_LIST_FIELDS,
)


def _is_business_api(domain: str, method: str) -> bool:
    return (
        domain.lower() not in _SUPPORT_DOMAINS
        and method.lower() not in _SUPPORT_METHODS
    )


def filter_business_action_texts(
    actions: Iterable[TaskContractValue],
) -> list[str]:
    """Keep replay steps containing at least one user-visible business API."""
    result = []
    for action in actions:
        text = str(action or "")
        if any(
            _is_business_api(match.group(1), match.group(2))
            for match in _API_PATTERN.finditer(text)
        ):
            result.append(text)
    return result


def extract_business_api_calls(code: Union[str, ast.AST, TaskContractValue]) -> list[str]:
    """Project executable Python into business API calls only."""
    text = str(code or "")
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return filter_business_action_texts(text.splitlines())
    calls = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        match = _API_PATTERN.fullmatch(_call_name(node))
        if match is None or not _is_business_api(
            match.group(1),
            match.group(2),
        ):
            continue
        source = ast.get_source_segment(text, node)
        if source:
            calls.append(source.strip())
    return calls


def _call_name(node: ast.Call) -> str:
    parts = []
    current: ast.AST = node.func
    while isinstance(current, ast.Attribute):
        parts.append(current.attr)
        current = current.value
    if isinstance(current, ast.Name):
        parts.append(current.id)
    return ".".join(reversed(parts))


def _is_auth_plumbing_name(name: str) -> bool:
    normalized = str(name or "").strip().lower()
    return bool(
        normalized in {
            "passwords",
            "credentials",
            "credential",
            "session",
            "token",
        }
        or "access_token" in normalized
        or "auth_token" in normalized
        or "session_token" in normalized
        or normalized.endswith("_login")
        or normalized.endswith("_login_result")
        or normalized.endswith("_credentials")
        or normalized.endswith("_credential")
        or normalized.endswith("_account_password")
    )


def _assignment_target_names(node: ast.AST) -> set[str]:
    return {
        item.id
        for item in ast.walk(node)
        if isinstance(item, ast.Name)
    }


def _api_call_kind(node: ast.Call) -> Optional[str]:
    match = _API_PATTERN.fullmatch(_call_name(node))
    if match is None:
        return None
    return (
        "business"
        if _is_business_api(match.group(1), match.group(2))
        else "support"
    )


def _contains_api_kind(node: ast.AST, kind: str) -> bool:
    return any(
        isinstance(item, ast.Call) and _api_call_kind(item) == kind
        for item in ast.walk(node)
    )


class _BusinessProgramProjector(ast.NodeTransformer):
    """Remove runtime infrastructure while retaining business dataflow."""

    def visit_Assign(self, node: ast.Assign):
        target_names = {
            name
            for target in node.targets
            for name in _assignment_target_names(target)
        }
        if (
            any(_is_auth_plumbing_name(name) for name in target_names)
            or (
                _contains_api_kind(node.value, "support")
                and not _contains_api_kind(node.value, "business")
            )
        ):
            return None
        return self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign):
        if any(
            _is_auth_plumbing_name(name)
            for name in _assignment_target_names(node.target)
        ):
            return None
        if (
            node.value is not None
            and _contains_api_kind(node.value, "support")
            and not _contains_api_kind(node.value, "business")
        ):
            return None
        return self.generic_visit(node)

    def visit_Expr(self, node: ast.Expr):
        if (
            _contains_api_kind(node, "support")
            and not _contains_api_kind(node, "business")
        ):
            return None
        return self.generic_visit(node)

    def visit_For(self, node: ast.For):
        node = self.generic_visit(node)
        node.body = [item for item in node.body if item is not None]
        node.orelse = [item for item in node.orelse if item is not None]
        return node if node.body else None

    def visit_While(self, node: ast.While):
        node = self.generic_visit(node)
        node.body = [item for item in node.body if item is not None]
        node.orelse = [item for item in node.orelse if item is not None]
        return node if node.body else None

    def visit_If(self, node: ast.If):
        node = self.generic_visit(node)
        node.body = [item for item in node.body if item is not None]
        node.orelse = [item for item in node.orelse if item is not None]
        if not node.body and not node.orelse:
            return None
        if not node.body:
            node.body = [ast.Pass()]
        return node

    def visit_Call(self, node: ast.Call):
        node = self.generic_visit(node)
        if _api_call_kind(node) == "business":
            node.keywords = [
                keyword
                for keyword in node.keywords
                if keyword.arg is None
                or keyword.arg.lower() not in _AUTH_CALL_KEYWORDS
            ]
        return node


def project_business_reference(code: Union[str, ast.AST, TaskContractValue]) -> str:
    """Project Python into an auth-free business program with dataflow."""
    text = str(code or "")
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return "\n".join(filter_business_action_texts(text.splitlines()))
    projected = _BusinessProgramProjector().visit(tree)
    ast.fix_missing_locations(projected)
    return ast.unparse(projected).strip()


def contract_batch_diagnostics(
    parsed_outputs: Sequence[TaskContractMapping],
) -> TaskContractRecord:
    score_values = [
        round(float(output["score"]), 6)
        for output in parsed_outputs
        if isinstance(output, Mapping) and "score" in output
    ]
    scores = set(score_values)
    signature_values = [
        json.dumps(
            {
                key: output.get(key)
                for key in _CONTRACT_SIGNATURE_FIELDS
            },
            ensure_ascii=False,
            sort_keys=True,
        )
        for output in parsed_outputs
        if isinstance(output, Mapping)
    ]
    signatures = set(signature_values)
    signature_counts = Counter(signature_values)
    output_count = len(parsed_outputs)
    score_one_rate = (
        sum(score == 1.0 for score in score_values) / output_count
        if output_count
        else 0.0
    )
    dominant_signature_rate = (
        max(signature_counts.values(), default=0) / output_count
        if output_count
        else 0.0
    )
    defect_counts = {
        field: sum(
            bool(output.get(field))
            for output in parsed_outputs
            if isinstance(output, Mapping)
        )
        for field in _CONTRACT_LIST_FIELDS
    }
    return {
        "parsed_output_count": output_count,
        "score_unique_count": len(scores),
        "score_distribution": {
            f"{score:g}": count
            for score, count in sorted(Counter(score_values).items())
        },
        "defect_nonempty_counts": defect_counts,
        "output_signature_unique_count": len(signatures),
        "score_one_rate": score_one_rate,
        "dominant_signature_rate": dominant_signature_rate,
        "task_contract_output_collapse": bool(
            output_count > 1 and len(signatures) == 1
        ),
        "task_contract_output_near_collapse": bool(
            output_count >= 10
            and (
                score_one_rate >= 0.90
                or dominant_signature_rate >= 0.90
            )
        ),
    }


@dataclass(frozen=True)
class ContractGateResult:
    accepted: bool
    failure_reason: Optional[str]
    composition: CompositionAnalysis
    contract: TaskContractRecord


class PostRewriteContractGate:
    API_PATTERN = re.compile(
        r"\bapis\.([A-Za-z_][A-Za-z0-9_]*)\.([A-Za-z_][A-Za-z0-9_]*)"
    )

    def __init__(
        self,
        analyzer: TaskCompositionAnalyzer,
        *,
        min_meaningful_actions: int,
        min_dependencies: int,
        contract_alignment_min_score: float,
        require_connected_business_graph: bool = False,
    ) -> None:
        self.analyzer = analyzer
        self.min_meaningful_actions = min_meaningful_actions
        self.min_dependencies = min_dependencies
        self.contract_alignment_min_score = contract_alignment_min_score
        self.require_connected_business_graph = (
            require_connected_business_graph
        )

    def deterministic_check(
        self,
        *,
        canonical_query: str,
        canonical_ground_truth: str,
        replay_evidence: TaskContractMapping,
        leakage_reasons: Optional[Iterable[str]] = None,
    ) -> ContractGateResult:
        composition = self.analyzer.analyze(canonical_ground_truth)
        if not canonical_query.strip():
            return self._reject("empty_canonical_query", composition)
        if leakage_reasons:
            return self._reject("canonical_query_leakage", composition)
        if composition.parse_error:
            return self._reject("invalid_ground_truth_ast", composition)
        successful_sequence = replay_evidence.get(
            "successful_api_sequence", []
        )
        if not replay_evidence.get("trajectory") or not successful_sequence:
            return self._reject(
                "missing_successful_replay_evidence", composition
            )
        replay_apis = {
            match.group(0)
            for item in successful_sequence
            for match in self.API_PATTERN.finditer(str(item))
        }
        reference_apis = {
            match.group(0)
            for match in self.API_PATTERN.finditer(canonical_ground_truth)
        }
        if not reference_apis:
            return self._reject("missing_core_business_api", composition)
        if not reference_apis.intersection(replay_apis):
            return self._reject("ungrounded_core_business_api", composition)
        if composition.meaningful_actions < self.min_meaningful_actions:
            return self._reject("too_few_meaningful_actions", composition)
        dependencies = (
            composition.data_dependencies
            + composition.control_dependencies
        )
        if dependencies < self.min_dependencies:
            return self._reject("too_few_dependencies", composition)
        if (
            self.require_connected_business_graph
            and len(composition.domains) > 1
            and len(composition.connected_components) != 1
        ):
            return self._reject(
                "disconnected_business_graph",
                composition,
            )
        return ContractGateResult(True, None, composition, {})

    @staticmethod
    def _reject(
        reason: str, composition: CompositionAnalysis
    ) -> ContractGateResult:
        return ContractGateResult(False, reason, composition, {})

    def build_judge_messages(
        self,
        *,
        original_query: str,
        canonical_query: str,
        canonical_ground_truth: str,
        replay_evidence: TaskContractMapping,
    ) -> list[dict[str, str]]:
        canonical_business_program = project_business_reference(
            canonical_ground_truth
        )
        canonical_business_actions = extract_business_api_calls(
            canonical_business_program
        )
        raw_replay_business_actions = list(
            replay_evidence.get("successful_business_actions", [])
        )
        replay_business_program = project_business_reference(
            "\n".join(
                str(action) for action in raw_replay_business_actions
            )
        )
        replay_business_actions = extract_business_api_calls(
            replay_business_program
        )
        user = {
            "canonical_query": canonical_query,
            "canonical_reference_business_program": (
                canonical_business_program
            ),
            "canonical_reference_business_actions": (
                canonical_business_actions
            ),
            "successful_replay_business_program": replay_business_program,
            "successful_replay_business_actions": replay_business_actions,
            "dependency_edges": list(
                replay_evidence.get("dependency_edges", [])
            ),
            "state_changes": list(
                replay_evidence.get("state_changes", [])
            ),
            "audit_policy": {
                "canonical_query_is_user_contract": True,
                "leaked_solution_steps_audit_source": (
                    "canonical_query_only"
                ),
                "allowed_reference_infrastructure": [
                    "authentication",
                    "credential_lookup",
                    "api_documentation",
                    "task_submission",
                ],
                "presupposed_dynamic_state_excludes": [
                    "preconfigured_accounts",
                    "credentials",
                    "authentication_tokens",
                ],
                "unauthorized_state_changes_scope": (
                    "business_mutations_only"
                ),
                "unauthorized_state_changes_excludes": [
                    "login",
                    "logout",
                    "read_only_calls",
                    "api_documentation",
                    "task_submission",
                ],
                "max_items_per_defect_field": 3,
                "reason_max_words": 80,
                "do_not_copy_reference_code": True,
                "field_roles": {
                    "canonical_query": (
                        "the only user-facing text that may leak solution "
                        "steps"
                    ),
                    "canonical_reference_business_actions": (
                        "business-only executable reference; infrastructure "
                        "has already been removed"
                    ),
                    "canonical_reference_business_program": (
                        "auth-free business program retaining assignments, "
                        "selection logic, loops, conditions, and dataflow"
                    ),
                    "successful_replay_business_actions": (
                        "business-only grounding evidence, not user text"
                    ),
                    "successful_replay_business_program": (
                        "auth-free successful replay projection retaining "
                        "business dataflow when parseable"
                    ),
                },
                "business_binding_rule": (
                    "Every dynamic amount, recipient, payer, contact, group, "
                    "expense, note, file, or record selected by the ground "
                    "truth must be fixed by the canonical query or by an "
                    "explicit query selection rule."
                ),
                "derived_business_binding_rule": (
                    "Allow derived runtime IDs and values when the canonical "
                    "query defines the business selection rule and the "
                    "projected program derives them from preceding business "
                    "API results, filtering, iteration, or computation. Do "
                    "not require such derived runtime IDs to be literal query "
                    "text."
                ),
                "dynamic_binding_provenance_rule": (
                    "Reject non-user-specified IDs, contacts, amounts, and "
                    "other dynamic business values unless the projected "
                    "program derives them from preceding business results."
                ),
                "quantified_coverage_rule": (
                    "When the canonical query says all, each, or every, "
                    "require the projected program to cover the complete "
                    "selected collection rather than only one indexed item."
                ),
                "directionality_rule": (
                    "Require debt, payment, and transfer direction to agree "
                    "with the semantic direction of the fields and business "
                    "actions used by the projected program."
                ),
            },
            "output_schema": {
                "standalone": "boolean",
                "aligned": "boolean",
                "score": "number in [0, 1]",
                "missing_query_goals": "array of strings",
                "unauthorized_state_changes": "array of strings",
                "presupposed_dynamic_state": "array of strings",
                "leaked_solution_steps": "array of strings",
                "unjustified_business_bindings": "array of strings",
                "reason": "non-empty string",
            },
            "consistency_rules": [
                "standalone is true exactly when "
                "presupposed_dynamic_state is empty",
                "aligned is true exactly when missing_query_goals, "
                "unauthorized_state_changes, presupposed_dynamic_state, "
                "leaked_solution_steps, and "
                "unjustified_business_bindings are all empty",
                "Each defect array has at most 3 concise semantic items; "
                "do not copy code",
                "reason has at most 80 words",
            ],
        }
        return [
            {"role": "system", "content": TASK_CONTRACT_SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(user, ensure_ascii=False)},
        ]

    def parse_judge(self, raw_text: str) -> TaskContractRecord:
        match = re.search(r"\{[\s\S]*\}", str(raw_text or ""))
        if not match:
            raise ValueError("missing JSON object")
        parsed = json.loads(match.group(0), strict=False)
        if not isinstance(parsed, dict):
            raise ValueError("contract output must be an object")
        required_fields = _CONTRACT_FIELDS - {
            "unjustified_business_bindings"
        }
        if not required_fields.issubset(parsed):
            raise ValueError("contract output fields do not match schema")
        parsed.setdefault("unjustified_business_bindings", [])
        parsed = {
            field_name: parsed[field_name]
            for field_name in _CONTRACT_FIELDS
        }
        if any(
            not isinstance(parsed.get(field), list)
            or any(not isinstance(item, str) for item in parsed[field])
            for field in _CONTRACT_LIST_FIELDS
        ):
            raise ValueError("contract list fields must be arrays")
        if isinstance(parsed["score"], bool) or not isinstance(
            parsed["score"], (int, float)
        ):
            raise ValueError("score must be a number")
        score = float(parsed["score"])
        if not 0.0 <= score <= 1.0:
            raise ValueError("score must be in [0, 1]")
        if not isinstance(parsed["reason"], str) or not parsed["reason"].strip():
            raise ValueError("reason must be a non-empty string")
        expected_standalone = not parsed["presupposed_dynamic_state"]
        parsed["standalone"] = expected_standalone
        alignment_defects = (
            parsed["missing_query_goals"]
            + parsed["unauthorized_state_changes"]
            + parsed["presupposed_dynamic_state"]
            + parsed["leaked_solution_steps"]
            + parsed["unjustified_business_bindings"]
        )
        expected_aligned = not alignment_defects
        parsed["aligned"] = expected_aligned
        accepted = bool(
            parsed.get("standalone") is True
            and parsed.get("aligned") is True
            and score >= self.contract_alignment_min_score
            and not any(parsed[field] for field in _CONTRACT_LIST_FIELDS)
        )
        parsed["score"] = score
        parsed["accepted"] = accepted
        return parsed
