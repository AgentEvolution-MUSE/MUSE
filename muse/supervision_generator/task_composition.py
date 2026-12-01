from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from typing import Any, Dict, FrozenSet, Iterable, Optional, Tuple


@dataclass(frozen=True)
class CompositionConfig:
    enabled: bool
    support_domains: FrozenSet[str]
    require_cross_domain_dependency: bool

    @classmethod
    def from_supervision_generator_config(
        cls,
        supervision_generator_config: Dict[str, Any],
    ) -> "CompositionConfig":
        raw_section = (supervision_generator_config or {}).get("task_composition", {})
        if raw_section is None:
            raw_section = {}
        if not isinstance(raw_section, dict):
            raise ValueError("supervision_generator.task_composition must be a mapping")
        raw = dict(raw_section)
        domains = raw.get("support_domains", [])
        if not isinstance(domains, list) or not all(
            isinstance(item, str) and item.strip() for item in domains
        ):
            raise ValueError(
                "supervision_generator.task_composition.support_domains must be "
                "a list of non-empty strings"
            )
        enabled = raw.get("enabled", False)
        if not isinstance(enabled, bool):
            raise ValueError("supervision_generator.task_composition.enabled must be a bool")
        require_cross_domain_dependency = raw.get(
            "require_cross_domain_dependency",
            True,
        )
        if not isinstance(require_cross_domain_dependency, bool):
            raise ValueError(
                "supervision_generator.task_composition.require_cross_domain_dependency "
                "must be a bool"
            )
        return cls(
            enabled=enabled,
            support_domains=frozenset(item.strip().lower() for item in domains),
            require_cross_domain_dependency=require_cross_domain_dependency,
        )


@dataclass(frozen=True)
class CompositionAnalysis:
    domains: Tuple[str, ...]
    dependency_edges: Tuple[Tuple[str, str], ...]
    bucket: str
    parse_error: Optional[str] = None
    meaningful_actions: int = 0
    data_dependencies: int = 0
    control_dependencies: int = 0
    dependency_depth: int = 0
    has_state_verification: bool = False
    has_set_reasoning: bool = False
    structural_level: str = "unknown"
    connected_components: Tuple[Tuple[str, ...], ...] = ()

    def to_metadata(self) -> Dict[str, Any]:
        return {
            "scheme": "appworld_structural",
            "bucket": self.bucket,
            "domains": list(self.domains),
            "dependency_edges": [list(edge) for edge in self.dependency_edges],
            "connected_components": [
                list(component) for component in self.connected_components
            ],
            "meaningful_actions": self.meaningful_actions,
            "data_dependencies": self.data_dependencies,
            "control_dependencies": self.control_dependencies,
            "dependency_depth": self.dependency_depth,
            "has_state_verification": self.has_state_verification,
            "has_set_reasoning": self.has_set_reasoning,
            "structural_level": self.structural_level,
            "parse_error": self.parse_error,
        }

    @classmethod
    def from_metadata(cls, value: Dict[str, Any]) -> "CompositionAnalysis":
        if not isinstance(value, dict):
            raise ValueError("composition metadata must be a mapping")
        domains = value.get("domains", [])
        raw_edges = value.get("dependency_edges", [])
        if not isinstance(domains, list) or not isinstance(raw_edges, list):
            raise ValueError("composition domains and dependency_edges must be lists")
        edges = []
        for edge in raw_edges:
            if (
                not isinstance(edge, (list, tuple))
                or len(edge) != 2
                or not all(isinstance(item, str) for item in edge)
            ):
                raise ValueError("composition dependency edge must contain two strings")
            edges.append((edge[0], edge[1]))
        raw_components = value.get("connected_components")
        if raw_components is None:
            components = _connected_components(
                tuple(str(item) for item in domains),
                tuple(edges),
            )
        else:
            if not isinstance(raw_components, list):
                raise ValueError(
                    "composition connected_components must be a list"
                )
            parsed_components = []
            for component in raw_components:
                if not isinstance(component, (list, tuple)) or not all(
                    isinstance(item, str) for item in component
                ):
                    raise ValueError(
                        "composition component must contain strings"
                    )
                parsed_components.append(tuple(component))
            components = tuple(parsed_components)
        return cls(
            domains=tuple(str(item) for item in domains),
            dependency_edges=tuple(edges),
            bucket=str(value.get("bucket", "composition_unknown")),
            parse_error=value.get("parse_error"),
            meaningful_actions=_non_negative_int(
                value.get("meaningful_actions", 0)
            ),
            data_dependencies=_non_negative_int(
                value.get("data_dependencies", 0)
            ),
            control_dependencies=_non_negative_int(
                value.get("control_dependencies", 0)
            ),
            dependency_depth=_non_negative_int(
                value.get("dependency_depth", 0)
            ),
            has_state_verification=bool(
                value.get("has_state_verification", False)
            ),
            has_set_reasoning=bool(value.get("has_set_reasoning", False)),
            structural_level=str(value.get("structural_level", "unknown")),
            connected_components=components,
        )


def _non_negative_int(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError("composition count fields must be non-negative integers")
    return value


def _connected_components(
    domains: Tuple[str, ...],
    edges: Tuple[Tuple[str, str], ...],
) -> Tuple[Tuple[str, ...], ...]:
    adjacency = {domain: set() for domain in domains}
    for producer, consumer in edges:
        if producer not in adjacency or consumer not in adjacency:
            continue
        adjacency[producer].add(consumer)
        adjacency[consumer].add(producer)
    components = []
    unseen = set(adjacency)
    while unseen:
        stack = [min(unseen)]
        component = set()
        while stack:
            current = stack.pop()
            if current in component:
                continue
            component.add(current)
            unseen.discard(current)
            stack.extend(adjacency[current] - component)
        components.append(tuple(sorted(component)))
    return tuple(sorted(components))


class TaskCompositionAnalyzer:
    API_PATTERN = re.compile(
        r"^apis\.([A-Za-z_][A-Za-z0-9_]*)\."
        r"([A-Za-z_][A-Za-z0-9_]*)$"
    )

    def __init__(self, config: CompositionConfig):
        self.config = config

    @classmethod
    def from_supervision_generator_config(
        cls,
        supervision_generator_config: Dict[str, Any],
    ) -> "TaskCompositionAnalyzer":
        return cls(CompositionConfig.from_supervision_generator_config(supervision_generator_config))

    def analyze(
        self,
        action_sequence: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> CompositionAnalysis:
        if not self.config.enabled:
            return CompositionAnalysis((), (), "composition_unknown")
        try:
            tree = ast.parse(action_sequence or "")
        except SyntaxError as exc:
            return CompositionAnalysis(
                (),
                (),
                "composition_unknown",
                f"{exc.__class__.__name__}: {exc}",
            )

        visitor = _CompositionVisitor(
            support_domains=self.config.support_domains,
        )
        visitor.visit(tree)
        domains = tuple(sorted(visitor.domains))
        edges = tuple(sorted(visitor.dependency_edges))
        connected_components = _connected_components(domains, edges)
        if not domains:
            bucket = "composition_unknown"
        elif len(domains) == 1:
            bucket = "single_domain"
        elif self.config.require_cross_domain_dependency and not edges:
            bucket = "single_domain"
        elif len(domains) == 2:
            bucket = "two_domain"
        else:
            bucket = "three_or_more_domain"
        dependency_count = (
            len(visitor.data_dependency_events)
            + len(visitor.control_dependency_events)
        )
        if visitor.meaningful_actions >= 5 and dependency_count >= 2:
            structural_level = "very_hard"
        elif visitor.meaningful_actions >= 4 and dependency_count >= 2:
            structural_level = "hard"
        elif visitor.meaningful_actions:
            structural_level = "medium"
        else:
            structural_level = "unknown"
        return CompositionAnalysis(
            domains=domains,
            dependency_edges=edges,
            bucket=bucket,
            meaningful_actions=visitor.meaningful_actions,
            data_dependencies=len(visitor.data_dependency_events),
            control_dependencies=len(visitor.control_dependency_events),
            dependency_depth=visitor.max_dependency_depth,
            has_state_verification=visitor.has_state_verification,
            has_set_reasoning=visitor.has_set_reasoning,
            structural_level=structural_level,
            connected_components=connected_components,
        )


class _CompositionVisitor(ast.NodeVisitor):
    _MUTATING_METHODS = frozenset(
        {
            "add",
            "append",
            "extend",
            "insert",
            "setdefault",
            "update",
        }
    )
    _READ_PREFIXES = (
        "check",
        "count",
        "fetch",
        "find",
        "get",
        "list",
        "lookup",
        "read",
        "retrieve",
        "search",
        "show",
        "view",
    )
    _NON_BUSINESS_METHODS = frozenset(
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
    _SET_REASONING_CALLS = frozenset(
        {
            "all",
            "any",
            "filter",
            "max",
            "min",
            "set",
            "sorted",
            "sum",
        }
    )
    _SET_REASONING_METHODS = frozenset(
        {
            "difference",
            "intersection",
            "symmetric_difference",
            "union",
        }
    )
    _RESOURCE_OUTPUT_METHODS = frozenset(
        {
            "create_file",
            "download_attachment",
            "download_file",
            "save_file",
            "upload_file",
            "write_file",
        }
    )
    _RESOURCE_OUTPUT_FIELDS = frozenset(
        {
            "file_name",
            "file_path",
            "output_path",
            "path",
        }
    )
    _RESOURCE_INPUT_FIELDS = frozenset(
        {
            "attachment_file_path",
            "attachment_file_paths",
            "attachment_path",
            "attachment_paths",
            "attachments",
        }
    )

    def __init__(self, support_domains: FrozenSet[str]):
        self.support_domains = support_domains
        self.domains = set()
        self.dependency_edges = set()
        self.meaningful_actions = 0
        self.data_dependency_events = set()
        self.control_dependency_events = set()
        self.max_dependency_depth = 0
        self.has_state_verification = False
        self.has_set_reasoning = False
        self._provenance_by_name = {}
        self._depth_by_name = {}
        self._control_provenance = []
        self._mutated_domains = set()
        self._reasoning_action_events = set()
        self._resource_provenance_by_key = {}

    def visit_Assign(self, node: ast.Assign) -> None:
        provenance = self._expression_provenance(node.value)
        dependency_depth = self._expression_dependency_depth(node.value)
        for target in node.targets:
            self._assign_provenance(target, provenance, dependency_depth)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if node.value is not None:
            dependency_depth = self._expression_dependency_depth(node.value)
            self._assign_provenance(
                node.target,
                self._expression_provenance(node.value),
                dependency_depth,
            )

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        provenance = self._expression_provenance(node.target)
        provenance.update(self._expression_provenance(node.value))
        self._assign_provenance(
            node.target,
            provenance,
            max(
                self._expression_dependency_depth(node.target),
                self._expression_dependency_depth(node.value),
            ),
        )

    def visit_Expr(self, node: ast.Expr) -> None:
        self._expression_provenance(node.value)

    def visit_If(self, node: ast.If) -> None:
        control = self._expression_provenance(node.test)
        self._visit_with_control(node.body, control)
        self._visit_with_control(node.orelse, control)

    def visit_For(self, node: ast.For) -> None:
        control = self._expression_provenance(node.iter)
        self._assign_provenance(
            node.target,
            control,
            self._expression_dependency_depth(node.iter),
        )
        self._visit_with_control(node.body, control)
        self._visit_with_control(node.orelse, control)

    visit_AsyncFor = visit_For

    def visit_While(self, node: ast.While) -> None:
        control = self._expression_provenance(node.test)
        self._visit_with_control(node.body, control)
        self._visit_with_control(node.orelse, control)

    def visit_With(self, node: ast.With) -> None:
        for item in node.items:
            provenance = self._expression_provenance(item.context_expr)
            if item.optional_vars is not None:
                self._assign_provenance(
                    item.optional_vars,
                    provenance,
                    self._expression_dependency_depth(item.context_expr),
                )
        for statement in node.body:
            self.visit(statement)

    visit_AsyncWith = visit_With

    def visit_Return(self, node: ast.Return) -> None:
        if node.value is not None:
            self._expression_provenance(node.value)

    def visit_Raise(self, node: ast.Raise) -> None:
        if node.exc is not None:
            self._expression_provenance(node.exc)
        if node.cause is not None:
            self._expression_provenance(node.cause)

    def visit_Assert(self, node: ast.Assert) -> None:
        self._expression_provenance(node.test)
        if node.msg is not None:
            self._expression_provenance(node.msg)

    def visit_NamedExpr(self, node: ast.NamedExpr) -> None:
        self._assign_provenance(
            node.target,
            self._expression_provenance(node.value),
            self._expression_dependency_depth(node.value),
        )

    def _visit_with_control(
        self,
        statements: Iterable[ast.stmt],
        provenance: set[str],
    ) -> None:
        self._control_provenance.append(set(provenance))
        try:
            for statement in statements:
                self.visit(statement)
        finally:
            self._control_provenance.pop()

    def _assign_provenance(
        self,
        target: ast.AST,
        provenance: set[str],
        dependency_depth: int = 0,
    ) -> None:
        if isinstance(target, ast.Name):
            self._provenance_by_name[target.id] = set(provenance)
            self._depth_by_name[target.id] = max(0, int(dependency_depth))
        elif isinstance(target, (ast.Tuple, ast.List)):
            for element in target.elts:
                self._assign_provenance(
                    element,
                    provenance,
                    dependency_depth,
                )
        elif isinstance(target, (ast.Attribute, ast.Subscript)):
            root_name = self._root_name(target)
            if root_name is not None:
                self._provenance_by_name.setdefault(root_name, set()).update(
                    provenance
                )
                self._depth_by_name[root_name] = max(
                    self._depth_by_name.get(root_name, 0),
                    dependency_depth,
                )

    def _expression_provenance(self, node: ast.AST) -> set[str]:
        if isinstance(node, ast.Name):
            return set(self._provenance_by_name.get(node.id, set()))
        if isinstance(node, ast.Subscript):
            return self._union_provenance((node.value, node.slice))
        if isinstance(node, ast.Attribute):
            return self._expression_provenance(node.value)
        if isinstance(node, ast.Call):
            return self._call_provenance(node)
        if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            return self._union_provenance(node.elts)
        if isinstance(node, ast.Dict):
            return self._union_provenance(
                value for pair in zip(node.keys, node.values) for value in pair if value
            )
        if isinstance(node, ast.BinOp):
            if isinstance(node.op, (ast.BitAnd, ast.BitOr, ast.BitXor)):
                self.has_set_reasoning = True
            return self._union_provenance((node.left, node.right))
        if isinstance(node, ast.BoolOp):
            return self._union_provenance(node.values)
        if isinstance(node, ast.UnaryOp):
            return self._expression_provenance(node.operand)
        if isinstance(node, ast.IfExp):
            return self._if_expression_provenance(node)
        if isinstance(node, ast.Compare):
            return self._union_provenance((node.left, *node.comparators))
        if isinstance(node, ast.JoinedStr):
            return self._union_provenance(node.values)
        if isinstance(node, ast.FormattedValue):
            values = [node.value]
            if node.format_spec is not None:
                values.append(node.format_spec)
            return self._union_provenance(values)
        if isinstance(node, ast.NamedExpr):
            provenance = self._expression_provenance(node.value)
            self._assign_provenance(node.target, provenance)
            return provenance
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp)):
            self.has_set_reasoning = True
            return self._comprehension_provenance(node.elt, node.generators)
        if isinstance(node, ast.DictComp):
            self.has_set_reasoning = True
            return self._comprehension_provenance(
                (node.key, node.value),
                node.generators,
            )
        return set()

    def _call_provenance(self, node: ast.Call) -> set[str]:
        function_provenance = self._expression_provenance(node.func)
        argument_provenance = self._union_provenance(node.args)
        argument_provenance.update(
            self._union_provenance(
                keyword.value
                for keyword in node.keywords
                if keyword.value is not None
            )
        )
        provenance = function_provenance | argument_provenance
        domain = self._api_domain(node)
        if domain is None:
            self._record_set_reasoning_call(node, argument_provenance)
            self._record_mutation(node, argument_provenance)
            return provenance
        if domain in self.support_domains:
            return provenance

        method = self._api_method(node)
        if method in self._NON_BUSINESS_METHODS:
            # Authentication/setup calls do not count as business apps and
            # cannot establish a business workflow edge or pass credentials/
            # provenance into later business actions.
            return set()

        argument_provenance.update(
            self._resource_input_provenance(node)
        )
        provenance = function_provenance | argument_provenance
        self.domains.add(domain)
        control_provenance = set().union(*self._control_provenance)
        call_marker = (getattr(node, "lineno", -1), domain, method or "")
        self.data_dependency_events.update(
            (producer, domain, *call_marker)
            for producer in provenance
        )
        self.control_dependency_events.update(
            (producer, domain, *call_marker)
            for producer in control_provenance
        )
        self.dependency_edges.update(
            (producer, domain)
            for producer in provenance | control_provenance
            if producer != domain
        )
        dependency_depth = 1 + max(
            (
                self._depth_by_name.get(child.id, 0)
                for child in ast.walk(node)
                if isinstance(child, ast.Name)
                and child.id not in {"apis"}
            ),
            default=0,
        )
        self.max_dependency_depth = max(
            self.max_dependency_depth,
            dependency_depth,
        )
        self.meaningful_actions += 1
        if self._is_read_method(method):
            if domain in self._mutated_domains:
                self.has_state_verification = True
        else:
            self._mutated_domains.add(domain)
        self._record_resource_outputs(node, domain, method)
        return provenance | {domain}

    def _expression_dependency_depth(self, node: ast.AST) -> int:
        name_depth = max(
            (
                self._depth_by_name.get(child.id, 0)
                for child in ast.walk(node)
                if isinstance(child, ast.Name)
            ),
            default=0,
        )
        contains_business_call = any(
            isinstance(child, ast.Call)
            and (domain := self._api_domain(child)) is not None
            and domain not in self.support_domains
            and self._api_method(child) not in self._NON_BUSINESS_METHODS
            for child in ast.walk(node)
        )
        return name_depth + int(contains_business_call)

    def _if_expression_provenance(self, node: ast.IfExp) -> set[str]:
        control = self._expression_provenance(node.test)
        self._control_provenance.append(set(control))
        try:
            body = self._expression_provenance(node.body)
            orelse = self._expression_provenance(node.orelse)
        finally:
            self._control_provenance.pop()
        return control | body | orelse

    def _record_mutation(
        self,
        node: ast.Call,
        argument_provenance: set[str],
    ) -> None:
        function = node.func
        if (
            not isinstance(function, ast.Attribute)
            or function.attr not in self._MUTATING_METHODS
        ):
            return
        root_name = self._root_name(function.value)
        if root_name is not None:
            control_provenance = set().union(*self._control_provenance)
            self._provenance_by_name.setdefault(root_name, set()).update(
                argument_provenance | control_provenance
            )
            control_depth = max(
                (
                    self._depth_by_name.get(name, 0)
                    for name in control_provenance
                ),
                default=0,
            )
            self._depth_by_name[root_name] = max(
                self._depth_by_name.get(root_name, 0),
                control_depth,
            )

    @staticmethod
    def _root_name(node: ast.AST) -> Optional[str]:
        current = node
        while isinstance(current, (ast.Attribute, ast.Subscript)):
            current = current.value
        return current.id if isinstance(current, ast.Name) else None

    def _comprehension_provenance(
        self,
        result: ast.AST | tuple[ast.AST, ast.AST],
        generators: list[ast.comprehension],
    ) -> set[str]:
        original_provenance = self._provenance_by_name.copy()
        original_depth = self._depth_by_name.copy()
        provenance = set()
        try:
            for generator in generators:
                iterator_provenance = self._expression_provenance(generator.iter)
                provenance.update(iterator_provenance)
                self._assign_provenance(
                    generator.target,
                    iterator_provenance,
                    self._expression_dependency_depth(generator.iter),
                )
                provenance.update(self._union_provenance(generator.ifs))
            if isinstance(result, tuple):
                provenance.update(self._union_provenance(result))
            else:
                provenance.update(self._expression_provenance(result))
            return provenance
        finally:
            self._provenance_by_name = original_provenance
            self._depth_by_name = original_depth

    def _union_provenance(self, nodes: Iterable[ast.AST]) -> set[str]:
        provenance = set()
        for node in nodes:
            provenance.update(self._expression_provenance(node))
        return provenance

    def _api_domain(self, node: ast.Call) -> Optional[str]:
        function = node.func
        if not (
            isinstance(function, ast.Attribute)
            and isinstance(function.value, ast.Attribute)
            and isinstance(function.value.value, ast.Name)
            and function.value.value.id == "apis"
        ):
            return None
        match = TaskCompositionAnalyzer.API_PATTERN.fullmatch(
            f"apis.{function.value.attr}.{function.attr}"
        )
        return match.group(1).lower() if match else None

    @staticmethod
    def _api_method(node: ast.Call) -> Optional[str]:
        function = node.func
        if isinstance(function, ast.Attribute):
            return function.attr.lower()
        return None

    def _record_set_reasoning_call(
        self,
        node: ast.Call,
        argument_provenance: set[str],
    ) -> None:
        function = node.func
        is_reasoning_call = False
        if (
            isinstance(function, ast.Name)
            and function.id.lower() in self._SET_REASONING_CALLS
        ):
            is_reasoning_call = True
        elif (
            isinstance(function, ast.Attribute)
            and function.attr.lower() in self._SET_REASONING_METHODS
        ):
            is_reasoning_call = True
        if not is_reasoning_call:
            return
        self.has_set_reasoning = True
        if argument_provenance:
            marker = (
                getattr(node, "lineno", -1),
                getattr(node, "col_offset", -1),
            )
            if marker not in self._reasoning_action_events:
                self._reasoning_action_events.add(marker)
                self.meaningful_actions += 1

    def _resource_input_provenance(self, node: ast.Call) -> set[str]:
        provenance = set()
        for keyword in node.keywords:
            if (
                keyword.arg is None
                or keyword.arg.lower() not in self._RESOURCE_INPUT_FIELDS
            ):
                continue
            for key in self._literal_string_values(keyword.value):
                provenance.update(
                    self._resource_provenance_by_key.get(key, set())
                )
        return provenance

    def _record_resource_outputs(
        self,
        node: ast.Call,
        domain: str,
        method: Optional[str],
    ) -> None:
        if method not in self._RESOURCE_OUTPUT_METHODS:
            return
        for keyword in node.keywords:
            if (
                keyword.arg is None
                or keyword.arg.lower() not in self._RESOURCE_OUTPUT_FIELDS
            ):
                continue
            for key in self._literal_string_values(keyword.value):
                self._resource_provenance_by_key.setdefault(
                    key,
                    set(),
                ).add(domain)

    @staticmethod
    def _literal_string_values(node: ast.AST) -> set[str]:
        return {
            str(child.value)
            for child in ast.walk(node)
            if isinstance(child, ast.Constant)
            and isinstance(child.value, str)
            and child.value.strip()
        }

    def _is_read_method(self, method: Optional[str]) -> bool:
        return bool(method and method.startswith(self._READ_PREFIXES))
