from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Dict, Iterable, Optional, Sequence, Tuple

from muse.supervision_generator.task_composition import (
    CompositionConfig,
    TaskCompositionAnalyzer,
)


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
_CODE_FENCE_PATTERN = re.compile(
    r"```(?:python|py)?[ \t]*\r?\n([\s\S]*?)```",
    flags=re.IGNORECASE,
)
_JSON_FENCE_PATTERN = re.compile(
    r"```(?:json)?[ \t]*\r?\n([\s\S]*?)```",
    flags=re.IGNORECASE,
)
_SENSITIVE_KEY_PATTERN = re.compile(
    r"(?i)(?:access[_-]?token|api[_-]?key|authorization|card[_-]?"
    r"number|cvv(?:[_-]?number)?|password|secret|street[_-]?address)"
)
_SENSITIVE_PAIR_PATTERN = re.compile(
    r"""(?ix)
    (
        ["']?
        (?:access[_-]?token|api[_-]?key|authorization|card[_-]?number|
           cvv(?:[_-]?number)?|password|secret|street[_-]?address)
        ["']?\s*[:=]\s*
    )
    (?:
        ["'][^"']*["']
        |
        [^\s,}\]]+
    )
    """
)
_LONG_DIGIT_PATTERN = re.compile(r"\b\d{6,}\b")


@dataclass(frozen=True)
class WorkflowAction:
    code: str
    observation: str
    apis: Tuple[str, ...]


@dataclass(frozen=True)
class SuccessfulWorkflowEvidence:
    successful_actions: Tuple[WorkflowAction, ...]
    business_actions: Tuple[WorkflowAction, ...]
    support_actions: Tuple[WorkflowAction, ...]
    failed_actions: Tuple[WorkflowAction, ...]
    business_domains: Tuple[str, ...]
    dependency_edges: Tuple[Tuple[str, str], ...]
    connected_components: Tuple[Tuple[str, ...], ...]
    observed_apis: Tuple[str, ...]
    composition_parse_error: Optional[str] = None

    @property
    def has_business_workflow(self) -> bool:
        return bool(
            self.business_actions
            and self.business_domains
            and self.composition_parse_error is None
        )

    def to_prompt_text(self) -> str:
        lines = ["## Verified Successful Workflow Evidence"]
        if self.support_actions:
            support_apis = sorted(
                {api for action in self.support_actions for api in action.apis}
            )
            lines.append(
                "Support APIs used for setup only: " + ", ".join(support_apis)
            )
        for index, action in enumerate(self.business_actions, 1):
            lines.append(f"\n### Business action {index}")
            lines.append(action.code.strip())
            observation = " ".join(action.observation.strip().split())
            if observation:
                lines.append("Verified output: " + observation[:600])
        if self.dependency_edges:
            lines.append("\nVerified cross-app dependency edges:")
            lines.extend(
                f"- {producer} -> {consumer}"
                for producer, consumer in self.dependency_edges
            )
        if self.connected_components:
            lines.append(
                "\nConnected business components (generate each candidate "
                "from exactly one component):"
            )
            lines.extend(
                f"- component {index}: {', '.join(component)}"
                for index, component in enumerate(
                    self.connected_components, start=1
                )
            )
        return "\n".join(lines)


class SuccessfulWorkflowExtractor:
    def __init__(self) -> None:
        self._composition = TaskCompositionAnalyzer(
            CompositionConfig(
                enabled=True,
                support_domains=_SUPPORT_DOMAINS,
                require_cross_domain_dependency=True,
            )
        )

    @staticmethod
    def _is_failure(observation: str) -> bool:
        return bool(
            re.search(
                r"traceback\s*\(|execution failed|\bexception\b|"
                r"\b(?:type|value|runtime|key|attribute|validation)error\b|"
                r"[\"']success[\"']\s*:\s*false",
                observation or "",
                flags=re.IGNORECASE,
            )
        )

    @staticmethod
    def _api_names(code: str) -> Tuple[str, ...]:
        seen = set()
        names = []
        for match in _API_PATTERN.finditer(code or ""):
            name = match.group(0)
            if name not in seen:
                seen.add(name)
                names.append(name)
        return tuple(names)

    @staticmethod
    def _extract_python_code(content: str) -> str:
        text = str(content or "").strip()
        fenced = [
            match.group(1).strip()
            for match in _CODE_FENCE_PATTERN.finditer(text)
            if match.group(1).strip()
        ]
        return "\n".join(fenced) if fenced else text

    @classmethod
    def _summarize_observation(cls, observation: str) -> str:
        text = str(observation or "").strip()
        if not text:
            return ""
        fenced = [
            match.group(1).strip()
            for match in _JSON_FENCE_PATTERN.finditer(text)
            if match.group(1).strip()
        ]
        candidate = fenced[0] if fenced else re.sub(
            r"^\s*output\s*:\s*",
            "",
            text,
            count=1,
            flags=re.IGNORECASE,
        ).strip()
        try:
            payload = json.loads(candidate)
        except (TypeError, ValueError):
            redacted = _SENSITIVE_PAIR_PATTERN.sub(r"\1<redacted>", candidate)
            redacted = _LONG_DIGIT_PATTERN.sub("<redacted-number>", redacted)
            return " ".join(redacted.split())[:240]
        schema = cls._value_schema(payload)
        return json.dumps(
            schema,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )[:360]

    @classmethod
    def _value_schema(cls, value: Any, depth: int = 0) -> Any:
        if depth >= 4:
            return "<nested>"
        if isinstance(value, dict):
            return {
                str(key): (
                    "<redacted>"
                    if _SENSITIVE_KEY_PATTERN.search(str(key))
                    else cls._value_schema(item, depth + 1)
                )
                for key, item in list(value.items())[:30]
            }
        if isinstance(value, list):
            return (
                [cls._value_schema(value[0], depth + 1)]
                if value
                else []
            )
        if value is None:
            return "null"
        if isinstance(value, bool):
            return "boolean"
        if isinstance(value, (int, float)):
            return "number"
        if isinstance(value, str):
            return "string"
        return type(value).__name__

    @staticmethod
    def _is_business_api(api_name: str) -> bool:
        _, domain, method = api_name.split(".", 2)
        return domain not in _SUPPORT_DOMAINS and method not in _SUPPORT_METHODS

    def extract(
        self,
        messages: Sequence[Dict[str, Any]] | Iterable[Dict[str, Any]],
    ) -> SuccessfulWorkflowEvidence:
        if hasattr(messages, "steps"):
            messages = getattr(messages, "steps")
        source = [message for message in messages if isinstance(message, dict)]
        successful = []
        business = []
        support = []
        failed = []
        observed = []
        seen_apis = set()
        for index, message in enumerate(source):
            if str(message.get("role", "")).lower() != "assistant":
                continue
            code = self._extract_python_code(
                str(message.get("content", "") or "")
            )
            apis = self._api_names(code)
            if not apis:
                continue
            observation = ""
            for following in source[index + 1 :]:
                role = str(following.get("role", "")).lower()
                if role == "assistant":
                    break
                if role == "user":
                    observation = str(following.get("content", "") or "")
                    break
            action = WorkflowAction(
                code,
                self._summarize_observation(observation),
                apis,
            )
            if not observation or self._is_failure(observation):
                failed.append(action)
                continue
            successful.append(action)
            for api_name in apis:
                if api_name not in seen_apis:
                    seen_apis.add(api_name)
                    observed.append(api_name)
            if any(self._is_business_api(api_name) for api_name in apis):
                business.append(action)
            else:
                support.append(action)

        business_code = "\n".join(action.code for action in business)
        analysis = self._composition.analyze(business_code)
        return SuccessfulWorkflowEvidence(
            successful_actions=tuple(successful),
            business_actions=tuple(business),
            support_actions=tuple(support),
            failed_actions=tuple(failed),
            business_domains=analysis.domains,
            dependency_edges=analysis.dependency_edges,
            connected_components=analysis.connected_components,
            observed_apis=tuple(observed),
            composition_parse_error=analysis.parse_error,
        )
