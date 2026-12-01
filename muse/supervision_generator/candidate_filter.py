"""Cheap, deterministic candidate filtering before environment rollouts."""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Optional, Sequence

from muse.legacy.schema.task import Task, TaskObjective


@dataclass(frozen=True)
class CandidateFilterSettings:
    dedup_threshold: float = 0.85
    enable_oracle_near_dup_filter: bool = True
    oracle_similarity_threshold: float = 0.85
    oracle_filter_scope: str = "same_seed"
    enable_static_quality_filter: bool = True
    min_ground_truth_actions: int = 3
    reject_doc_only_tasks: bool = True
    reject_single_action_queries: bool = True


@dataclass(frozen=True)
class CandidateFilterResult:
    retained: list[TaskObjective]
    rejection_counts: dict[str, int] = field(default_factory=dict)


class TaskCandidatePrefilter:
    """Apply CPU-only filters and reuse normalized query token sets."""

    def __init__(self, settings: CandidateFilterSettings) -> None:
        self.settings = settings
        self._query_tokens: dict[str, frozenset[str]] = {}
        self.tokenization_count = 0

    def query_token_set(self, query: str) -> frozenset[str]:
        key = query or ""
        cached = self._query_tokens.get(key)
        if cached is None:
            cached = frozenset(key.lower().split())
            self._query_tokens[key] = cached
            self.tokenization_count += 1
        return cached

    @staticmethod
    def jaccard_token_sets(
        first: frozenset[str] | set[str],
        second: frozenset[str] | set[str],
    ) -> float:
        if not first and not second:
            return 1.0
        union = first | second
        return len(first & second) / len(union) if union else 0.0

    def jaccard_queries(self, first: str, second: str) -> float:
        return self.jaccard_token_sets(
            self.query_token_set(first), self.query_token_set(second)
        )

    def deduplicate(self, tasks: Sequence[TaskObjective]) -> list[TaskObjective]:
        if len(tasks) <= 1:
            return list(tasks)
        ordered = sorted(
            tasks,
            key=lambda task: task.confidence or 0.0,
            reverse=True,
        )
        retained: list[TaskObjective] = []
        retained_tokens: list[frozenset[str]] = []
        for task in ordered:
            tokens = self.query_token_set(task.objective or "")
            if any(
                self.jaccard_token_sets(tokens, existing)
                >= self.settings.dedup_threshold
                for existing in retained_tokens
            ):
                continue
            retained.append(task)
            retained_tokens.append(tokens)
        return retained

    def filter_oracle_near_duplicates(
        self,
        tasks: Sequence[TaskObjective],
        oracle_tasks: Optional[Sequence[Task]],
    ) -> list[TaskObjective]:
        if not self.settings.enable_oracle_near_dup_filter or not oracle_tasks:
            return list(tasks)

        oracle_by_id: dict[str, str] = {}
        all_queries: list[str] = []
        for task in oracle_tasks:
            query = (task.query or "").strip()
            if query:
                oracle_by_id[str(task.task_id)] = query
                all_queries.append(query)
        if not all_queries:
            return list(tasks)

        retained: list[TaskObjective] = []
        threshold = float(self.settings.oracle_similarity_threshold)
        for objective in tasks:
            query = (objective.objective or "").strip()
            if not query:
                retained.append(objective)
                continue
            source_id = str(
                (objective.task.metadata or {}).get("source_task_id") or ""
            )
            references = (
                [oracle_by_id[source_id]]
                if self.settings.oracle_filter_scope == "same_seed"
                and source_id in oracle_by_id
                else ([] if self.settings.oracle_filter_scope == "same_seed" else all_queries)
            )
            if any(
                self.jaccard_queries(query, reference) >= threshold
                for reference in references
            ):
                continue
            retained.append(objective)
        return retained

    def filter_static_quality(
        self,
        tasks: Sequence[TaskObjective],
    ) -> CandidateFilterResult:
        if not self.settings.enable_static_quality_filter:
            return CandidateFilterResult(retained=list(tasks))
        counts = {
            "short_ground_truth": 0,
            "doc_only": 0,
            "single_action_query": 0,
        }
        retained: list[TaskObjective] = []
        for objective in tasks:
            query = objective.objective or ""
            ground_truth = objective.task.ground_truth or ""
            if (
                self.settings.reject_doc_only_tasks
                and self.is_doc_only_task(query, ground_truth)
            ):
                counts["doc_only"] += 1
                continue
            if self.count_ground_truth_actions(ground_truth) < self.settings.min_ground_truth_actions:
                counts["short_ground_truth"] += 1
                continue
            if (
                self.settings.reject_single_action_queries
                and self.is_single_action_query(query)
            ):
                counts["single_action_query"] += 1
                continue
            retained.append(objective)
        return CandidateFilterResult(retained=retained, rejection_counts=counts)

    @staticmethod
    def count_ground_truth_actions(ground_truth: str) -> int:
        text = (ground_truth or "").strip()
        if not text:
            return 0
        api_calls = re.findall(
            r"\b(?:apis\.)?[a-z_][a-z0-9_]*(?:\.[a-z_][a-z0-9_]*)+\s*\(",
            text,
            flags=re.IGNORECASE,
        )
        api_count = sum(
            "supervisor.complete_task" not in call.lower() for call in api_calls
        )
        separator = re.compile(
            r"\s*(?:;|->|→|\n+)\s*"
            r"|\s+\b(?:then|next|finally|afterwards|after\s+that)\b[:,]?\s*",
            flags=re.IGNORECASE,
        )
        structured_count = 0
        if separator.search(text):
            structured_count = sum(
                not re.fullmatch(
                    r"\s*(?:apis\.)?supervisor\.complete_task\s*\(.*\)\s*",
                    part,
                    flags=re.IGNORECASE | re.DOTALL,
                )
                for part in separator.split(text)
                if part.strip()
            )
        numbered_count = len(
            re.findall(r"(?:^|[;\n])\s*(?:\d+[.)]|[-*])\s+", text, re.MULTILINE)
        )
        action_prefix = re.compile(
            r"^(?:(?:\d+[.)]|[-*])\s*)?"
            r"(?:(?:and\s+)?(?:then|next|finally|afterwards|also)\s+)?"
            r"(?:accept|add|aggregate|archive|authenticate|calculate|call|check|"
            r"collect|compare|complete|create|delete|download|extract|fetch|"
            r"filter|find|forward|get|group|identify|inspect|iterate|like|list|"
            r"load|locate|log\s+in|login|mark|match|move|obtain|open|paginate|"
            r"parse|query|read|request|resolve|retrieve|save|search|select|send|"
            r"show|sort|summarize|transfer|update|upload|use|verify)\b",
            flags=re.IGNORECASE,
        )
        comma_count = sum(
            bool(action_prefix.match(part.strip().rstrip(".")))
            for part in text.split(",")
            if part.strip()
        )
        return max(api_count, structured_count, numbered_count, comma_count, 1)

    @classmethod
    def is_doc_only_task(cls, query: str, ground_truth: str) -> bool:
        text = (query + " " + ground_truth).lower()
        doc_apis = ("show_api_descriptions", "show_app_descriptions")
        if not any(api in text for api in doc_apis):
            return False
        remainder = text
        for api in doc_apis:
            remainder = remainder.replace(api, "")
        return "apis." not in remainder or cls.count_ground_truth_actions(ground_truth) <= 1

    @staticmethod
    def is_single_action_query(query: str) -> bool:
        normalized = " ".join((query or "").strip().lower().split())
        if not normalized:
            return False
        first_word = normalized.split(" ", 1)[0].strip("?:!.,")
        if first_word not in {"check", "show", "list"}:
            return False
        return not any(
            marker in normalized
            for marker in (" and ", " then ", " if ", " after ", " before ", ",")
        )
