from __future__ import annotations

import itertools
import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any, Mapping, Sequence, TypeAlias, Union

from muse.legacy.schema.task import TaskObjective
from muse.type_contracts import JsonValue


PreselectionValue: TypeAlias = Union[Any, JsonValue, TaskObjective]
PreselectionRecord: TypeAlias = dict[str, PreselectionValue]
PreselectionMapping: TypeAlias = Mapping[str, PreselectionValue]


DEFAULT_WEIGHTS = {
    "structural_level": {
        "unknown": 0.0,
        "medium": 1.0,
        "hard": 2.0,
        "very_hard": 3.0,
    },
    "meaningful_action": 0.15,
    "dependency": 0.50,
    "dependency_depth": 0.25,
    "set_reasoning": 0.50,
    "state_verification": 0.40,
    "anchor_match": 0.60,
    "rare_domain": 0.80,
    "rare_dependency_pair": 0.60,
    "source_family_repeat_penalty": 0.40,
    "confidence": 0.10,
    "query_difficulty_prior": 1.50,
}

_QUERY_PRIOR_BUCKETS = (
    "0.0-0.2",
    "0.2-0.4",
    "0.4-0.6",
    "0.6-0.8",
    "0.8-1.0",
)


def _require_bool(raw: PreselectionMapping, key: str, default: bool) -> bool:
    value = raw.get(key, default)
    if not isinstance(value, bool):
        raise ValueError(
            f"supervision_generator.candidate_preselection.{key} must be a boolean"
        )
    return value


@dataclass(frozen=True)
class CandidatePreselectionConfig:
    enabled: bool = False
    strategy: str = "structural_coverage_greedy"
    target_size: int = 256
    prefer_anchor_match: bool = True
    prefer_rare_domains: bool = True
    prefer_rare_dependency_pairs: bool = True
    source_family_diminishing_return: bool = True
    use_query_difficulty_prior: bool = False

    @classmethod
    def from_supervision_generator_config(
        cls,
        supervision_generator_config: PreselectionMapping,
    ) -> "CandidatePreselectionConfig":
        raw = (supervision_generator_config or {}).get(
            "candidate_preselection",
            {},
        )
        if raw is None:
            raw = {}
        if not isinstance(raw, Mapping):
            raise ValueError(
                "supervision_generator.candidate_preselection must be a mapping"
            )
        strategy = str(
            raw.get("strategy", "structural_coverage_greedy")
        ).strip()
        if strategy != "structural_coverage_greedy":
            raise ValueError(
                "supervision_generator.candidate_preselection.strategy must be "
                "'structural_coverage_greedy'"
            )
        target_size = raw.get("target_size", 256)
        if (
            isinstance(target_size, bool)
            or not isinstance(target_size, int)
            or target_size < 1
        ):
            raise ValueError(
                "supervision_generator.candidate_preselection.target_size must be "
                "a positive integer"
            )
        return cls(
            enabled=_require_bool(raw, "enabled", False),
            strategy=strategy,
            target_size=target_size,
            prefer_anchor_match=_require_bool(
                raw,
                "prefer_anchor_match",
                True,
            ),
            prefer_rare_domains=_require_bool(
                raw,
                "prefer_rare_domains",
                True,
            ),
            prefer_rare_dependency_pairs=_require_bool(
                raw,
                "prefer_rare_dependency_pairs",
                True,
            ),
            source_family_diminishing_return=_require_bool(
                raw,
                "source_family_diminishing_return",
                True,
            ),
            use_query_difficulty_prior=bool(
                (
                    supervision_generator_config.get("two_stage_filter", {})
                    or {}
                ).get("grounded_canonical", False)
            ),
        )


@dataclass
class PreselectionResult:
    selected: list[TaskObjective]
    diagnostics: PreselectionRecord


def _metadata(candidate: TaskObjective) -> PreselectionRecord:
    value = getattr(candidate.task, "metadata", None)
    return value if isinstance(value, dict) else {}


def _difficulty(candidate: TaskObjective) -> PreselectionRecord:
    value = _metadata(candidate).get("difficulty_features")
    return value if isinstance(value, dict) else {}


def _non_negative_number(value: PreselectionValue, default: float = 0.0) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return default
    number = float(value)
    return number if math.isfinite(number) and number >= 0 else default


def _query_prior_score(candidate: TaskObjective) -> float:
    value = _metadata(candidate).get("query_difficulty_prior", {})
    if not isinstance(value, Mapping):
        return 0.0
    return min(1.0, _non_negative_number(value.get("score")))


def _query_prior_distribution(
    candidates: Sequence[TaskObjective],
) -> PreselectionRecord:
    scores = [_query_prior_score(candidate) for candidate in candidates]
    histogram = {label: 0 for label in _QUERY_PRIOR_BUCKETS}
    for score in scores:
        bucket_index = min(4, int(score * 5))
        histogram[_QUERY_PRIOR_BUCKETS[bucket_index]] += 1
    return {
        "count": len(scores),
        "mean": sum(scores) / len(scores) if scores else 0.0,
        "min": min(scores) if scores else 0.0,
        "max": max(scores) if scores else 0.0,
        "histogram": histogram,
    }


def _domains(candidate: TaskObjective) -> tuple[str, ...]:
    raw = _difficulty(candidate).get("business_domains")
    if isinstance(raw, list):
        normalized = sorted(
            {
                str(domain).strip().lower()
                for domain in raw
                if str(domain).strip()
                and str(domain).strip().lower()
                not in {"supervisor", "api_docs"}
            }
        )
        if normalized:
            return tuple(normalized)

    source_apis = _metadata(candidate).get("source_apis", [])
    if not isinstance(source_apis, list):
        source_apis = []
    return tuple(
        sorted(
            {
                match.group(1).lower()
                for api in source_apis
                if (
                    match := re.search(
                        r"\bapis\.([A-Za-z_][A-Za-z0-9_]*)\.",
                        str(api),
                    )
                )
                and match.group(1).lower()
                not in {"supervisor", "api_docs"}
            }
        )
    )


def _dependency_pairs(candidate: TaskObjective) -> tuple[str, ...]:
    difficulty = _difficulty(candidate)
    dependency_count = (
        _non_negative_number(difficulty.get("data_dependencies"))
        + _non_negative_number(difficulty.get("control_dependencies"))
    )
    if dependency_count <= 0:
        return ()

    raw_edges = _metadata(candidate).get(
        "successful_dependency_edges",
        [],
    )
    pairs = []
    if isinstance(raw_edges, list):
        for edge in raw_edges:
            if (
                isinstance(edge, (list, tuple))
                and len(edge) == 2
                and all(str(item).strip() for item in edge)
            ):
                pairs.append(
                    f"{str(edge[0]).strip().lower()}->"
                    f"{str(edge[1]).strip().lower()}"
                )
    if pairs:
        return tuple(sorted(set(pairs)))

    domains = _domains(candidate)
    return tuple(
        f"{left}<->{right}"
        for left, right in itertools.combinations(domains, 2)
    )


def _source_family(candidate: TaskObjective) -> str:
    metadata = _metadata(candidate)
    return str(
        metadata.get("source_task_id")
        or getattr(candidate.task, "task_id", "")
    )


def _distribution(
    candidates: Sequence[TaskObjective],
) -> PreselectionRecord:
    domain_counts: Counter[str] = Counter()
    pair_counts: Counter[str] = Counter()
    source_counts: Counter[str] = Counter()
    structural_counts: Counter[str] = Counter()
    anchor_matches = 0
    for candidate in candidates:
        domains = _domains(candidate)
        domain_counts.update(domains)
        pair_counts.update(_dependency_pairs(candidate))
        source_counts[_source_family(candidate)] += 1
        level = str(
            _difficulty(candidate).get("structural_level", "unknown")
        ).strip().lower()
        structural_counts[
            level if level in {"medium", "hard", "very_hard"} else "unknown"
        ] += 1
        metadata = _metadata(candidate)
        anchor = str(
            metadata.get("coverage_anchor_domain", "")
        ).strip().lower()
        if (
            anchor
            and anchor in domains
            and bool(metadata.get("coverage_anchor_successful", False))
        ):
            anchor_matches += 1
    return {
        "candidate_count": len(candidates),
        "domain_distribution": dict(sorted(domain_counts.items())),
        "dependency_pair_distribution": dict(sorted(pair_counts.items())),
        "source_family_distribution": dict(sorted(source_counts.items())),
        "structural_level_distribution": dict(
            sorted(structural_counts.items())
        ),
        "coverage_anchor_match_count": anchor_matches,
        "query_prior_distribution": _query_prior_distribution(candidates),
    }


def summarize_candidate_distribution(
    candidates: Sequence[TaskObjective],
) -> PreselectionRecord:
    """Return environment-generic candidate coverage diagnostics."""
    return _distribution(candidates)


class StructureCoveragePreselector:
    def __init__(self, config: CandidatePreselectionConfig) -> None:
        self.config = config

    @classmethod
    def from_supervision_generator_config(
        cls,
        supervision_generator_config: PreselectionMapping,
    ) -> "StructureCoveragePreselector":
        return cls(
            CandidatePreselectionConfig.from_supervision_generator_config(
                supervision_generator_config
            )
        )

    def _base_score(self, candidate: TaskObjective) -> float:
        difficulty = _difficulty(candidate)
        level = str(
            difficulty.get("structural_level", "unknown")
        ).strip().lower()
        weights = DEFAULT_WEIGHTS
        score = weights["structural_level"].get(level, 0.0)
        score += (
            min(
                6.0,
                _non_negative_number(
                    difficulty.get("meaningful_actions")
                ),
            )
            * weights["meaningful_action"]
        )
        dependency_count = (
            _non_negative_number(difficulty.get("data_dependencies"))
            + _non_negative_number(
                difficulty.get("control_dependencies")
            )
        )
        score += min(4.0, dependency_count) * weights["dependency"]
        score += (
            min(
                4.0,
                _non_negative_number(
                    difficulty.get("dependency_depth")
                ),
            )
            * weights["dependency_depth"]
        )
        if bool(difficulty.get("has_set_reasoning", False)):
            score += weights["set_reasoning"]
        if bool(difficulty.get("has_state_verification", False)):
            score += weights["state_verification"]

        metadata = _metadata(candidate)
        anchor = str(
            metadata.get("coverage_anchor_domain", "")
        ).strip().lower()
        if (
            self.config.prefer_anchor_match
            and anchor
            and anchor in _domains(candidate)
            and bool(metadata.get("coverage_anchor_successful", False))
        ):
            score += weights["anchor_match"]

        confidence = getattr(candidate, "confidence", None)
        if confidence is None:
            confidence = metadata.get("confidence", 0.0)
        score += max(
            0.0,
            min(1.0, _non_negative_number(confidence)),
        ) * weights["confidence"]
        query_prior = metadata.get("query_difficulty_prior", {})
        if (
            self.config.use_query_difficulty_prior
            and isinstance(query_prior, Mapping)
        ):
            score += (
                min(
                    1.0,
                    _non_negative_number(query_prior.get("score")),
                )
                * weights["query_difficulty_prior"]
            )
        return score

    def _marginal_score(
        self,
        candidate: TaskObjective,
        domain_counts: Counter[str],
        pair_counts: Counter[str],
        source_counts: Counter[str],
    ) -> float:
        score = self._base_score(candidate)
        if self.config.prefer_rare_domains:
            domains = _domains(candidate)
            if domains:
                score += DEFAULT_WEIGHTS["rare_domain"] * sum(
                    1.0 / (1.0 + domain_counts[domain])
                    for domain in domains
                ) / len(domains)
        if self.config.prefer_rare_dependency_pairs:
            pairs = _dependency_pairs(candidate)
            if pairs:
                score += DEFAULT_WEIGHTS["rare_dependency_pair"] * sum(
                    1.0 / (1.0 + pair_counts[pair])
                    for pair in pairs
                ) / len(pairs)
        if self.config.source_family_diminishing_return:
            score -= (
                DEFAULT_WEIGHTS["source_family_repeat_penalty"]
                * source_counts[_source_family(candidate)]
            )
        return score

    def select(
        self,
        candidates: Sequence[TaskObjective],
        target_size: int | None = None,
    ) -> PreselectionResult:
        values = list(candidates)
        effective_target = (
            self.config.target_size
            if target_size is None
            else int(target_size)
        )
        if effective_target < 1:
            raise ValueError("candidate preselection target_size must be positive")

        if not self.config.enabled or len(values) <= effective_target:
            selected = values[:effective_target]
            return self._result(values, selected, effective_target, [])

        remaining = list(enumerate(values))
        selected = []
        selected_scores = []
        domain_counts: Counter[str] = Counter()
        pair_counts: Counter[str] = Counter()
        source_counts: Counter[str] = Counter()

        while remaining and len(selected) < effective_target:
            best_position, (original_index, candidate) = max(
                enumerate(remaining),
                key=lambda item: (
                    self._marginal_score(
                        item[1][1],
                        domain_counts,
                        pair_counts,
                        source_counts,
                    ),
                    -item[1][0],
                ),
            )
            frontier_score = _query_prior_score(candidate)
            score = self._marginal_score(
                candidate,
                domain_counts,
                pair_counts,
                source_counts,
            )
            remaining.pop(best_position)
            selected.append(candidate)
            selected_scores.append(
                {
                    "task_id": str(candidate.task.task_id),
                    "score": score,
                    "frontier_score": frontier_score,
                    "original_index": original_index,
                }
            )
            domain_counts.update(_domains(candidate))
            pair_counts.update(_dependency_pairs(candidate))
            source_counts[_source_family(candidate)] += 1

        return self._result(
            values,
            selected,
            effective_target,
            selected_scores,
        )

    def _result(
        self,
        reservoir: list[TaskObjective],
        selected: list[TaskObjective],
        target_size: int,
        selected_scores: list[PreselectionRecord],
    ) -> PreselectionResult:
        return PreselectionResult(
            selected=selected,
            diagnostics={
                "enabled": self.config.enabled,
                "strategy": self.config.strategy,
                "ranking_mode": (
                    "structural_coverage_greedy_with_query_prior"
                    if self.config.use_query_difficulty_prior
                    else "structural_coverage_greedy"
                ),
                "target_size": target_size,
                "reservoir_count": len(reservoir),
                "preselected_count": len(selected),
                "reservoir_distribution": _distribution(reservoir),
                "preselected_distribution": _distribution(selected),
                "effective_weights": DEFAULT_WEIGHTS,
                "reservoir_query_prior_distribution": (
                    _query_prior_distribution(reservoir)
                ),
                "preselected_query_prior_distribution": (
                    _query_prior_distribution(selected)
                ),
                "selected_scores": selected_scores,
            },
        )
