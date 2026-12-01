"""Deterministic, quota-aware selection for validated supervision_generation tasks."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Sequence, TypeAlias, Union

from muse.legacy.schema.task import Task, TaskObjective
from muse.supervision_generator.task_composition import (
    CompositionAnalysis,
    TaskCompositionAnalyzer,
)
from muse.type_contracts import JsonValue


TaskPoolValue: TypeAlias = Union[
    Any,
    JsonValue,
    Task,
    TaskObjective,
    CompositionAnalysis,
]
TaskPoolRecord: TypeAlias = Dict[str, TaskPoolValue]
TaskPoolMapping: TypeAlias = Mapping[str, TaskPoolValue]


_LEGACY_DIFFICULTY_ORDER = ("hard", "medium", "challenge")
_CHOICE_DIFFICULTY_ORDER = ("regular", "challenge")
_COMPOSITION_ORDER = (
    "single_domain",
    "two_domain",
    "three_or_more_domain",
)


@dataclass(frozen=True)
class TaskSelectionConfig:
    uncertainty_penalty: float
    max_tasks_per_source_family: int
    difficulty_ratios: Dict[str, float]
    composition_ratios: Dict[str, float]
    guided_score_min: float
    guided_score_mean_min: float
    free_score_min: float
    free_score_max: float
    min_learnability_gap: float
    max_learnability_gap: float
    hard_free_score_boundary: float
    challenge_guided_mean_min: float
    challenge_gap_min: float
    outcome_judge_method: str
    challenge_free_best_min: float
    direct_frontier_metric: str
    direct_guided_success_rate_min: float
    direct_regular_free_success_rate_min: float
    direct_regular_free_success_rate_max: float
    direct_challenge_partial_score_min: float
    transfer_quality_soft_ranking: bool

    @property
    def direct_success_rate_enabled(self) -> bool:
        return bool(
            self.outcome_judge_method == "direct"
            and self.direct_frontier_metric == "success_rate"
        )

    @property
    def difficulty_order(self) -> tuple[str, ...]:
        return (
            _CHOICE_DIFFICULTY_ORDER
            if (
                self.outcome_judge_method == "choice_logits"
                or self.direct_success_rate_enabled
            )
            else _LEGACY_DIFFICULTY_ORDER
        )

    def validate(self) -> None:
        if not math.isfinite(self.uncertainty_penalty) or self.uncertainty_penalty < 0.0:
            raise ValueError(
                "free_score_uncertainty_penalty must be a non-negative number"
            )
        if self.max_tasks_per_source_family <= 0:
            raise ValueError("max_tasks_per_source_family must be positive")
        if self.outcome_judge_method not in {"direct", "choice_logits"}:
            raise ValueError(
                "outcome_judge.method must be direct or choice_logits"
            )
        if self.direct_frontier_metric not in {"score", "success_rate"}:
            raise ValueError(
                "direct_frontier_metric must be score or success_rate"
            )
        if not _in_unit_interval(self.direct_guided_success_rate_min):
            raise ValueError(
                "direct_guided_success_rate_min must be in [0, 1]"
            )
        if not (
            0.0
            <= self.direct_regular_free_success_rate_min
            <= self.direct_regular_free_success_rate_max
            <= 1.0
        ):
            raise ValueError(
                "direct_regular_free_success_rate interval must satisfy "
                "0 <= min <= max <= 1"
            )
        if not _in_unit_interval(self.direct_challenge_partial_score_min):
            raise ValueError(
                "direct_challenge_partial_score_min must be in [0, 1]"
            )
        if not _in_unit_interval(self.challenge_free_best_min):
            raise ValueError("challenge_free_best_min must be in [0, 1]")
        for name, value in {
            "guided_score_min": self.guided_score_min,
            "guided_score_mean_min": self.guided_score_mean_min,
            "free_score_min": self.free_score_min,
            "free_score_max": self.free_score_max,
            "challenge_guided_mean_min": self.challenge_guided_mean_min,
            "challenge_gap_min": self.challenge_gap_min,
        }.items():
            if not _in_unit_interval(value):
                raise ValueError(f"{name} must be in [0, 1]")
        if self.free_score_min > self.free_score_max:
            raise ValueError(
                "free_score_min must be less than or equal to free_score_max"
            )
        if (
            self.outcome_judge_method != "choice_logits"
            and not self.free_score_min
            <= self.hard_free_score_boundary
            <= self.free_score_max
        ):
            raise ValueError(
                "hard_free_score_boundary must lie inside the configured "
                "free score interval"
            )
        if not -1.0 <= self.min_learnability_gap <= 1.0:
            raise ValueError("min_learnability_gap must be in [-1, 1]")
        if not self.min_learnability_gap <= self.max_learnability_gap <= 1.0:
            raise ValueError(
                "max_learnability_gap must satisfy "
                "min_learnability_gap <= max_learnability_gap <= 1"
            )
        _validate_ratios(
            self.difficulty_ratios,
            self.difficulty_order,
            "task_selection frontier ratios",
        )
        _validate_ratios(
            self.composition_ratios,
            _COMPOSITION_ORDER,
            "task_composition ratios "
            "(single_domain_ratio, two_domain_ratio, "
            "three_or_more_domain_ratio)",
        )

    @classmethod
    def from_supervision_generator_config(
        cls,
        supervision_generator_config: TaskPoolRecord,
    ) -> "TaskSelectionConfig":
        if supervision_generator_config is None:
            supervision_generator_config = {}
        if not isinstance(supervision_generator_config, Mapping):
            raise ValueError("supervision_generator_config must be a mapping")
        selection = _section(supervision_generator_config, "task_selection")
        composition = _section(supervision_generator_config, "task_composition")
        two_stage = _section(supervision_generator_config, "two_stage_filter")
        outcome_judge = _section(supervision_generator_config, "outcome_judge")
        outcome_judge_method = str(
            outcome_judge.get("method", "direct")
        ).strip().lower()
        direct_frontier_metric = str(
            selection.get("direct_frontier_metric", "score")
        ).strip().lower()
        if (
            outcome_judge_method == "choice_logits"
            or (
                outcome_judge_method == "direct"
                and direct_frontier_metric == "success_rate"
            )
        ):
            challenge_ratio = _number(selection, "challenge_ratio", 0.20)
            regular_ratio = _number(
                selection,
                "regular_ratio",
                1.0 - challenge_ratio,
            )
            difficulty_ratios = {
                "regular": regular_ratio,
                "challenge": challenge_ratio,
            }
        else:
            difficulty_ratios = {
                "hard": _number(selection, "hard_frontier_ratio", 0.50),
                "medium": _number(selection, "medium_frontier_ratio", 0.30),
                "challenge": _number(selection, "challenge_ratio", 0.20),
            }
        config = cls(
            uncertainty_penalty=_number(
                selection,
                "free_score_uncertainty_penalty",
                0.25,
            ),
            max_tasks_per_source_family=_positive_int(
                selection,
                "max_tasks_per_source_family",
                3,
            ),
            difficulty_ratios=difficulty_ratios,
            composition_ratios={
                "single_domain": _number(
                    composition,
                    "single_domain_ratio",
                    0.25,
                ),
                "two_domain": _number(composition, "two_domain_ratio", 0.60),
                "three_or_more_domain": _number(
                    composition,
                    "three_or_more_domain_ratio",
                    0.15,
                ),
            },
            guided_score_min=_number(
                two_stage,
                "guided_score_min",
                0.85,
            ),
            guided_score_mean_min=_number(
                two_stage,
                "guided_score_mean_min",
                0.75,
            ),
            free_score_min=_number(
                two_stage,
                "free_score_min",
                0.10,
            ),
            free_score_max=_number(
                two_stage,
                "free_score_max",
                0.70,
            ),
            min_learnability_gap=_number(
                two_stage,
                "min_learnability_gap",
                0.20,
            ),
            max_learnability_gap=_number(
                two_stage,
                "max_learnability_gap",
                1.0,
            ),
            hard_free_score_boundary=_number(
                selection,
                "hard_free_score_boundary",
                0.40,
            ),
            challenge_guided_mean_min=_number(
                selection,
                "challenge_guided_mean_min",
                0.90,
            ),
            challenge_gap_min=_number(selection, "challenge_gap_min", 0.80),
            outcome_judge_method=outcome_judge_method,
            challenge_free_best_min=_number(
                outcome_judge,
                "challenge_free_best_min",
                0.10,
            ),
            direct_frontier_metric=direct_frontier_metric,
            direct_guided_success_rate_min=_number(
                selection,
                "direct_guided_success_rate_min",
                1.0,
            ),
            direct_regular_free_success_rate_min=_number(
                selection,
                "direct_regular_free_success_rate_min",
                0.0,
            ),
            direct_regular_free_success_rate_max=_number(
                selection,
                "direct_regular_free_success_rate_max",
                1.0,
            ),
            direct_challenge_partial_score_min=_number(
                selection,
                "direct_challenge_partial_score_min",
                0.0,
            ),
            transfer_quality_soft_ranking=_boolean(
                selection,
                "transfer_quality_soft_ranking",
                False,
            ),
        )
        config.validate()
        return config


@dataclass
class PoolSelectionResult:
    selected: List[TaskObjective]
    diagnostics: TaskPoolRecord


@dataclass(frozen=True)
class _PreparedCandidate:
    objective: TaskObjective
    task_id: str
    selection_priority: float
    transfer_quality_score: float
    free_soft_score_mean: float
    guided_score_mean: float
    confidence: float
    difficulty_bucket: str
    composition_analysis: CompositionAnalysis
    source_family: str
    candidate_origin: str


class TaskPoolSelector:
    def __init__(
        self,
        config: TaskSelectionConfig,
        composition_analyzer: TaskCompositionAnalyzer,
    ):
        self.config = config
        self.composition_analyzer = composition_analyzer

    @classmethod
    def from_supervision_generator_config(
        cls,
        supervision_generator_config: TaskPoolRecord,
    ) -> "TaskPoolSelector":
        return cls(
            config=TaskSelectionConfig.from_supervision_generator_config(supervision_generator_config),
            composition_analyzer=TaskCompositionAnalyzer.from_supervision_generator_config(
                supervision_generator_config
            ),
        )

    def select(
        self,
        candidates: Sequence[TaskObjective],
        target_size: int,
        refresh_seed: int,
    ) -> PoolSelectionResult:
        if target_size <= 0 or not candidates:
            return PoolSelectionResult(
                selected=[],
                diagnostics=self._empty_diagnostics(target_size, refresh_seed),
            )
        prepared, rejection_distribution = (
            self._prepare_candidates_with_rejections(candidates)
        )
        prepared.sort(key=self._selection_sort_key)
        difficulty_slots = self._largest_remainder(
            target_size,
            self.config.difficulty_ratios,
        )
        composition_slots = self._largest_remainder(
            target_size,
            self.config.composition_ratios,
        )
        selected = self._select_grid_with_fallback(
            prepared=prepared,
            target_size=target_size,
            difficulty_slots=difficulty_slots,
            composition_slots=composition_slots,
            refresh_seed=refresh_seed,
        )
        self._annotate_selection(selected)
        return PoolSelectionResult(
            selected=[item.objective for item in selected],
            diagnostics=self._build_diagnostics(
                prepared=prepared,
                selected=selected,
                target_size=target_size,
                refresh_seed=refresh_seed,
                rejection_distribution=rejection_distribution,
            ),
        )

    def _prepare_candidates(
        self,
        candidates: Sequence[TaskObjective],
    ) -> List[_PreparedCandidate]:
        prepared, _ = self._prepare_candidates_with_rejections(candidates)
        return prepared

    def _prepare_candidates_with_rejections(
        self,
        candidates: Sequence[TaskObjective],
    ) -> tuple[List[_PreparedCandidate], Dict[str, int]]:
        prepared = []
        rejection_counts: Counter[str] = Counter()
        for objective in candidates:
            task = getattr(objective, "task", None)
            metadata = getattr(task, "metadata", None)
            task_id = getattr(task, "task_id", None)
            if not isinstance(metadata, dict) or not isinstance(task_id, str) or not task_id:
                rejection_counts["invalid_task_shape"] += 1
                continue
            candidate_origin = metadata.get("candidate_origin")
            if candidate_origin not in {"new", "previous"}:
                rejection_counts["invalid_candidate_origin"] += 1
                continue
            if (
                metadata.get("quality_pipeline_branch") == "grounded_canonical"
                and self._canonical_quality_ineligible(metadata)
            ):
                rejection_counts["canonical_quality_ineligible"] += 1
                continue
            metrics = _candidate_metrics(objective, metadata)
            if metrics is None:
                rejection_counts["missing_frontier_metadata"] += 1
                continue
            free_mean, free_std, gap, guided_best, guided_mean, confidence = metrics
            free_soft_score_mean = _finite_number(
                metadata.get("free_soft_score_mean"),
            )
            difficulty_bucket = self._difficulty_bucket(
                metadata,
                free_mean,
                gap,
                guided_best,
                guided_mean,
            )
            if difficulty_bucket is None:
                rejection_counts["frontier_ineligible"] += 1
                continue
            analysis = self._composition_analysis(task, metadata)
            metadata["composition"] = analysis.to_metadata()
            transfer_quality_score, transfer_quality_reasons = (
                self._transfer_quality(metadata, analysis)
            )
            metadata["transfer_quality_score"] = transfer_quality_score
            metadata["transfer_quality_reasons"] = transfer_quality_reasons
            source_family = metadata.get("source_task_id") or task_id
            prepared.append(
                _PreparedCandidate(
                    objective=objective,
                    task_id=task_id,
                    selection_priority=(
                        gap
                        if self.config.direct_success_rate_enabled
                        else gap
                        - self.config.uncertainty_penalty * free_std
                    ),
                    transfer_quality_score=transfer_quality_score,
                    free_soft_score_mean=free_soft_score_mean,
                    guided_score_mean=guided_mean,
                    confidence=confidence,
                    difficulty_bucket=difficulty_bucket,
                    composition_analysis=analysis,
                    source_family=str(source_family),
                    candidate_origin=str(candidate_origin),
                )
            )
        return prepared, dict(sorted(rejection_counts.items()))

    @staticmethod
    def _canonical_quality_ineligible(metadata: TaskPoolMapping) -> bool:
        if (
            metadata.get("canonical_quality_policy")
            == "business_contract_authority"
        ):
            return bool(
                metadata.get("canonical_query_alignment_accepted")
                is not True
                or metadata.get("canonical_contract_source_accepted")
                is not True
                or metadata.get("canonical_contract_coverage_accepted")
                is not True
                or metadata.get("canonical_quality_accepted") is not True
            )
        return bool(
            metadata.get("canonical_query_alignment_accepted") is False
            or metadata.get("canonical_intent_preservation_accepted")
            is False
            or metadata.get("canonical_quality_accepted") is False
        )

    def _composition_analysis(
        self,
        task: Task,
        metadata: TaskPoolRecord,
    ) -> CompositionAnalysis:
        payload = metadata.get("composition")
        if (
            isinstance(payload, dict)
            and payload.get("scheme") == "appworld_structural"
        ):
            try:
                return CompositionAnalysis.from_metadata(payload)
            except (TypeError, ValueError):
                pass
        return self.composition_analyzer.analyze(
            str(getattr(task, "ground_truth", "") or ""),
            metadata,
        )

    def _difficulty_bucket(
        self,
        metadata: TaskPoolRecord,
        free_mean: float,
        gap: float,
        guided_best: float,
        guided_mean: float,
    ) -> str | None:
        if not (
            self.config.min_learnability_gap
            <= gap
            <= self.config.max_learnability_gap
        ):
            return None
        if self.config.direct_success_rate_enabled:
            return self._direct_success_rate_bucket(metadata)
        if guided_best < self.config.guided_score_min:
            return None
        free_scores = metadata.get("free_scores")
        if not isinstance(free_scores, (list, tuple)):
            return None
        if 0.0 <= free_mean < self.config.free_score_min:
            free_best = max(
                (_finite_number(value) for value in free_scores),
                default=0.0,
            )
            progress = (
                free_best >= self.config.challenge_free_best_min
                if self.config.outcome_judge_method == "choice_logits"
                else free_best > 0.0
            )
            if (
                guided_mean >= self.config.challenge_guided_mean_min
                and gap >= self.config.challenge_gap_min
                and progress
            ):
                return "challenge"
            return None
        if (
            not self.config.free_score_min
            <= free_mean
            <= self.config.free_score_max
            or guided_mean < self.config.guided_score_mean_min
        ):
            return None
        if self.config.outcome_judge_method == "choice_logits":
            return "regular"
        return (
            "hard"
            if free_mean < self.config.hard_free_score_boundary
            else "medium"
        )

    def _direct_success_rate_bucket(
        self,
        metadata: TaskPoolRecord,
    ) -> str | None:
        """Recheck Direct success-rate eligibility after TaskFilter."""
        if metadata.get("frontier_metric") != "success_rate":
            return None
        guided_rate = _finite_number(metadata.get("guided_success_rate"))
        free_rate = _finite_number(metadata.get("free_success_rate"))
        free_success_count = _finite_number(
            metadata.get("free_success_count")
        )
        guided_expected = _finite_number(
            metadata.get("guided_expected_rollout_count")
        )
        guided_observed = _finite_number(
            metadata.get("guided_observed_rollout_count")
        )
        free_expected = _finite_number(
            metadata.get("free_expected_rollout_count")
        )
        free_observed = _finite_number(
            metadata.get("free_observed_rollout_count")
        )
        free_best = _finite_number(metadata.get("free_score_best"))
        if not math.isfinite(free_best):
            free_scores = metadata.get("free_scores")
            if isinstance(free_scores, (list, tuple)):
                free_best = max(
                    (_finite_number(value) for value in free_scores),
                    default=float("-inf"),
                )
            else:
                free_best = float("-inf")
        if (
            guided_expected <= 0
            or free_expected <= 0
            or guided_observed != guided_expected
            or free_observed != free_expected
            or guided_rate < self.config.direct_guided_success_rate_min
        ):
            return None
        if (
            self.config.direct_regular_free_success_rate_min - 1e-9
            <= free_rate
            <= self.config.direct_regular_free_success_rate_max + 1e-9
        ):
            return "regular"
        if (
            free_success_count == 0
            and free_best
            >= self.config.direct_challenge_partial_score_min
        ):
            return "challenge"
        return None

    def _selection_sort_key(
        self,
        item: _PreparedCandidate,
    ) -> tuple[float, float, float, float, float, str]:
        return (
            -item.selection_priority,
            -item.transfer_quality_score,
            -item.free_soft_score_mean,
            -item.guided_score_mean,
            -item.confidence,
            item.task_id,
        )

    def _transfer_quality(
        self,
        metadata: TaskPoolMapping,
        analysis: CompositionAnalysis,
    ) -> tuple[float, List[str]]:
        """Return a non-blocking transfer preference for equally learnable tasks."""
        if not self.config.transfer_quality_soft_ranking:
            return 0.0, []

        score = 0.0
        reasons: List[str] = []
        dependency_edges = metadata.get("successful_dependency_edges", [])
        if (
            isinstance(dependency_edges, Sequence)
            and not isinstance(dependency_edges, str)
            and dependency_edges
        ):
            score += 2.0
            reasons.append("successful_cross_app_dependency")

        domains = metadata.get("successful_business_domains", [])
        if isinstance(domains, Sequence) and not isinstance(domains, str):
            distinct_domains = {
                str(domain) for domain in domains if str(domain)
            }
            if 2 <= len(distinct_domains) <= 3:
                score += 1.0
                reasons.append("focused_multi_app_subgraph")

        if 3 <= int(analysis.meaningful_actions) <= 6:
            score += 1.0
            reasons.append("compact_business_action_chain")
        return score, reasons

    @staticmethod
    def _largest_remainder(total: int, ratios: Mapping[str, float]) -> Dict[str, int]:
        exact = {name: total * ratio for name, ratio in ratios.items()}
        slots = {name: math.floor(value) for name, value in exact.items()}
        remaining = total - sum(slots.values())
        order = {name: index for index, name in enumerate(ratios)}
        for name in sorted(
            ratios,
            key=lambda key: (-(exact[key] - slots[key]), order[key]),
        )[:remaining]:
            slots[name] += 1
        return slots

    def _select_grid_with_fallback(
        self,
        prepared: List[_PreparedCandidate],
        target_size: int,
        difficulty_slots: Dict[str, int],
        composition_slots: Dict[str, int],
        refresh_seed: int,
    ) -> List[_PreparedCandidate]:
        del refresh_seed
        selected: List[_PreparedCandidate] = []
        selected_ids = set()
        source_counts: Counter[str] = Counter()
        grid_slots = self._grid_slots(difficulty_slots, composition_slots)
        by_cell: Dict[tuple[str, str], List[_PreparedCandidate]] = defaultdict(list)
        for item in prepared:
            bucket = item.composition_analysis.bucket
            if bucket in _COMPOSITION_ORDER:
                by_cell[(item.difficulty_bucket, bucket)].append(item)

        cell_counts: Counter[tuple[str, str]] = Counter()
        cells = [
            (difficulty, composition)
            for difficulty in self.config.difficulty_order
            for composition in _COMPOSITION_ORDER
        ]
        while len(selected) < target_size:
            progressed = False
            for cell in cells:
                difficulty, composition = cell
                if cell_counts[cell] >= grid_slots[difficulty][composition]:
                    continue
                item = self._next_selectable(
                    by_cell[cell],
                    selected_ids,
                    source_counts,
                )
                if item is None:
                    continue
                selected.append(item)
                selected_ids.add(item.task_id)
                source_counts[item.source_family] += 1
                cell_counts[cell] += 1
                progressed = True
                if len(selected) >= target_size:
                    break
            if not progressed:
                break

        for difficulty in self.config.difficulty_order:
            while (
                len(selected) < target_size
                and sum(item.difficulty_bucket == difficulty for item in selected)
                < difficulty_slots[difficulty]
            ):
                item = self._next_selectable(
                    [entry for entry in prepared if entry.difficulty_bucket == difficulty],
                    selected_ids,
                    source_counts,
                )
                if item is None:
                    break
                selected.append(item)
                selected_ids.add(item.task_id)
                source_counts[item.source_family] += 1

        while len(selected) < target_size:
            item = self._next_selectable(
                prepared,
                selected_ids,
                source_counts,
            )
            if item is None:
                break
            selected.append(item)
            selected_ids.add(item.task_id)
            source_counts[item.source_family] += 1
        return selected

    def _grid_slots(
        self,
        difficulty_slots: Mapping[str, int],
        composition_slots: Mapping[str, int],
    ) -> Dict[str, Dict[str, int]]:
        slots = {
            difficulty: {
                composition: math.floor(
                    difficulty_slots[difficulty]
                    * self.config.composition_ratios[composition]
                )
                for composition in _COMPOSITION_ORDER
            }
            for difficulty in self.config.difficulty_order
        }
        row_remaining = {
            difficulty: difficulty_slots[difficulty]
            - sum(slots[difficulty].values())
            for difficulty in self.config.difficulty_order
        }
        column_remaining = {
            composition: composition_slots[composition]
            - sum(
                slots[difficulty][composition]
                for difficulty in self.config.difficulty_order
            )
            for composition in _COMPOSITION_ORDER
        }
        difficulty_order = {
            name: index
            for index, name in enumerate(self.config.difficulty_order)
        }
        composition_order = {
            name: index for index, name in enumerate(_COMPOSITION_ORDER)
        }
        while any(row_remaining.values()):
            available = [
                (difficulty, composition)
                for difficulty in self.config.difficulty_order
                for composition in _COMPOSITION_ORDER
                if row_remaining[difficulty] > 0 and column_remaining[composition] > 0
            ]
            if not available:
                raise ValueError("difficulty and composition quotas are incompatible")
            difficulty, composition = max(
                available,
                key=lambda cell: (
                    difficulty_slots[cell[0]]
                    * self.config.composition_ratios[cell[1]]
                    - math.floor(
                        difficulty_slots[cell[0]]
                        * self.config.composition_ratios[cell[1]]
                    ),
                    -difficulty_order[cell[0]],
                    -composition_order[cell[1]],
                ),
            )
            slots[difficulty][composition] += 1
            row_remaining[difficulty] -= 1
            column_remaining[composition] -= 1
        return slots

    def _next_selectable(
        self,
        candidates: Sequence[_PreparedCandidate],
        selected_ids: set[str],
        source_counts: Counter[str],
    ) -> _PreparedCandidate | None:
        for item in candidates:
            if item.task_id in selected_ids:
                continue
            if source_counts[item.source_family] >= self.config.max_tasks_per_source_family:
                continue
            return item
        return None

    @staticmethod
    def _annotate_selection(selected: Sequence[_PreparedCandidate]) -> None:
        for rank, item in enumerate(selected, start=1):
            metadata = item.objective.task.metadata
            metadata.update(
                {
                    "selection_rank": rank,
                    "selection_priority": item.selection_priority,
                    "transfer_quality_score": item.transfer_quality_score,
                    "difficulty_bucket": item.difficulty_bucket,
                    "composition_bucket": item.composition_analysis.bucket,
                    "composition_domains": list(item.composition_analysis.domains),
                    "composition_dependency_edges": [
                        list(edge)
                        for edge in item.composition_analysis.dependency_edges
                    ],
                    "source_family": item.source_family,
                }
            )

    def _build_diagnostics(
        self,
        prepared: Sequence[_PreparedCandidate],
        selected: Sequence[_PreparedCandidate],
        target_size: int,
        refresh_seed: int,
        rejection_distribution: Mapping[str, int],
    ) -> TaskPoolRecord:
        difficulty_slots = self._largest_remainder(
            target_size,
            self.config.difficulty_ratios,
        )
        composition_slots = self._largest_remainder(
            target_size,
            self.config.composition_ratios,
        )
        difficulty_distribution = _distribution(
            item.difficulty_bucket for item in selected
        )
        composition_distribution = _distribution(
            item.composition_analysis.bucket for item in selected
        )
        return {
            "requested": target_size,
            "selected": len(selected),
            "eligible": len(prepared),
            "refresh_seed": refresh_seed,
            "quota_slots": {
                "difficulty": difficulty_slots,
                "composition": composition_slots,
            },
            "quota_fill": {
                "difficulty": {
                    name: difficulty_distribution.get(name, 0)
                    for name in self.config.difficulty_order
                },
                "composition": {
                    name: composition_distribution.get(name, 0)
                    for name in _COMPOSITION_ORDER
                },
            },
            "source_distribution": _distribution(
                item.source_family for item in selected
            ),
            "origin_distribution": _distribution(
                item.candidate_origin for item in selected
            ),
            "difficulty_distribution": difficulty_distribution,
            "composition_distribution": composition_distribution,
            "rejection_distribution": dict(rejection_distribution),
        }

    def _empty_diagnostics(
        self,
        target_size: int,
        refresh_seed: int,
    ) -> TaskPoolRecord:
        difficulty = {
            name: 0 for name in self.config.difficulty_order
        }
        composition = {name: 0 for name in _COMPOSITION_ORDER}
        return {
            "requested": max(0, target_size),
            "selected": 0,
            "eligible": 0,
            "refresh_seed": refresh_seed,
            "quota_slots": {
                "difficulty": dict(difficulty),
                "composition": dict(composition),
            },
            "quota_fill": {
                "difficulty": dict(difficulty),
                "composition": dict(composition),
            },
            "source_distribution": {},
            "origin_distribution": {},
            "difficulty_distribution": {},
            "composition_distribution": {},
        }


def _section(config: TaskPoolMapping, name: str) -> TaskPoolRecord:
    value = config.get(name, {})
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping")
    return dict(value)


def _number(section: TaskPoolMapping, name: str, default: float) -> float:
    value = section.get(name, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return value


def _positive_int(section: TaskPoolMapping, name: str, default: int) -> int:
    value = section.get(name, default)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be a positive integer")
    return value


def _boolean(
    section: TaskPoolMapping,
    name: str,
    default: bool,
) -> bool:
    value = section.get(name, default)
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a boolean")
    return value


def _in_unit_interval(value: float) -> bool:
    return math.isfinite(value) and 0.0 <= value <= 1.0


def _validate_ratios(
    ratios: Mapping[str, float],
    expected_order: Sequence[str],
    label: str,
) -> None:
    if tuple(ratios) != tuple(expected_order):
        raise ValueError(f"{label} must use the configured keys")
    if any(not math.isfinite(value) or value < 0.0 for value in ratios.values()):
        raise ValueError(f"{label} must be non-negative")
    if not math.isclose(sum(ratios.values()), 1.0, abs_tol=1e-9):
        raise ValueError(f"{label} must sum to 1.0")


def _candidate_metrics(
    objective: TaskObjective,
    metadata: TaskPoolMapping,
) -> tuple[float, float, float, float, float, float] | None:
    values = (
        metadata.get("free_score_mean"),
        metadata.get("free_score_std"),
        metadata.get("learnability_gap"),
        metadata.get(
            "guided_outcome_score_best",
            metadata.get("guided_score_best"),
        ),
        metadata.get(
            "guided_outcome_mean",
            metadata.get("guided_score_mean"),
        ),
    )
    if any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in values):
        return None
    confidence = getattr(objective, "confidence", None)
    if confidence is None and metadata.get("candidate_origin") == "previous":
        confidence = 0.0
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
        return None
    numeric_values = tuple(float(value) for value in (*values, confidence))
    if not all(math.isfinite(value) for value in numeric_values):
        return None
    return numeric_values


def _finite_number(value: TaskPoolValue) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return float("-inf")
    value = float(value)
    return value if math.isfinite(value) else float("-inf")


def _distribution(values: Union[Sequence[str], TaskPoolValue]) -> Dict[str, int]:
    counts = Counter(values)
    return dict(sorted(counts.items()))
