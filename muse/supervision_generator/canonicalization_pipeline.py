"""Canonical query and guided-closure stages for supervision generation."""

from __future__ import annotations

import json
import unicodedata
from dataclasses import dataclass
from typing import Callable, Dict, List, Mapping, Optional, Tuple, Union

from loguru import logger

from muse.legacy.schema.task import Task, TaskObjective
from muse.supervision_generator.batch_judge import (
    BatchJudgeRunner,
    JudgeRequest,
    JudgeResult,
)
from muse.supervision_generator.canonical_identity import (
    build_synthetic_task_id,
    canonical_query_hash,
    normalize_canonical_query,
)
from muse.supervision_generator.outcome_choice_judge import OutcomeChoiceResult
from muse.supervision_generator.supervision_generation_quality_config import (
    JudgeBatchingConfig,
)


ValidationValue = Union[
    object,
    None,
    bool,
    int,
    float,
    str,
    Task,
    TaskObjective,
    JudgeResult,
    OutcomeChoiceResult,
]
StageOperation = Callable[..., object]


@dataclass(frozen=True)
class CanonicalizedCandidate:
    objective: TaskObjective
    generation_task_id: str
    diagnostic: Dict[str, ValidationValue]


@dataclass(frozen=True)
class CanonicalizationSettings:
    canonical_query_alignment_min_score: float = 0.0
    canonical_query_enabled: bool = False
    canonical_guided_closure_enabled: bool = False
    grounded_canonical: bool = False


@dataclass(frozen=True)
class CanonicalizationOperations:
    sampling_params_factory: StageOperation
    build_business_contract_messages: StageOperation
    build_canonical_contract_audit_messages: StageOperation
    build_isolated_goal_messages: StageOperation
    build_grounded_outcome_alignment_messages: StageOperation
    canonical_replay_summary: StageOperation
    detect_query_leakage: StageOperation
    fallback_business_contract: StageOperation
    judge_batching_config: Callable[[], JudgeBatchingConfig]
    missing_contract_business_bindings: StageOperation
    parse_business_contract: StageOperation
    parse_canonical_contract_audit: StageOperation
    parse_canonical_outcome_alignment: StageOperation
    parse_isolated_canonical_goal: StageOperation
    record_judge_batch_metrics: StageOperation
    render_contract_template: StageOperation
    runtime_observation_literals: StageOperation
    sanitize_business_contract: StageOperation
    unverified_business_literals: StageOperation
    grounded_hard_query_leakage_reasons: StageOperation
    build_canonical_outcome_alignment_messages: StageOperation
    build_canonical_query_rewrite_messages: StageOperation
    hard_query_leakage_reasons: StageOperation
    parse_canonical_query_result: StageOperation
    build_canonical_closure_evidence: StageOperation
    build_canonical_guided_closure_messages: StageOperation
    canonical_alignment_hard_semantic_defects: StageOperation
    find_sensitive_values: StageOperation
    ground_truth_from_cleaned_trajectory: StageOperation
    hardcoded_replay_output_literals: StageOperation
    parse_canonical_guided_closure: StageOperation
    redact_values: StageOperation
    required_rewrite_apis: StageOperation
    undefined_ground_truth_names: StageOperation
    validate_rewritten_reference: StageOperation


class CanonicalizationPipeline:
    """Own canonicalization algorithms without a TaskFilter back-reference."""

    def __init__(
        self,
        settings: CanonicalizationSettings,
        operations: CanonicalizationOperations,
    ) -> None:
        self.canonical_query_alignment_min_score = (
            settings.canonical_query_alignment_min_score
        )
        self.canonical_query_enabled = settings.canonical_query_enabled
        self.canonical_guided_closure_enabled = (
            settings.canonical_guided_closure_enabled
        )
        self.grounded_canonical = settings.grounded_canonical
        self._sampling_params_factory = operations.sampling_params_factory
        self._build_business_contract_messages = operations.build_business_contract_messages
        self._build_canonical_contract_audit_messages = operations.build_canonical_contract_audit_messages
        self._build_isolated_goal_messages = operations.build_isolated_goal_messages
        self._build_grounded_outcome_alignment_messages = operations.build_grounded_outcome_alignment_messages
        self._canonical_replay_summary = operations.canonical_replay_summary
        self._detect_query_leakage = operations.detect_query_leakage
        self._fallback_business_contract = operations.fallback_business_contract
        self._judge_batching_config = operations.judge_batching_config
        self._missing_contract_business_bindings = operations.missing_contract_business_bindings
        self._parse_business_contract = operations.parse_business_contract
        self._parse_canonical_contract_audit = operations.parse_canonical_contract_audit
        self._parse_canonical_outcome_alignment = operations.parse_canonical_outcome_alignment
        self._parse_isolated_canonical_goal = operations.parse_isolated_canonical_goal
        self._record_judge_batch_metrics = operations.record_judge_batch_metrics
        self._render_contract_template = operations.render_contract_template
        self._runtime_observation_literals = operations.runtime_observation_literals
        self._sanitize_business_contract = operations.sanitize_business_contract
        self._unverified_business_literals = operations.unverified_business_literals
        self._grounded_hard_query_leakage_reasons = operations.grounded_hard_query_leakage_reasons
        self._build_canonical_outcome_alignment_messages = operations.build_canonical_outcome_alignment_messages
        self._build_canonical_query_rewrite_messages = operations.build_canonical_query_rewrite_messages
        self._hard_query_leakage_reasons = operations.hard_query_leakage_reasons
        self._parse_canonical_query_result = operations.parse_canonical_query_result
        self._build_canonical_closure_evidence = operations.build_canonical_closure_evidence
        self._build_canonical_guided_closure_messages = operations.build_canonical_guided_closure_messages
        self._canonical_alignment_hard_semantic_defects = operations.canonical_alignment_hard_semantic_defects
        self._find_sensitive_values = operations.find_sensitive_values
        self._ground_truth_from_cleaned_trajectory = operations.ground_truth_from_cleaned_trajectory
        self._hardcoded_replay_output_literals = operations.hardcoded_replay_output_literals
        self._parse_canonical_guided_closure = operations.parse_canonical_guided_closure
        self._redact_values = operations.redact_values
        self._required_rewrite_apis = operations.required_rewrite_apis
        self._undefined_ground_truth_names = operations.undefined_ground_truth_names
        self._validate_rewritten_reference = operations.validate_rewritten_reference

    @staticmethod
    def _normalize_ground_truth_identity(ground_truth: str) -> str:
        normalized = unicodedata.normalize("NFKC", str(ground_truth or ""))
        return normalized.replace("\r\n", "\n").replace("\r", "\n").strip()

    def _resolve_canonical_identity_collisions(
        self,
        candidates: List[CanonicalizedCandidate],
        diagnostics_by_id: Dict[str, Dict[str, ValidationValue]],
    ) -> List[TaskObjective]:
        grouped: Dict[str, List[CanonicalizedCandidate]] = {}
        for candidate in candidates:
            canonical_id = str(candidate.objective.task.task_id)
            grouped.setdefault(canonical_id, []).append(candidate)

        retained: List[TaskObjective] = []
        merged_count = 0
        conflict_group_count = 0
        for canonical_id, group in grouped.items():
            ground_truth_identities = {
                self._normalize_ground_truth_identity(
                    item.objective.task.ground_truth or ""
                )
                for item in group
            }
            if len(ground_truth_identities) > 1:
                generation_task_ids = [
                    item.generation_task_id for item in group
                ]
                diagnostics_by_id.pop(canonical_id, None)
                for item in group:
                    metadata = dict(item.objective.task.metadata or {})
                    metadata["generation_task_id"] = (
                        item.generation_task_id
                    )
                    metadata["canonical_identity_conflict_id"] = (
                        canonical_id
                    )
                    metadata["canonical_identity_conflict_task_ids"] = (
                        generation_task_ids
                    )
                    item.objective.task.metadata = metadata
                    item.diagnostic["generation_task_id"] = (
                        item.generation_task_id
                    )
                    item.diagnostic["failure_stage"] = (
                        "canonical_identity_conflict"
                    )
                    item.diagnostic["canonical_identity_conflict_id"] = (
                        canonical_id
                    )
                    item.diagnostic[
                        "canonical_identity_conflict_task_ids"
                    ] = generation_task_ids
                    diagnostics_by_id[item.generation_task_id] = (
                        item.diagnostic
                    )
                conflict_group_count += 1
                continue
            primary = group[0]
            merged = group[1:]
            merged_task_ids = [item.generation_task_id for item in merged]
            merged_diagnostics = [
                {
                    **dict(item.diagnostic),
                    "generation_task_id": item.generation_task_id,
                }
                for item in merged
            ]
            metadata = dict(primary.objective.task.metadata or {})
            metadata["generation_task_id"] = primary.generation_task_id
            metadata["canonical_identity_merged_task_ids"] = merged_task_ids
            metadata["canonical_identity_merged_diagnostics"] = (
                merged_diagnostics
            )
            primary.objective.task.metadata = metadata
            primary.diagnostic["generation_task_id"] = (
                primary.generation_task_id
            )
            primary.diagnostic["canonical_identity_merged_task_ids"] = (
                merged_task_ids
            )
            primary.diagnostic[
                "canonical_identity_merged_diagnostics"
            ] = merged_diagnostics
            diagnostics_by_id.pop(canonical_id, None)
            for item in group:
                diagnostics_by_id.pop(item.generation_task_id, None)
            diagnostics_by_id[canonical_id] = primary.diagnostic
            retained.append(primary.objective)
            merged_count += len(merged)

        if merged_count:
            logger.info(
                "[TaskFilter-TwoStage] Canonical identity merged "
                f"{merged_count} equivalent candidate(s)"
            )
        if conflict_group_count:
            logger.warning(
                "[TaskFilter-TwoStage] Canonical identity rejected "
                f"{conflict_group_count} conflicting group(s)"
            )
        return retained

    def canonicalize_isolated_goals(
        self,
        tasks: List[TaskObjective],
        diagnostics_by_id: Dict[str, Dict[str, ValidationValue]],
        batch_inference_fn: Callable,
    ) -> List[TaskObjective]:
        """Build V2 canonical queries through an isolated business contract."""
        if not tasks:
            return []
        batching = self._judge_batching_config()
        contexts: Dict[str, Dict[str, ValidationValue]] = {}
        contract_requests: List[JudgeRequest] = []
        for objective in tasks:
            task = objective.task
            task_id = str(task.task_id)
            metadata = dict(task.metadata or {})
            original_query = str(
                metadata.get("generation_original_query")
                or metadata.get("original_query")
                or task.query
                or ""
            )
            raw_evidence = (
                metadata.get("reference_rewrite_evidence")
                or diagnostics_by_id.get(task_id, {}).get(
                    "query_replay_evidence"
                )
                or {}
            )
            evidence = (
                raw_evidence if isinstance(raw_evidence, dict) else {}
            )
            replay_summary = self._canonical_replay_summary(evidence)
            contexts[task_id] = {
                "objective": objective,
                "original_query": original_query,
                "replay_summary": replay_summary,
                "runtime_literals": self._runtime_observation_literals(
                    evidence
                ),
            }
            contract_requests.append(
                JudgeRequest(
                    request_id=task_id,
                    messages=self._build_business_contract_messages(
                        original_query,
                        str(task.ground_truth or ""),
                        replay_summary,
                    ),
                    parser=self._parse_business_contract,
                )
            )

        contract_runner = BatchJudgeRunner(
            batch_inference_fn,
            min_batch_size=batching.min_batch_size,
            oom_backoff=batching.oom_backoff,
        )
        contract_results = contract_runner.run(
            contract_requests,
            sampling_params=self._sampling_params_factory(
                temperature=0.0,
                max_tokens=512,
                stop=["<|im_end|>"],
            ),
            batch_size=(
                batching.rewrite_batch_size if batching.enabled else 1
            ),
            enable_thinking=False,
            progress_desc="SG Query Contract",
        )
        self._record_judge_batch_metrics(
            "canonical_business_contract",
            contract_runner.metrics_snapshot(),
        )

        contracts: Dict[str, Dict[str, ValidationValue]] = {}
        goal_requests: List[JudgeRequest] = []
        for result in contract_results:
            context = contexts[result.request_id]
            objective = context["objective"]
            contract = (
                dict(result.parsed)
                if isinstance(result.parsed, dict)
                else self._fallback_business_contract(objective)
            )
            contract = self._sanitize_business_contract(
                contract,
                forbidden_runtime_literals=context["runtime_literals"],
                original_query=context["original_query"],
            )
            contracts[result.request_id] = contract
            record = diagnostics_by_id.setdefault(
                result.request_id,
                {"task_id": result.request_id},
            )
            record["business_contract"] = contract
            record["business_contract_fallback_reason"] = result.error
            goal_requests.append(
                JudgeRequest(
                    request_id=result.request_id,
                    messages=self._build_isolated_goal_messages(contract),
                    parser=self._parse_isolated_canonical_goal,
                )
            )

        goal_runner = BatchJudgeRunner(
            batch_inference_fn,
            min_batch_size=batching.min_batch_size,
            oom_backoff=batching.oom_backoff,
        )
        goal_results = goal_runner.run(
            goal_requests,
            sampling_params=self._sampling_params_factory(
                temperature=0.0,
                max_tokens=256,
                stop=["<|im_end|>"],
            ),
            batch_size=(
                batching.rewrite_batch_size if batching.enabled else 1
            ),
            enable_thinking=False,
            progress_desc="SG Query Rewrite",
        )
        self._record_judge_batch_metrics(
            "isolated_canonical_goal",
            goal_runner.metrics_snapshot(),
        )

        rendered: Dict[str, Dict[str, ValidationValue]] = {}
        alignment_requests: List[JudgeRequest] = []
        contract_audit_requests: List[JudgeRequest] = []

        for result in goal_results:
            old_task_id = result.request_id
            context = contexts[old_task_id]
            contract = contracts[old_task_id]
            record = diagnostics_by_id.setdefault(
                old_task_id,
                {"task_id": old_task_id},
            )
            canonical_source = "isolated_goal"
            fallback_reason = result.error
            if isinstance(result.parsed, dict):
                canonical_query = str(result.parsed["canonical_query"])
                hard_reasons = (
                    self._grounded_hard_query_leakage_reasons(
                        self._detect_query_leakage(canonical_query)
                    )
                )
                unverified_literals = self._unverified_business_literals(
                    canonical_query,
                    context["original_query"],
                    context["runtime_literals"],
                )
                if hard_reasons or unverified_literals:
                    canonical_query = str(
                        result.parsed["conservative_query"]
                    )
                    canonical_source = "isolated_conservative_goal"
                    fallback_reason = ",".join(
                        hard_reasons
                        + [
                            "unverified_business_literal"
                            for _ in unverified_literals[:1]
                        ]
                    )
                conservative_hard_reasons = (
                    self._grounded_hard_query_leakage_reasons(
                        self._detect_query_leakage(canonical_query)
                    )
                )
                conservative_unverified_literals = (
                    self._unverified_business_literals(
                        canonical_query,
                        context["original_query"],
                        context["runtime_literals"],
                    )
                )
                if (
                    conservative_hard_reasons
                    or conservative_unverified_literals
                ):
                    canonical_query = self._render_contract_template(
                        contract
                    )
                    canonical_source = "compact_contract_fallback"
                    fallback_reason = ",".join(
                        conservative_hard_reasons
                        + [
                            "unverified_business_literal"
                            for _ in conservative_unverified_literals[:1]
                        ]
                    )
            else:
                canonical_query = self._render_contract_template(contract)
                canonical_source = "compact_contract_fallback"

            missing_bindings = self._missing_contract_business_bindings(
                contract,
                canonical_query,
            )
            if missing_bindings:
                canonical_query = self._render_contract_template(contract)
                canonical_source = "compact_contract_fallback"
                fallback_reason = "missing_explicit_business_binding"
                missing_bindings = (
                    self._missing_contract_business_bindings(
                        contract,
                        canonical_query,
                    )
                )
            record["canonical_query_missing_user_bindings"] = (
                missing_bindings
            )
            rendered[old_task_id] = {
                "canonical_query": canonical_query,
                "canonical_source": canonical_source,
                "fallback_reason": fallback_reason,
            }
            objective = context["objective"]
            alignment_requests.append(
                JudgeRequest(
                    request_id=old_task_id,
                    messages=(
                        self._build_grounded_outcome_alignment_messages(
                        canonical_query,
                        str(objective.task.ground_truth or ""),
                        context["replay_summary"],
                        )
                    ),
                    parser=self._parse_canonical_outcome_alignment,
                )
            )
            contract_audit_requests.append(
                JudgeRequest(
                    request_id=old_task_id,
                    messages=self._build_canonical_contract_audit_messages(
                        context["original_query"],
                        contract,
                        canonical_query,
                    ),
                    parser=self._parse_canonical_contract_audit,
                )
            )

        alignment_runner = BatchJudgeRunner(
            batch_inference_fn,
            min_batch_size=batching.min_batch_size,
            oom_backoff=batching.oom_backoff,
        )
        alignment_results = alignment_runner.run(
            alignment_requests,
            sampling_params=self._sampling_params_factory(
                temperature=0.0,
                max_tokens=512,
                stop=["<|im_end|>"],
            ),
            batch_size=(
                batching.alignment_batch_size
                if batching.enabled
                else 1
            ),
            enable_thinking=False,
            progress_desc="SG Query Alignment",
        )
        self._record_judge_batch_metrics(
            "isolated_canonical_goal_alignment",
            alignment_runner.metrics_snapshot(),
        )
        alignments = {
            result.request_id: result for result in alignment_results
        }
        contract_audit_runner = BatchJudgeRunner(
            batch_inference_fn,
            min_batch_size=batching.min_batch_size,
            oom_backoff=batching.oom_backoff,
        )
        contract_audit_results = contract_audit_runner.run(
            contract_audit_requests,
            sampling_params=self._sampling_params_factory(
                temperature=0.0,
                max_tokens=512,
                stop=["<|im_end|>"],
            ),
            batch_size=(
                batching.alignment_batch_size
                if batching.enabled
                else 1
            ),
            enable_thinking=False,
            progress_desc="SG Contract Check",
        )
        self._record_judge_batch_metrics(
            "isolated_canonical_contract_audit",
            contract_audit_runner.metrics_snapshot(),
        )
        contract_audits = {
            result.request_id: result for result in contract_audit_results
        }

        accepted_candidates: List[CanonicalizedCandidate] = []
        for old_task_id, candidate in rendered.items():
            context = contexts[old_task_id]
            objective = context["objective"]
            task = objective.task
            contract = contracts[old_task_id]
            canonical_query = str(candidate["canonical_query"])
            canonical_source = str(candidate["canonical_source"])
            fallback_reason = candidate["fallback_reason"]
            record = diagnostics_by_id.setdefault(
                old_task_id,
                {"task_id": old_task_id},
            )
            alignment_result = alignments.get(old_task_id)
            alignment = (
                alignment_result.parsed
                if alignment_result is not None
                and isinstance(alignment_result.parsed, dict)
                else None
            )
            alignment_ok = bool(
                alignment
                and alignment["aligned"]
                and float(alignment["score"])
                >= self.canonical_query_alignment_min_score
            )
            contract_audit_result = contract_audits.get(old_task_id)
            contract_audit = (
                contract_audit_result.parsed
                if contract_audit_result is not None
                and isinstance(contract_audit_result.parsed, dict)
                else None
            )
            contract_source_ok = bool(
                contract_audit
                and contract_audit["contract_source_aligned"]
                and float(contract_audit["contract_source_score"])
                >= self.canonical_query_alignment_min_score
            )
            contract_coverage_ok = bool(
                contract_audit
                and contract_audit["canonical_contract_aligned"]
                and float(contract_audit["canonical_contract_score"])
                >= self.canonical_query_alignment_min_score
            )
            missing_bindings = list(
                record.get("canonical_query_missing_user_bindings", [])
            )
            hard_leakage_reasons = self._grounded_hard_query_leakage_reasons(
                self._detect_query_leakage(canonical_query)
            )
            quality_rejection_reasons: List[str] = []
            if not alignment_ok:
                quality_rejection_reasons.append(
                    "outcome_alignment_failed"
                )
            if not contract_source_ok:
                quality_rejection_reasons.append(
                    "business_contract_source_incomplete"
                )
            if not contract_coverage_ok:
                quality_rejection_reasons.append(
                    "canonical_contract_coverage_failed"
                )
            if missing_bindings:
                quality_rejection_reasons.append(
                    "missing_explicit_business_bindings"
                )
            if hard_leakage_reasons:
                quality_rejection_reasons.append(
                    "residual_hard_leakage"
                )
            canonical_quality_accepted = not quality_rejection_reasons
            record["canonical_query_alignment"] = alignment
            record["canonical_query_alignment_error"] = (
                alignment_result.error
                if alignment_result is not None
                else "missing_alignment_result"
            )
            record["canonical_contract_audit"] = contract_audit
            record["canonical_contract_audit_error"] = (
                contract_audit_result.error
                if contract_audit_result is not None
                else "missing_contract_audit_result"
            )
            record["canonical_query_alignment_accepted"] = alignment_ok
            record["canonical_contract_source_accepted"] = (
                contract_source_ok
            )
            record["canonical_contract_coverage_accepted"] = (
                contract_coverage_ok
            )
            record["canonical_query_hard_leakage_reasons"] = list(
                hard_leakage_reasons
            )
            record["canonical_quality_accepted"] = (
                canonical_quality_accepted
            )
            record["canonical_quality_rejection_reasons"] = list(
                quality_rejection_reasons
            )

            metadata = dict(task.metadata or {})
            original_query = context["original_query"]
            metadata.update(
                {
                    "original_query": original_query,
                    "canonical_query": canonical_query,
                    "canonicalization_applied": True,
                    "query_rewritten": (
                        normalize_canonical_query(canonical_query)
                        != normalize_canonical_query(original_query)
                    ),
                    "business_contract": contract,
                    "canonical_query_source": canonical_source,
                    "canonical_query_fallback_reason": fallback_reason,
                    "canonical_query_alignment": alignment,
                    "canonical_query_alignment_accepted": alignment_ok,
                    "canonical_contract_audit": contract_audit,
                    "canonical_contract_source_accepted": (
                        contract_source_ok
                    ),
                    "canonical_contract_coverage_accepted": (
                        contract_coverage_ok
                    ),
                    "canonical_query_hard_leakage_reasons": list(
                        hard_leakage_reasons
                    ),
                    "canonical_quality_accepted": (
                        canonical_quality_accepted
                    ),
                    "canonical_quality_rejection_reasons": list(
                        quality_rejection_reasons
                    ),
                    "canonical_quality_policy": (
                        "business_contract_authority"
                    ),
                    "quality_pipeline_branch": "grounded_canonical",
                }
            )
            task.query = canonical_query
            source_task_id = str(
                metadata.get("source_task_id") or old_task_id
            )
            new_task_id = build_synthetic_task_id(
                source_task_id,
                canonical_query,
            )
            metadata["canonical_query_hash"] = canonical_query_hash(
                canonical_query
            )
            metadata["generation_task_id"] = old_task_id
            task.task_id = new_task_id
            task.metadata = metadata
            record.update(
                {
                    "task_id": new_task_id,
                    "generation_original_query": original_query,
                    "query": canonical_query,
                    "ground_truth": str(task.ground_truth or ""),
                    "canonical_query": canonical_query,
                    "business_contract": contract,
                    "canonical_query_source": canonical_source,
                    "canonical_query_fallback_reason": fallback_reason,
                    "canonical_contract_audit": contract_audit,
                    "canonical_contract_source_accepted": (
                        contract_source_ok
                    ),
                    "canonical_contract_coverage_accepted": (
                        contract_coverage_ok
                    ),
                    "canonical_quality_policy": (
                        "business_contract_authority"
                    ),
                    "quality_pipeline_branch": "grounded_canonical",
                }
            )
            if canonical_quality_accepted:
                accepted_candidates.append(
                    CanonicalizedCandidate(
                        objective=objective,
                        generation_task_id=old_task_id,
                        diagnostic=record,
                    )
                )
            else:
                record["failure_stage"] = "canonical_quality_rejected"
                diagnostics_by_id.pop(old_task_id, None)
                diagnostics_by_id[new_task_id] = record
        return self._resolve_canonical_identity_collisions(
            accepted_candidates,
            diagnostics_by_id,
        )

    def canonicalize_post_rewrite_queries(
        self,
        tasks: List[TaskObjective],
        diagnostics_by_id: Dict[str, Dict[str, ValidationValue]],
        batch_inference_fn: Callable,
    ) -> List[TaskObjective]:
        """Build canonical outcome queries only after canonical GT exists."""
        if not self.canonical_query_enabled or not tasks:
            return list(tasks)

        rewrite_requests: List[JudgeRequest] = []
        context_by_id: Dict[str, Dict[str, ValidationValue]] = {}

        def parse_rewrite(raw_text: str) -> Dict[str, ValidationValue]:
            parsed, error = self._parse_canonical_query_result(raw_text)
            if parsed is None:
                raise ValueError(error or "invalid_canonical_rewrite")
            return parsed

        for objective in tasks:
            task = objective.task
            task_id = str(task.task_id)
            metadata = dict(task.metadata or {})
            original_query = str(
                metadata.get("generation_original_query")
                or metadata.get("original_query")
                or task.query
                or ""
            )
            generation_gt = str(
                metadata.get("generation_original_ground_truth")
                or metadata.get("original_ground_truth")
                or ""
            )
            canonical_gt = str(task.ground_truth or "")
            diagnostic_record = diagnostics_by_id.get(task_id, {})
            raw_evidence = (
                metadata.get("reference_rewrite_evidence")
                or diagnostic_record.get("query_replay_evidence")
                or {}
            )
            evidence = (
                raw_evidence if isinstance(raw_evidence, dict) else {}
            )
            replay_summary = self._canonical_replay_summary(evidence)
            leakage = self._detect_query_leakage(original_query)
            metadata["generation_original_query"] = original_query
            metadata["generation_original_ground_truth"] = generation_gt
            task.metadata = metadata
            context_by_id[task_id] = {
                "objective": objective,
                "original_query": original_query,
                "canonical_ground_truth": canonical_gt,
                "replay_summary": replay_summary,
            }
            rewrite_requests.append(
                JudgeRequest(
                    request_id=task_id,
                    messages=self._build_canonical_query_rewrite_messages(
                        original_query,
                        canonical_gt,
                        list(leakage["reasons"]),
                        generation_original_ground_truth=generation_gt,
                        replay_evidence=replay_summary,
                    ),
                    parser=parse_rewrite,
                )
            )

        batching = self._judge_batching_config()
        rewrite_runner = BatchJudgeRunner(
            batch_inference_fn,
            min_batch_size=batching.min_batch_size,
            oom_backoff=batching.oom_backoff,
        )
        rewrite_results = rewrite_runner.run(
            rewrite_requests,
            sampling_params=self._sampling_params_factory(
                temperature=0.0,
                max_tokens=512,
                stop=["<|im_end|>"],
            ),
            batch_size=(
                batching.rewrite_batch_size if batching.enabled else 1
            ),
            enable_thinking=False,
            progress_desc="SG Query Rewrite",
        )
        self._record_judge_batch_metrics(
            "canonical_query_rewrite",
            rewrite_runner.metrics_snapshot(),
        )

        alignment_requests: List[JudgeRequest] = []
        parsed_rewrites: Dict[str, Dict[str, ValidationValue]] = {}
        for result in rewrite_results:
            context = context_by_id[result.request_id]
            objective = context["objective"]
            record = diagnostics_by_id.setdefault(
                result.request_id,
                {"task_id": result.request_id},
            )
            record["generation_original_query"] = context["original_query"]
            record["generation_original_ground_truth"] = str(
                (objective.task.metadata or {}).get(
                    "generation_original_ground_truth", ""
                )
            )
            record["canonical_query_raw_output"] = result.raw_output
            if not isinstance(result.parsed, dict):
                record["failure_stage"] = "canonical_alignment"
                record["canonical_query_rejection_reason"] = (
                    "canonical_query_rewrite_"
                    + str(result.error or "invalid_output")
                )
                continue
            parsed = result.parsed
            canonical_query = str(parsed["canonical_query"])
            static_leakage = self._detect_query_leakage(canonical_query)
            hard_leakage_reasons = self._hard_query_leakage_reasons(
                static_leakage
            )
            record["canonical_query"] = canonical_query
            record["query_leakage_reasons"] = list(
                static_leakage["reasons"]
            )
            record["query_hard_leakage_reasons"] = list(
                hard_leakage_reasons
            )
            if hard_leakage_reasons:
                record["canonical_query"] = canonical_query
                record["failure_stage"] = "canonical_leakage"
                record["canonical_query_rejection_reason"] = (
                    "canonical_query_residual_leakage"
                )
                continue
            parsed_rewrites[result.request_id] = parsed
            alignment_requests.append(
                JudgeRequest(
                    request_id=result.request_id,
                    messages=self._build_canonical_outcome_alignment_messages(
                        context["original_query"],
                        canonical_query,
                        context["canonical_ground_truth"],
                        context["replay_summary"],
                    ),
                    parser=self._parse_canonical_outcome_alignment,
                )
            )

        if not alignment_requests:
            return []
        alignment_runner = BatchJudgeRunner(
            batch_inference_fn,
            min_batch_size=batching.min_batch_size,
            oom_backoff=batching.oom_backoff,
        )
        alignment_results = alignment_runner.run(
            alignment_requests,
            sampling_params=self._sampling_params_factory(
                temperature=0.0,
                max_tokens=512,
                stop=["<|im_end|>"],
            ),
            batch_size=(
                batching.alignment_batch_size if batching.enabled else 1
            ),
            enable_thinking=False,
            progress_desc="SG Query Alignment",
        )
        self._record_judge_batch_metrics(
            "canonical_query_alignment",
            alignment_runner.metrics_snapshot(),
        )

        accepted_candidates: List[CanonicalizedCandidate] = []
        for result in alignment_results:
            old_task_id = result.request_id
            context = context_by_id[old_task_id]
            objective = context["objective"]
            task = objective.task
            parsed_rewrite = parsed_rewrites[old_task_id]
            canonical_query = str(parsed_rewrite["canonical_query"])
            record = diagnostics_by_id.setdefault(
                old_task_id,
                {"task_id": old_task_id},
            )
            record["canonical_query_alignment_raw_output"] = (
                result.raw_output
            )
            if not isinstance(result.parsed, dict):
                record["failure_stage"] = "canonical_alignment"
                record["canonical_query_rejection_reason"] = (
                    "canonical_query_alignment_"
                    + str(result.error or "invalid_output")
                )
                continue
            alignment = result.parsed
            record["canonical_query_alignment"] = dict(alignment)
            if (
                not alignment["aligned"]
                or float(alignment["score"])
                < self.canonical_query_alignment_min_score
            ):
                record["failure_stage"] = (
                    "canonical_leakage"
                    if alignment["residual_procedural_leakage"]
                    else "canonical_alignment"
                )
                record["canonical_query_rejection_reason"] = (
                    "canonical_query_not_aligned"
                )
                continue

            metadata = dict(task.metadata or {})
            original_query = context["original_query"]
            rewritten = (
                normalize_canonical_query(canonical_query)
                != normalize_canonical_query(original_query)
            )
            metadata.update(
                {
                    "original_query": original_query,
                    "original_ground_truth": str(
                        metadata.get("generation_original_ground_truth", "")
                    ),
                    "canonical_query": canonical_query,
                    "canonical_query_raw_output": record[
                        "canonical_query_raw_output"
                    ],
                    "canonicalization_applied": True,
                    "query_rewritten": rewritten,
                    "removed_leakage": list(
                        parsed_rewrite["removed_leakage"]
                    ),
                    "preserved_requirements": list(
                        parsed_rewrite["preserved_requirements"]
                    ),
                    "query_leakage_reasons": list(
                        record.get("query_leakage_reasons", [])
                    ),
                    "query_hard_leakage_reasons": list(
                        record.get("query_hard_leakage_reasons", [])
                    ),
                    "canonical_query_alignment": dict(alignment),
                    "query_rewrite_alignment_score": float(
                        alignment["score"]
                    ),
                }
            )
            task.query = canonical_query
            task.metadata = metadata
            record.update(
                {
                    "canonical_query": canonical_query,
                    "canonicalization_applied": True,
                    "query_rewritten": rewritten,
                    "removed_leakage": list(
                        parsed_rewrite["removed_leakage"]
                    ),
                    "preserved_requirements": list(
                        parsed_rewrite["preserved_requirements"]
                    ),
                    "query_leakage_reasons": list(
                        record.get("query_leakage_reasons", [])
                    ),
                    "query_hard_leakage_reasons": list(
                        record.get("query_hard_leakage_reasons", [])
                    ),
                }
            )
            source_task_id = str(
                metadata.get("source_task_id") or old_task_id
            )
            new_task_id = build_synthetic_task_id(
                source_task_id,
                canonical_query,
            )
            metadata["canonical_query_hash"] = canonical_query_hash(
                canonical_query
            )
            metadata["generation_task_id"] = old_task_id
            task.metadata = metadata
            task.task_id = new_task_id
            record["task_id"] = new_task_id
            record["source_task_id"] = source_task_id
            accepted_candidates.append(
                CanonicalizedCandidate(
                    objective=objective,
                    generation_task_id=old_task_id,
                    diagnostic=record,
                )
            )
        return self._resolve_canonical_identity_collisions(
            accepted_candidates,
            diagnostics_by_id,
        )

    def apply_guided_closure(
        self,
        tasks: List[TaskObjective],
        best_attempts_by_id: Dict[str, Dict[str, ValidationValue]],
        diagnostics_by_id: Dict[str, Dict[str, ValidationValue]],
        batch_inference_fn: Callable,
    ) -> List[TaskObjective]:
        """Synchronize final query, GT, trajectory, and ID without rejecting."""
        if not self.canonical_guided_closure_enabled or not tasks:
            return list(tasks)

        contexts: Dict[str, Dict[str, ValidationValue]] = {}
        requests: List[JudgeRequest] = []
        for index, task in enumerate(tasks):
            old_id = str(task.task.task_id)
            attempt = best_attempts_by_id.get(old_id, {})
            messages = (
                attempt.get("messages", [])
                if isinstance(attempt, dict)
                else []
            )
            evidence = self._build_canonical_closure_evidence(messages)
            cleaned = list(evidence.get("trajectory", []))
            fallback_gt = self._ground_truth_from_cleaned_trajectory(cleaned)
            pre_closure_gt = str(task.task.ground_truth or "")
            fallback_undefined_names = (
                self._undefined_ground_truth_names(fallback_gt)
                if self.grounded_canonical and fallback_gt
                else []
            )
            pre_closure_undefined_names = (
                self._undefined_ground_truth_names(pre_closure_gt)
                if self.grounded_canonical and pre_closure_gt
                else []
            )
            if (
                self.grounded_canonical
                and fallback_undefined_names
                and pre_closure_gt
                and not pre_closure_undefined_names
            ):
                fallback_gt = pre_closure_gt
                fallback_undefined_names = []
            contexts[old_id] = {
                "task": task,
                "evidence": evidence,
                "cleaned": cleaned,
                "fallback_ground_truth": (
                    fallback_gt or pre_closure_gt
                ),
                "fallback_undefined_names": fallback_undefined_names,
                "pre_closure_undefined_names": (
                    pre_closure_undefined_names
                ),
            }
            requests.append(
                JudgeRequest(
                    request_id=f"closure:{index}:{old_id}",
                    messages=self._build_canonical_guided_closure_messages(
                        task, cleaned
                    ),
                    parser=self._parse_canonical_guided_closure,
                    metadata={"old_task_id": old_id},
                )
            )

        batching = self._judge_batching_config()
        runner = BatchJudgeRunner(
            batch_inference_fn,
            min_batch_size=batching.min_batch_size,
            oom_backoff=batching.oom_backoff,
        )
        results = runner.run(
            requests,
            sampling_params=self._sampling_params_factory(
                temperature=0.0,
                max_tokens=2048,
                stop=["<|im_end|>"],
            ),
            batch_size=(
                batching.rewrite_batch_size if batching.enabled else 1
            ),
            enable_thinking=False,
            progress_desc="SG Guided Closure",
        )
        self._record_judge_batch_metrics(
            "canonical_guided_closure", runner.metrics_snapshot()
        )
        result_by_old_id = {
            str(result.metadata.get("old_task_id", "")): result
            for result in results
        }

        candidate_decisions: Dict[str, Dict[str, ValidationValue]] = {}
        alignment_requests: List[JudgeRequest] = []
        for old_id, context in contexts.items():
            result = result_by_old_id.get(old_id)
            parsed = result.parsed if result is not None else None
            if not isinstance(parsed, dict):
                continue
            task = context["task"]
            if self.grounded_canonical:
                pre_query = str(task.task.query or "")
                pre_ground_truth = str(task.task.ground_truth or "")
                fallback_gt = str(
                    context.get("fallback_ground_truth") or pre_ground_truth
                )
                if "<redacted:" in fallback_gt and pre_ground_truth.strip():
                    fallback_gt = pre_ground_truth
                candidate_query = str(parsed["canonical_query"])
                candidate_gt = str(parsed["ground_truth"])
                leakage = self._detect_query_leakage(candidate_query)
                leakage_reasons = list(leakage.get("reasons", []))
                metadata = dict(task.task.metadata or {})
                original_query_provenance = "\n".join(
                    str(value or "")
                    for value in (
                        metadata.get("generation_original_query"),
                        metadata.get("original_query"),
                    )
                    if str(value or "").strip()
                )
                query_provenance = (
                    original_query_provenance or pre_query
                )
                unverified_query_literals = (
                    self._unverified_business_literals(
                        candidate_query,
                        query_provenance,
                        self._runtime_observation_literals(
                            context["evidence"]
                        ),
                    )
                )
                query_valid = bool(
                    not leakage_reasons
                    and not unverified_query_literals
                )
                selected_query = (
                    candidate_query if query_valid else pre_query
                )
                copied_literals = self._hardcoded_replay_output_literals(
                    candidate_gt,
                    pre_query,
                    context["cleaned"],
                )
                candidate_undefined_names = (
                    self._undefined_ground_truth_names(candidate_gt)
                )
                wrapped = (
                    "<task>"
                    + json.dumps(
                        {
                            "confidence": 1.0,
                            "action_sequence": candidate_gt,
                        },
                        ensure_ascii=False,
                    )
                    + "</task>"
                )
                required_apis = self._required_rewrite_apis(
                    task, context["evidence"]
                )
                validated_gt, validation_error = (
                    self._validate_rewritten_reference(
                        wrapped,
                        evidence=context["evidence"],
                        required_core_apis=list(
                            dict.fromkeys(required_apis)
                        ),
                        query=selected_query,
                    )
                )
                ground_truth_valid = bool(
                    not copied_literals
                    and validated_gt
                    and not candidate_undefined_names
                )
                selected_ground_truth = (
                    str(validated_gt)
                    if ground_truth_valid
                    else fallback_gt
                )
                ground_truth_rejection_reason = ""
                if not ground_truth_valid:
                    ground_truth_rejection_reason = (
                        "hardcoded_replay_output_literal"
                        if copied_literals
                        else (
                            "undefined_ground_truth_names"
                            if candidate_undefined_names
                            else (
                                validation_error
                                or "invalid_closure_ground_truth"
                            )
                        )
                    )
                candidate_decisions[old_id] = {
                    "candidate_query": candidate_query,
                    "candidate_ground_truth": candidate_gt,
                    "selected_query": selected_query,
                    "selected_ground_truth": selected_ground_truth,
                    "query_valid": query_valid,
                    "query_rejection_reasons": leakage_reasons,
                    "unverified_query_literals": (
                        unverified_query_literals
                    ),
                    "ground_truth_valid": ground_truth_valid,
                    "ground_truth_rejection_reason": (
                        ground_truth_rejection_reason
                    ),
                    "candidate_undefined_names": (
                        candidate_undefined_names
                    ),
                    "copied_literals": copied_literals,
                    "validation_error": validation_error,
                }
                alignment_messages = (
                    self._build_grounded_outcome_alignment_messages(
                        selected_query,
                        selected_ground_truth,
                        self._canonical_replay_summary(
                            context["evidence"]
                        ),
                    )
                )
            else:
                alignment_messages = (
                    self._build_canonical_outcome_alignment_messages(
                        str(task.task.query or ""),
                        str(parsed["canonical_query"]),
                        str(parsed["ground_truth"]),
                        self._canonical_replay_summary(
                            context["evidence"]
                        ),
                    )
                )
            alignment_requests.append(
                JudgeRequest(
                    request_id=f"closure_alignment:{old_id}",
                    messages=alignment_messages,
                    parser=self._parse_canonical_outcome_alignment,
                    metadata={"old_task_id": old_id},
                )
            )
        alignment_results: List[JudgeResult] = []
        if alignment_requests:
            alignment_runner = BatchJudgeRunner(
                batch_inference_fn,
                min_batch_size=batching.min_batch_size,
                oom_backoff=batching.oom_backoff,
            )
            alignment_results = alignment_runner.run(
                alignment_requests,
                sampling_params=self._sampling_params_factory(
                    temperature=0.0,
                    max_tokens=512,
                    stop=["<|im_end|>"],
                ),
                batch_size=(
                    batching.alignment_batch_size
                    if batching.enabled
                    else 1
                ),
                enable_thinking=False,
                progress_desc="SG Guided Closure Alignment",
            )
            self._record_judge_batch_metrics(
                "canonical_guided_closure_alignment",
                alignment_runner.metrics_snapshot(),
            )
        alignment_by_old_id = {
            str(result.metadata.get("old_task_id", "")): result
            for result in alignment_results
        }

        closed: List[TaskObjective] = []
        closed_by_id: Dict[str, TaskObjective] = {}
        hard_rejected_count = 0
        for old_id, context in contexts.items():
            task = context["task"]
            evidence = context["evidence"]
            cleaned = context["cleaned"]
            fallback_gt = context["fallback_ground_truth"]
            result = result_by_old_id.get(old_id)
            record = diagnostics_by_id.pop(
                old_id, {"task_id": old_id}
            )
            metadata = dict(task.task.metadata or {})
            pre_query = str(task.task.query or "")
            pre_ground_truth = str(task.task.ground_truth or "")
            fallback_uses_pre_ground_truth = bool(
                "<redacted:" in fallback_gt and pre_ground_truth.strip()
            )
            if fallback_uses_pre_ground_truth:
                fallback_gt = pre_ground_truth
            raw_output = result.raw_output if result is not None else ""
            raw_sensitive = self._find_sensitive_values(raw_output)
            redacted_raw, _ = self._redact_values(
                raw_output, raw_sensitive
            )

            final_query = pre_query
            final_ground_truth = fallback_gt
            status = "fallback"
            fallback_reason = (
                "redacted_runtime_literal"
                if fallback_uses_pre_ground_truth
                else (
                    result.error
                    if result is not None and result.error
                    else "missing_closure_output"
                )
            )
            repairs: List[str] = []
            repair_reason = ""
            candidate_undefined_names: List[str] = []
            query_status = "fallback"
            ground_truth_status = "fallback"
            query_rejection_reason = ""
            ground_truth_rejection_reason = ""
            pair_rejection_reason = ""

            parsed = result.parsed if result is not None else None
            closure_candidate_query = (
                str(parsed.get("canonical_query", ""))
                if isinstance(parsed, dict)
                else ""
            )
            closure_candidate_ground_truth = (
                str(parsed.get("ground_truth", ""))
                if isinstance(parsed, dict)
                else ""
            )
            closure_candidate_query, _ = self._redact_values(
                closure_candidate_query,
                raw_sensitive,
            )
            closure_candidate_ground_truth, _ = self._redact_values(
                closure_candidate_ground_truth,
                raw_sensitive,
            )
            alignment_result = alignment_by_old_id.get(old_id)
            semantic_alignment = (
                alignment_result.parsed
                if alignment_result is not None
                and isinstance(alignment_result.parsed, dict)
                else None
            )
            semantic_alignment_ok = bool(
                semantic_alignment
                and semantic_alignment["aligned"]
                and float(semantic_alignment["score"])
                >= self.canonical_query_alignment_min_score
            )
            alignment_explicitly_failed = bool(
                semantic_alignment is not None and not semantic_alignment_ok
            )
            hard_semantic_defects = (
                self._canonical_alignment_hard_semantic_defects(
                    semantic_alignment
                )
                if self.grounded_canonical
                else []
            )
            if (
                self.grounded_canonical
                and isinstance(parsed, dict)
                and old_id in candidate_decisions
            ):
                decision = candidate_decisions[old_id]
                candidate_undefined_names = list(
                    decision["candidate_undefined_names"]
                )
                query_rejection_reasons = list(
                    decision["query_rejection_reasons"]
                )
                query_rejection_reason = (
                    "canonical_closure_query_leakage"
                    if query_rejection_reasons
                    else (
                        "canonical_closure_query_unverified_binding"
                        if decision["unverified_query_literals"]
                        else ""
                    )
                )
                ground_truth_rejection_reason = str(
                    decision["ground_truth_rejection_reason"]
                )
                if alignment_explicitly_failed:
                    final_query = pre_query
                    final_ground_truth = fallback_gt
                    pair_rejection_reason = (
                        "canonical_closure_semantic_alignment"
                    )
                else:
                    final_query = str(decision["selected_query"])
                    final_ground_truth = str(
                        decision["selected_ground_truth"]
                    )
                    query_status = (
                        "rewritten"
                        if decision["query_valid"]
                        else "fallback"
                    )
                    ground_truth_status = (
                        "rewritten"
                        if decision["ground_truth_valid"]
                        else "fallback"
                    )
                    repairs = list(
                        parsed["dynamic_premise_repairs"]
                    )
                    repair_reason = str(parsed["repair_reason"])
                if (
                    query_status == "rewritten"
                    and ground_truth_status == "rewritten"
                ):
                    status = "rewritten"
                elif (
                    query_status == "rewritten"
                    or ground_truth_status == "rewritten"
                ):
                    status = "partial"
                else:
                    status = "fallback"
                fallback_reason = (
                    pair_rejection_reason
                    or query_rejection_reason
                    or ground_truth_rejection_reason
                    or ""
                )
            elif isinstance(parsed, dict):
                candidate_query = str(parsed["canonical_query"])
                candidate_gt = str(parsed["ground_truth"])
                candidate_undefined_names = []
                leakage = self._detect_query_leakage(candidate_query)
                leakage_reasons = list(leakage.get("reasons", []))
                copied_literals = self._hardcoded_replay_output_literals(
                    candidate_gt,
                    pre_query,
                    cleaned,
                )
                wrapped = (
                    "<task>"
                    + json.dumps(
                        {
                            "confidence": 1.0,
                            "action_sequence": candidate_gt,
                        },
                        ensure_ascii=False,
                    )
                    + "</task>"
                )
                required_apis = self._required_rewrite_apis(
                    task, evidence
                )
                validated_gt, validation_error = (
                    self._validate_rewritten_reference(
                        wrapped,
                        evidence=evidence,
                        required_core_apis=list(
                            dict.fromkeys(required_apis)
                        ),
                        query=candidate_query,
                    )
                )
                if (
                    not leakage_reasons
                    and not copied_literals
                    and validated_gt
                    and semantic_alignment_ok
                    and not candidate_undefined_names
                ):
                    final_query = candidate_query
                    final_ground_truth = validated_gt
                    status = "rewritten"
                    query_status = "rewritten"
                    ground_truth_status = "rewritten"
                    fallback_reason = ""
                    repairs = list(
                        parsed["dynamic_premise_repairs"]
                    )
                    repair_reason = str(parsed["repair_reason"])
                else:
                    fallback_reason = (
                        "canonical_closure_query_leakage"
                        if leakage_reasons
                        else (
                            "hardcoded_replay_output_literal"
                            if copied_literals
                            else (
                                "undefined_ground_truth_names"
                                if candidate_undefined_names
                                else (
                                    validation_error
                                    or "invalid_closure_ground_truth"
                                    if not validated_gt
                                    else (
                                        "canonical_closure_semantic_alignment"
                                    )
                                )
                            )
                        )
                    )
                    query_rejection_reason = (
                        "canonical_closure_query_leakage"
                        if leakage_reasons
                        else ""
                    )
                    ground_truth_rejection_reason = (
                        fallback_reason
                        if not query_rejection_reason
                        else ""
                    )
                    pair_rejection_reason = (
                        "canonical_closure_semantic_alignment"
                        if (
                            not query_rejection_reason
                            and validated_gt
                            and not copied_literals
                            and not semantic_alignment_ok
                        )
                        else ""
                    )

            final_undefined_names = (
                self._undefined_ground_truth_names(final_ground_truth)
                if self.grounded_canonical
                else []
            )

            alignment_raw = (
                alignment_result.raw_output
                if alignment_result is not None
                else ""
            )
            alignment_sensitive = self._find_sensitive_values(
                alignment_raw
            )
            redacted_alignment_raw, _ = self._redact_values(
                alignment_raw,
                alignment_sensitive,
            )
            metadata.update(
                {
                    "pre_closure_query": pre_query,
                    "pre_closure_ground_truth": pre_ground_truth,
                    "canonical_closure_candidate_query": (
                        closure_candidate_query
                    ),
                    "canonical_closure_candidate_ground_truth": (
                        closure_candidate_ground_truth
                    ),
                    "canonical_closure_applied": True,
                    "canonical_closure_status": status,
                    "canonical_closure_query_status": query_status,
                    "canonical_closure_ground_truth_status": (
                        ground_truth_status
                    ),
                    "canonical_closure_query_rejection_reason": (
                        query_rejection_reason
                    ),
                    "canonical_closure_ground_truth_rejection_reason": (
                        ground_truth_rejection_reason
                    ),
                    "canonical_closure_pair_rejection_reason": (
                        pair_rejection_reason
                    ),
                    "canonical_closure_repair_reason": repair_reason,
                    "canonical_closure_dynamic_premise_repairs": repairs,
                    "canonical_closure_raw_output": redacted_raw,
                    "canonical_closure_rewrite_error": (
                        result.error if result is not None else None
                    ),
                    "canonical_closure_alignment": semantic_alignment,
                    "canonical_closure_alignment_raw_output": (
                        redacted_alignment_raw
                    ),
                    "canonical_closure_alignment_error": (
                        alignment_result.error
                        if alignment_result is not None
                        else None
                    ),
                    "canonical_closure_hard_rejected": bool(
                        hard_semantic_defects
                    ),
                    "canonical_closure_hard_semantic_defects": list(
                        hard_semantic_defects
                    ),
                    "canonical_closure_cleaned_step_count": int(
                        evidence.get("cleaned_step_count", 0)
                    ),
                    "canonical_closure_fallback_reason": fallback_reason,
                    "canonical_closure_candidate_undefined_names": (
                        candidate_undefined_names
                    ),
                    "canonical_closure_final_undefined_names": (
                        final_undefined_names
                    ),
                    "canonical_closure_retained_dependency_statement_count": (
                        int(
                            evidence.get(
                                "retained_dependency_statement_count",
                                0,
                            )
                        )
                    ),
                    "canonical_query": final_query,
                    "ground_truth_source": (
                        "canonical_guided_closure"
                        if ground_truth_status == "rewritten"
                        else "canonical_guided_closure_fallback"
                    ),
                    "reference_solution_source": (
                        "canonical_guided_trajectory"
                    ),
                    "gt_traj": cleaned,
                    "canonical_query_hash": canonical_query_hash(
                        final_query
                    ),
                }
            )
            task.task.query = final_query
            task.task.ground_truth = final_ground_truth
            source_task_id = str(
                metadata.get("source_task_id") or old_id
            )
            new_id = build_synthetic_task_id(
                source_task_id, final_query
            )
            task.task.task_id = new_id
            task.task.metadata = metadata

            record.update(
                {
                    "task_id": new_id,
                    "pre_closure_task_id": old_id,
                    "pre_closure_query": pre_query,
                    "pre_closure_ground_truth": pre_ground_truth,
                    "canonical_closure_candidate_query": (
                        closure_candidate_query
                    ),
                    "canonical_closure_candidate_ground_truth": (
                        closure_candidate_ground_truth
                    ),
                    "query": final_query,
                    "ground_truth": final_ground_truth,
                    "canonical_query": final_query,
                    "rewritten_ground_truth": final_ground_truth,
                    "canonical_closure_applied": True,
                    "canonical_closure_status": status,
                    "canonical_closure_query_status": query_status,
                    "canonical_closure_ground_truth_status": (
                        ground_truth_status
                    ),
                    "canonical_closure_query_rejection_reason": (
                        query_rejection_reason
                    ),
                    "canonical_closure_ground_truth_rejection_reason": (
                        ground_truth_rejection_reason
                    ),
                    "canonical_closure_pair_rejection_reason": (
                        pair_rejection_reason
                    ),
                    "canonical_closure_repair_reason": repair_reason,
                    "canonical_closure_dynamic_premise_repairs": repairs,
                    "canonical_closure_raw_output": redacted_raw,
                    "canonical_closure_rewrite_error": (
                        result.error if result is not None else None
                    ),
                    "canonical_closure_alignment": semantic_alignment,
                    "canonical_closure_alignment_raw_output": (
                        redacted_alignment_raw
                    ),
                    "canonical_closure_alignment_error": (
                        alignment_result.error
                        if alignment_result is not None
                        else None
                    ),
                    "canonical_closure_hard_rejected": bool(
                        hard_semantic_defects
                    ),
                    "canonical_closure_hard_semantic_defects": list(
                        hard_semantic_defects
                    ),
                    "canonical_closure_cleaned_step_count": int(
                        evidence.get("cleaned_step_count", 0)
                    ),
                    "canonical_closure_fallback_reason": fallback_reason,
                    "canonical_closure_candidate_undefined_names": (
                        candidate_undefined_names
                    ),
                    "canonical_closure_final_undefined_names": (
                        final_undefined_names
                    ),
                    "canonical_closure_retained_dependency_statement_count": (
                        int(
                            evidence.get(
                                "retained_dependency_statement_count",
                                0,
                            )
                        )
                    ),
                }
            )
            if hard_semantic_defects:
                record["failure_stage"] = (
                    "canonical_closure_semantic_integrity"
                )
                diagnostics_by_id[new_id] = record
                hard_rejected_count += 1
                continue
            if new_id in closed_by_id:
                primary = closed_by_id[new_id]
                primary_record = diagnostics_by_id[new_id]
                record["task_id"] = old_id
                record["canonical_closure_merged_into_task_id"] = new_id
                primary_record.setdefault(
                    "canonical_closure_merged_task_ids", []
                ).append(old_id)
                primary_record.setdefault(
                    "canonical_closure_merged_diagnostics", []
                ).append(record)
                primary_metadata = dict(primary.task.metadata or {})
                primary_metadata.setdefault(
                    "canonical_closure_merged_task_ids", []
                ).append(old_id)
                primary.task.metadata = primary_metadata
                continue
            diagnostics_by_id[new_id] = record
            closed_by_id[new_id] = task
            closed.append(task)

        rewritten_count = sum(
            (task.task.metadata or {}).get(
                "canonical_closure_status"
            )
            == "rewritten"
            for task in closed
        )
        partial_count = sum(
            (task.task.metadata or {}).get(
                "canonical_closure_status"
            )
            == "partial"
            for task in closed
        )
        logger.info(
            "[TaskFilter-TwoStage] Canonical guided closure processed "
            f"{len(contexts)} task(s): unique={len(closed)}, "
            f"merged={len(contexts) - len(closed) - hard_rejected_count}, "
            f"hard_rejected={hard_rejected_count}, "
            f"rewritten={rewritten_count}, "
            f"partial={partial_count}, "
            f"fallback={len(closed) - rewritten_count - partial_count}"
        )
        return closed
