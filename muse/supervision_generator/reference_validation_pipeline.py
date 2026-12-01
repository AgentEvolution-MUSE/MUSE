"""Reference rewrite, rejudging and post-contract validation stages."""

from __future__ import annotations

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
from muse.supervision_generator.task_contract import (
    PostRewriteContractGate,
    contract_batch_diagnostics,
    extract_business_api_calls,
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
class ReferenceValidationSettings:
    rewrite_query_alignment_enabled: bool = False
    rewrite_reference_after_guided: bool = False
    grounded_canonical: bool = False
    guided_score_max: float = 1.0
    guided_score_min: float = 0.0
    post_rewrite_contract_gate: Optional[PostRewriteContractGate] = None


@dataclass(frozen=True)
class ReferenceValidationOperations:
    sampling_params_factory: StageOperation
    build_pipeline_successful_replay_evidence: StageOperation
    build_query_rewritten_gt_alignment_messages: StageOperation
    build_reference_rewrite_messages: StageOperation
    can_fallback_to_grounded_reference: StageOperation
    find_sensitive_values: StageOperation
    judge_batching_config: Callable[[], JudgeBatchingConfig]
    judge_query_rewritten_gt_alignment: StageOperation
    parse_query_rewritten_gt_alignment: StageOperation
    query_rewritten_alignment_result: StageOperation
    record_judge_batch_metrics: StageOperation
    redact_values: StageOperation
    required_rewrite_apis: StageOperation
    v2_successful_replay_provisional_ground_truth: StageOperation
    validate_rewritten_reference: StageOperation
    batch_judge_outcomes: StageOperation
    choice_frontier_score: StageOperation
    detect_query_leakage: StageOperation
    extract_state_changing_apis: StageOperation
    hard_query_leakage_reasons: StageOperation


class ReferenceValidationPipeline:
    """Own reference validation algorithms through explicit dependencies."""

    def __init__(
        self,
        settings: ReferenceValidationSettings,
        operations: ReferenceValidationOperations,
    ) -> None:
        self.rewrite_query_alignment_enabled = (
            settings.rewrite_query_alignment_enabled
        )
        self.rewrite_reference_after_guided = (
            settings.rewrite_reference_after_guided
        )
        self.grounded_canonical = settings.grounded_canonical
        self.guided_score_max = settings.guided_score_max
        self.guided_score_min = settings.guided_score_min
        self.post_rewrite_contract_gate = settings.post_rewrite_contract_gate
        self._sampling_params_factory = operations.sampling_params_factory
        self._build_pipeline_successful_replay_evidence = operations.build_pipeline_successful_replay_evidence
        self._build_query_rewritten_gt_alignment_messages = operations.build_query_rewritten_gt_alignment_messages
        self._build_reference_rewrite_messages = operations.build_reference_rewrite_messages
        self._can_fallback_to_grounded_reference = operations.can_fallback_to_grounded_reference
        self._find_sensitive_values = operations.find_sensitive_values
        self._judge_batching_config = operations.judge_batching_config
        self._judge_query_rewritten_gt_alignment = operations.judge_query_rewritten_gt_alignment
        self._parse_query_rewritten_gt_alignment = operations.parse_query_rewritten_gt_alignment
        self._query_rewritten_alignment_result = operations.query_rewritten_alignment_result
        self._record_judge_batch_metrics = operations.record_judge_batch_metrics
        self._redact_values = operations.redact_values
        self._required_rewrite_apis = operations.required_rewrite_apis
        self._successful_replay_provisional_ground_truth = operations.v2_successful_replay_provisional_ground_truth
        self._validate_rewritten_reference = operations.validate_rewritten_reference
        self._batch_judge_outcomes = operations.batch_judge_outcomes
        self._choice_frontier_score = operations.choice_frontier_score
        self._detect_query_leakage = operations.detect_query_leakage
        self._extract_state_changing_apis = operations.extract_state_changing_apis
        self._hard_query_leakage_reasons = operations.hard_query_leakage_reasons

    @staticmethod
    def _assert_unique_task_ids(
        tasks: List[TaskObjective],
        stage: str,
    ) -> None:
        seen: set[str] = set()
        duplicates: set[str] = set()
        for task in tasks:
            task_id = str(task.task.task_id)
            if task_id in seen:
                duplicates.add(task_id)
            seen.add(task_id)
        if duplicates:
            raise ValueError(
                f"{stage} received duplicate task IDs: "
                f"{sorted(duplicates)}"
            )

    def rewrite_guided_references(
        self,
        tasks: List[TaskObjective],
        diagnostics_by_id: Dict[str, Dict[str, ValidationValue]],
        batch_inference_fn: Callable,
        inference_fn: Optional[Callable] = None,
    ) -> List[TaskObjective]:
        if not self.rewrite_reference_after_guided or not tasks:
            return list(tasks)

        batch_messages = []
        for task in tasks:
            best_known = (task.task.metadata or {}).get("best_known_trajectory", [])
            batch_messages.append(
                self._build_reference_rewrite_messages(task, best_known)
            )

        sampling_params = self._sampling_params_factory(
            temperature=0.0,
            max_tokens=768,
            stop=["<|im_end|>"],
        )
        batching = self._judge_batching_config()
        if batching.enabled:
            rewrite_runner = BatchJudgeRunner(
                batch_inference_fn,
                min_batch_size=batching.min_batch_size,
                oom_backoff=batching.oom_backoff,
            )
            rewrite_results = rewrite_runner.run(
                [
                    JudgeRequest(
                        request_id=f"rewrite:{index}:{task.task.task_id}",
                        messages=messages,
                        parser=lambda output: str(output)
                        if str(output or "").strip()
                        else None,
                    )
                    for index, (task, messages) in enumerate(
                        zip(tasks, batch_messages)
                    )
                ],
                sampling_params=sampling_params,
                batch_size=batching.rewrite_batch_size,
                enable_thinking=False,
                progress_desc="SG Reference Rewrite",
            )
            self._record_judge_batch_metrics(
                "reference_rewrite", rewrite_runner.metrics_snapshot()
            )
            outputs = [
                result.raw_output if result.error is None else ""
                for result in rewrite_results
            ]
        else:
            try:
                outputs = batch_inference_fn(
                    batch_messages,
                    sampling_params=sampling_params,
                    enable_thinking=False,
                )
            except Exception as exc:
                logger.warning(
                    "[TaskFilter-TwoStage] Reference rewrite batch failed; "
                    f"trying grounded fallback for {len(tasks)} task(s): {exc}"
                )
                outputs = []

        batched_rewrite_alignments: Dict[str, Dict[str, ValidationValue]] = {}
        if (
            batching.enabled
            and self.rewrite_query_alignment_enabled
            and outputs
        ):
            alignment_requests: List[JudgeRequest] = []

            def parse_rewrite_alignment(raw_text: str) -> Dict[str, ValidationValue]:
                parsed, parse_error = (
                    self._parse_query_rewritten_gt_alignment(raw_text)
                )
                if parsed is None:
                    raise ValueError(
                        parse_error or "invalid_rewrite_alignment_output"
                    )
                return parsed

            for index, task in enumerate(tasks):
                metadata = dict(task.task.metadata or {})
                best_known = metadata.get("best_known_trajectory", [])
                evidence = metadata.get("reference_rewrite_evidence")
                if not isinstance(evidence, dict):
                    evidence = self._build_pipeline_successful_replay_evidence(
                        best_known
                    )
                required_core_apis = self._required_rewrite_apis(
                    task, evidence
                )
                rewritten, _ = self._validate_rewritten_reference(
                    outputs[index] if index < len(outputs) else "",
                    best_known,
                    evidence=evidence,
                    required_core_apis=required_core_apis,
                    query=task.objective or "",
                )
                if not rewritten:
                    continue
                alignment_requests.append(
                    JudgeRequest(
                        request_id=task.task.task_id,
                        messages=(
                            self._build_query_rewritten_gt_alignment_messages(
                                task.objective or "", rewritten
                            )
                        ),
                        parser=parse_rewrite_alignment,
                    )
                )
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
                        max_tokens=768,
                        stop=["<|im_end|>"],
                    ),
                    batch_size=(
                        batching.alignment_batch_size
                        if batching.enabled
                        else 1
                    ),
                    enable_thinking=False,
                    progress_desc="SG Rewrite Alignment",
                )
                self._record_judge_batch_metrics(
                    "rewrite_query_alignment",
                    alignment_runner.metrics_snapshot(),
                )
                for result in alignment_results:
                    batched_rewrite_alignments[result.request_id] = (
                        self._query_rewritten_alignment_result(
                            result.parsed
                            if isinstance(result.parsed, dict)
                            else None,
                            result.error,
                        )
                    )

        rewritten_count = 0
        alignment_checked = 0
        alignment_accepted = 0
        alignment_rejections: Dict[str, int] = {}
        accepted: List[TaskObjective] = []
        output_list = outputs if isinstance(outputs, list) else []
        for index, task in enumerate(tasks):
            raw_text = output_list[index] if index < len(output_list) else ""
            metadata = dict(task.task.metadata or {})
            best_known = metadata.get("best_known_trajectory", [])
            evidence = metadata.get("reference_rewrite_evidence")
            if not isinstance(evidence, dict):
                evidence = self._build_pipeline_successful_replay_evidence(
                    best_known
                )
            required_core_apis = self._required_rewrite_apis(task, evidence)
            record = diagnostics_by_id.setdefault(task.task.task_id, {})
            raw_sensitive = self._find_sensitive_values(str(raw_text or ""))
            redacted_raw, _ = self._redact_values(str(raw_text or ""), raw_sensitive)
            original_ground_truth = str(task.task.ground_truth or "")
            original_sensitive = self._find_sensitive_values(original_ground_truth)
            redacted_original, _ = self._redact_values(
                original_ground_truth, original_sensitive
            )
            record.update(
                {
                    "reference_rewrite_raw_output": redacted_raw,
                    "reference_successful_api_sequence": list(
                        evidence.get("successful_api_sequence", [])
                    ),
                    "reference_required_core_apis": required_core_apis,
                    "reference_failed_step_count": int(
                        evidence.get("failed_step_count", 0)
                    ),
                    "reference_redaction_count": int(
                        evidence.get("redaction_count", 0)
                    ),
                    "original_summarized_ground_truth": redacted_original,
                }
            )
            if not evidence.get("trajectory") or not evidence.get(
                "successful_api_sequence"
            ):
                record["reference_rewritten"] = False
                record["reference_rewrite_rejection_reason"] = (
                    "missing_successful_replay_evidence"
                )
                continue
            rewritten, rejection_reason = self._validate_rewritten_reference(
                raw_text,
                best_known,
                evidence=evidence,
                required_core_apis=required_core_apis,
                query=task.objective or "",
            )
            record["reference_rewritten"] = bool(rewritten)
            if not rewritten:
                record["reference_rewrite_rejection_reason"] = (
                    rejection_reason or "missing_rewrite_output"
                )
                provisional, cleaned_trajectory = (
                    self._successful_replay_provisional_ground_truth(
                        task,
                        evidence,
                    )
                )
                if provisional:
                    task.task.ground_truth = provisional
                    metadata["summarized_ground_truth"] = redacted_original
                    metadata["ground_truth_source"] = (
                        "successful_replay_provisional"
                    )
                    metadata["reference_solution_source"] = (
                        "successful_replay_provisional"
                    )
                    metadata["best_known_trajectory"] = cleaned_trajectory
                    task.task.metadata = metadata
                    record["reference_ground_truth_source"] = (
                        "successful_replay_provisional"
                    )
                    record.pop("reference_rewrite_rejection_reason", None)
                    accepted.append(task)
                    continue
                fallback = self._can_fallback_to_grounded_reference(
                    task,
                    evidence,
                    inference_fn,
                )
                record["grounded_reference_fallback_accepted"] = bool(
                    fallback["accepted"]
                )
                record["grounded_reference_fallback_rejection_reason"] = (
                    fallback["rejection_reason"]
                )
                record["grounded_reference_fallback_alignment_score"] = (
                    fallback["alignment_score"]
                )
                if fallback["accepted"]:
                    task.task.ground_truth = str(fallback["ground_truth"])
                    metadata["summarized_ground_truth"] = redacted_original
                    metadata["ground_truth_source"] = (
                        "original_grounded_fallback"
                    )
                    metadata["reference_solution_source"] = (
                        "original_grounded_fallback"
                    )
                    metadata.pop("reference_rewrite_evidence", None)
                    task.task.metadata = metadata
                    record.pop(
                        "grounded_reference_fallback_rejection_reason",
                        None,
                    )
                    accepted.append(task)
                    continue
                logger.debug(
                    f"[TaskFilter-TwoStage] Rejected rewritten reference for "
                    f"{task.task.task_id}: reason={rejection_reason}, "
                    f"output={str(raw_text)[:240]!r}"
                )
                continue

            if getattr(self, "rewrite_query_alignment_enabled", False):
                alignment_checked += 1
                if task.task.task_id in batched_rewrite_alignments:
                    alignment_result = batched_rewrite_alignments[
                        task.task.task_id
                    ]
                elif batching.enabled or inference_fn is None:
                    alignment_result = {
                        "accepted": False,
                        "aligned": False,
                        "score": 0.0,
                        "missing_requirements": [],
                        "output_mismatches": [],
                        "contradictions": [],
                        "unjustified_extra_goals": [],
                        "computation_errors": [],
                        "reason": "",
                        "rejection_reason": (
                            "rewrite_query_alignment_inference_failed"
                        ),
                    }
                else:
                    alignment_result = (
                        self._judge_query_rewritten_gt_alignment(
                            task.objective or "",
                            rewritten,
                            inference_fn,
                        )
                    )

                record.update(
                    {
                        "rewrite_query_aligned": bool(
                            alignment_result["aligned"]
                        ),
                        "rewrite_query_alignment_score": float(
                            alignment_result["score"]
                        ),
                        "rewrite_query_missing_requirements": list(
                            alignment_result["missing_requirements"]
                        ),
                        "rewrite_query_output_mismatches": list(
                            alignment_result["output_mismatches"]
                        ),
                        "rewrite_query_contradictions": list(
                            alignment_result["contradictions"]
                        ),
                        "rewrite_query_unjustified_extra_goals": list(
                            alignment_result["unjustified_extra_goals"]
                        ),
                        "rewrite_query_computation_errors": list(
                            alignment_result["computation_errors"]
                        ),
                        "rewrite_query_alignment_reason": str(
                            alignment_result["reason"]
                        ),
                    }
                )
                if not alignment_result["accepted"]:
                    alignment_reason = str(
                        alignment_result["rejection_reason"]
                        or "rewrite_query_not_aligned"
                    )
                    record["rewrite_query_alignment_rejection_reason"] = (
                        alignment_reason
                    )
                    alignment_rejections[alignment_reason] = (
                        alignment_rejections.get(alignment_reason, 0) + 1
                    )
                    logger.debug(
                        "[TaskFilter-TwoStage] Rejected query/rewrite "
                        f"alignment for {task.task.task_id}: "
                        f"reason={alignment_reason}, "
                        f"score={alignment_result['score']:.3f}"
                    )
                    provisional, cleaned_trajectory = (
                        self._successful_replay_provisional_ground_truth(
                            task,
                            evidence,
                        )
                    )
                    if provisional:
                        task.task.ground_truth = provisional
                        metadata["summarized_ground_truth"] = (
                            redacted_original
                        )
                        metadata["ground_truth_source"] = (
                            "successful_replay_provisional"
                        )
                        metadata["reference_solution_source"] = (
                            "successful_replay_provisional"
                        )
                        metadata["best_known_trajectory"] = (
                            cleaned_trajectory
                        )
                        task.task.metadata = metadata
                        record["reference_ground_truth_source"] = (
                            "successful_replay_provisional"
                        )
                        record.pop(
                            "rewrite_query_alignment_rejection_reason",
                            None,
                        )
                        accepted.append(task)
                        continue
                    fallback = self._can_fallback_to_grounded_reference(
                        task,
                        evidence,
                        inference_fn,
                    )
                    record["grounded_reference_fallback_accepted"] = bool(
                        fallback["accepted"]
                    )
                    record[
                        "grounded_reference_fallback_rejection_reason"
                    ] = fallback["rejection_reason"]
                    record[
                        "grounded_reference_fallback_alignment_score"
                    ] = fallback["alignment_score"]
                    if fallback["accepted"]:
                        task.task.ground_truth = str(
                            fallback["ground_truth"]
                        )
                        metadata["summarized_ground_truth"] = (
                            redacted_original
                        )
                        metadata["ground_truth_source"] = (
                            "original_grounded_fallback"
                        )
                        metadata["reference_solution_source"] = (
                            "original_grounded_fallback"
                        )
                        metadata.pop("reference_rewrite_evidence", None)
                        task.task.metadata = metadata
                        record.pop(
                            "grounded_reference_fallback_rejection_reason",
                            None,
                        )
                        accepted.append(task)
                    continue
                alignment_accepted += 1
                record.pop(
                    "rewrite_query_alignment_rejection_reason",
                    None,
                )

            metadata["summarized_ground_truth"] = redacted_original
            metadata["ground_truth_source"] = "guided_rewrite"
            metadata["reference_solution_source"] = "guided_replay"
            metadata.pop("reference_rewrite_evidence", None)
            task.task.ground_truth = rewritten
            task.task.metadata = metadata
            record["rewritten_ground_truth"] = rewritten
            record.pop("reference_rewrite_rejection_reason", None)
            rewritten_count += 1
            accepted.append(task)

        logger.info(
            f"[TaskFilter-TwoStage] Rewrote {rewritten_count}/{len(tasks)} "
            "reference solutions from verified guided replays"
        )
        if getattr(self, "rewrite_query_alignment_enabled", False):
            logger.info(
                "[TaskFilter-TwoStage] Query-rewritten-GT alignment: "
                f"accepted={alignment_accepted}/{alignment_checked}, "
                f"rejections={alignment_rejections}"
            )
        return accepted

    def rejudge_closed_guided_trajectories(
        self,
        tasks: List[TaskObjective],
        best_attempts_by_id: Dict[str, Dict[str, ValidationValue]],
        diagnostics_by_id: Dict[str, Dict[str, ValidationValue]],
        batch_inference_fn: Callable,
        inference_fn: Optional[Callable],
    ) -> List[TaskObjective]:
        """Rejudge changed V2 queries on the existing successful replay."""
        if not self.grounded_canonical or not tasks:
            return list(tasks)

        judge_items: List[Dict[str, ValidationValue]] = []
        context_by_request: Dict[str, Dict[str, ValidationValue]] = {}
        for task in tasks:
            task_id = str(task.task.task_id)
            metadata = dict(task.task.metadata or {})
            pre_query = str(
                metadata.get("pre_closure_query") or task.task.query or ""
            )
            final_query = str(task.task.query or "")
            changed = (
                normalize_canonical_query(pre_query)
                != normalize_canonical_query(final_query)
            )
            record = diagnostics_by_id.setdefault(
                task_id,
                {"task_id": task_id},
            )
            record["closure_query_changed"] = changed
            metadata["closure_query_changed"] = changed
            task.task.metadata = metadata
            if not changed:
                continue
            pre_closure_id = str(
                record.get("pre_closure_task_id") or task_id
            )
            attempt = best_attempts_by_id.get(pre_closure_id, {})
            messages = (
                attempt.get("messages", [])
                if isinstance(attempt, dict)
                else []
            )
            request_id = f"closure_guided_rejudge:{task_id}"
            judge_items.append(
                {
                    "request_id": request_id,
                    "query": final_query,
                    "ground_truth": str(task.task.ground_truth or ""),
                    "messages": messages,
                }
            )
            context_by_request[request_id] = {
                "task": task,
                "task_id": task_id,
                "pre_query": pre_query,
            }

        if not judge_items:
            return list(tasks)
        judgements = self._batch_judge_outcomes(
            judge_items,
            batch_inference_fn,
            metric_name="closure_guided_rejudge",
        )

        retained: List[TaskObjective] = []
        seen_ids: set[str] = set()
        for task in tasks:
            task_id = str(task.task.task_id)
            pre_rejudge_task_id = task_id
            request_id = f"closure_guided_rejudge:{task_id}"
            context = context_by_request.get(request_id)
            if context is None:
                if task_id not in seen_ids:
                    retained.append(task)
                    seen_ids.add(task_id)
                continue
            judge_success, score = judgements.get(
                request_id,
                (False, 0.0),
            )
            choice_diagnostics = getattr(
                self,
                "last_outcome_choice_diagnostics",
                {},
            ).get(
                request_id,
                {},
            )
            frontier_score = self._choice_frontier_score(
                reward=float(score),
                diagnostics=choice_diagnostics,
            )
            accepted = bool(
                judge_success
                and self.guided_score_min
                <= frontier_score
                <= self.guided_score_max
            )
            record = diagnostics_by_id.setdefault(
                task_id,
                {"task_id": task_id},
            )
            record["closure_guided_rejudge_score"] = frontier_score
            record["closure_guided_rejudge_reward"] = float(score)
            record["closure_guided_rejudge_outcome_choice"] = (
                choice_diagnostics
            )
            record["closure_guided_rejudge_accepted"] = accepted
            metadata = dict(task.task.metadata or {})
            metadata["closure_guided_rejudge_score"] = frontier_score
            metadata["closure_guided_rejudge_reward"] = float(score)
            metadata["closure_guided_rejudge_accepted"] = accepted
            if not accepted:
                # Keep pool cardinality stable: reject the closure query
                # repair, not the already guided-feasible task.
                pre_query = str(context["pre_query"])
                metadata["canonical_closure_query_reverted"] = True
                metadata["canonical_query"] = pre_query
                metadata["canonical_closure_query_status"] = "fallback"
                if (
                    metadata.get(
                        "canonical_closure_ground_truth_status"
                    )
                    == "rewritten"
                ):
                    metadata["canonical_closure_status"] = "partial"
                else:
                    metadata["canonical_closure_status"] = "fallback"
                metadata["canonical_closure_fallback_reason"] = (
                    "closure_guided_rejudge"
                )
                metadata[
                    "canonical_closure_query_rejection_reason"
                ] = "closure_guided_rejudge"
                task.task.query = pre_query
                source_task_id = str(
                    metadata.get("source_task_id") or task_id
                )
                reverted_id = build_synthetic_task_id(
                    source_task_id,
                    pre_query,
                )
                task.task.task_id = reverted_id
                metadata["canonical_query_hash"] = canonical_query_hash(
                    pre_query
                )
                diagnostics_by_id.pop(task_id, None)
                record["task_id"] = reverted_id
                record["query"] = pre_query
                record["canonical_query"] = pre_query
                record["canonical_closure_query_reverted"] = True
                record["canonical_closure_query_status"] = "fallback"
                record["canonical_closure_status"] = metadata[
                    "canonical_closure_status"
                ]
                record["canonical_closure_fallback_reason"] = (
                    "closure_guided_rejudge"
                )
                record[
                    "canonical_closure_query_rejection_reason"
                ] = "closure_guided_rejudge"
                if reverted_id in seen_ids:
                    primary_record = diagnostics_by_id.get(
                        reverted_id, {}
                    )
                    primary_record.setdefault(
                        "canonical_closure_rejudge_merged_task_ids",
                        [],
                    ).append(pre_rejudge_task_id)
                    primary_record.setdefault(
                        "canonical_closure_rejudge_merged_diagnostics",
                        [],
                    ).append(record)
                    primary_task = next(
                        (
                            retained_task
                            for retained_task in retained
                            if str(retained_task.task.task_id)
                            == reverted_id
                        ),
                        None,
                    )
                    if primary_task is not None:
                        primary_metadata = dict(
                            primary_task.task.metadata or {}
                        )
                        primary_metadata.setdefault(
                            "canonical_closure_rejudge_merged_task_ids",
                            [],
                        ).append(pre_rejudge_task_id)
                        primary_task.task.metadata = primary_metadata
                    continue
                diagnostics_by_id[reverted_id] = record
                task_id = reverted_id
            task.task.metadata = metadata
            if task_id in seen_ids:
                continue
            retained.append(task)
            seen_ids.add(task_id)
        return retained

    def apply_post_rewrite_contract_gate(
        self,
        tasks: List[TaskObjective],
        diagnostics_by_id: Dict[str, Dict[str, ValidationValue]],
        batch_inference_fn: Callable,
    ) -> List[TaskObjective]:
        gate = getattr(self, "post_rewrite_contract_gate", None)
        if gate is None or not tasks:
            return list(tasks)
        self._assert_unique_task_ids(tasks, "post-rewrite contract gate")

        deterministic_passed: List[TaskObjective] = []
        requests: List[JudgeRequest] = []
        for task in tasks:
            task_id = task.task.task_id
            record = diagnostics_by_id.setdefault(task_id, {})
            evidence = record.get("query_replay_evidence", {})
            if not isinstance(evidence, dict):
                evidence = {}
            leakage = self._detect_query_leakage(task.objective or "")
            hard_leakage_reasons = self._hard_query_leakage_reasons(
                leakage
            )
            record["query_leakage_reasons"] = list(
                leakage.get("reasons", [])
            )
            record["query_hard_leakage_reasons"] = list(
                hard_leakage_reasons
            )
            check = gate.deterministic_check(
                canonical_query=task.objective or "",
                canonical_ground_truth=task.task.ground_truth or "",
                replay_evidence=evidence,
                leakage_reasons=hard_leakage_reasons,
            )
            composition = check.composition.to_metadata()
            record["post_rewrite_composition"] = composition
            metadata = dict(task.task.metadata or {})
            metadata["composition"] = composition
            metadata["composition_bucket"] = composition["bucket"]
            metadata["composition_domains"] = composition["domains"]
            metadata["composition_dependency_edges"] = composition[
                "dependency_edges"
            ]
            task.task.metadata = metadata
            if not check.accepted:
                record["failure_stage"] = (
                    "canonical_leakage"
                    if check.failure_reason == "canonical_query_leakage"
                    else "post_rewrite_structure"
                )
                record["post_rewrite_rejection_reason"] = check.failure_reason
                continue
            deterministic_passed.append(task)
            successful_business_actions = []
            for message in evidence.get("trajectory", []):
                if (
                    str(message.get("role", "")).lower()
                    != "assistant"
                ):
                    continue
                successful_business_actions.extend(
                    extract_business_api_calls(
                        message.get("content", "")
                    )
                )
            replay_summary = {
                "successful_business_actions": (
                    successful_business_actions
                ),
                "dependency_edges": composition.get(
                    "dependency_edges", []
                ),
                "state_changes": self._extract_state_changing_apis(
                    evidence
                ),
            }
            requests.append(
                JudgeRequest(
                    request_id=task_id,
                    messages=gate.build_judge_messages(
                        original_query=str(
                            metadata.get(
                                "generation_original_query",
                                metadata.get(
                                    "original_query",
                                    task.objective or "",
                                ),
                            )
                        ),
                        canonical_query=task.objective or "",
                        canonical_ground_truth=task.task.ground_truth or "",
                        replay_evidence=replay_summary,
                    ),
                    parser=gate.parse_judge,
                )
            )

        if not requests:
            return []
        batching = self._judge_batching_config()
        runner = BatchJudgeRunner(
            batch_inference_fn,
            min_batch_size=batching.min_batch_size,
            oom_backoff=batching.oom_backoff,
        )
        results = runner.run(
            requests,
            sampling_params=self._sampling_params_factory(temperature=0.0, max_tokens=768),
            batch_size=(
                batching.alignment_batch_size if batching.enabled else 1
            ),
            enable_thinking=False,
            progress_desc="SG Contract Check",
        )
        task_contract_metrics = runner.metrics_snapshot()
        task_contract_metrics.update(
            contract_batch_diagnostics(
                [
                    result.parsed
                    for result in results
                    if isinstance(result.parsed, dict)
                ]
            )
        )
        self._record_judge_batch_metrics(
            "task_contract", task_contract_metrics
        )
        result_by_id = {result.request_id: result for result in results}
        accepted: List[TaskObjective] = []
        for task in deterministic_passed:
            record = diagnostics_by_id[task.task.task_id]
            judge_result = result_by_id.get(task.task.task_id)
            parsed = judge_result.parsed if judge_result else None
            record["task_contract_raw_output"] = (
                judge_result.raw_output
                if judge_result is not None
                else ""
            )
            if not isinstance(parsed, dict) or not parsed.get("accepted", False):
                record["failure_stage"] = "task_contract"
                record["task_contract_error"] = (
                    judge_result.error
                    if judge_result is not None
                    else "missing_result"
                )
                record["task_contract"] = parsed or {}
                continue
            record["task_contract"] = parsed
            accepted.append(task)
        logger.info(
            "[TaskFilter-TwoStage] Post-rewrite contract/structure kept "
            f"{len(accepted)}/{len(tasks)} tasks"
        )
        return accepted
