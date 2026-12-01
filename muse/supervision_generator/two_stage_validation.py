"""Two-stage supervision validation orchestration.

The pipeline owns stage sequencing while concrete canonicalization, reference,
environment and judge algorithms are supplied as explicit operations. It never
holds a TaskFilter or SupervisionGenerationManager reference.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Mapping, Optional, Tuple, Union

from loguru import logger
from muse.legacy.schema.task import Task, TaskObjective
from muse.supervision_generator.batch_judge import BatchJudgeRunner, JudgeRequest, JudgeResult
from muse.supervision_generator.outcome_choice_judge import OutcomeChoiceResult
from muse.supervision_generator.outcome_judge import OutcomeJudgeResult
from muse.supervision_generator.supervision_generation_quality_config import JudgeBatchingConfig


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
class TwoStageValidationSettings:
    canonical_guided_rollouts: int = 1
    canonical_query_enabled: bool = False
    choice_frontier_metric: str = "completion_probability"
    direct_challenge_partial_score_min: float = 0.0
    direct_frontier_metric: str = "score"
    direct_guided_success_rate_min: float = 0.0
    direct_regular_free_success_rate_max: float = 1.0
    direct_regular_free_success_rate_min: float = 0.0
    free_rollout_temperature: float = 0.0
    free_rollouts: int = 1
    free_score_max: float = 1.0
    free_score_min: float = 0.0
    grounded_canonical: bool = False
    guided_rollout_temperature: float = 0.0
    guided_score_max: float = 1.0
    guided_score_mean_min: float = 0.0
    guided_score_min: float = 0.0
    max_learnability_gap: float = 1.0
    min_learnability_gap: float = 0.0
    query_replay_alignment_enabled: bool = False
    reference_discovery_rollouts: int = 1
    rewrite_reference_after_guided: bool = False
    rewrite_query_alignment_enabled: bool = False


@dataclass(frozen=True)
class TwoStageValidationOperations:
    sampling_params_factory: StageOperation
    outcome_choice_diagnostics: Callable[
        [], Mapping[str, Mapping[str, ValidationValue]]
    ]
    aggregate_free_probe_scores: StageOperation
    apply_canonical_guided_closure: StageOperation
    apply_post_rewrite_contract_gate: StageOperation
    batch_judge_outcomes: StageOperation
    build_pipeline_successful_replay_evidence: StageOperation
    build_query_replay_alignment_messages: StageOperation
    canonicalize_isolated_goals: StageOperation
    canonicalize_post_rewrite_queries: StageOperation
    choice_frontier_score: StageOperation
    clean_best_known_trajectory: StageOperation
    direct_guided_success_gate: StageOperation
    direct_success_rate_frontier_enabled: StageOperation
    env_validation_filter: StageOperation
    extract_state_changing_apis: StageOperation
    judge_batching_config: Callable[[], JudgeBatchingConfig]
    judge_query_replay_alignment: StageOperation
    llm_judge_single: StageOperation
    outcome_choice_enabled: StageOperation
    parse_query_replay_alignment: StageOperation
    query_replay_alignment_result: StageOperation
    record_judge_batch_metrics: StageOperation
    rejudge_closed_guided_trajectories: StageOperation
    rewrite_guided_references: StageOperation
    success_rate_stats: StageOperation

    @classmethod
    def for_empty_input(cls) -> "TwoStageValidationOperations":
        def unused(*_args: object, **_kwargs: object) -> object:
            raise AssertionError("empty input must not invoke stage operations")

        return cls(
            sampling_params_factory=unused,
            outcome_choice_diagnostics=lambda: {},
            aggregate_free_probe_scores=unused,
            apply_canonical_guided_closure=unused,
            apply_post_rewrite_contract_gate=unused,
            batch_judge_outcomes=unused,
            build_pipeline_successful_replay_evidence=unused,
            build_query_replay_alignment_messages=unused,
            canonicalize_isolated_goals=unused,
            canonicalize_post_rewrite_queries=unused,
            choice_frontier_score=unused,
            clean_best_known_trajectory=unused,
            direct_guided_success_gate=unused,
            direct_success_rate_frontier_enabled=unused,
            env_validation_filter=unused,
            extract_state_changing_apis=unused,
            judge_batching_config=lambda: JudgeBatchingConfig(),
            judge_query_replay_alignment=unused,
            llm_judge_single=unused,
            outcome_choice_enabled=unused,
            parse_query_replay_alignment=unused,
            query_replay_alignment_result=unused,
            record_judge_batch_metrics=unused,
            rejudge_closed_guided_trajectories=unused,
            rewrite_guided_references=unused,
            success_rate_stats=unused,
        )



@dataclass(frozen=True)
class TwoStageValidationRuntime:
    """Read-only dependencies shared by the three validation stages."""

    settings: TwoStageValidationSettings
    operations: TwoStageValidationOperations

    def __getattr__(self, name: str) -> object:
        if hasattr(self.settings, name):
            return getattr(self.settings, name)
        operation_name = name[1:] if name.startswith("_") else name
        if hasattr(self.operations, operation_name):
            return getattr(self.operations, operation_name)
        raise AttributeError(name)


@dataclass(frozen=True)
class ReferenceDiscoveryResult:
    tasks: List[TaskObjective]
    diagnostics: List[Dict[str, ValidationValue]]
    diagnostics_by_id: Dict[str, Dict[str, ValidationValue]]


@dataclass(frozen=True)
class GuidedFeasibilityResult:
    tasks: List[TaskObjective]
    best_attempts_by_id: Dict[str, Dict[str, ValidationValue]]


class _TwoStageValidationStage:
    def __init__(self, runtime: TwoStageValidationRuntime) -> None:
        self.runtime = runtime

    def __getattr__(self, name: str) -> object:
        return getattr(self.runtime, name)


class ReferenceDiscoveryStage(_TwoStageValidationStage):
    """Discover executable references, then rewrite and contract-check them."""

    def run(
        self,
        tasks: List[TaskObjective],
        guided_env_results: List[Dict[str, ValidationValue]],
        batch_inference_fn: Callable[
            [List[List[Dict[str, str]]], Optional[SamplingParams]],
            List[str],
        ],
        inference_fn: Callable[
            [List[Dict[str, str]], Optional[SamplingParams]],
            str,
        ],
    ) -> ReferenceDiscoveryResult:
        diagnostics: List[Dict[str, ValidationValue]] = []
        diagnostics_by_id: Dict[str, Dict[str, ValidationValue]] = {}
        discovery_feasible_tasks: List[TaskObjective] = []
        batched_alignment_results: Dict[str, Dict[str, ValidationValue]] = {}
        judge_batching = self._judge_batching_config()
        if self.query_replay_alignment_enabled and judge_batching.enabled:
            alignment_requests: List[JudgeRequest] = []
            alignment_evidence: Dict[str, Dict[str, ValidationValue]] = {}

            def parse_alignment(raw_text: str) -> Dict[str, ValidationValue]:
                parsed, parse_error = self._parse_query_replay_alignment(
                    raw_text
                )
                if parsed is None:
                    raise ValueError(parse_error or "invalid_alignment_output")
                return parsed

            for task_index, obj in enumerate(tasks):
                start = task_index * self.reference_discovery_rollouts
                task_env_results = guided_env_results[
                    start : start + self.reference_discovery_rollouts
                ]
                for attempt_index, env_result in enumerate(task_env_results):
                    messages = env_result.get("messages", [])
                    if not bool(
                        env_result.get("execution_valid", bool(messages))
                    ):
                        continue
                    evidence = (
                        self._build_pipeline_successful_replay_evidence(
                            messages
                        )
                    )
                    if not evidence.get("trajectory"):
                        continue
                    request_id = (
                        f"query_replay:{task_index}:{attempt_index}:"
                        f"{obj.task.task_id}"
                    )
                    state_changing_apis = self._extract_state_changing_apis(
                        evidence
                    )
                    alignment_requests.append(
                        JudgeRequest(
                            request_id=request_id,
                            messages=(
                                self._build_query_replay_alignment_messages(
                                    obj.objective or "",
                                    evidence,
                                    state_changing_apis,
                                )
                            ),
                            parser=parse_alignment,
                        )
                    )
                    alignment_evidence[request_id] = evidence
            if alignment_requests:
                batching = judge_batching
                runner = BatchJudgeRunner(
                    batch_inference_fn,
                    min_batch_size=batching.min_batch_size,
                    oom_backoff=batching.oom_backoff,
                )
                batch_results = runner.run(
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
                    progress_desc="SG Replay Alignment",
                )
                self._record_judge_batch_metrics(
                    "query_replay_alignment", runner.metrics_snapshot()
                )
                for result in batch_results:
                    batched_alignment_results[result.request_id] = (
                        self._query_replay_alignment_result(
                            alignment_evidence[result.request_id],
                            result.parsed
                            if isinstance(result.parsed, dict)
                            else None,
                            result.error,
                        )
                    )

        for task_index, obj in enumerate(tasks):
            start = task_index * self.reference_discovery_rollouts
            task_env_results = guided_env_results[
                start : start + self.reference_discovery_rollouts
            ]
            discovery_attempts: List[Dict[str, ValidationValue]] = []
            for attempt_index, env_result in enumerate(task_env_results):
                messages = env_result.get("messages", [])
                execution_valid = bool(
                    env_result.get("execution_valid", bool(messages))
                )
                alignment_fields: Dict[str, ValidationValue] = {}
                if execution_valid and self.query_replay_alignment_enabled:
                    replay_evidence = (
                        self._build_pipeline_successful_replay_evidence(
                            messages
                        )
                    )
                    if replay_evidence.get("trajectory"):
                        if judge_batching.enabled:
                            request_id = (
                                f"query_replay:{task_index}:{attempt_index}:"
                                f"{obj.task.task_id}"
                            )
                            alignment = batched_alignment_results.get(
                                request_id,
                                self._query_replay_alignment_result(
                                    replay_evidence,
                                    None,
                                    "alignment_inference_failed",
                                ),
                            )
                        else:
                            alignment = self._judge_query_replay_alignment(
                                query=obj.objective or "",
                                evidence=replay_evidence,
                                inference_fn=inference_fn,
                            )
                    else:
                        alignment = {
                            "accepted": False,
                            "aligned": False,
                            "score": 0.0,
                            "missing_requirements": [],
                            "unauthorized_state_changes": [],
                            "reason": "No successful replay evidence was available.",
                            "state_changing_apis": [],
                            "rejection_reason": (
                                "missing_successful_replay_evidence"
                            ),
                        }
                    discovery_accepted = bool(alignment["accepted"])
                    discovery_score = float(alignment["score"])
                    alignment_fields = {
                        "query_replay_evidence": replay_evidence,
                        "query_replay_aligned": bool(alignment["accepted"]),
                        "query_replay_alignment_score": float(
                            alignment["score"]
                        ),
                        "query_replay_missing_requirements": list(
                            alignment["missing_requirements"]
                        ),
                        "query_replay_unauthorized_state_changes": list(
                            alignment["unauthorized_state_changes"]
                        ),
                        "query_replay_alignment_reason": str(
                            alignment["reason"]
                        ),
                        "query_replay_state_changing_apis": list(
                            alignment["state_changing_apis"]
                        ),
                        "query_replay_alignment_rejection_reason": alignment[
                            "rejection_reason"
                        ],
                    }
                elif execution_valid:
                    discovery_accepted, discovery_score = (
                        self._llm_judge_single(
                        query=obj.objective or "",
                        ground_truth=obj.task.ground_truth or "",
                        ground_truth_traj=None,
                        messages=messages,
                        inference_fn=inference_fn,
                    )
                    )
                else:
                    discovery_accepted, discovery_score = False, 0.0
                    if self.query_replay_alignment_enabled:
                        alignment_fields = {
                            "query_replay_aligned": False,
                            "query_replay_alignment_score": 0.0,
                            "query_replay_missing_requirements": [],
                            "query_replay_unauthorized_state_changes": [],
                            "query_replay_alignment_reason": "",
                            "query_replay_state_changing_apis": [],
                            "query_replay_alignment_rejection_reason": (
                                "invalid_execution"
                            ),
                        }
                attempt = dict(env_result)
                attempt.update(
                    {
                        "reference_discovery_accepted": bool(
                            discovery_accepted
                        ),
                        "reference_discovery_score": float(
                            discovery_score
                        ),
                        "reference_discovery_execution_valid": execution_valid,
                    }
                )
                attempt.update(alignment_fields)
                discovery_attempts.append(attempt)

            if discovery_attempts:
                best_attempt = max(
                    discovery_attempts,
                    key=lambda item: (
                        bool(
                            item.get(
                                "reference_discovery_accepted", False
                            )
                        ),
                        float(
                            item.get("reference_discovery_score", 0.0)
                        ),
                    ),
                )
                discovery_scores = [
                    float(item["reference_discovery_score"])
                    for item in discovery_attempts
                ]
                discovery_score_best = float(
                    best_attempt["reference_discovery_score"]
                )
            else:
                best_attempt = {}
                discovery_scores = []
                discovery_score_best = 0.0

            messages = best_attempt.get("messages", [])
            execution_valid = bool(
                best_attempt.get(
                    "reference_discovery_execution_valid", False
                )
            )
            discovery_accepted = bool(
                best_attempt.get("reference_discovery_accepted", False)
            )
            discovery_feasible = bool(
                execution_valid
                and discovery_accepted
            )
            record = dict(best_attempt)
            record.update(
                {
                    "reference_discovery_score_best": discovery_score_best,
                    "reference_discovery_scores": discovery_scores,
                    "reference_discovery_rollout_count": len(
                        discovery_attempts
                    ),
                    "reference_discovery_attempts": discovery_attempts,
                    "reference_discovery_feasible": discovery_feasible,
                    "best_known_trajectory_saved": False,
                    "frontier_selected": False,
                }
            )
            diagnostics.append(record)
            diagnostics_by_id[obj.task.task_id] = record

            if not discovery_feasible:
                record["failure_stage"] = "reference_discovery"
                continue

            if self.rewrite_reference_after_guided:
                rewrite_evidence = best_attempt.get("query_replay_evidence")
                if not isinstance(rewrite_evidence, dict):
                    rewrite_evidence = (
                        self._build_pipeline_successful_replay_evidence(
                            messages
                        )
                    )
                best_known = rewrite_evidence["trajectory"]
            else:
                rewrite_evidence = None
                best_known = self._clean_best_known_trajectory(messages)
            metadata = dict(obj.task.metadata or {})
            metadata["best_known_trajectory"] = best_known
            if rewrite_evidence is not None:
                metadata["reference_rewrite_evidence"] = rewrite_evidence
            # Keep the established rollout-manager key for backward compatibility.
            metadata["reference_discovery_score_best"] = (
                discovery_score_best
            )
            metadata["reference_discovery_scores"] = discovery_scores
            metadata["reference_discovery_rollout_count"] = len(
                discovery_attempts
            )
            obj.task.metadata = metadata
            record["best_known_trajectory_saved"] = True
            if rewrite_evidence is not None:
                record["reference_successful_api_sequence"] = list(
                    rewrite_evidence.get("successful_api_sequence", [])
                )
                record["reference_failed_step_count"] = int(
                    rewrite_evidence.get("failed_step_count", 0)
                )
                record["reference_redaction_count"] = int(
                    rewrite_evidence.get("redaction_count", 0)
                )
            discovery_feasible_tasks.append(obj)

        if self.query_replay_alignment_enabled:
            alignment_attempts = [
                attempt
                for record in diagnostics
                for attempt in record.get(
                    "reference_discovery_attempts", []
                )
                if "query_replay_aligned" in attempt
            ]
            aligned_count = sum(
                bool(attempt.get("query_replay_aligned", False))
                for attempt in alignment_attempts
            )
            unauthorized_count = sum(
                bool(
                    attempt.get(
                        "query_replay_unauthorized_state_changes", []
                    )
                )
                for attempt in alignment_attempts
            )
            missing_count = sum(
                bool(attempt.get("query_replay_missing_requirements", []))
                for attempt in alignment_attempts
            )
            malformed_count = sum(
                str(
                    attempt.get(
                        "query_replay_alignment_rejection_reason", ""
                    )
                ).startswith("invalid_")
                or attempt.get("query_replay_alignment_rejection_reason")
                == "alignment_inference_failed"
                for attempt in alignment_attempts
            )
            logger.info(
                "[TaskFilter-TwoStage] Query-replay alignment: "
                f"aligned={aligned_count}/{len(alignment_attempts)}, "
                f"unauthorized={unauthorized_count}, missing={missing_count}, "
                f"malformed_or_failed={malformed_count}, "
                f"passed_to_rewrite={len(discovery_feasible_tasks)}"
            )

        logger.info(
            "[TaskFilter-TwoStage] Reference discovery kept "
            f"{len(discovery_feasible_tasks)}/{len(tasks)} tasks"
        )
        if not discovery_feasible_tasks:
            return ReferenceDiscoveryResult([], diagnostics, diagnostics_by_id)

        # Rewrite from successful replay evidence. Once enabled, invalid
        # rewrites are fail-closed and cannot proceed to query-only probes.
        if getattr(self, "rewrite_query_alignment_enabled", False):
            discovery_feasible_tasks = self._rewrite_guided_references(
                discovery_feasible_tasks,
                diagnostics_by_id,
                batch_inference_fn,
                inference_fn,
            )
        else:
            discovery_feasible_tasks = self._rewrite_guided_references(
                discovery_feasible_tasks,
                diagnostics_by_id,
                batch_inference_fn,
            )
        if not discovery_feasible_tasks:
            logger.info(
                f"[TaskFilter-TwoStage] No task retained after reference rewrite"
            )
            return ReferenceDiscoveryResult([], diagnostics, diagnostics_by_id)
        retained_after_rewrite = {
            obj.task.task_id for obj in discovery_feasible_tasks
        }
        for task_id, record in diagnostics_by_id.items():
            if task_id not in retained_after_rewrite and not record.get(
                "failure_stage"
            ):
                record["failure_stage"] = (
                    "rewrite_query_alignment"
                    if record.get("rewrite_query_alignment_rejection_reason")
                    else "reference_rewrite"
                )
        if self.canonical_query_enabled:
            if self.grounded_canonical:
                discovery_feasible_tasks = (
                    self._canonicalize_isolated_goals(
                        discovery_feasible_tasks,
                        diagnostics_by_id,
                        batch_inference_fn,
                    )
                )
            else:
                discovery_feasible_tasks = (
                    self._canonicalize_post_rewrite_queries(
                        discovery_feasible_tasks,
                        diagnostics_by_id,
                        batch_inference_fn,
                    )
                )
            if not discovery_feasible_tasks:
                logger.info(
                    f"[TaskFilter-TwoStage] No task retained after canonical "
                    "outcome-query rewrite"
                )
                return ReferenceDiscoveryResult([], diagnostics, diagnostics_by_id)
        discovery_feasible_tasks = self._apply_post_rewrite_contract_gate(
            discovery_feasible_tasks,
            diagnostics_by_id,
            batch_inference_fn,
        )
        if not discovery_feasible_tasks:
            logger.info(
                f"[TaskFilter-TwoStage] No task retained after post-rewrite "
                "contract/structure validation"
            )
            return ReferenceDiscoveryResult([], diagnostics, diagnostics_by_id)

        return ReferenceDiscoveryResult(
            discovery_feasible_tasks,
            diagnostics,
            diagnostics_by_id,
        )


class GuidedFeasibilityStage(_TwoStageValidationStage):
    """Validate canonical references and retain grounded guided trajectories."""

    def run(
        self,
        discovery_feasible_tasks: List[TaskObjective],
        diagnostics_by_id: Dict[str, Dict[str, ValidationValue]],
        batch_inference_fn: Callable[
            [List[List[Dict[str, str]]], Optional[SamplingParams]],
            List[str],
        ],
        inference_fn: Callable[
            [List[Dict[str, str]], Optional[SamplingParams]],
            str,
        ],
    ) -> GuidedFeasibilityResult:
        judge_batching = self._judge_batching_config()
        canonical_guided_tasks = [
            obj
            for obj in discovery_feasible_tasks
            for _ in range(self.canonical_guided_rollouts)
        ]
        _, canonical_guided_results = self._env_validation_filter(
            canonical_guided_tasks,
            batch_inference_fn,
            inject_solution=True,
            rollout_temperature=self.guided_rollout_temperature,
        )
        guided_attempts_by_id: Dict[str, List[Dict[str, ValidationValue]]] = {
            obj.task.task_id: [] for obj in discovery_feasible_tasks
        }
        guided_judge_items = []
        for rollout_index, obj in enumerate(canonical_guided_tasks):
            if not judge_batching.enabled:
                break
            env_result = (
                canonical_guided_results[rollout_index]
                if rollout_index < len(canonical_guided_results)
                else {}
            )
            messages = env_result.get("messages", [])
            if bool(env_result.get("execution_valid", bool(messages))):
                guided_judge_items.append(
                    {
                        "request_id": f"guided:{rollout_index}:{obj.task.task_id}",
                        "query": obj.objective or "",
                        "ground_truth": obj.task.ground_truth or "",
                        "ground_truth_traj": (
                            (obj.task.metadata or {}).get("gt_traj")
                            or (obj.task.metadata or {}).get("source_gt_traj")
                        ),
                        "messages": messages,
                    }
                )
        guided_judgements = (
            self._batch_judge_outcomes(
                guided_judge_items,
                batch_inference_fn,
                metric_name="guided_outcome",
                progress_desc="SG Guided Judge",
            )
            if judge_batching.enabled
            else {}
        )
        for rollout_index, obj in enumerate(canonical_guided_tasks):
            env_result = (
                canonical_guided_results[rollout_index]
                if rollout_index < len(canonical_guided_results)
                else {}
            )
            messages = env_result.get("messages", [])
            execution_valid = bool(
                env_result.get("execution_valid", bool(messages))
            )
            if execution_valid:
                if judge_batching.enabled:
                    judge_success, guided_score = guided_judgements.get(
                        f"guided:{rollout_index}:{obj.task.task_id}",
                        (False, 0.0),
                    )
                else:
                    judge_success, guided_score = self._llm_judge_single(
                        query=obj.objective or "",
                        ground_truth=obj.task.ground_truth or "",
                        ground_truth_traj=None,
                        messages=messages,
                        inference_fn=inference_fn,
                    )
            else:
                judge_success, guided_score = False, 0.0
            attempt = dict(env_result)
            guided_request_id = (
                f"guided:{rollout_index}:{obj.task.task_id}"
            )
            attempt.update(
                {
                    "guided_outcome_judge_success": bool(judge_success),
                    "guided_outcome_score": float(guided_score),
                    "guided_outcome_execution_valid": execution_valid,
                }
            )
            if self._outcome_choice_enabled():
                attempt["outcome_choice"] = (
                    self._outcome_choice_diagnostics().get(
                        guided_request_id,
                        {},
                    )
                )
            attempt["guided_frontier_score"] = self._choice_frontier_score(
                reward=float(guided_score),
                diagnostics=attempt.get("outcome_choice"),
            )
            guided_attempts_by_id[obj.task.task_id].append(attempt)

        guided_feasible_tasks: List[TaskObjective] = []
        best_guided_attempts_by_id: Dict[str, Dict[str, ValidationValue]] = {}
        for obj in discovery_feasible_tasks:
            task_id = obj.task.task_id
            attempts_for_task = guided_attempts_by_id.get(task_id, [])
            reward_scores = [
                float(attempt["guided_outcome_score"])
                for attempt in attempts_for_task
            ]
            guided_soft_scores = [
                float(attempt.get("outcome_choice", {}).get("soft_score", 0.0))
                for attempt in attempts_for_task
                if isinstance(attempt.get("outcome_choice"), Mapping)
            ]
            guided_completion_probabilities = [
                float(
                    attempt.get("outcome_choice", {}).get(
                        "completion_probability",
                        0.0,
                    )
                )
                for attempt in attempts_for_task
                if isinstance(attempt.get("outcome_choice"), Mapping)
            ]
            scores = [
                float(
                    attempt.get(
                        "guided_frontier_score",
                        attempt["guided_outcome_score"],
                    )
                )
                for attempt in attempts_for_task
            ]
            score_mean = sum(scores) / len(scores) if scores else 0.0
            best_attempt = (
                max(
                    attempts_for_task,
                    key=lambda attempt: float(
                        attempt.get(
                            "guided_frontier_score",
                            attempt["guided_outcome_score"],
                        )
                    ),
                )
                if attempts_for_task
                else {}
            )
            score_best = float(
                best_attempt.get(
                    "guided_frontier_score",
                    best_attempt.get("guided_outcome_score", 0.0),
                )
            )
            reward_best = float(
                best_attempt.get("guided_outcome_score", 0.0)
            )
            guided_successes = [
                bool(
                    attempt.get("guided_outcome_execution_valid", False)
                    and attempt.get("guided_outcome_judge_success", False)
                )
                for attempt in attempts_for_task
            ]
            if self._direct_success_rate_frontier_enabled():
                guided_feasible, guided_success_stats = (
                    self._direct_guided_success_gate(guided_successes)
                )
            else:
                guided_feasible = bool(
                    attempts_for_task
                    and best_attempt.get(
                        "guided_outcome_execution_valid", False
                    )
                    and best_attempt.get(
                        "guided_outcome_judge_success", False
                    )
                    and self.guided_score_min
                    <= score_best
                    <= self.guided_score_max
                    and score_mean >= self.guided_score_mean_min
                )
                guided_success_stats = self._success_rate_stats(
                    guided_successes,
                    expected_rollouts=self.canonical_guided_rollouts,
                    prefix="guided",
                )
            record = diagnostics_by_id[task_id]
            record.update(
                {
                    "guided_outcome_scores": scores,
                    "guided_reward_scores": reward_scores,
                    "guided_soft_scores": guided_soft_scores,
                    "guided_completion_probabilities": (
                        guided_completion_probabilities
                    ),
                    "guided_outcome_best": score_best,
                    "guided_outcome_score_best": score_best,
                    "guided_reward_best": reward_best,
                    "guided_outcome_mean": score_mean,
                    "guided_outcome_rollout_count": len(
                        attempts_for_task
                    ),
                    "guided_outcome_attempts": attempts_for_task,
                    "guided_feasible": guided_feasible,
                    # Backward-compatible aliases for downstream readers.
                    "guided_scores": scores,
                    "guided_score_best": score_best,
                    "guided_score_mean": score_mean,
                    "guided_rollout_count": len(attempts_for_task),
                    **guided_success_stats,
                }
            )
            metadata = dict(obj.task.metadata or {})
            metadata.update(
                {
                    "guided_outcome_scores": scores,
                    "guided_reward_scores": reward_scores,
                    "guided_soft_scores": guided_soft_scores,
                    "guided_completion_probabilities": (
                        guided_completion_probabilities
                    ),
                    "guided_outcome_best": score_best,
                    "guided_outcome_score_best": score_best,
                    "guided_reward_best": reward_best,
                    "guided_outcome_mean": score_mean,
                    "guided_outcome_rollout_count": len(
                        attempts_for_task
                    ),
                    "guided_scores": scores,
                    "guided_score_best": score_best,
                    "guided_score_mean": score_mean,
                    "guided_rollout_count": len(attempts_for_task),
                    **guided_success_stats,
                }
            )
            if guided_feasible:
                best_guided_attempts_by_id[task_id] = best_attempt
                canonical_trajectory = self._clean_best_known_trajectory(
                    best_attempt.get("messages", [])
                )
                metadata["gt_traj"] = canonical_trajectory
                metadata["gt_traj_score"] = score_best
                metadata["gt_traj_reward"] = reward_best
                record["canonical_guided_trajectory_saved"] = bool(
                    canonical_trajectory
                )
                guided_feasible_tasks.append(obj)
            else:
                record["failure_stage"] = "guided_feasibility"
            obj.task.metadata = metadata

        guided_policy = (
            "success_rate>="
            f"{self.direct_guided_success_rate_min:.3f}"
            if self._direct_success_rate_frontier_enabled()
            else (
                f"score=[{self.guided_score_min:.2f}, "
                f"{self.guided_score_max:.2f}]"
            )
        )
        logger.info(
            "[TaskFilter-TwoStage] Canonical guided outcome "
            f"({guided_policy}) kept {len(guided_feasible_tasks)}/"
            f"{len(discovery_feasible_tasks)} tasks using "
            f"{self.canonical_guided_rollouts} rollout(s) each"
        )
        if not guided_feasible_tasks:
            return GuidedFeasibilityResult([], {})

        guided_feasible_tasks = self._apply_canonical_guided_closure(
            guided_feasible_tasks,
            best_guided_attempts_by_id,
            diagnostics_by_id,
            batch_inference_fn,
        )
        guided_feasible_tasks = (
            self._rejudge_closed_guided_trajectories(
                guided_feasible_tasks,
                best_guided_attempts_by_id,
                diagnostics_by_id,
                batch_inference_fn,
                inference_fn,
            )
        )

        return GuidedFeasibilityResult(
            guided_feasible_tasks,
            best_guided_attempts_by_id,
        )


class FreeFrontierStage(_TwoStageValidationStage):
    """Probe closed-book behavior and select the learnability frontier."""

    def run(
        self,
        guided_feasible_tasks: List[TaskObjective],
        diagnostics_by_id: Dict[str, Dict[str, ValidationValue]],
        batch_inference_fn: Callable[
            [List[List[Dict[str, str]]], Optional[SamplingParams]],
            List[str],
        ],
        inference_fn: Callable[
            [List[Dict[str, str]], Optional[SamplingParams]],
            str,
        ],
    ) -> List[TaskObjective]:
        judge_batching = self._judge_batching_config()
        probe_tasks = [
            obj
            for obj in guided_feasible_tasks
            for _ in range(self.free_rollouts)
        ]
        _, free_env_results = self._env_validation_filter(
            probe_tasks,
            batch_inference_fn,
            inject_solution=False,
            rollout_temperature=self.free_rollout_temperature,
        )

        free_scores_by_id: Dict[str, List[float]] = {
            obj.task.task_id: [] for obj in guided_feasible_tasks
        }
        free_probe_records_by_id: Dict[str, List[Dict[str, ValidationValue]]] = {
            obj.task.task_id: [] for obj in guided_feasible_tasks
        }
        free_judge_items = []
        for rollout_index, obj in enumerate(probe_tasks):
            if not judge_batching.enabled:
                break
            env_result = (
                free_env_results[rollout_index]
                if rollout_index < len(free_env_results)
                else {}
            )
            messages = env_result.get("messages", [])
            if bool(env_result.get("execution_valid", bool(messages))):
                free_judge_items.append(
                    {
                        "request_id": f"free:{rollout_index}:{obj.task.task_id}",
                        "query": obj.objective or "",
                        "ground_truth": obj.task.ground_truth or "",
                        "ground_truth_traj": (
                            (obj.task.metadata or {}).get("gt_traj")
                            or (obj.task.metadata or {}).get("source_gt_traj")
                        ),
                        "messages": messages,
                    }
                )
        free_judgements = (
            self._batch_judge_outcomes(
                free_judge_items,
                batch_inference_fn,
                metric_name="free_outcome",
                progress_desc="SG Free Judge",
            )
            if judge_batching.enabled
            else {}
        )
        for rollout_index, obj in enumerate(probe_tasks):
            env_result = (
                free_env_results[rollout_index]
                if rollout_index < len(free_env_results)
                else {}
            )
            task_id = obj.task.task_id
            messages = env_result.get("messages", [])
            execution_valid = bool(env_result.get("execution_valid", bool(messages)))
            if execution_valid:
                if judge_batching.enabled:
                    judgement = free_judgements.get(
                        f"free:{rollout_index}:{obj.task.task_id}",
                        OutcomeJudgeResult.invalid("missing_judge_result"),
                    )
                else:
                    judgement = self._llm_judge_single(
                        query=obj.objective or "",
                        ground_truth=obj.task.ground_truth or "",
                        ground_truth_traj=None,
                        messages=messages,
                        inference_fn=inference_fn,
                    )
            else:
                judgement = OutcomeJudgeResult.invalid("execution_invalid")
            judge_success, free_score = judgement
            judge_valid = bool(getattr(judgement, "judge_valid", True))
            free_request_id = f"free:{rollout_index}:{obj.task.task_id}"
            outcome_choice = (
                self._outcome_choice_diagnostics().get(
                    free_request_id,
                    {},
                )
                if self._outcome_choice_enabled()
                else None
            )
            frontier_score = self._choice_frontier_score(
                reward=float(free_score),
                diagnostics=outcome_choice,
            )
            free_scores_by_id[task_id].append(frontier_score)
            free_probe_record = dict(env_result)
            free_probe_record.update(
                {
                    "free_judge_success": judge_success,
                    "free_score": frontier_score,
                    "free_reward": float(free_score),
                    "free_execution_valid": execution_valid,
                    "judge_valid": judge_valid,
                    "judge_error": getattr(judgement, "judge_error", None),
                }
            )
            if self._outcome_choice_enabled():
                free_probe_record["outcome_choice"] = outcome_choice
            free_probe_records_by_id[task_id].append(free_probe_record)

        selected: List[TaskObjective] = []
        for obj in guided_feasible_tasks:
            task_id = obj.task.task_id
            metadata = obj.task.metadata or {}
            guided_score_best = float(
                metadata.get(
                    "guided_outcome_score_best",
                    metadata.get(
                        "guided_score_best",
                        metadata.get("guided_score", 0.0),
                    ),
                )
            )
            guided_score_mean = float(
                metadata.get(
                    "guided_outcome_mean",
                    metadata.get("guided_score_mean", guided_score_best),
                )
            )
            free_probe_records = free_probe_records_by_id.get(task_id, [])
            valid_free_probes = [
                probe
                for probe in free_probe_records
                if bool(probe.get("free_execution_valid", False))
                and bool(probe.get("judge_valid", True))
            ]
            invalid_free_count = len(free_probe_records) - len(valid_free_probes)
            valid_free_scores = [
                float(probe.get("free_score", 0.0))
                for probe in valid_free_probes
            ]
            free_reward_scores = [
                float(probe.get("free_reward", probe.get("free_score", 0.0)))
                for probe in valid_free_probes
            ]
            free_successes = [
                bool(probe.get("free_judge_success", False))
                for probe in valid_free_probes
            ]
            is_frontier, aggregate = self._aggregate_free_probe_scores(
                guided_score_best=guided_score_best,
                guided_score_mean=guided_score_mean,
                free_scores=valid_free_scores,
                guided_successes=metadata.get("guided_successes", []),
                free_successes=free_successes,
                free_reward_scores=free_reward_scores,
            )
            free_execution_incomplete = bool(
                invalid_free_count > 0
                or len(valid_free_probes) < self.free_rollouts
            )
            if free_execution_incomplete:
                is_frontier = False
                aggregate["frontier_selected"] = False
                aggregate["frontier_kind"] = "rejected"
            aggregate["free_valid_execution_count"] = len(valid_free_probes)
            aggregate["free_invalid_execution_count"] = invalid_free_count
            record = diagnostics_by_id[task_id]
            record.update(aggregate)
            record["free_probes"] = free_probe_records

            free_soft_scores = [
                float(probe.get("outcome_choice", {}).get("soft_score", 0.0))
                for probe in valid_free_probes
                if isinstance(probe.get("outcome_choice"), Mapping)
            ]
            free_completion_probabilities = [
                float(
                    probe.get("outcome_choice", {}).get(
                        "completion_probability",
                        0.0,
                    )
                )
                for probe in valid_free_probes
                if isinstance(probe.get("outcome_choice"), Mapping)
            ]
            aggregate.update(
                {
                    "frontier_metric": (
                        self.choice_frontier_metric
                        if self._outcome_choice_enabled()
                        else self.direct_frontier_metric
                    ),
                    "free_reward_scores": free_reward_scores,
                    "free_soft_scores": free_soft_scores,
                    "free_soft_score_mean": (
                        sum(free_soft_scores) / len(free_soft_scores)
                        if free_soft_scores
                        else 0.0
                    ),
                    "free_completion_probabilities": (
                        free_completion_probabilities
                    ),
                    "free_completion_probability_mean": (
                        sum(free_completion_probabilities)
                        / len(free_completion_probabilities)
                        if free_completion_probabilities
                        else 0.0
                    ),
                    "completion_probability_gap": (
                        aggregate["learnability_gap"]
                        if self._outcome_choice_enabled()
                        and self.choice_frontier_metric
                        == "completion_probability"
                        else None
                    ),
                }
            )
            record.update(aggregate)

            metadata = dict(obj.task.metadata or {})
            metadata.update(aggregate)
            obj.task.metadata = metadata
            obj.reward = aggregate["free_score_mean"]
            if is_frontier:
                record["failure_stage"] = "selected"
                selected.append(obj)
            elif free_execution_incomplete:
                record["failure_stage"] = "free_execution_invalid"
            elif self._direct_success_rate_frontier_enabled():
                if aggregate["free_success_rate"] > (
                    self.direct_regular_free_success_rate_max
                ):
                    record["failure_stage"] = "free_too_easy"
                elif aggregate["learnability_gap"] < (
                    self.min_learnability_gap
                ):
                    record["failure_stage"] = "gap_below_min"
                elif aggregate["learnability_gap"] > (
                    self.max_learnability_gap
                ):
                    record["failure_stage"] = "gap_above_max"
                elif (
                    aggregate["free_success_count"] == 0
                    and aggregate["free_score_best"]
                    < self.direct_challenge_partial_score_min
                ):
                    record["failure_stage"] = "free_no_partial_progress"
                else:
                    record["failure_stage"] = "free_success_rate_rejected"
            elif aggregate["free_score_mean"] < self.free_score_min:
                record["failure_stage"] = "free_below_min"
            elif aggregate["free_score_mean"] > self.free_score_max:
                record["failure_stage"] = "free_above_max"
            elif aggregate["learnability_gap"] > (
                self.max_learnability_gap
            ):
                record["failure_stage"] = "gap_above_max"
            else:
                record["failure_stage"] = "gap_below_min"

        frontier_policy = (
            "success_rate=["
            f"{self.direct_regular_free_success_rate_min:.3f}, "
            f"{self.direct_regular_free_success_rate_max:.3f}]"
            if self._direct_success_rate_frontier_enabled()
            else (
                f"score=[{self.free_score_min:.2f}, "
                f"{self.free_score_max:.2f}]"
            )
        )
        logger.info(
            "[TaskFilter-TwoStage] Query-only frontier "
            f"({frontier_policy}) kept "
            f"{len(selected)}/{len(guided_feasible_tasks)} "
            "canonical-guided-feasible tasks "
            f"using {self.free_rollouts} probe(s) each; "
            f"gap=[{self.min_learnability_gap:.2f}, "
            f"{self.max_learnability_gap:.2f}]"
        )
        return selected


class TwoStageValidationPipeline:
    """Coordinate explicit discovery, guided, and free-frontier stages."""

    def __init__(
        self,
        settings: TwoStageValidationSettings,
        operations: TwoStageValidationOperations,
    ) -> None:
        runtime = TwoStageValidationRuntime(settings, operations)
        self.reference_discovery = ReferenceDiscoveryStage(runtime)
        self.guided_feasibility = GuidedFeasibilityStage(runtime)
        self.free_frontier = FreeFrontierStage(runtime)

    def run(
        self,
        tasks: List[TaskObjective],
        guided_env_results: List[Dict[str, ValidationValue]],
        batch_inference_fn: Callable[
            [List[List[Dict[str, str]]], Optional[SamplingParams]],
            List[str],
        ],
        inference_fn: Callable[
            [List[Dict[str, str]], Optional[SamplingParams]],
            str,
        ],
    ) -> Tuple[List[TaskObjective], List[Dict[str, ValidationValue]]]:
        """Run reference discovery, canonical guided outcome, then free outcome."""
        if not tasks:
            return [], []
        discovery = self.reference_discovery.run(
            tasks,
            guided_env_results,
            batch_inference_fn,
            inference_fn,
        )
        if not discovery.tasks:
            return [], discovery.diagnostics
        guided = self.guided_feasibility.run(
            discovery.tasks,
            discovery.diagnostics_by_id,
            batch_inference_fn,
            inference_fn,
        )
        if not guided.tasks:
            return [], discovery.diagnostics
        selected = self.free_frontier.run(
            guided.tasks,
            discovery.diagnostics_by_id,
            batch_inference_fn,
            inference_fn,
        )
        return selected, discovery.diagnostics
