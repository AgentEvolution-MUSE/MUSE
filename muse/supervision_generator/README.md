[English](README.md) | [简体中文](README.zh-CN.md)

# Interaction-grounded supervision

Explore source tasks, propose synthetic tasks, validate semantics/outcomes, maintain the soft pool and route generated data to consumers.

## Interfaces and ownership

SupervisionGenerationManager orchestrates pool lifecycle. resolve_env_profile prioritizes explicit profile, configured file, built-in profile and default, followed by validation. EnvProfile describes environment entities and preferences, while inference ports and validation/selection pipelines separate distinct responsibilities.

## Configuration

supervision_generator.enabled controls construction and `supervision_generator.type` (default `base`) selects the registered factory. env_profile_path and task_preference describe tasks, while filtering and pool lifecycle have dedicated options. Enabled dependency failures are explicit. The default `base` pipeline is rejected for BFCL/Multi-Hop Reasoning, and registering an environment-specific `supervision_generator` bypasses that default-pipeline restriction.

## How to extend

Register a `supervision_generator` factory taking `(env_manager, env_type, config)` and select it through `supervision_generator.type` to plug in a new supervision or task-synthesis strategy. For AppWorld, modify a narrow candidate/filter/selection stage while retaining lifecycle. For a new environment audit exploration actions, reset/replay, termination, canonical identity, task contracts, objective verification and tool semantics. A profile file alone is insufficient because some validators still encode AppWorld behavior.

See the [extension guide](../../docs/extending.md) for registration and YAML examples.

## Invariants and validation

Keep generated IDs separate from source IDs and preserve objective/ground-truth provenance and task exclusions. Test rejection, refresh, retirement, source reuse and consumer-specific budgets. Prompt changes may affect algorithm behavior even without changing YAML.

`JudgeOutput` preserves inference errors alongside text. `OutcomeJudgeResult` retains `(success, score)` unpacking and adds `judge_valid` and `judge_error`. Custom judges should retain this metadata when forwarding results. Free-frontier validation rejects incomplete execution or invalid judgments through `free_execution_incomplete`, and mastery refresh excludes invalid judgments from score aggregation. A valid zero score remains a measured task outcome.

## Source map

These are source entry points. Consult the contracts above to distinguish extension APIs from implementation helpers.

| File | Entry points / responsibility |
| --- | --- |
| [__init__.py](__init__.py) | Self-supervision_generation package with lazy public imports. |
| [async_explorer.py](async_explorer.py) | `SupervisionGenerationRolloutAdapter`, `AsyncSupervisionGenerationExplorer`. SupervisionGeneration exploration adapter for the unified async rollout runtime. |
| [async_judge.py](async_judge.py) | `AsyncJudgeRunner`. Independent asynchronous execution for SG judge requests. |
| [async_semantic_pipeline.py](async_semantic_pipeline.py) | `AsyncSemanticTwoStagePipeline`. Run the main-aligned SG decision pipeline with async dependencies. |
| [batch_judge.py](batch_judge.py) | `JudgeOutput`, `JudgeRequest`, `JudgeResult`, `BatchJudgeRunner` |
| [candidate_difficulty_prior.py](candidate_difficulty_prior.py) | `QueryDifficultyPriorRunner` |
| [candidate_filter.py](candidate_filter.py) | `CandidateFilterSettings`, `CandidateFilterResult`, `TaskCandidatePrefilter`. Cheap, deterministic candidate filtering before environment rollouts. |
| [candidate_preselector.py](candidate_preselector.py) | `CandidatePreselectionConfig`, `PreselectionResult`, `summarize_candidate_distribution`, `StructureCoveragePreselector` |
| [canonical_identity.py](canonical_identity.py) | `normalize_canonical_query`, `canonical_query_hash`, `build_synthetic_task_id`. Stable identity helpers shared by canonical SG stages. |
| [canonicalization_pipeline.py](canonicalization_pipeline.py) | `CanonicalizedCandidate`, `CanonicalizationSettings`, `CanonicalizationOperations`, `CanonicalizationPipeline`. Canonical query and guided-closure stages for supervision generation. |
| [consumer_router.py](consumer_router.py) | `SyntheticTaskConsumerRouter`. Route validated synthetic tasks to component-specific rollout pools. |
| [coverage_planner.py](coverage_planner.py) | `normalize_business_domain`, `CoverageAnchor`, `ExplorationCoverageConfig`, `BalancedAnchorPlanner` |
| [env_profile.py](env_profile.py) | `EnvEntityOperation`, `EnvEntity`, `TaskPreference`, `apply_task_preference_config`, `EnvProfile`. Structured environment profile data and phase-specific guidance. |
| [env_profile_resolver.py](env_profile_resolver.py) | `resolve_env_profile`. Resolve the EnvProfile for Supervision Generation. |
| [environment_validation.py](environment_validation.py) | `ResultFuture`, `EnvironmentManagerPort`, `ValidationLogger`, `EnvironmentValidationSettings`, `TaskEnvironmentValidator`. Environment rollout validation stage for Supervision Generation. |
| [explorer.py](explorer.py) | `ExplorationTrajectory`, `Explorer`. Environment explorer (Explorer). |
| [filter_pipeline.py](filter_pipeline.py) | `PipelineLogger`, `OracleFilter`, `EnvironmentFilter`, `TwoStageFilter`, `LLMFilter`, `FilterPipelineSettings`. Top-level TaskFilter stage orchestration without validation algorithms. |
| [inference_port.py](inference_port.py) | `SupervisionGenerationRequest`, `SupervisionInferencePort`. Native asynchronous inference boundary for Supervision Generation. |
| [mastery_tracker.py](mastery_tracker.py) | `PoolRetirementConfig`, `SyntheticTaskMasteryTracker`. Track stable mastery evidence for active synthetic tasks. |
| [objective_retrieval.py](objective_retrieval.py) | `TaskObjectiveRetrieval`, `NaiveTaskObjectiveRetrieval`. Retrieve generated objectives by source_task_id to inject a "do not repeat objectives already generated for this seed" instruction during summarization. |
| [outcome_choice_judge.py](outcome_choice_judge.py) | `OutcomeChoice`, `OutcomeChoiceConfig`, `OutcomeChoiceResult`, `score_outcome_choice_logprobs`, `build_outcome_choice_messages`. Choice-logits outcome scoring for synthetic SupervisionGeneration tasks. |
| [outcome_judge.py](outcome_judge.py) | `OutcomeJudgeResult`, `OutcomeJudgeSettings`, `TaskOutcomeJudge`. Rollout-facing outcome-judge prompt and parsing service. |
| [prelude_profiles.py](prelude_profiles.py) | `get_appworld_profile`, `get_prelude_profile`. AppWorld environment profile for supervision generation. |
| [prompts.py](prompts.py) | `build_exploration_prompt`, `build_exploration_bootstrap`, `build_exploration_anchor_instruction`, `build_summarize_system_prompt`, `build_summarize_user_prompt`. Supervision Generation prompt templates. |
| [reference_validation_pipeline.py](reference_validation_pipeline.py) | `ReferenceValidationSettings`, `ReferenceValidationOperations`, `ReferenceValidationPipeline`. Reference rewrite, rejudging and post-contract validation stages. |
| [soft_pool_lifecycle.py](soft_pool_lifecycle.py) | `SoftPoolLifecycleConfig`, `SoftPoolLifecycle`. Persistent soft-selection lifecycle for validated synthetic tasks. |
| [summarizer.py](summarizer.py) | `Summarizer`. Task summarizer (Summarizer). |
| [supervision_generation_manager.py](supervision_generation_manager.py) | `PoolRefreshRequest`, `SupervisionMaintenancePlan`, `PoolBuildResult`, `SupervisionGenerationManager`. Core Supervision Generation manager. |
| [supervision_generation_quality_config.py](supervision_generation_quality_config.py) | `PostRewriteQualityConfig`, `JudgeBatchingConfig`, `SupervisionGenerationQualityConfig` |
| [synthetic_rotation.py](synthetic_rotation.py) | `SyntheticRotationConfig`, `SyntheticRotationSelection`, `SyntheticRotationSelector`. Value-aware sampling for persistent synthetic task pools. |
| [synthetic_task_scorer.py](synthetic_task_scorer.py) | `SyntheticTaskScorerSettings`, `SyntheticTaskScoreResult`, `SyntheticTaskScorer`. Scoring policy for environment-validated synthetic tasks. |
| [task_composition.py](task_composition.py) | `CompositionConfig`, `CompositionAnalysis`, `TaskCompositionAnalyzer` |
| [task_contract.py](task_contract.py) | `filter_business_action_texts`, `extract_business_api_calls`, `project_business_reference`, `contract_batch_diagnostics`, `ContractGateResult`, `PostRewriteContractGate` |
| [task_filter.py](task_filter.py) | `TaskFilter`. Task quality filter (TaskFilter). |
| [task_pool_selector.py](task_pool_selector.py) | `TaskSelectionConfig`, `PoolSelectionResult`, `TaskPoolSelector`. Deterministic, quota-aware selection for validated supervision_generation tasks. |
| [two_stage_validation.py](two_stage_validation.py) | `TwoStageValidationSettings`, `TwoStageValidationOperations`, `TwoStageValidationRuntime`, `ReferenceDiscoveryResult`, `GuidedFeasibilityResult`, `ReferenceDiscoveryStage`. Two-stage supervision validation orchestration. |
| [validation_workspace.py](validation_workspace.py) | `ValidationWorkspace`. Bounded caches shared by repeated TaskFilter validation stages. |
| [workflow_evidence.py](workflow_evidence.py) | `WorkflowAction`, `SuccessfulWorkflowEvidence`, `SuccessfulWorkflowExtractor` |
