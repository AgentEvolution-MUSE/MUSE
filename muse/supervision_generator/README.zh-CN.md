[English](README.md) | [简体中文](README.zh-CN.md)

# 基于交互的监督生成

从种子任务出发探索环境，生成候选合成任务，完成语义与结果验证，维护动态候选池，并将筛选后的任务路由至各下游训练与符号组件。

## 接口与职责

`SupervisionGenerationManager` 统筹任务池的完整生命周期。`resolve_env_profile` 按显式传入、配置文件、内置配置与默认值的优先级解析环境画像并执行校验。`EnvProfile` 刻画环境实体与任务偏好，推理端口与验证/筛选流水线则各自解耦、职责分明。

## 配置

`supervision_generator.enabled` 控制是否启用该模块，`supervision_generator.type`（默认 `base`）选择已注册的工厂实现。`env_profile_path` 与 `task_preference` 用于描述任务偏好，过滤与池生命周期各有独立配置段。启用后若依赖缺失会直接报错。BFCL与Multi-Hop Reasoning默认不启用内置 `base` 流水线，如需接入可注册环境专属的 `supervision_generator`。

## 扩展方式

注册接收 `(env_manager, env_type, config)` 的 `supervision_generator` 工厂并通过 `supervision_generator.type` 选用，即可接入新的自监督或任务合成策略。在AppWorld场景下，可在保留池生命周期框架的前提下局部替换候选生成、过滤或筛选阶段。适配全新环境时，须逐一核对探索动作、重置与重放、终止条件、规范任务标识、任务契约、目标验证与工具语义，仅替换profile文件不足以完成完整适配（部分验证器内嵌了AppWorld语义）。

注册与YAML示例见[扩展指南](../../docs/extending.zh-CN.md)。

## 不变条件与验证

严格区分合成任务ID与源任务ID，完整保留目标与真值来源信息以及任务排除规则。请重点测试候选拒绝、池刷新、任务退役、源任务复用与不同下游组件的配额路由。即使YAML配置不变，提示词改动同样会直接影响生成质量与算法行为。

`JudgeOutput` 在文本之外保留推理错误。`OutcomeJudgeResult` 支持 `(success, score)` 解包，并提供 `judge_valid` 与 `judge_error`。自定义 judge 转发结果时应保留这些状态。自由探索验证通过 `free_execution_incomplete` 拒绝执行不完整或评分无效的候选，掌握度刷新也将无效评分排除在聚合之外。有效零分仍作为任务的实际表现。

## 源码导航

以下为源码入口。请结合上述契约区分扩展API和实现辅助函数。

| 文件 | 入口 / 职责 |
| --- | --- |
| [__init__.py](__init__.py) | 支持惰性公开导入的自监督生成包。 |
| [async_explorer.py](async_explorer.py) | `SupervisionGenerationRolloutAdapter`, `AsyncSupervisionGenerationExplorer`. 统一异步rollout运行时的SupervisionGeneration探索适配器。 |
| [async_judge.py](async_judge.py) | `AsyncJudgeRunner`. SG判断请求的独立异步执行。 |
| [async_semantic_pipeline.py](async_semantic_pipeline.py) | `AsyncSemanticTwoStagePipeline`. 使用异步依赖运行与主流程对齐的SG决策流水线。 |
| [batch_judge.py](batch_judge.py) | `JudgeOutput`, `JudgeRequest`, `JudgeResult`, `BatchJudgeRunner` |
| [candidate_difficulty_prior.py](candidate_difficulty_prior.py) | `QueryDifficultyPriorRunner` |
| [candidate_filter.py](candidate_filter.py) | `CandidateFilterSettings`, `CandidateFilterResult`, `TaskCandidatePrefilter`. 环境rollout前低成本、确定性的候选过滤。 |
| [candidate_preselector.py](candidate_preselector.py) | `CandidatePreselectionConfig`, `PreselectionResult`, `summarize_candidate_distribution`, `StructureCoveragePreselector` |
| [canonical_identity.py](canonical_identity.py) | `normalize_canonical_query`, `canonical_query_hash`, `build_synthetic_task_id`. 规范SG阶段共享的稳定身份辅助函数。 |
| [canonicalization_pipeline.py](canonicalization_pipeline.py) | `CanonicalizedCandidate`, `CanonicalizationSettings`, `CanonicalizationOperations`, `CanonicalizationPipeline`. 监督生成的规范查询和引导闭环阶段。 |
| [consumer_router.py](consumer_router.py) | `SyntheticTaskConsumerRouter`. 将已验证合成任务路由到组件专属rollout池。 |
| [coverage_planner.py](coverage_planner.py) | `normalize_business_domain`, `CoverageAnchor`, `ExplorationCoverageConfig`, `BalancedAnchorPlanner` |
| [env_profile.py](env_profile.py) | `EnvEntityOperation`, `EnvEntity`, `TaskPreference`, `apply_task_preference_config`, `EnvProfile`. 结构化环境profile数据及阶段专属指导。 |
| [env_profile_resolver.py](env_profile_resolver.py) | `resolve_env_profile`. 解析监督生成使用的EnvProfile。 |
| [environment_validation.py](environment_validation.py) | `ResultFuture`, `EnvironmentManagerPort`, `ValidationLogger`, `EnvironmentValidationSettings`, `TaskEnvironmentValidator`. 监督生成使用的环境rollout验证阶段。 |
| [explorer.py](explorer.py) | `ExplorationTrajectory`, `Explorer`. 环境探索器（Explorer）。 |
| [filter_pipeline.py](filter_pipeline.py) | `PipelineLogger`, `OracleFilter`, `EnvironmentFilter`, `TwoStageFilter`, `LLMFilter`, `FilterPipelineSettings`. 不包含验证算法的顶层TaskFilter阶段编排。 |
| [inference_port.py](inference_port.py) | `SupervisionGenerationRequest`, `SupervisionInferencePort`. 监督生成的原生异步推理边界。 |
| [mastery_tracker.py](mastery_tracker.py) | `PoolRetirementConfig`, `SyntheticTaskMasteryTracker`. 跟踪活跃合成任务的稳定掌握证据。 |
| [objective_retrieval.py](objective_retrieval.py) | `TaskObjectiveRetrieval`, `NaiveTaskObjectiveRetrieval`. 按source_task_id检索已生成目标，以在总结时注入“不要重复为此种子已生成的目标”指令。 |
| [outcome_choice_judge.py](outcome_choice_judge.py) | `OutcomeChoice`, `OutcomeChoiceConfig`, `OutcomeChoiceResult`, `score_outcome_choice_logprobs`, `build_outcome_choice_messages`. 合成SupervisionGeneration任务的选项logit结果评分。 |
| [outcome_judge.py](outcome_judge.py) | `OutcomeJudgeResult`, `OutcomeJudgeSettings`, `TaskOutcomeJudge`. 面向rollout的结果判断提示与解析服务。 |
| [prelude_profiles.py](prelude_profiles.py) | `get_appworld_profile`, `get_prelude_profile`. 监督生成的AppWorld环境profile。 |
| [prompts.py](prompts.py) | `build_exploration_prompt`, `build_exploration_bootstrap`, `build_exploration_anchor_instruction`, `build_summarize_system_prompt`, `build_summarize_user_prompt`. 监督生成提示模板。 |
| [reference_validation_pipeline.py](reference_validation_pipeline.py) | `ReferenceValidationSettings`, `ReferenceValidationOperations`, `ReferenceValidationPipeline`. 参考重写、重新判断及契约后验证阶段。 |
| [soft_pool_lifecycle.py](soft_pool_lifecycle.py) | `SoftPoolLifecycleConfig`, `SoftPoolLifecycle`. 已验证合成任务的持久软选择生命周期。 |
| [summarizer.py](summarizer.py) | `Summarizer`. 任务总结器（Summarizer）。 |
| [supervision_generation_manager.py](supervision_generation_manager.py) | `PoolRefreshRequest`, `SupervisionMaintenancePlan`, `PoolBuildResult`, `SupervisionGenerationManager`. 核心监督生成管理器。 |
| [supervision_generation_quality_config.py](supervision_generation_quality_config.py) | `PostRewriteQualityConfig`, `JudgeBatchingConfig`, `SupervisionGenerationQualityConfig` |
| [synthetic_rotation.py](synthetic_rotation.py) | `SyntheticRotationConfig`, `SyntheticRotationSelection`, `SyntheticRotationSelector`. 持久合成任务池的价值感知采样。 |
| [synthetic_task_scorer.py](synthetic_task_scorer.py) | `SyntheticTaskScorerSettings`, `SyntheticTaskScoreResult`, `SyntheticTaskScorer`. 经过环境验证的合成任务评分策略。 |
| [task_composition.py](task_composition.py) | `CompositionConfig`, `CompositionAnalysis`, `TaskCompositionAnalyzer` |
| [task_contract.py](task_contract.py) | `filter_business_action_texts`, `extract_business_api_calls`, `project_business_reference`, `contract_batch_diagnostics`, `ContractGateResult`, `PostRewriteContractGate` |
| [task_filter.py](task_filter.py) | `TaskFilter`. 任务质量过滤器（TaskFilter）。 |
| [task_pool_selector.py](task_pool_selector.py) | `TaskSelectionConfig`, `PoolSelectionResult`, `TaskPoolSelector`. 已验证supervision_generation任务的确定性、配额感知选择。 |
| [two_stage_validation.py](two_stage_validation.py) | `TwoStageValidationSettings`, `TwoStageValidationOperations`, `TwoStageValidationRuntime`, `ReferenceDiscoveryResult`, `GuidedFeasibilityResult`, `ReferenceDiscoveryStage`. 两阶段监督验证编排。 |
| [validation_workspace.py](validation_workspace.py) | `ValidationWorkspace`. 重复TaskFilter验证阶段共享的有界缓存。 |
| [workflow_evidence.py](workflow_evidence.py) | `WorkflowAction`, `SuccessfulWorkflowEvidence`, `SuccessfulWorkflowExtractor` |
