[English](README.md) | [简体中文](README.zh-CN.md)

# 元认知诊断与路由

构建部署证据窗口，审查能力缺口，并对已启用组件进行路由，同时维护确定性/随机预算对照与审计证据。

## 接口与职责

MetacognitiveGatingManager管理窗口更新、触发、diagnose_and_route和reset。structured_routing验证有证据支撑的路由，deployment_window管理选择，review模块分别负责专门的证据构建。

## 配置

metacognitive_gating控制阈值、诊断、路由模式以及通过 `metacognitive_gating.type`（默认 `base`）选择工厂实现，engine路由开关限定可用组件。

## 扩展方式

注册接收 `(config, agent)` 的 `metacognitive_gating` 工厂并通过 `metacognitive_gating.type` 选用，即可在不改动engine的前提下替换触发或路由策略。若需调整轮内组件调度顺序，请替换 `recipe`。扩展内置管理器时，须同步更新路由模式、证据校验与诊断报告。

注册与YAML示例见[扩展指南](../../docs/extending.zh-CN.md)。

## 不变条件与验证

严格区分候选评估结果与已部署状态的证据，无效诊断不得静默退化为强制训练。请重点测试未解析路由、全部组件禁用、回滚证据、冷却与窗口重置以及可复现随机预算等边界情况。

## 源码导航

以下为源码入口。请结合上述契约区分扩展API和实现辅助函数。

| 文件 | 入口 / 职责 |
| --- | --- |
| [__init__.py](__init__.py) | `load_metacognitive_gating_manager` |
| [deployment_window.py](deployment_window.py) | `DeploymentWindowSelector`. 不使用结果信息，对当前部署状态的观测进行轮转。 |
| [diagnosis_evidence.py](diagnosis_evidence.py) | `succeeded`, `failed_before_interaction`, `family_id`, `sample_cases`, `case_facts`, `strip_thinking`. 用于元认知诊断的有界事实证据和质量检查。 |
| [diagnostic_overview.py](diagnostic_overview.py) | `build_task_overview`. 长诊断证据之前的精简事实索引，不推断任务恢复。 |
| [learning_evidence.py](learning_evidence.py) | `collect_training_usage_contexts`, `build_learning_evidence`, `summarize_verification`. 用于路由的有界观测，不改变资产准入策略。 |
| [metacognitive_gating_manager.py](metacognitive_gating_manager.py) | `MetacognitiveGatingManager` |
| [model_trace_review.py](model_trace_review.py) | `model_trace_conflicts`. 供模型闭环审查使用的保守、可核对来源的观测。 |
| [observability.py](observability.py) | `build_decision_record`, `decision_metrics`. 可序列化的元认知决策，与路由策略分离。 |
| [principle_review.py](principle_review.py) | `PrincipleReviewError`, `build_principle_review_sources`, `principle_review_schema`, `validate_principle_reviews`. 基于来源的原则检查，将暴露和任务成功与原则效用分开评估。 |
| [principle_support.py](principle_support.py) | `build_principle_support`, `sample_with_principle_support`. 原则诊断所需的经验暴露前提，仅使用部署阶段。 |
| [random_budget.py](random_budget.py) | `RandomBudgetSchedule`. 带种子、独立于结果的路由，严格遵守逐行和模块预算。 |
| [review_contract.py](review_contract.py) | `UncertainReviewError`, `InconsistentReviewError`, `model_failed_task_checklist`, `tool_operation_candidates`, `review_schema`, `validate_review_assessment`. 可核验的审查输出和范围有限的反证。 |
| [structured_routing.py](structured_routing.py) | `MetacognitiveDiagnosisError`, `EvidenceReferenceError`, `NonexistentProseReferenceError`, `evidence_repair_context`, `evidence_patch_schema`, `apply_evidence_patch`. 稳定来源引用及可独立恢复的结构化路由。 |
| [symbolic_evidence.py](symbolic_evidence.py) | `summarize_window_exposure`, `build_symbolic_evidence`. 元认知门控提示使用的只读符号交付证据。 |
| [symbolic_inspection.py](symbolic_inspection.py) | `SymbolicInspectionError`, `paired_action_indices`, `experience_review_candidates`, `experience_inspection_schema`, `tool_inspection_schema`, `validate_symbolic_inspections`. 仅以部署证据为依据的有界符号候选检查。 |
| [trajectory_abstraction.py](trajectory_abstraction.py) | `clean`, `clip`, `call_name`, `feedback_status`, `documentation_output`, `extract_trace_facts`. 在展示压缩前提取的确定性部署证据。 |
