[English](README.md) | [简体中文](README.zh-CN.md)

# 演化组件契约

管理经验、原则、工具集和模型权重更新的提议、验证与应用。

## 接口与职责

EvolverResources提供agent、config、run_dir、logger、rollout_service和artifact_writer。符号组件通过EvolutionRunContext实现异步evolve(rollout_results, context)。须保留engine期待的具体审计载荷。ModelWeightEvolverResources及模型evolve的仅关键字参数签名构成独立契约。

## 配置

engine.evolvers将experience/principle/toolset/model_weight槽位映射到已注册evolver名称。存储实现分别通过experience.type、general_principles.type和functional_toolset.type选择，权重训练通过model_weight_trainer.type选择。路由开关独立启用演化，并要求对应模块配置节存在且启用。注册工厂不会启用路由。

## 扩展方式

继承现有Evolver或实现其消费者契约，在evolver下注册并在YAML中选择槽位。复用EvolutionRolloutService和verification_scheduler处理对照。新组件类别需要同步修改engine、recipe与状态管理，仅注册新名称不会创建内置路由。

注册与YAML示例见[扩展指南](../../docs/extending.zh-CN.md)。

## 不变条件与验证

仅在使用时构造组件。日志不得初始化已禁用工厂。保留来源信息、任务排除、候选拒绝证据和回滚状态。测试接受和拒绝路径，包括快照恢复。

禁用 experience 存储时，Principle 进化跳过经验裁剪与保存。静态 A/B 验证先通过 `with_rollout_query` 从发现阶段的 rollout 补全缺失查询，再构建背景资产。自定义符号 Evolver 应遵循相同步骤，使两组验证均保留已部署的上下文。

## 源码导航

以下为源码入口。请结合上述契约区分扩展API和实现辅助函数。

| 文件 | 入口 / 职责 |
| --- | --- |
| [__init__.py](__init__.py) | 包导出与兼容导入。 |
| [base.py](base.py) | `str_to_data_id`, `EvolutionStageResult`, `EvolverResources`, `EvolutionRunContext`, `component_rollout_requirements`, `ComponentEvolver` |
| [experience_evolver.py](experience_evolver.py) | `resolve_candidate_task`, `ExperienceEvolver` |
| [model_weight_evolver.py](model_weight_evolver.py) | `TrainingDataCollator`, `ModelWeightEvolverResources`, `ModelWeightEvolver`. 在编排Engine之外管理模型参数演化。 |
| [principle_evolver.py](principle_evolver.py) | `PrincipleEvolver` |
| [rollout_service.py](rollout_service.py) | `EvolutionRolloutService` |
| [toolset_evolver.py](toolset_evolver.py) | `ToolsetEvolver` |
| [verification_scheduler.py](verification_scheduler.py) | `ControlKey`, `VerificationCase`, `PlannedVerification`, `VerificationScheduler`, `stable_asset_revision`, `share_verification_controls`. 共享A/B验证对照的确定性规划。 |
