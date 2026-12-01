[English](README.md) | [简体中文](README.zh-CN.md)

# Engine编排与生命周期

组装组件，提供评估、探索、运行时管理、产物及检查点仲裁。参考算法策略位于recipes。

## 接口与职责

已注册engine接收规范化配置，实现run()，并应实现close()。内置engine提供evolve_component(name, rollout_num=None)、evaluate_tasks、run_full_evaluation和run_training_set_exploration。ModelRuntimeCoordinator管理worker绑定、故障恢复及状态恢复。没有权重训练时，SharedModelRuntimeState为共享推理提供配置、模型产物和回滚状态。

## 配置

engine.recipe选择策略，engine.evolvers为固定槽位选择实现。内置运行模式为evaluation、evolution_once和online。training.weight_sync_mode=memory使用共享VERL worker后端，无需MUSEModelWeightTrainer、奖励处理或回放。共享worker的actor/优化器及硬件设置仍须在training/model_runtime中提供。显式启用的演化路由要求相应模块配置节存在且启用。

## 扩展方式

在recipe中通过evolve_component调用符号组件更新。它沿用现有探索预算、上下文和验证审计路径运行符号组件。显式指定的rollout_num必须为正数。模型权重更新具有独立生命周期。需要不同的在线触发、初始化或额外组件类别时，应注册新的engine。

注册与YAML示例见[扩展指南](../../docs/extending.zh-CN.md)。

## 不变条件与验证

保留全局最优指标、已部署状态的证据、持久化模型路径及检查点保留逻辑。独立或内存共享的符号演化/评估运行均可省略权重训练。共享推理保留现有worker后端及其配置要求。使用确定性模拟端口测试生命周期，并单独验证真实GPU worker。

`MUSEEvolutionEngine.close()` 在关闭运行时组件、产物写入器和日志捕获器的同时关闭环境管理器。前序阶段抛出异常后，后续清理阶段仍会执行。自定义环境管理器应提供 `close()`，释放其服务进程与任务资源。

## 源码导航

以下为源码入口。请结合上述契约区分扩展API和实现辅助函数。

| 文件 | 入口 / 职责 |
| --- | --- |
| [__init__.py](__init__.py) | `load_engine`. 公开Engine工厂。 |
| [artifact_writer.py](artifact_writer.py) | `ArtifactQueueFullError`, `ArtifactWriter` |
| [checkpoint_retention.py](checkpoint_retention.py) | `prune_evolution_checkpoints`. 在部署仲裁后删除未被引用的逐轮归档。 |
| [evaluation_selection.py](evaluation_selection.py) | `select_evaluation_tasks` |
| [evolution_engine.py](evolution_engine.py) | `get_configured_agent_type`, `should_request_supervision_refresh`, `str_to_data_id`, `MUSEEvolutionEngine` |
| [global_best_checkpoint.py](global_best_checkpoint.py) | `MetricDecision`, `EvaluationMetrics`, `compare_evaluation_metrics`, `ConvergenceTracker`, `GlobalBestCheckpoint` |
| [model_runtime_coordinator.py](model_runtime_coordinator.py) | `WorkerRuntime`, `ModelRuntimeCoordinator`. 由Engine管理、供Agent rollout和VERL训练使用的模型运行时生命周期。 |
| [oracle_supervision.py](oracle_supervision.py) | `OracleSupervisionSelection`, `select_oracle_supervision`, `training_task_budget`. 固定任务标签预算，独立于无标签环境访问。 |
| [record_paths.py](record_paths.py) | `resolve_record_root`. Engine启动和轻量测试共享的产物根目录辅助函数。 |
| [run_log_capture.py](run_log_capture.py) | `RunLogCapture`. 将带时间戳的stdout、stderr与进度条输出镜像保存到 `<run_dir>/run.log`。 |
