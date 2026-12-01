[English](README.md) | [简体中文](README.zh-CN.md)

# 模型更新与奖励处理

实现VERL训练、数据整理、结果/势函数奖励处理、优势分配、回放和检查点发布。

## 接口与职责

load_model_weight_trainer(config, agent, run_dir, type="base", tracker=None)调用所选model_weight_trainer工厂。规范实现为base.py中的MUSEModelWeightTrainer，负责绑定/解绑worker、准备数据集、预处理奖励、拟合并创建状态快照。SharedModelRuntimeState单独提供actor/ref配置、tokenizer和模型恢复状态，不构造权重训练器、奖励计算器或回放缓冲区。muse.trainer命名空间保留旧导入兼容性。

## 配置

可选顶层model_weight_trainer配置节通过type: base或已注册名称选择工厂，并承载algorithm、replay等仅用于权重更新的设置。training保留通用任务采样和共享VERL worker设置，运行时选项仍位于training与model_runtime。model_weight_trainer缺省、为null或enabled:false时不构造权重训练器，新配置节缺省时仍支持旧training.type。显式启用engine.evolve_model要求权重模块存在且启用。默认评分器保留论文特定的选择logit、期望和前缀约束。

## 扩展方式

对于保留worker契约的算法，在model_weight_trainer类别下注册，并通过model_weight_trainer.type选择。更换运行时时，应同步协调权重训练器、ModelWeightEvolver和运行时管理。通过独立实现/配置修改奖励，同时保留参考评分器的保护约束。旧注册类别trainer及内置名称qwen35仍作为兼容别名保留。

注册与YAML示例见[扩展指南](../../docs/extending.zh-CN.md)。

## 不变条件与验证

务必保持步骤到token的对齐映射、掩码、分组、经验回放与参考模型同步。先完成检查点发布，再对外暴露路径。重点测试空批次、无效批次、被拒绝的分组、发布中断与状态恢复。GPU训练与数值复现需通过服务器实机运行单独验证。

## 源码导航

以下为源码入口。请结合上述契约区分扩展API和实现辅助函数。

| 文件 | 入口 / 职责 |
| --- | --- |
| [__init__.py](__init__.py) | `load_model_weight_trainer`. 可选模型权重训练与共享VERL运行时的惰性导出。 |
| [advantage_engine.py](advantage_engine.py) | `AdvantageLogger`, `AdvantageBatch`, `AdvantageEngine`. MUSE的纯张量结果优势与前缀势函数优势分配。 |
| [advantage_strategies.py](advantage_strategies.py) | `AdvantageGroupContext`, `PotentialSuffixResult`, `PotentialSuffixStrategy`, `build_group_context`, `token_backed_step_mask`, `last_token_values_by_step`. 步骤级优势策略共享的轻依赖张量辅助函数。 |
| [batch_builder.py](batch_builder.py) | `ReplayStorePort`, `BatchBuilderLogger`, `TrainingBatchBuilder`. 面向Trainer输入、支持回放的轨迹组准备。 |
| [checkpoint_manager.py](checkpoint_manager.py) | `CheckpointWorkerGroup`, `PretrainedArtifact`, `CheckpointLogger`, `TrainerRestorePlan`, `TrainerCheckpointManager`. 为 :class:`MUSEModelWeightTrainer` 持久化检查点产物。 |
| [checkpoint_publication.py](checkpoint_publication.py) | `publish_checkpoint_directory`. 以移动语义发布已完成的检查点目录。 |
| [checkpoint_storage.py](checkpoint_storage.py) | `checkpoint_size`, `require_checkpoint_space`, `validate_checkpoint_weights`, `exchange_directories`, `staged_checkpoint`. 检查点目录的容量检查和事务式替换。 |
| [collation_tensors.py](collation_tensors.py) | `collate_sample_tensors`. 不等长MUSE rollout样本的单次遍历张量组装。 |
| [data_collector.py](data_collector.py) | `MUSEDataCollator` |
| [fsdp2_offload_compat.py](fsdp2_offload_compat.py) | `initialize_fsdp2_cpu_offload_state`, `install_fsdp2_offload_weight_export_compat`. 将FSDP2 CPU卸载权重导出到vLLM的兼容功能。 |
| [fused_ppo.py](fused_ppo.py) | `build_fused_model_overrides`, `assign_ppo_temperature`. vERL PPO融合内核配置的轻量边界辅助函数。 |
| [model_runtime_state.py](model_runtime_state.py) | `SharedModelRuntimeState`。共享模型配置、产物和回滚状态，不构造权重训练、奖励或回放组件。 |
| [base.py](base.py) | `MUSEModelWeightTrainer` |
| [muse_worker.py](muse_worker.py) | `MUSEWorker` |
| [phase_residency.py](phase_residency.py) | `PhaseResidentActor`, `PhaseResidencyController`. VERL训练worker的阶段级GPU驻留。 |
| [potential_config.py](potential_config.py) | `validate_potential_signal_options`. 验证MUSE使用的前缀期望评分协议。 |
| [potential_scoring_recovery.py](potential_scoring_recovery.py) | `ScoringCapabilityError`, `recovery_options`, `effective_predecessor`, `append_choice_audit`, `score_choice_batch`, `resolve_scalar_fallbacks`. MUSE前缀选项评分的恢复策略。 |
| [potential_step_reward_calculator.py](potential_step_reward_calculator.py) | `PotentialBin`, `PrefixRequest`, `normalize_query_for_key`, `short_hash`, `build_initial_key`, `build_prefix_potential_prompt`. 基于势函数的步骤奖励计算器。 |
| [potential_visibility.py](potential_visibility.py) | `compact_action_thinking`, `summarize_action_visibility`. 诊断判断器可见多少规范化工具展开代码。 |
| [reference_sync.py](reference_sync.py) | `StatefulModule`, `sync_module_state`. 进程内从当前Actor到冻结Ref的同步。 |
| [replay_policy.py](replay_policy.py) | `ReplayTaskRemovalSnapshot`, `snapshot_replay_task_pairs`, `restore_replay_task_pairs`, `remove_replay_task_pairs`, `persist_replay_buffers_atomic`, `infer_task_source`. 来源感知的回放资格与有界语义回放保留。 |
| [replay_store.py](replay_store.py) | `ReplayStore`. 在Trainer循环外管理、具有来源感知的持久回放状态。 |
| [reward_pipeline.py](reward_pipeline.py) | `RewardBatch`, `RewardCalculator`, `RewardTracker`, `RewardLogger`, `RewardPipeline`. 独立于Ray/VERL worker生命周期的奖励准备。 |
| [sample_cloning.py](sample_cloning.py) | `clone_sample_with_zero_loss`, `clone_result_with_zero_loss`. 不可变rollout样本的低成本零损失视图。 |
| [sample_integrity.py](sample_integrity.py) | `invalidate_sample`, `is_training_sample_valid`, `validate_result_samples`. 独立于奖励和rollout结果的训练资格。 |
| [scoring_retention.py](scoring_retention.py) | `retain_scoring_results`, `retained_call`, `retain_request_outputs`, `gather_scoring_calls`. 仅在一个有界恢复阶段内保留已完成评分请求。 |
| [step_mapping.py](step_mapping.py) | `build_step_mapping`, `validate_step_mapping`, `validate_sample_step_mapping`. 根据记录的消息token区间建立精确动作/反馈映射。 |
| [step_reward_calculator.py](step_reward_calculator.py) | `rescale_score`, `compute_group_relative_outcome_advantages`, `infer_outcome_success`, `StepEvaluationParseResult`, `StepDeltaParseResult`, `parse_batch_delta_evaluation_result` |
| [trainer_runtime.py](trainer_runtime.py) | `FitBatch`, `FitBatchLogger`, `summarize_attention_lengths`, `FitBatchPreparer`. Trainer本地批次准备。 |
| [verl_runtime_config.py](verl_runtime_config.py) | `configure_runtime_logging`, `remove_deprecated_global_micro_batch_sizes`, `resolve_rollout_topology`, `resolve_rollout_engine_options`, `resolve_dynamic_batching`, `resolve_model_memory_configuration`. VERL模型运行时的轻依赖配置辅助函数。 |
| [verl_worker_runtime.py](verl_worker_runtime.py) | `ActorWorkerGroup`, `WorkerContainer`, `VerlWorkerRuntime`. 由Engine运行时管理的Ray/VERL worker生命周期。 |
