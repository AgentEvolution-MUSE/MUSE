[English](README.md) | [简体中文](README.zh-CN.md)

# Model updates and reward processing

Implement VERL training, collation, outcome/potential reward processing, advantage allocation, replay and checkpoint publication.

## Interfaces and ownership

load_model_weight_trainer(config, agent, run_dir, type="base", tracker=None) invokes the selected model_weight_trainer factory. The canonical implementation is MUSEModelWeightTrainer in base.py, which binds/unbinds workers, prepares datasets, preprocesses rewards, fits and snapshots state. SharedModelRuntimeState separately supplies actor/ref configuration, tokenizer and model restoration state without constructing the weight trainer, reward calculator or replay buffer. The muse.trainer namespace preserves legacy imports.

## Configuration

The optional top-level model_weight_trainer section selects type: base or a registered factory and holds weight-only settings such as algorithm and replay. training retains generic task sampling and shared VERL worker settings, while runtime options remain under training and model_runtime. An absent, null or enabled:false model_weight_trainer section skips weight-trainer construction, and legacy training.type remains supported when the new section is absent. Explicit engine.evolve_model requires an enabled weight module. The default scorer retains paper-specific choice-logit, expectation and prefix constraints.

## How to extend

Register under model_weight_trainer and select model_weight_trainer.type for algorithms retaining the worker contract. For another runtime, coordinate the weight trainer, ModelWeightEvolver and runtime ownership together. Change rewards through a separate implementation/config while keeping reference scorer guards intact. Legacy registry category trainer and built-in name qwen35 remain compatibility aliases.

See the [extension guide](../../docs/extending.md) for registration and YAML examples.

## Invariants and validation

Preserve step-to-token mapping, masks, groups, replay and reference synchronization. Publish checkpoints before exposing paths. Test empty/invalid batches, rejected groups, interrupted publication and restoration. Validate GPU training and numerical reproduction separately through server runs.

## Source map

These are source entry points. Consult the contracts above to distinguish extension APIs from implementation helpers.

| File | Entry points / responsibility |
| --- | --- |
| [__init__.py](__init__.py) | `load_model_weight_trainer`. Lazy exports for optional model-weight training and the shared VERL runtime. |
| [advantage_engine.py](advantage_engine.py) | `AdvantageLogger`, `AdvantageBatch`, `AdvantageEngine`. Tensor-only outcome and prefix-potential advantage allocation for MUSE. |
| [advantage_strategies.py](advantage_strategies.py) | `AdvantageGroupContext`, `PotentialSuffixResult`, `PotentialSuffixStrategy`, `build_group_context`, `token_backed_step_mask`, `last_token_values_by_step`. Dependency-light tensor helpers shared by step-level advantage strategies. |
| [batch_builder.py](batch_builder.py) | `ReplayStorePort`, `BatchBuilderLogger`, `TrainingBatchBuilder`. Replay-aware trajectory group preparation for Trainer input. |
| [checkpoint_manager.py](checkpoint_manager.py) | `CheckpointWorkerGroup`, `PretrainedArtifact`, `CheckpointLogger`, `TrainerRestorePlan`, `TrainerCheckpointManager`. Checkpoint artifact persistence for :class:`MUSEModelWeightTrainer`. |
| [checkpoint_publication.py](checkpoint_publication.py) | `publish_checkpoint_directory`. Publish completed checkpoint directories with move semantics. |
| [checkpoint_storage.py](checkpoint_storage.py) | `checkpoint_size`, `require_checkpoint_space`, `validate_checkpoint_weights`, `exchange_directories`, `staged_checkpoint`. Capacity checks and transactional replacement of checkpoint directories. |
| [collation_tensors.py](collation_tensors.py) | `collate_sample_tensors`. Single-pass tensor assembly for ragged MUSE rollout samples. |
| [data_collector.py](data_collector.py) | `MUSEDataCollator` |
| [fsdp2_offload_compat.py](fsdp2_offload_compat.py) | `initialize_fsdp2_cpu_offload_state`, `install_fsdp2_offload_weight_export_compat`. Compatibility for exporting FSDP2 CPU-offloaded weights to vLLM. |
| [fused_ppo.py](fused_ppo.py) | `build_fused_model_overrides`, `assign_ppo_temperature`. Small boundary helpers for vERL PPO fused-kernel configuration. |
| [model_runtime_state.py](model_runtime_state.py) | `SharedModelRuntimeState`. Shared model configuration, artifacts and rollback state without weight-training, reward or replay construction. |
| [base.py](base.py) | `MUSEModelWeightTrainer` |
| [muse_worker.py](muse_worker.py) | `MUSEWorker` |
| [phase_residency.py](phase_residency.py) | `PhaseResidentActor`, `PhaseResidencyController`. Phase-level GPU residency for the VERL training worker. |
| [potential_config.py](potential_config.py) | `validate_potential_signal_options`. Validate the prefix-expectation scoring protocol in MUSE. |
| [potential_scoring_recovery.py](potential_scoring_recovery.py) | `ScoringCapabilityError`, `recovery_options`, `effective_predecessor`, `append_choice_audit`, `score_choice_batch`, `resolve_scalar_fallbacks`. Recovery policy for MUSE prefix choice scoring. |
| [potential_step_reward_calculator.py](potential_step_reward_calculator.py) | `PotentialBin`, `PrefixRequest`, `normalize_query_for_key`, `short_hash`, `build_initial_key`, `build_prefix_potential_prompt`. Potential-based step reward calculator. |
| [potential_visibility.py](potential_visibility.py) | `compact_action_thinking`, `summarize_action_visibility`. Diagnostics for how much canonical Tool-expanded code a judge can see. |
| [reference_sync.py](reference_sync.py) | `StatefulModule`, `sync_module_state`. In-process synchronization from the current Actor to the frozen Ref. |
| [replay_policy.py](replay_policy.py) | `ReplayTaskRemovalSnapshot`, `snapshot_replay_task_pairs`, `restore_replay_task_pairs`, `remove_replay_task_pairs`, `persist_replay_buffers_atomic`, `infer_task_source`. Source-aware replay eligibility and bounded semantic replay retention. |
| [replay_store.py](replay_store.py) | `ReplayStore`. Persistent, source-aware Replay state owned outside the Trainer loop. |
| [reward_pipeline.py](reward_pipeline.py) | `RewardBatch`, `RewardCalculator`, `RewardTracker`, `RewardLogger`, `RewardPipeline`. Reward preparation independent from Ray/VERL worker lifecycle. |
| [sample_cloning.py](sample_cloning.py) | `clone_sample_with_zero_loss`, `clone_result_with_zero_loss`. Cheap zero-loss views of immutable rollout samples. |
| [sample_integrity.py](sample_integrity.py) | `invalidate_sample`, `is_training_sample_valid`, `validate_result_samples`. Training eligibility, independent of rewards and rollout outcomes. |
| [scoring_retention.py](scoring_retention.py) | `retain_scoring_results`, `retained_call`, `retain_request_outputs`, `gather_scoring_calls`. Retain completed scoring requests only within one bounded recovery phase. |
| [step_mapping.py](step_mapping.py) | `build_step_mapping`, `validate_step_mapping`, `validate_sample_step_mapping`. Exact action/feedback mapping from recorded message token spans. |
| [step_reward_calculator.py](step_reward_calculator.py) | `rescale_score`, `compute_group_relative_outcome_advantages`, `infer_outcome_success`, `StepEvaluationParseResult`, `StepDeltaParseResult`, `parse_batch_delta_evaluation_result` |
| [trainer_runtime.py](trainer_runtime.py) | `FitBatch`, `FitBatchLogger`, `summarize_attention_lengths`, `FitBatchPreparer`. Trainer-local batch preparation without owning VERL workers. |
| [verl_runtime_config.py](verl_runtime_config.py) | `configure_runtime_logging`, `remove_deprecated_global_micro_batch_sizes`, `resolve_rollout_topology`, `resolve_rollout_engine_options`, `resolve_dynamic_batching`, `resolve_model_memory_configuration`. Dependency-light configuration helpers for the VERL model runtime. |
| [verl_worker_runtime.py](verl_worker_runtime.py) | `ActorWorkerGroup`, `WorkerContainer`, `VerlWorkerRuntime`. Engine-runtime-owned Ray/VERL worker lifecycle. |
