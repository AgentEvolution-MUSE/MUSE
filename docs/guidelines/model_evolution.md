[English](model_evolution.md) | [简体中文](model_evolution.zh-CN.md)

# Model Evolution

Model evolution turns accepted rollout evidence into a candidate policy checkpoint and coordinates inference-to-training runtime transitions.

## Responsibilities

Key implementation areas:

- `muse/evolvers/model_weight_evolver.py`
- `muse/model_weight_trainer/`
- `muse/core/model_runtime_coordinator.py`
- `muse/core/global_best_checkpoint.py`

`ModelWeightEvolver` follows a dedicated resource contract distinct from `ComponentEvolver`. Training owns worker groups, GPU residency, replay buffers, reference synchronization, and checkpoint publication, which differ from symbolic candidate promotion.

## Training Flow

```text
rollout trajectories
        |
        v
training-sample collation and alignment
        |
        v
reward and step-reward processing
        |
        v
group-relative advantage computation
        |
        v
policy optimization through veRL
        |
        v
candidate checkpoint publication
        |
        v
full evaluation and global-best decision
```

### Data preparation

`MUSEDataCollator` consumes structured `training_sample` data attached to rollout results. It aligns samples, checks batch grouping and crops samples for distributed alignment, and produces veRL `DataProto` inputs.

Symbolic context may guide rollout behavior, while training data construction controls which prompt-side scaffolding is retained for policy optimization. This boundary is where open-book interaction can become internalized behavior. Changes must be tested against the exact collator contract.

### Rewards and advantages

The reward pipeline combines environment outcome, optional step rewards, penalties, and shaping. `AdvantageEngine` dispatches to the selected strategy, including GRPO-style group-relative estimation.

Potential-based rewards are configured under `training.algorithm.potential_config`. Legacy `prm_config` values may be read for compatibility, but new profiles should declare the canonical section.

Prefix-potential assessments estimate task-completion prospects from successive
visible interaction prefixes. Their changes supply step-level guidance alongside
trajectory outcome rewards for oracle and synthetic tasks. MUSE (Parametric)
includes this supervision, while the Vanilla GRPO profile supplies the
outcome-supervised reference. See the [configuration inventory](../../config/README.md)
for the corresponding profiles and task sources.

### Replay

`ReplayStore` persists trajectories and training samples, applies distinct thresholds to original and synthetic tasks, and builds bounded training views. Replay-policy helpers support transactional retirement and restoration when the synthetic pool changes.

In the paper, task-specific historical trajectory replay instantiates the capability-retention boundary $\mathcal{B}$. Candidate evaluation and global-best recovery provide a separate selection step after refinement.

### Runtime transitions

`ModelRuntimeCoordinator` and the trainer runtime coordinate phases. With phase-resident training, actor state remains managed while vLLM sleeps during training and resumes with refreshed weights for rollout.

Reference synchronization is explicit. In-memory synchronization requires compatible veRL/vLLM support and matching canonical configuration.

### Checkpoint publication

The trainer publishes a candidate checkpoint for evaluation. `GlobalBestCheckpoint` then compares the evaluated candidate with the accepted configuration and selects promotion, exploration, or restoration.

## Code Map

| Area | Modules |
| --- | --- |
| Orchestration | `base.py`, `trainer_runtime.py`, `verl_worker_runtime.py` |
| Data | `data_collector.py`, `batch_builder.py`, `collation_tensors.py` |
| Rewards | `reward_pipeline.py`, `potential_step_reward_calculator.py`, `step_reward_calculator.py` |
| Advantages | `advantage_engine.py`, `advantage_strategies.py` |
| Replay | `replay_store.py`, `replay_policy.py` |
| Residency and sync | `phase_residency.py`, `reference_sync.py`, `verl_vllm_backend.py` |
| Checkpoints | `checkpoint_manager.py`, `checkpoint_publication.py` |

## Configuration

```yaml
model_runtime:
  model_path: /path/to/model
  tensor_parallel_size: 2
  max_model_len: 32768
  gpu_memory_utilization: 0.65

model_weight_trainer:
  type: base
  algorithm: {}

training:
  batch_size: 32
  group_size: 8
  phase_resident_training: true
  weight_sync_mode: memory
```

`model_runtime` is the shared source of truth for model path, topology, context length, and inference memory. `model_weight_trainer` selects the weight optimizer (`type: base`) and holds update-only algorithm and replay settings, while `training` retains task sampling, residency, and shared VERL worker settings.

## Resource Guidance

Memory consumption depends on model and reference weights, tensor parallelism, sequence lengths, rollout concurrency, phase residency, reward inference, and environment memory. Batch size is only one factor.

Validate GPU behavior with the target CUDA, vLLM, veRL, and model versions.

## Debugging

Separate failures into data collation, numerical reward/advantage, runtime transition, and checkpoint/evaluation classes. A valid training run can still be rejected by global-best arbitration.

## Extension Boundary

New algorithms should plug into reward and advantage contracts without bypassing rollout-result or checkpoint-publication contracts. Keep framework-wide model ownership in `ModelRuntimeCoordinator`.

