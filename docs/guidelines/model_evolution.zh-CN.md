[English](model_evolution.md) | [简体中文](model_evolution.zh-CN.md)

# 模型进化

模型进化负责将已采纳的 rollout 证据转化为候选策略检查点，并协调从推理阶段到训练阶段的运行时转换。

## 职责分工

主要实现位置：

- `muse/evolvers/model_weight_evolver.py`
- `muse/model_weight_trainer/`
- `muse/core/model_runtime_coordinator.py`
- `muse/core/global_best_checkpoint.py`

`ModelWeightEvolver` 遵循区别于 `ComponentEvolver` 的专用资源契约。训练模块拥有 worker 进程组、GPU 显存驻留、回放缓冲区、参考模型同步以及检查点发布等职责，与符号资产候选晋升机制不同。

## 训练流程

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

### 数据准备

`MUSEDataCollator` 读取附着在 rollout 结果中的结构化 `training_sample` 数据。它负责样本对齐、检查批内分组并在分布式训练对齐前裁剪样本长度，最终生成 veRL `DataProto` 输入。

符号上下文可在 rollout 阶段引导交互行为，而训练数据构造阶段决定哪些提示侧辅助结构保留至策略优化。这一边界是将开卷辅助内化为闭卷模型能力的关键节点，任何改动都必须对照 collator 契约进行验证。

### 奖励与优势估计

奖励流水线结合环境结果奖励、可选步骤级奖励、格式惩罚以及奖励塑形。`AdvantageEngine` 将计算分派至所选策略，包括 GRPO 风格的组相对优势估计。

基于势能的奖励在 `training.algorithm.potential_config` 下配置。系统保留读取旧版 `prm_config` 的兼容性，新配置应直接声明规范字段。

前缀势能评估从连续可见交互前缀中估计任务完成前景，其变化量为 oracle 任务与合成任务提供与轨迹结果奖励并行的步骤级监督信号。MUSE (Parametric) 包含该监督信号，而 Vanilla GRPO 配置作为纯结果监督基线提供参照。对应配置与任务来源见[配置清单](../../config/README.zh-CN.md)。

### 历史回放

`ReplayStore` 持久化存储轨迹与训练样本，对原始 oracle 任务与合成任务分别应用不同阈值，并构造有界训练视图。回放策略辅助工具支持在合成任务池变动时执行事务性的退役与恢复操作。

在论文中，基于任务的历史轨迹回放实现了能力保持的边界约束 $\mathcal{B}$。候选评估与全局最优恢复则在优化后提供独立的选择步骤。

### 运行时切换

`ModelRuntimeCoordinator` 与训练器运行时协同管理阶段切换。在阶段常驻训练模式下，actor 状态持续受管，vLLM 在训练期间进入休眠，并在权重更新后以最新权重恢复推理服务。

参考模型同步采用显式控制。内存同步模式要求底层 veRL 与 vLLM 版本兼容，且配置与规范格式一致。

### 检查点发布

训练器发布候选检查点用于评估，随后由 `GlobalBestCheckpoint` 将评估结果与当前已采纳配置比较，决定晋升、探索保留或恢复回滚。

## 代码结构映射

| 功能区域 | 相关模块 |
| --- | --- |
| 编排与调度 | `base.py`、`trainer_runtime.py`、`verl_worker_runtime.py` |
| 数据整理 | `data_collector.py`、`batch_builder.py`、`collation_tensors.py` |
| 奖励计算 | `reward_pipeline.py`、`potential_step_reward_calculator.py`、`step_reward_calculator.py` |
| 优势估计 | `advantage_engine.py`、`advantage_strategies.py` |
| 历史回放 | `replay_store.py`、`replay_policy.py` |
| 驻留与同步 | `phase_residency.py`、`reference_sync.py`、`verl_vllm_backend.py` |
| 检查点管理 | `checkpoint_manager.py`、`checkpoint_publication.py` |

## 配置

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

`model_runtime` 是模型路径、并行拓扑、上下文长度与推理显存配置的唯一权威来源。`model_weight_trainer` 选择权重优化器（`type: base`）并存放仅用于权重更新的算法与回放设置，而 `training` 保留任务采样、阶段常驻与共享 VERL worker 配置。

## 资源配置建议

显存消耗取决于策略模型与参考模型权重、张量并行度、序列长度、rollout 并发数、阶段常驻、奖励推理以及环境内存开销，批大小仅是其中一项因素。

请在目标 CUDA、vLLM、veRL 与模型版本环境下实测验证 GPU 运行行为。

## 调试方法

排查故障时建议将异常划分为数据整理、数值奖励或优势计算、运行时状态切换以及检查点或评估四类。训练过程本身成功完成后，候选检查点仍可能被全局最优仲裁拒绝。

## 扩展边界

新算法应接入奖励与优势计算契约，避免绕过 rollout 结果或检查点发布契约。框架级模型所有权应保留在 `ModelRuntimeCoordinator` 中。
