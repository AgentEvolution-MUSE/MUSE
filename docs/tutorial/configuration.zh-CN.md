[English](configuration.md) | [简体中文](configuration.zh-CN.md)

# 配置指南

MUSE 实验由 YAML 配置文件定义，每份配置描述目标组件组合、交互环境、模型运行时、优化参数以及各子系统策略。

## 标准配置文件

参考配置文件按模型系列组织：

```text
config/appworld/
├── qwen35_9b/
└── qwen35_27b/
```

本地路径通过环境变量配置。发布的配置文件包含英文参数说明，并统一以 H200 为参考硬件目标。各可用配置清单见[配置清单](../../config/README.zh-CN.md)。

## 顶层配置结构

完整流程配置包含以下配置段：

| 配置段 | 职责 |
| --- | --- |
| `env` | 环境类型、服务端口、启动命令、worker 数量与重试策略 |
| `training` | 任务采样、批大小、rollout 数量与共享 VERL worker 资源 |
| `model_weight_trainer` | 可选权重优化器选择（`type: base`）、奖励算法与回放策略 |
| `evaluation` | 评估采样与执行设置 |
| `model_runtime` | 统一的模型路径、张量并行度、上下文长度与 GPU 显存占用率 |
| `symbolic_embedding` | 无经验库时用于工具或原则检索的可选共享 embedding 模型 |
| `agent` | Agent 提示词、推理默认参数与输入长度上限 |
| `experience` | 经验生成、检索、重排序、效用更新与剪枝 |
| `general_principles` | 原则提炼、验证、适用性判定、检索与生命周期 |
| `functional_toolset` | 工具挖掘、验证、检索、激活、运行统计与剪枝 |
| `context_manager` | 统一符号检索、筛选、冲突消解与提示词长度预算 |
| `metacognitive_gating` | 证据窗口、激活阈值、能力诊断与路由控制 |
| `supervision_generator` | 合成任务生成、验证、筛选、混合、刷新与淘汰 |
| `engine` | 进化轮数上限、启用的更新路径、记录路径与全局编排 |
| `tracker` | SwanLab、Weights & Biases 或本地日志跟踪设置 |
| `rollout_runtime` | 异步 rollout 并发数、推理、环境与生命周期控制 |

部分配置还包含由训练器读取的算法专用字段。

## 组件声明与启用开关

运行时行为由 `engine.evolve_*` 开关及各子系统的启用设置共同控制，调整配置时需保持两者与目标实验一致。

派生消融实验配置时建议遵循以下步骤：

1. 从最接近的标准配置出发。
2. 更新实验标签并注明目标对比内容。
3. 更新对应的启用与进化开关。
4. 仅当某组件独享特定参数时再移除它，勿随意删除共享运行时设置。
5. 运行 `python launch.py --config <profile.yaml> --check-config` 校验运行时别名与环境启动路径。

## 以 `model_runtime` 作为单一配置源

新建配置应在 `model_runtime` 中声明共享的策略运行时参数，包括：

- `model_path`。
- 张量并行规模。
- 模型与生成长度上限。
- GPU 显存占用率。
- 运行时分配行为。

`muse.configuration` 会对选定的旧字段进行归一化处理，新代码与新配置不应继续引入额外别名。

## 路径与凭据

`muse.paths.resolve_config_paths` 仅对指定路径字段展开环境变量。`MUSE_MODEL_ROOT` 默认为 `<repository>/models`，`MUSE_OUTPUT_ROOT` 默认为 `<repository>/outputs`，`MUSE_REPO_ROOT` 由源码树路径自动推导。无论从哪个工作目录启动，相对路径均相对于仓库根目录解析。类似 `Qwen/Qwen3.5-9B` 的裸 Hugging Face 模型标识符会原样保留。本地相对模型路径请以 `./` 或 `${MUSE_MODEL_ROOT}` 开头。路径中若引用未设置的环境变量，将在运行时初始化前报错。

`env.conda_activate_path: null` 表示从 PATH 中调用 `conda run`。设置显式路径或 `CONDA_ACTIVATE_PATH` 则切换为激活脚本模式。发布配置中的凭据字段与跟踪器工作空间均保持为空。

以下与具体机器相关的配置在每台新主机上均应重新核对：

- 策略模型与辅助模型路径。
- Conda 激活路径。
- 缓存与临时目录。
- 环境启动脚本与端口。
- 运行记录与检查点目录。
- 作业调度器资源配置。

跟踪器凭据应通过环境变量提供：

```bash
export SWANLAB_API_KEY="..."
export WANDB_API_KEY="..."
```

## 评估覆盖范围

论文在每轮进化后对全部 168 个 APPWorld `test_normal` 任务进行评估。较小的 `evaluation.max_tasks` 适合本地冒烟测试，但会改变被测任务集合。进行论文对比时请保持全量评估覆盖，并保留第 0 轮及后续候选评估记录用于指标计算。

## 资源调优

资源参数需联动调整，避免孤立修改单个数值。主要耦合参数包括：

- 张量并行度与可见 GPU 数量。
- 模型上下文长度与最大生成长度。
- rollout 并发数与环境 worker 数量。
- 评估批大小与验证重复次数。
- GPU 显存占用率与训练阶段常驻模式。

若模型常驻或张量并行已占满显存预算，仅调小批大小可能无法解决显存溢出。

## 启动前检查清单

在启动长时实验前，请逐项确认：

```text
[ ] every local path exists on the compute node
[ ] the environment port is free
[ ] visible GPU count matches tensor parallelism
[ ] engine evolution flags and subsystem settings match the intended experiment
[ ] record and checkpoint directories are writable
[ ] tracker credentials are available or tracking is disabled
[ ] a small rollout or evaluation completes successfully
```

各子系统的详细配置说明见对应的[框架指南](../index.zh-CN.md#框架指南)。
