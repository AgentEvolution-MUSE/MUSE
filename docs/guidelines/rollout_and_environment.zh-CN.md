[English](rollout_and_environment.md) | [简体中文](rollout_and_environment.zh-CN.md)

# Rollout 与环境运行时

MUSE 将 rollout 编排与环境执行解耦。rollout 运行时负责请求状态、推理调度、提示词组装与结果契约，环境服务负责具体基准环境的状态转移。

## 运行时组件

主要代码包如下：

- `muse/rollout_runtime/`
- `muse/rollout_manager/`
- `muse/env_manager/`
- `env_service/`
- `muse/agents/`

异步 rollout 路径为标准默认实现，同步管理器保留用于兼容性支持与局部调试。

## Rollout 生命周期

`RolloutRequest`、`RolloutState` 与 `RolloutResult` 定义了调用方与运行时之间的边界。每个请求依次经过受校验的 `RolloutPhase` 状态转移，包括环境初始化、模型推理、环境步进、裁判评估、结果封装、资源释放与终止状态。

```text
task request
    |
    v
wait for task-specific environment gate
    |
    v
initialize isolated environment session
    |
    v
build base + task + symbolic prompt
    |
    v
batched inference <-> environment steps
    |
    v
judge and finalize structured result
    |
    v
release environment and runtime resources
```

运行时会检查每次请求的状态转移，并拒绝超出生命周期契约的非法跳转。

论文仅从为符号优化与模型权重更新新采集的轨迹中统计探索开销。运行时记录同时覆盖评估、监督构造与验证轨迹，因此在聚合报告中的探索轨迹指标时需严格区分用途。

## 并发与隔离

`EnvTaskGate` 对同一环境任务标识的访问进行串行化控制，同时允许无关任务并发推进。协调器独立追踪每个请求，从而将超时或环境故障限制在局部范围。

推理代理将动作生成、裁判打分、监督生成与对数概率计算负载分离调度，避免将环境并发度绑定到单一模型调用类型。

## 提示词组装

提示词构建器按以下来源组合上下文：

1. 任务查询与当前环境状态。
2. 基础 Agent 系统提示词。
3. 针对当前任务的符号上下文。
4. 当前策略交互历史。

符号投递元数据会附着于 rollout 结果中，用于资产归因计数、冲突诊断与工具运行时观测。

## 环境管理与所有权

`EnvManager` 负责启动、健康检查、重启与停止环境服务进程，并持续监测内存压力，在重负载模型操作前释放环境资源。

`env_service` 下的服务层暴露通用生命周期接口，各适配器实现具体基准行为。论文发布版本包含 AppWorld 环境。

HTTP 接口契约详见[环境服务接口](../../env_service/interface.md)。

## 配置

```yaml
env:
  type: appworld
  port: 8099
  launch_script: env_service/launch_script/appworld.sh
  max_workers: 32

rollout_runtime: {}
evaluation: {}
agent: {}
model_runtime: {}
```

环境 worker 数量需匹配主机 CPU 与内存预算，不可仅按 GPU 批大小设置。模型拓扑配置应统一置于 `model_runtime` 下。

## 故障诊断

当任务看似卡住时，请依次检查：

1. 环境启动日志与健康检查接口。
2. Rollout 各阶段计数与挂起请求。
3. 环境门锁（task gate）持有状态。
4. 推理代理请求队列。
5. 单请求超时与重试记录。
6. 作业调度器状态与进程退出码。

常见原因包括 Ray 启动超时、无效的 Conda 路径、残留环境进程、并发度过高或请求长期等待任务门锁。若无堆栈异常或健康检查失败，单纯的弃用警告通常不构成故障。

## 扩展边界

新增基准环境行为应封装在环境接口之后。通用 rollout 代码应依赖任务、步进、重置、裁判与清理契约，避免直接导入特定基准的实现细节。
