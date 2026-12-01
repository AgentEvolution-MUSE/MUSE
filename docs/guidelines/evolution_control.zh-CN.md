[English](evolution_control.md) | [简体中文](evolution_control.zh-CN.md)

# 进化控制

本指南说明 MUSE 如何决定何时触发进化、本轮调整哪些组件，以及候选状态是否替代当前全局最优配置。

## 职责分工

进化控制包含两个协同工作的层级：

- **元认知门控**将近期的能力证据转换为结构化的路由决策方案。
- **进化编排**执行被路由选中的组件更新、评估候选效果，并作出全局最优仲裁决策。

核心文件：

- `muse/metacognitive_gating/metacognitive_gating_manager.py`
- `muse/core/evolution_engine.py`
- `muse/core/global_best_checkpoint.py`
- `muse/evolvers/`

## 控制流程

```text
recent rollout and evaluation evidence
                |
                v
      metacognitive diagnosis
                |
                v
 structured component routing plan
                |
                v
 routed symbolic and model evolution
                |
                v
        full evaluation metrics
                |
                v
      PROMOTE / EXPLORE / RESTORE
                |
                v
  reroute, converge, or stop the session
```

### 证据窗口

`MetacognitiveGatingManager` 维护部署或评估结果的滑动窗口。这些长期交互证据用于支持触发决策并刻画当前能力短板。

路由器显式输出四项路由决策：

```text
evolve_experience
evolve_principle
evolve_toolset
evolve_model
```

输出在执行前会经过严格校验。通用原则进化要求来自多个任务的证据支撑，避免仅凭单个孤立样本归纳全局规则。

### 有效路由

诊断所得路由受限于 `engine` 下已启用的组件。在常规路由模式下，只有同时满足“配置已启用”且“诊断选中”的组件才会运行。启用 `force_enabled_routes` 后，已配置组件将直接执行，以便开展受控消融实验。

关闭元认知门控不会隐式启用全部组件，engine 会回退采用实验配置中显式设置的组件开关。

论文对比了元认知门控、随机路由与 Always-on 路由，三者在每一轮均保留模型更新与补充监督。随机路由按匹配每轮符号激活预算及总体组件激活次数的方式执行，具体发布调度配置见 [`config/appworld/qwen35_9b/gating/random_gating.yaml`](../../config/appworld/qwen35_9b/gating/random_gating.yaml)。

### 路由进化执行

`MUSEEvolutionEngine._evolve()` 调用被选中的组件 evolver。符号组件遵循统一的 evolver 生命周期，而模型权重进化由于拥有独立的训练器与检查点状态转换，遵循专属的资源契约。

仅当选中的下游消费者需要合成任务池时才运行监督生成。监督生成属于编排服务，不属于被路由的符号资产。

### 全局最优仲裁

完成路由更新后，MUSE 执行全量评估，并将候选状态与永久全局最优检查点进行比较。

| 决策 | 含义 |
| --- | --- |
| `PROMOTE` | 候选配置提升了优化目标，成为新的全局最优配置。 |
| `EXPLORE` | 符合条件的符号进度予以保留，必要时恢复模型运行时状态。 |
| `RESTORE` | 拒绝候选配置，并恢复此前采纳的 Agent 与训练器状态。 |

获得晋升的模型由于能力边界发生变化，可请求后续刷新监督任务池。

报告中的 Final SR 反映最后一次评估的候选实例表现。全局最优恢复机制负责决定部署期保留的配置，因此需将候选评估记录与恢复决策分开查看。

### 重路由与终止条件

新一轮评估结果会在下次尝试前返回给门控管理器。当不存在有效路由、检测到收敛、超出性能退化容忍次数或达到尝试上限时，当前进化会话终止。

## 配置

```yaml
metacognitive_gating:
  enabled: true
  window_size: 32
  pseudo_init_size: 32
  threshold: 0.6
  delta_threshold: 0.01
  degradation_threshold: -0.02
  degradation_tolerance_time: 3
  force_enabled_routes: false

engine:
  evolve_experience: true
  evolve_principle: true
  evolve_toolset: true
  evolve_model: true
```

设置 `force_enabled_routes` 可开展激活所有已配置路径的受控消融实验。请保持 `engine` 下四个进化开关与目标实验及子系统启用设置一致。

## 产物与调试

可依次检查序列化配置文件、元认知证据、路由记录、各 evolver 验证产物、全量评估输出以及全局最优仲裁决策。

若进化立即退出，请先确认至少启用了一条有效进化路径。若候选配置反复进入 `RESTORE`，请先检查组件级验证日志，再考虑放宽全局最优阈值。

## 扩展边界

新增“提议与验证”式符号组件应封装为 `ComponentEvolver`，并将候选生成、验证、持久化与回滚保留在该组件内部。engine 仅负责协调生命周期与全局仲裁。
