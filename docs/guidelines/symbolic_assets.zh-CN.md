[English](symbolic_assets.md) | [简体中文](symbolic_assets.zh-CN.md)

# 符号资产

MUSE 维护三类持久化符号资产：经验（experience）、通用原则（general principles）与功能工具（functional tools）。每类资产分别承载不同抽象层级的可复用知识，并独立拥有各自的提议、验证、效用更新与持久化策略。

## 共享生命周期

```text
interaction trajectories
        |
        v
component-specific proposal
        |
        v
structural and semantic checks
        |
        v
control/test verification
        |
        v
commit to persistent store
        |
        v
runtime retrieval and feedback
        |
        v
utility update, pruning, or retirement
```

engine 通过 `ExperienceEvolver`、`PrincipleEvolver` 与 `ToolsetEvolver` 协调上述生命周期，具体领域逻辑仍保留在各自管理器中。

经验与工具优化在论文中对应符号组件内更新，而从经验提炼为通用原则的过程则串联起不同组件。运行时各类资产如何共同辅助任务执行见[符号集成指南](symbolic_integration.zh-CN.md)。

## 经验

实现路径：`muse/experience/`

经验记录与特定任务边界相关的证据，说明某种行为在何时有效以及何种动作模式改进了任务结果。`ExperienceManager` 支持基于轨迹的经验提议、embedding 与重排序检索、候选验证、效用更新、剪枝与持久化。

经验可保留操作上下文，适合承载比单条轨迹更泛化、又比全局规则更具体的经验教训。

核心文件：

- `experience_generator.py`
- `experience_manager.py`
- `experience_policy.py`

## 通用原则

实现路径：`muse/general_principles/`

通用原则从已采纳的经验中提炼出更宽泛的策略指导。结构化记录明确区分触发条件、动作指导、保护约束、检索文本、来源溯源与效用分。原则提炼完成后，需在相关任务上通过验证才能准入。

由于原则本身具有通用性，仅凭向量相似度不足以安全部署。运行时适用性检查用于判断其触发条件是否匹配当前任务，检查结果会缓存以避免重复调用裁判模型。

核心文件：

- `general_principle_manager.py`
- `principle_policy.py`
- `config.py`

## 功能工具

实现路径：`muse/functional_toolset/`

功能工具将从成功行为中挖掘出的可执行工作流编码为可调用函数。当前流水线基于操作级结构构造工具：

1. 分析轨迹代码与环境观测输出。
2. 在保留数据依赖关系的前提下构建 `OperationIR`。
3. 挖掘高频复现的操作模式。
4. 合成可调用的 Python 函数。
5. 校验语法、API 行为与执行夹具。
6. 在激活前通过对照测试验证其实际贡献。
7. 必要时在运行时将选定调用展开。

运行时观测严格区分投递展示、实际调用、执行成功与结果贡献。只有实际调用与执行记录才能反映运行时成功情况。

核心文件：

- `operation_ir.py`
- `operation_mining.py`
- `operation_synthesis.py`
- `execution_validation.py`
- `functional_toolset_manager.py`
- `runtime_observation.py`
- `call_expansion.py`

## 语义差异

| 资产类型 | 核心角色 | 典型粒度 | 运行时权威性 |
| --- | --- | --- | --- |
| 经验 | 任务边界处的实证经验教训 | 中等 | 依托历史证据辅助决策 |
| 通用原则 | 跨任务的通用策略约束 | 宽泛 | 适用时主导策略方向 |
| 功能工具 | 可执行工作流与 API 契约 | 操作级 | 作为可执行 API 事实的权威依据 |

独立存储各司其职，为后续检索、冲突仲裁、渲染与淘汰保留清晰的语义边界。

## 配置

```yaml
experience: {}
general_principles: {}
functional_toolset: {}
```

每个配置段分别控制对应资产类型的提议、验证、检索、效用更新、剪枝与持久化。运行时的统一集成则在 `context_manager` 下单独配置。

调参时注意：

- 将准入晋升阈值与运行时检索阈值区分设置。
- 为宽泛原则保持运行时适用性检查开启。
- 仅在工具发生实际调用后解读其运行时效用指标。
- 评估新的生成策略时避免加载陈旧资产库。

## 持久化与调试

已提交的资产应保留稳定的标识符、来源溯源、效用分数与创建时间。通用原则关联其来源经验，功能工具保留 API 与操作证据。

若资产质量偏低，请依次排查来源轨迹、候选内容、拒绝或验证结果、持久化库、投递追踪与运行时效用更新记录。

若已准入资产从未产生投递记录，请排查检索、适用性检查与上下文容量决策。若某高频投递资产贡献不佳，请检查其指导内容是否真正契合任务，以及 Agent 是否按其指导正确执行。

## 扩展边界

新增符号资产类型接入共享符号集成前，必须明确定义稳定身份标识、检索文本、适用性判定、冲突角色、渲染开销、效用信号、持久化格式与回滚行为。
