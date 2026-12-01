[English](symbolic_integration.md) | [简体中文](symbolic_integration.zh-CN.md)

# 符号集成

`SymbolicIntegrationManager` 从经验、通用原则与功能工具中为当前任务构造专属上下文。它负责检索与投递资产，不负责生成或晋升资产。

该运行时集成机制支撑论文中的组件间同步。经验到通用原则的提炼由符号管理器承担，而闭卷掌握检查与随后的冗余剪枝由进化 engine 协调。这些机制共同将符号知识优化与参数化模型适配连接起来。

## 职责分工

实现路径：`muse/symbolic_integration/`

该子系统提供以下能力：

- 跨存储候选检索。
- 统一相关性打分。
- 运行时准入与适用性门控。
- 满足配额约束的 MMR 选择。
- 面向资产角色的冲突仲裁。
- 冲突过滤后的多样性补齐（refill）。
- 提示词打包与缓存。
- 投递记录与淘汰原因可观测性。

## 动态筛选流程

```text
task query and environment context
               |
               v
 retrieve candidates by asset type
               |
               v
 relevance and eligibility filtering
               |
               v
 minimum per-type reservations
               |
               v
 global MMR selection under capacity
               |
               v
 conflict and semantic deduplication
               |
               v
 diversity-aware MMR refill
               |
               v
 prompt packing, cache, and trace output
```

### 检索与准入

候选适配器将不同管理器的记录统一规范为 `RagCandidate`。检索得分仅作为第一道筛选门限，管理器还可提供更严格的准入判断，例如通用原则触发器适用性或工具环境兼容性。

原则会先经过轻量级预过滤，随后通过可选的运行时适用性裁判。适用性检查会过滤掉触发条件与当前任务不匹配的规则。

### MMR 选择

选择器先为每类资产预留配置的最小配额容量，再在全局范围内填充剩余容量。最大边际相关性（MMR）在相关性与冗余度之间取得平衡。

选择过程严格遵守总容量与分类型上限。当冲突过滤释放出空位时，`refill_candidates()` 会基于幸存资产重新计算多样性并补位，避免仅按原始排序分数机械递补。

### 冲突仲裁

仲裁策略取决于断言性质：

- **可执行 API 事实**：工具契约优先于经验断言。
- **策略性指导**：适用性更高且证据更充分的指导胜出，若双方证据支撑力度相当且直接冲突，则优先保留通用原则。
- **非冲突细节**：经验可作为原则或工具的补充说明共同注入。

在经过低开销范围预筛后，可选的 NLI 模型负责检测语义矛盾，避免将主题相近的陈述误判为冲突。

### 渲染与缓存

`packing.py` 将选中的资产渲染为满足长度预算的提示词片段。`SymbolicContextCache` 以任务上下文与知识库版本号作为缓存键，保证资产库发生变更后旧提示词缓存自动失效。

管理器在返回渲染文本的同时附带结构化元数据，供调用方进行运行时统计与调试追踪。

## 代码结构映射

| 模块 | 职责 |
| --- | --- |
| `models.py` | 候选、淘汰、追踪与提示词结果数据结构 |
| `retrieval.py` | 检索适配器与排序特征 |
| `selector.py` | 配额控制、MMR 选择与多样性补齐 |
| `static_verification.py` | 静态上下文兼容性检查 |
| `packing.py` | 受上下文预算约束的渲染 |
| `context_cache.py` | 版本感知的提示词缓存 |
| `observability.py` | 投递追踪与诊断信息 |
| `symbolic_integration_manager.py` | 端到端编排与冲突消解 |

## 配置

运行时控制位于 `context_manager.rag_injection` 下，涵盖启用的资产类型、检索深度、相关性阈值、重排序、MMR、容量预算、适用性判定、冲突检测、NLI 模型、渲染模式以及追踪日志。

请参考标准配置确定受支持的键名，勿将资产晋升阈值直接当作运行时检索阈值使用。

## 可观测性

可审查检索到的 ID 与得分、准入检查结果、最终选中资产、淘汰原因、补位决策、提示词开销、实际工具调用情况以及下游任务贡献。

若某一类资产在注入中占据主导，应在修改资产库之前先排查究竟是检索召回、配额、适用性判定还是补位逻辑所致。

## 扩展边界

新增资产类型应通过统一规范化的候选契约接入，避免在 Agent 代码中为特定资产类型硬编码检索捷径。各类资产之间的权威优先级与冲突处理规则必须显式声明。
