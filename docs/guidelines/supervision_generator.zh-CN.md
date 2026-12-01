[English](supervision_generator.md) | [简体中文](supervision_generator.zh-CN.md)

# 监督生成器

监督生成器在不依赖更强教师模型的前提下，将基于环境交互获得的证据转换为经过验证的合成任务池。

在论文中，监督生成器 $\Delta$ 涵盖补充任务、合成任务的结果奖励以及面向 oracle 任务和合成任务的前缀势能监督。oracle 任务保留环境提供的结果指标。在代码实现中，任务构造与合成任务结果打分位于 `muse/supervision_generator`，而前缀势能计算位于 `muse/model_weight_trainer/potential_step_reward_calculator.py`。

## 职责分工

该子系统位于 `muse/supervision_generator/`，核心入口为 `SupervisionGenerationManager`。

其主要协调以下流程：

- 由环境画像引导的探索采样。
- 将探索轨迹归纳为候选任务。
- 结构校验与语义校验。
- 无指导（free）与有指导（guided）能力测量。
- 任务筛选、轮换与淘汰。
- 持久化软任务池维护。

合成任务为下游符号优化与参数优化提供交互目标及奖励证据。当选中的优化组件需要合成任务池时，engine 会调用该服务。

## 生成流程

```text
seed tasks + environment profile
              |
              v
 grounded exploration trajectories
              |
              v
 candidate task summarization
              |
              v
 canonicalization and static checks
              |
              v
 replay/reference semantic validation
              |
              v
 free and guided rollout scoring
              |
              v
 frontier-aware selection and pool update
```

### 探索采样

探索器接收种子任务、环境画像与覆盖率目标，并复用与 MUSE 其余模块一致的 Agent 推理接口。配置参数控制种子采样、探索重复次数、采样温度与交互步数上限。

环境画像在任务合成前引导探索方向，描述可用应用、操作族、实体结构与组合约束。

缺乏有效 Agent 步骤的轨迹会在进入归纳前被直接过滤。

### 归纳总结

归纳器将压缩后的探索证据转化为候选任务。任务查询与参考答案必须基于实际观察到的 API 调用与执行证据，流水线会避免将未裁剪的原始超长轨迹直接传给模型。

结构化处理阶段采用确定性解码与显式输出契约，将模型推理过程与机器可读结果明确分离。

### 规范化与验证

候选任务依次通过契约校验、规范身份生成、静态检查、回放对齐、参考答案验证与环境感知语义检查。改写失败或未通过严格校验的候选任务会被直接拒绝，不会回退采用未经验证的参考答案。

仅靠环境奖励不足以证明任务有效，查询意图、回放行为与改写后的参考方案必须保持一致。

### 能力打分

当前模型在以下两种条件下分别接受测量：

- **无指导得分（free score）**：不提供候选参考信息时的表现。
- **有指导得分（guided score）**：提供经过验证的参考指导时的表现。

两者之差用于估计任务的可学习性。任务池筛选可综合考量分数区间、不确定性、多样性、来源任务族限制以及应用组合目标，避免仅按原始分差简单排序。

论文从目标清晰度、环境可行性与参考一致性三个维度评估任务质量，并通过结果奖励审计将完整奖励分配与人工完成度判断进行对比。这些审计独立于下游任务成功率来评估合成监督本身的质量。对应实验配置见[配置清单](../../config/README.zh-CN.md)。

### 任务池维护

初始生成调用 `generate_synthetic_tasks()`，刷新时调用 `refresh_synthetic_tasks()`，并在合入新候选前可对历史候选重新验证。任务池更新及关联的回放数据清理均支持事务回滚。

任务池刷新应在模型发生实质性能力变化（例如新检查点晋升）之后触发。静态环境元数据可复用，但模型变更后任务得分必须重新计算。

## 代码结构映射

| 功能区域 | 相关模块 |
| --- | --- |
| 探索采样 | `explorer.py`、`async_explorer.py`、`coverage_planner.py`、`env_profile.py` |
| 归纳总结 | `summarizer.py`、`prompts.py`、`objective_retrieval.py` |
| 契约与身份 | `task_contract.py`、`canonical_identity.py`、`canonicalization_pipeline.py` |
| 多阶段验证 | `filter_pipeline.py`、`task_filter.py`、`environment_validation.py`、`reference_validation_pipeline.py`、`two_stage_validation.py` |
| 能力打分 | `outcome_judge.py`、`outcome_choice_judge.py`、`synthetic_task_scorer.py` |
| 任务池生命周期 | `task_pool_selector.py`、`soft_pool_lifecycle.py`、`synthetic_rotation.py`、`mastery_tracker.py` |

## 配置

相关控制项位于 `supervision_generator` 下，关键配置组涵盖探索、归纳、验证、free/guided 打分、任务池构成、刷新与淘汰策略。

建议从标准配置文件出发修改参数，避免从零拼装默认值。仅调高或调低最终准入阈值往往只会把过滤瓶颈转移到其他阶段。

## 产物与调试

运行目录会留存过滤前候选任务、准入任务、验证结果、漏斗统计计数、选池诊断以及刷新决策。当存活任务数量偏少时，应在调整参数前先定位产生最大数量折损的首个阶段。

常见失败类型包括不支持的 API、查询与回放行为偏离、参考方案无效、有指导执行不稳定、候选落在学习前沿之外以及多样性过滤淘汰。

## 扩展边界

特定基准的领域知识应封装在环境画像、适配器与验证器之后。通用的打分与选池逻辑应基于统一任务契约运行，以保持框架向 AppWorld 之外环境迁移的能力。
