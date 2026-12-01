[English](README.md) | [简体中文](README.zh-CN.md)

# 扩展可选进化模块

MUSE提供模型权重训练、经验记忆、原则和工具集的参考实现。框架负责注册、生命周期编排、轨迹采样和检查点管理，`base` 实现提供论文中的行为。开发者可以通过YAML选择新实现，无须修改论文recipe。环境、recipe和engine的扩展见[通用扩展指南](extending.zh-CN.md)。

## 组件选择与默认行为

| YAML配置段 | 注册类别 | 参考实现 | 进化开关 |
| --- | --- | --- | --- |
| `model_weight_trainer` | `model_weight_trainer` | `MUSEModelWeightTrainer` | `engine.evolve_model` |
| `experience` | `experience` | `ExperienceManager` | `engine.evolve_experience` |
| `general_principles` | `principle` | `GeneralPrincipleManager` | `engine.evolve_general_principles` |
| `functional_toolset` | `toolset` | `FunctionalToolsetManager` | `engine.evolve_functional_toolset` |

每个配置段默认通过 `type: base` 选择工厂。缺失配置段、`null` 或 `enabled: false` 都会禁用组件，空映射则显式启用默认实现。进化开关默认关闭，开启进化开关却没有启用对应组件时配置校验会报错。保留符号组件配置但关闭其进化开关，可以使用已有资产库而不更新资产。权重更新需要同时启用组件和进化开关，evaluation模式始终不构造权重训练器。

`extends` 递归合并映射。子配置中省略某段会保留继承值，例如设置 `experience: null` 可禁用继承的组件。旧权重训练配置仍支持 `training.type`，新配置使用 `model_weight_trainer.type`。请勿在两套写法中指定冲突的值。

`training` 仍包含任务采样和共享VERL worker设置，`model_runtime` 包含通用模型与推理别名。内存共享推理通过 `SharedModelRuntimeState` 运行，无须构造MUSE权重训练器、replay store或reward calculator。VERL worker后端内部仍需actor、optimizer、精度和拓扑配置，因此论文配置保留这些有效参数。`model_weight_trainer` 包含仅用于权重更新的设置，例如奖励算法、回放策略和更新轮数。

被禁用的符号组件使用明确的空读取与生命周期适配器。这些适配器不会导入默认manager、加载资产库、创建generator或加载模型，也不提供修改资产的方法。向被禁用组件恢复非空快照会报错。当experience缺失但工具或原则启用时，通过 `symbolic_embedding.model` 配置独立于经验存储的延迟加载共享检索模型。

## 替换存储或生成逻辑

```python
from muse.plugins import register
from muse.experience import ExperienceManager

@register("experience", "research_memory")
class ResearchMemory(ExperienceManager):
    def retrieve(self, current_query, top_k=3, rough_k=20, **kwargs):
        # Keep the existing record schema while replacing retrieval policy.
        return super().retrieve(current_query, top_k, rough_k, **kwargs)
```

```yaml
plugins: [my_project.memory]
experience:
  type: research_memory
engine:
  evolve_experience: true
```

以上是合并到完整环境和模型配置中的片段。experience工厂接收 `config`，principle工厂接收 `config`、`agent_async_inference_fn` 和 `agent_async_batch_inference_fn`，toolset工厂接收 `config`、`embed_model_provider` 和 `agent_async_inference_fn`。模型provider为延迟加载，除非实现确实需要embedding，否则不要在构造时调用。通过 `register("experience", "research_memory", "my_project.memory:ResearchMemory")` 这样的字符串目标注册，可以进一步推迟实现模块的导入。

继承参考manager是保持当前接口契约的最短路径。经验记录保留ID、来源任务ID、内容、分数和频率，检索接口接受共享查询向量和候选过滤器。原则保留ID、文本、部署状态和适用性元数据。工具保留名称、可执行定义、环境元数据、操作签名和验证状态。Agent与参考集成代码直接读取这些结构。如果更换资产表示，还需同步提供兼容的Agent或集成实现。

所有启用的存储均参与offload/reload、选择版本失效、保存/加载和Agent快照。替换时须保留参考manager的状态字段和这些操作。比较新检索策略与论文实现时，应保留查询编码与候选来源过滤。具体入口见[经验](../muse/experience/README.zh-CN.md)、[原则](../muse/general_principles/README.zh-CN.md)、[工具集](../muse/functional_toolset/README.zh-CN.md)和[符号集成](../muse/symbolic_integration/README.zh-CN.md)模块指南。

## 替换进化策略或优化器

存储替换与进化策略是不同的扩展点。注册 `evolver` 后，在 `engine.evolvers.experience`、`principle`、`toolset` 或 `model_weight` 下选择它。符号evolver接收 `EvolverResources`，权重evolver接收 `ModelWeightEvolverResources`。须保留各自不同的输入和结果契约、不可变轮次上下文、候选验证元数据和回滚语义，详见[evolver契约](../muse/evolvers/README.zh-CN.md)。

要替换权重优化器，在 `model_weight_trainer` 类别下注册工厂，并通过 `model_weight_trainer.type` 选择。工厂接收 `config`、`agent`、`run_dir` 和 `tracker`。MUSE recipe需要数据集准备、拟合、保存和快照操作，共享运行时集成还需要actor/ref配置、tokenizer/processor和worker绑定方法。可从[MUSEModelWeightTrainer](../muse/model_weight_trainer/base.py)及其[开发指南](../muse/model_weight_trainer/README.zh-CN.md)开始。基础实现继承共享运行时状态，因此自定义训练器可以覆盖更新行为而不复制运行时配置。

若要改变组件顺序或接受策略，可替换recipe。若算法需要不同生命周期或不兼容的状态结构，则替换engine。请保持论文配置与参考recipe稳定，将实验性配置放入单独目录。

## 验证与后续开发

通过 `python launch.py --config PATH --check-config` 校验目标YAML。数值复现需匹配数据、检查点、依赖版本与随机种子，并完成完整服务器运行。

开发新策略时，可参考[仓库开发skill](../skills/README.zh-CN.md)选择合适的扩展边界。该skill随仓库分发，专注于按开发者需求推进实现任务。
