[English](extending.md) | [简体中文](extending.zh-CN.md)

# 基于 MUSE 开发进化算法

MUSE 是用于构建智能体进化算法的研究原型，其默认 `muse` recipe 完整保留了论文参考实现。扩展示例位于论文预设配置目录之外，不构成对基准实验结果的复现声明。

## 目录

- [首次运行](#首次运行)
- [配置继承](#配置继承)
- [替换算法](#替换算法)
- [替换组件](#替换组件)
- [运行时边界](#运行时边界)
- [兼容性检查](#兼容性检查)
- [公共 recipe 服务](#公共-recipe-服务)
- [外部环境包](#外部环境包)
- [模块指南](#模块指南)

## 首次运行

通过 `bash install.sh` 安装主运行环境。安装脚本按仓库相对路径读取 `requirements.txt`，在其他工作目录下调用同样有效。将 `MUSE_MODEL_ROOT` 设为已下载的模型目录，随后选择一份配置文件：

```bash
python launch.py --config config/appworld/qwen35_9b/base_model.yaml --check-config
python launch.py --config config/appworld/qwen35_9b/base_model.yaml
```

BFCL 与 Multi-Hop Reasoning 需要单独安装各自的环境依赖：

- [BFCL 安装说明](../env_service/environments/bfcl/README.zh-CN.md)
- [Multi-Hop Reasoning 安装说明](../env_service/environments/multi_hop_reasoning/README.zh-CN.md)

两者的 `evaluation.yaml` 示例将初始评测限制为 16 个任务，且 Multi-Hop Reasoning 检索默认运行在 CPU 上。这些预设用作交互环境接入入口。默认工具挖掘与合成任务生成需要专用环境适配器，在直接选用时会于预检查阶段被拦截。已注册的替换 toolset Evolver 可以接入其他环境实现，但同时必须提供兼容的状态管理、验证与执行行为。

## 配置继承

既有独立 YAML 文件继续保持有效。新扩展示例可以在 `extends` 中指定单个文件名或按顺序排列的文件名列表，路径相对于当前 YAML 文件解析。映射类型按递归方式合并，标量、列表与 null 则直接覆盖继承值。若存在循环继承，启动前会直接报错。运行时与模型路径仍按既有方式相对于仓库解析。可在运行目录下查看 `resolved_config.json`，以确认进化修改检查点路径前的最终生效配置。

`--check-config` 会校验配置继承、共享运行时别名以及 engine 注册项。对于内置 engine，还会校验所选服务名称、动作格式及本地环境启动脚本。自定义 engine 自行负责其配置方言，无需强制提供本地服务，但显式指定了启动脚本时仍会对其检查。该命令不加载模型、不安装依赖、不测试 CUDA，也不连接环境服务。YAML 中列出的插件模块视作可信 Python 代码，并在校验阶段被导入。

## 替换算法

可复制[单次执行示例](../examples/single_pass_recipe.py)。该 recipe 运行一次已启用的符号组件后立即执行评估，在成功后推进进化计数并重置在线触发窗口。它复用既有的 rollout 与组件实现，无需修改 engine 即可启用：

```yaml
extends: ../appworld/qwen35_9b/components/experience.yaml
plugins: [examples.single_pass_recipe]
engine:
  recipe: single_pass
  evolve_model: false
training:
  weight_sync_mode: checkpoint
```

recipe 是一个返回带有 `evolve(engine)` 方法对象的工厂。在 `evolution_once` 模式下执行一次。在 `online` 模式下由既有的元认知触发器调用，而 `evaluation` 模式仅执行评估。默认策略位于 `muse/recipes/muse.py`，保留其组件执行顺序、监督调度、晋升与回滚逻辑。如需更换在线触发机制或整个生命周期，请改为注册 `engine` 工厂。recipe 扩展边界构建在既有的 engine 服务与 Agent 接口契约之上。

## 替换组件

```python
from muse.plugins import register
from muse.evolvers.experience_evolver import ExperienceEvolver

@register("evolver", "my_experience")
class MyExperienceEvolver(ExperienceEvolver):
    async def evolve(self, rollout_results, context):
        # Replace candidate generation/verification here, keeping the result contract.
        return await super().evolve(rollout_results, context)
```

通过 `plugins` 导入该模块后，选择 `engine.evolvers: {experience: my_experience}`。既有的资源与结果契约定义在 `muse/evolvers/base.py`。修改候选采纳逻辑时，需保持快照与结果元数据一致。`model_weight` 槽位接收 `ModelWeightEvolverResources`，并遵循其独立的 `evolve` 签名。

可用的注册类目包括 `engine`、`recipe`、`agent`、`model_weight_trainer`、`experience`、`principle`、`toolset`、`metacognitive_gating`、`supervision_generator`、`rollout_manager` 与 `evolver`。工厂签名、状态契约与显式启用规则详见[可选组件指南](README.zh-CN.md)。旧版训练器导入路径与选择项仍作为兼容别名保留。

## 运行时边界

仅评估或仅符号进化模式会跳过 MUSE 模型权重训练器与 collator。内存共享推理通过 `SharedModelRuntimeState` 复用既有的 VERL worker 后端与硬件设置。该后端仍需 actor/optimizer 基础设施，但不构造 MUSE 的奖励与回放服务。默认 Agent 依赖 GPU 推理栈，已注册的替换实现必须满足所选 engine 消费的接口契约。

`agent.action_format: python` 完整保留 AppWorld 的执行逻辑。`agent.action_format: text` 在剥离思考内容后，将工具调用与答案标签传给 BFCL 或 Multi-Hop Reasoning。`env.params` 为任务列表获取、实例创建与评测提供默认请求参数，单次请求传入的参数优先级更高。环境服务按注册名称加载对应环境，包括 `multi_hop_reasoning`。

## 兼容性检查

```bash
python launch.py --config config/examples/single_pass.yaml --check-config
```

新增插件或预设配置后，请运行 `--check-config` 与针对性本地校验，并对比修改前后的有效配置取值。

完整数值复现需要在全量服务器运行期间匹配数据、检查点、随机种子与依赖版本，默认启动随机种子设为 24。新策略的具体实现可参考[仓库内开发 skill](../skills/muse-development/SKILL.md)。

## 公共 recipe 服务

调用 `engine.evolve_component("experience")`、`engine.evolve_component("principle")` 或 `engine.evolve_component("toolset")` 可直接复用探索采样、不可变运行上下文与验证日志机制。默认采用既有各组件 rollout 预算，也可传入 `rollout_num=4` 指定显式的正整数预算。模型权重更新维持独立的 Trainer 与运行时生命周期，无法通过该符号辅助接口调度。

## 外部环境包

在可导入的包中注册 `BaseEnv` 子类，将 `env.custom_envs.ENV_SERVICE_PLUGINS` 设为对应模块名，并提供匹配的启动脚本。加载器会在环境服务进程与 Ray worker 进程中先导入这些可信模块，再按名称查找环境。支持间接子类继承，但不同类不能静默覆盖同一个已注册名称。详见[环境服务开发指南](../env_service/README.zh-CN.md)。

## 模块指南

可从[包结构地图](../muse/README.zh-CN.md)、[环境服务](../env_service/README.zh-CN.md)、[扩展示例](../examples/README.zh-CN.md)或[资产准备脚本](../scripts/README.zh-CN.md)开始阅读。每个代码目录均提供配套的 README，说明模块职责、公开入口、配置方式、扩展边界、不变条件与源码导航。内部辅助函数不自动构成受支持的插件接口。
