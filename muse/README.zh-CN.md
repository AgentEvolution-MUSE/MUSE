[English](README.md) | [简体中文](README.zh-CN.md)

# MUSE包与扩展架构

基于现有的Agent、rollout、环境与训练服务灵活组合新的智能体进化算法。论文参考策略作为内置 `recipe` 独立保留，开发新策略无需改动默认实现。

## 接口与职责

包根目录暴露 `load_engine` 与 `load_agent`。`plugins.register` 支持直接注册工厂函数，也支持惰性加载的 `module:attribute` 路径。`config_loader` 负责解析YAML继承关系，`configuration` 负责展开运行时别名。`type_contracts` 提供轻量类型别名，用于文档说明与静态类型提示。

## 配置

通过 `plugins` 列表导入可信的自定义模块，并通过 `engine.engine_type`、`engine.recipe`、`agent.agent_type`、`model_weight_trainer.type`、`metacognitive_gating.type`、`supervision_generator.type`、`engine.rollout_manager` 与 `engine.evolvers` 选择具体工厂实现。现有别名与独立论文YAML均保持兼容。`extends` 按当前YAML的相对路径解析，模型与输出路径默认相对于仓库根目录解析。

## 扩展方式

建议在满足需求的前提下选择最小的扩展边界：仅调整候选生成或验证逻辑时替换 `Evolver`，调整单轮编排顺序时替换 `recipe`，修改交互语义时替换 `rollout_manager`，仅在需要全新生命周期时才替换 `engine`。自定义 `engine` 可自行管理配置格式，而继承并调用MUSE基类构造函数的子类须满足 `validate_muse_config`。可执行 `recipe` 示例见 `examples/single_pass_recipe.py`。

注册与YAML示例见[扩展指南](../docs/extending.zh-CN.md)。

## 不变条件与验证

插件发现阶段必须保持纯CPU、无CUDA依赖，重名注册会直接报错，已注册插件须遵循下文约定的调用契约。修改公共路径时请对照论文预设配置与参考 `recipe`，确保默认行为不受影响。数值复现需在配置校验之外通过GPU服务器实机验证。

## 源码导航

以下为源码入口。请结合上述契约区分扩展API和实现辅助函数。

| 文件 | 入口 / 职责 |
| --- | --- |
| [__init__.py](__init__.py) | 公开MUSE包导出。 |
| [assembly.py](assembly.py) | `requires_trainer`, `LazyComponents`. 启动器和MUSE engine共享的轻量组装辅助函数。 |
| [config_loader.py](config_loader.py) | `merge_config`, `load_config`. 支持显式替换和循环检测的可选YAML继承。 |
| [configuration.py](configuration.py) | `get_model_runtime_config`, `normalize_model_runtime_config`. 规范的MUSE模型运行时配置及历史兼容。 |
| [optional_components.py](optional_components.py) | `component_enabled`, `load_symbolic_stores`, `SymbolicEmbedding`. 显式可选组件组装、空生命周期适配和共享检索模型。 |
| [paths.py](paths.py) | `resolve_config_paths`, `environment_launch_script`, `environment_launch_command`, `output_path`. 解析安装路径，不改变实验设置。 |
| [plugins.py](plugins.py) | `ComponentRegistry`, `register`, `load_plugins`. 公开的惰性组件注册，导入本模块不需要GPU软件栈。 |
| [type_contracts.py](type_contracts.py) | `ExperienceRecord`, `PrincipleRecord`, `LoggerLike`, `ProgressBarLike`, `InferenceBridge`. 用于MUSE框架边界的轻依赖类型别名。 |
| [validation.py](validation.py) | `validate_config`, `validate_muse_config`. 将框架选择验证与内置MUSE engine契约验证分离。 |

## 子模块

- [agents](agents/README.zh-CN.md)
- [core](core/README.zh-CN.md)
- [env_manager](env_manager/README.zh-CN.md)
- [evolvers](evolvers/README.zh-CN.md)
- [experience](experience/README.zh-CN.md)
- [functional_toolset](functional_toolset/README.zh-CN.md)
- [general_principles](general_principles/README.zh-CN.md)
- [legacy](legacy/README.zh-CN.md)
- [metacognitive_gating](metacognitive_gating/README.zh-CN.md)
- [recipes](recipes/README.zh-CN.md)
- [rollout_manager](rollout_manager/README.zh-CN.md)
- [rollout_runtime](rollout_runtime/README.zh-CN.md)
- [supervision_generator](supervision_generator/README.zh-CN.md)
- [symbolic_integration](symbolic_integration/README.zh-CN.md)
- [tracker](tracker/README.zh-CN.md)
- [model_weight_trainer](model_weight_trainer/README.zh-CN.md)
- [utils](utils/README.zh-CN.md)

组件选择、工厂签名与状态契约见[可选模块指南](../docs/README.zh-CN.md)。
