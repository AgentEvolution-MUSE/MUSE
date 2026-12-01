[English](index.md) | [简体中文](index.zh-CN.md)

# MUSE 文档

MUSE（Metacognitive Unison Self-Evolution，元认知协同自进化）是面向五阶段进化谱系第四阶段能力构建的研究原型。本文档说明如何安装和运行该框架、配置实验流程，并将其实现对应到元认知门控、基于交互的自监督与协同组件进化。

如需了解研究动机、智能体进化谱系、宏观架构图与核心实验结果，请先阅读[仓库主页 README](../README.zh-CN.md)。如需了解 Python 包边界与公共入口，请参阅[包结构指南](../muse/README.zh-CN.md)。

## 从这里开始

- [安装指南](tutorial/install.zh-CN.md)：准备 CUDA 12.8 与 Python 3.11 参考运行环境。
- [快速开始](tutorial/quick_start.zh-CN.md)：配置模型路径并启动标准实验。
- [配置指南](tutorial/configuration.zh-CN.md)：理解 YAML 配置层级与组件开关。
- [启动器指南](launcher.zh-CN.md)：了解由 `launch.py` 驱动的完整执行生命周期。

## 框架指南

下列指南按 MUSE 六要素进化策略组织，并将协同变更与运行的代码模块归类说明。

| 指南 | 主要实现区域 | 论文对应角色 |
| --- | --- | --- |
| [进化控制](guidelines/evolution_control.zh-CN.md) | `core`、`evolvers`、`metacognitive_gating` | 门控 $\Gamma$、范围 $\mathcal{C}$、目标 $\mathcal{O}$ 与边界 $\mathcal{B}$ |
| [监督生成器](guidelines/supervision_generator.zh-CN.md) | `supervision_generator` | 基于交互的监督信号 $\Delta$ |
| [符号资产](guidelines/symbolic_assets.zh-CN.md) | `experience`、`general_principles`、`functional_toolset` | 符号资产组件内优化 |
| [符号集成](guidelines/symbolic_integration.zh-CN.md) | `symbolic_integration` | 组件间同步与运行时注入 |
| [Rollout 与环境](guidelines/rollout_and_environment.zh-CN.md) | `agents`、`rollout_manager`、`rollout_runtime`、`env_manager`、`env_service` | 智能体与环境交互及证据采集 |
| [模型进化](guidelines/model_evolution.zh-CN.md) | `model_weight_trainer`、`ModelWeightEvolver` | 参数优化与基于回放的能力保持 |

## 文档约定

每份指南均围绕以下六个部分展开：

1. 子系统的核心职责。
2. 主要代码入口。
3. 运行时数据流。
4. 对应的 YAML 配置段。
5. 生成产物与可观测性记录。
6. 扩展与调试边界。

论文定义了概念框架，当前源码则是可执行行为、配置字段名称与产物目录结构的权威依据。
