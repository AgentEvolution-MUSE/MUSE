[English](README.md) | [简体中文](README.zh-CN.md)

# 基准实现

包含AppWorld、BFCL和Multi-Hop Reasoning适配器，各自具有不同的动作、任务、安装及评估方式。

## 接口与职责

每个子目录实现BaseEnv并提供安装说明。加载器优先使用已注册名称，同时保留约定模块。

## 配置

选择env.type及匹配的启动器/Conda配置。依赖/数据见子目录指南。论文预设位于config/appworld。

## 扩展方式

通过外部注册模块添加环境，无需修改此目录。实现可选的MUSE工具/SG适配前，先验证基础生命周期和交互。

注册与YAML示例见[扩展指南](../../docs/extending.zh-CN.md)。

## 不变条件与验证

在扩展环境中启用各演化组件前需确认组件级适配，并记录数据集版本、划分ID和评估器语义。扩展环境示例作为接入入口提供。

## 源码导航

以下为源码入口。请结合上述契约区分扩展API和实现辅助函数。

| 文件 | 入口 / 职责 |
| --- | --- |
| [__init__.py](__init__.py) | 包导出与兼容导入。 |

## 子模块

- [appworld](appworld/README.zh-CN.md)
- [bfcl](bfcl/README.zh-CN.md)
- [multi_hop_reasoning](multi_hop_reasoning/README.zh-CN.md)
