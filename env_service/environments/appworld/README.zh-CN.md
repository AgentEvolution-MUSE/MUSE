[English](README.md) | [简体中文](README.zh-CN.md)

# AppWorld适配器

为参考实验封装AppWorld任务实例、Python执行、评估和清理。

## 接口与职责

AppworldEnv实现BaseEnv生命周期/任务枚举。setup.sh和requirements.txt准备独立环境安装。

## 配置

env.type=appworld和APPWORLD_ROOT定位资产。agent.action_format=python保留代码提取。config/appworld预设定义实验参数。

## 扩展方式

若修改交互协议，在新的注册名称和YAML下封装/继承适配器。除非明确改变实验，否则应保留ID和评估器语义。通用传输层不应包含AppWorld API。

注册与YAML示例见[扩展指南](../../../docs/extending.zh-CN.md)。

## 不变条件与验证

针对实际AppWorld安装验证枚举、初始状态、执行、完成和释放，并在真实基准评估中记录包与数据版本。

## 源码导航

以下为源码入口。请结合上述契约区分扩展API和实现辅助函数。

| 文件 | 入口 / 职责 |
| --- | --- |
| [__init__.py](__init__.py) | 包导出与兼容导入。 |
| [appworld_env.py](appworld_env.py) | `AppworldEnv`. 本文件来自https://github.com/StonyBrookNLP/appworld |
