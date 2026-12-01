[English](README.md) | [简体中文](README.zh-CN.md)

# 对话上下文管理

维护任务对话状态，构造模型可见上下文，并提取环境交互内容。

## 接口与职责

cmt_base和cmt_linear定义MUSEAgent使用的上下文实现。其操作保存LLM输出、更新观测并准备模型/环境交互。每个rollout UID拥有独立上下文。

## 配置

context_manager提供token预算和上下文策略。文本动作Agent分支针对BFCL/Multi-Hop Reasoning绕过Python提取。

## 扩展方式

通过自定义Agent实现新的上下文策略，同时保持训练记录和任务隔离契约。进行摘要时，应明确哪些原始消息仍可用于训练/评分。

注册与YAML示例见[扩展指南](../../../docs/extending.zh-CN.md)。

## 不变条件与验证

测试截断、空响应、思考/工具标签和清理。不得静默改写已执行动作。即使配置相同，上下文策略变化也可能影响论文结果。

## 源码导航

以下为源码入口。请结合上述契约区分扩展API和实现辅助函数。

| 文件 | 入口 / 职责 |
| --- | --- |
| [__init__.py](__init__.py) | 包导出与兼容导入。 |
| [cmt_base.py](cmt_base.py) | `ContextManagerBase`, `ExtendedMessage`, `find_sublist_indices`, `replace_token_ids` |
| [cmt_linear.py](cmt_linear.py) | `prune_system_prompt`, `Linear_CMT` |
