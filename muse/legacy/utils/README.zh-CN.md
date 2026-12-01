[English](README.md) | [简体中文](README.zh-CN.md)

# 历史数值辅助函数

提供现有调用方仍使用的数值辅助函数。

## 接口与职责

复用前检查compute_madness.py的导出及其调用方，这些函数属于内部辅助工具。

## 配置

数值输入由调用方提供，无专门配置节。

## 扩展方式

仅在数学语义匹配新用例时复用辅助函数，否则添加独立函数并显式连接其消费者。

注册与YAML示例见[扩展指南](../../../docs/extending.zh-CN.md)。

## 不变条件与验证

测试空/零输入、形状、有限值及数值容差。不得静默改变论文实验使用的统计量。

## 源码导航

以下为源码入口。请结合上述契约区分扩展API和实现辅助函数。

| 文件 | 入口 / 职责 |
| --- | --- |
| [__init__.py](__init__.py) | 包导出与兼容导入。 |
| [compute_madness.py](compute_madness.py) | `build_pattern`, `has_non_ascii`, `has_repeat`, `repetition_penalty_reward_scalar`, `repetition_penalty_reward_scalar_debug`. 检测异常模型输出的工具：非ASCII字符、重复字符及特殊错误标记。 |
