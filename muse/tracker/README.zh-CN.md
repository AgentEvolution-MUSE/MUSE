[English](README.md) | [简体中文](README.zh-CN.md)

# 实验跟踪

将数值/文本记录适配到外部跟踪器，同时支持本地/空操作实验。

## 接口与职责

BaseTracker定义init、log、log_with_text和finish。load_tracker目前通过本地工厂选择SwanLab/WandB或BaseTracker。

## 配置

tracker.type、workspace/project和实验标签配置跟踪，凭据可来自环境变量。未知跟踪器名称回退为空操作，跟踪配置通过tracker段直接管理。

## 扩展方式

实现BaseTracker方法并接入工厂，或通过自定义engine注入。保留载荷类型及可选文本行为。除非应用明确要求，否则外部跟踪应保持可选。

注册与YAML示例见[扩展指南](../../docs/extending.zh-CN.md)。

## 不变条件与验证

单元测试应基于本地记录或模拟客户端运行。示例/日志中不得包含凭据，并应区分遥测错误与算法失败。

## 源码导航

以下为源码入口。请结合上述契约区分扩展API和实现辅助函数。

| 文件 | 入口 / 职责 |
| --- | --- |
| [__init__.py](__init__.py) | `load_tracker` |
| [base_tracker.py](base_tracker.py) | `BaseTracker` |
| [swanlab_tracker.py](swanlab_tracker.py) | `SwanLabTracker` |
| [wandb_tracker.py](wandb_tracker.py) | `WandbTracker` |
