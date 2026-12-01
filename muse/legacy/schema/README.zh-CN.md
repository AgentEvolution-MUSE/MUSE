[English](README.md) | [简体中文](README.zh-CN.md)

# 任务与轨迹数据模式

定义Agent、rollout、监督和训练共享的任务元数据及轨迹/样本记录。

## 接口与职责

Task携带task_id、env_type、query、ground_truth、evaluator和metadata，TaskObjective封装提议。添加消息/样本字段前先检查trajectory.py。

## 配置

本目录定义共享数据契约。环境与来源信息应以结构化字段显式存储，避免混杂编码进纯文本中。

## 扩展方式

优先新增带默认值的可选字段以保持向后兼容。涉及必选字段变更时，须同步更新序列化、数据整理逻辑以及所有下游调用方，并确保生成任务ID与源任务ID严格区分。

注册与YAML示例见[扩展指南](../../../docs/extending.zh-CN.md)。

## 不变条件与验证

请对新旧记录执行Pydantic与JSON序列化往返测试，避免共享可变默认值，并确保任务与轨迹、步骤与token之间的对齐关系不被破坏。

## 源码导航

以下为源码入口。请结合上述契约区分扩展API和实现辅助函数。

| 文件 | 入口 / 职责 |
| --- | --- |
| [__init__.py](__init__.py) | 包导出与兼容导入。 |
| [task.py](task.py) | `Task`, `TaskObjective` |
| [trajectory.py](trajectory.py) | `Reward`, `Trajectory`, `Sample` |
