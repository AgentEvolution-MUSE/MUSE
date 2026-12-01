[English](README.md) | [简体中文](README.zh-CN.md)

# 运行时诊断与辅助函数

提供产物命名、阶段进度、rollout计数、终端格式及轨迹平衡功能。

## 接口与职责

使用debug_artifacts、phase_progress、rollout_tracking、terminal_style和trajectory_balancer中职责集中的函数。这些模块提供通用实现工具。

## 配置

输入由调用方提供，本包不管理单独的插件配置。

## 扩展方式

保持辅助函数明确且简小。领域评分/演化决策应位于所属子系统。新增产物应复用运行专属路径和稳定rollout ID。

注册与YAML示例见[扩展指南](../../docs/extending.zh-CN.md)。

## 不变条件与验证

测试空/部分输入、确定性计数及并发产物命名冲突。诊断不得改变已接受的模型或资产状态，实验成功需以评估指标为准。

## 源码导航

以下为源码入口。请结合上述契约区分扩展API和实现辅助函数。

| 文件 | 入口 / 职责 |
| --- | --- |
| [__init__.py](__init__.py) | 包导出与兼容导入。 |
| [debug_artifacts.py](debug_artifacts.py) | `write_evaluation_artifacts`, `write_symbolic_delivery_artifacts`, `allocate_symbolic_delivery_artifact_name`, `write_tool_evolution_artifact`, `write_principle_evolution_artifact`. 稳定的DebugEvalRecord子目录布局和JSON序列化。 |
| [phase_progress.py](phase_progress.py) | `SequentialPhaseProgress`, `SwitchableStageProgress` |
| [rollout_tracking.py](rollout_tracking.py) | `build_rollout_source_metrics`. 仅用于跟踪的训练rollout聚合辅助函数。 |
| [terminal_style.py](terminal_style.py) | `progress_colour`, `log_semantic` |
| [trajectory_balancer.py](trajectory_balancer.py) | `CodeCanonicalizer`, `get_traj_semantic_fingerprint`, `get_result_traj_semantic_fingerprint`, `balance_and_pad_batch` |
