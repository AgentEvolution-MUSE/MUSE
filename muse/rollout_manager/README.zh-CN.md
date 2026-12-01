[English](README.md) | [简体中文](README.zh-CN.md)

# Rollout manager工厂

将Agent/环境业务逻辑适配到轨迹执行。async是当前运行时集成方式，同时保留sync兼容性。

## 接口与职责

load_rollout_manager(config, agent, env_manager, supervision_generation_manager=None, type="sync", run_dir=None, **kwargs)构造所选实现。公开只读映射和加载器共享同一注册表。成员查询和迭代不会导入工厂。

## 配置

engine.rollout_manager选择实现，rollout_runtime提供并发和截止时间设置。保留run_rollout输入及所选engine期待的记录。

## 扩展方式

在rollout_manager下注册。仅修改动作/观测语义时复用运行时协调器。对于内存共享推理，还需实现ModelRuntimeCoordinator使用的后端绑定、解绑和探测。

注册与YAML示例见[扩展指南](../../docs/extending.zh-CN.md)。

## 不变条件与验证

确保rollout ID、环境任务ID、分数与成功状态以及训练样本记录严格对齐，并在可重试故障发生时保留已完成的结果。除正常轨迹外，还需重点测试任务取消、同任务并发、部分失败与优雅关闭等场景。

`SyncRolloutManager.async_run_rollout` 在线程中执行同步状态机，为异步 Evolver 提供调用入口。两个内置管理器均提供单 token 推理探针，支持 checkpoint 恢复并保留 Agent 原始采样参数。异步管理器在推理后端卸载期间延后绑定监督探索器，待推理后端与环境均可用时重新绑定。

## 源码导航

以下为源码入口。请结合上述契约区分扩展API和实现辅助函数。

| 文件 | 入口 / 职责 |
| --- | --- |
| [__init__.py](__init__.py) | `load_rollout_manager`. 支持惰性导入的rollout manager注册表。 |
| [async_rollout_manager.py](async_rollout_manager.py) | `TrainingRolloutAdapter`, `AsyncInferenceBridge`, `AsyncRolloutManager`. 统一异步rollout运行时的训练/评估适配器。 |
| [base.py](base.py) | `BaseRolloutManagerDeprecated`, `BaseRolloutManager` |
| [judge_dispatch.py](judge_dispatch.py) | `dispatch_judge_requests`. 按方法分派异步结果判断请求。 |
| [sync_rollout_manager.py](sync_rollout_manager.py) | `SyncRolloutManager` |
