[English](README.md) | [简体中文](README.zh-CN.md)

# 经验生成与记忆

生成可复用的任务级经验，检索相关条目，并跨演化轮次维护效用及来源信息。

## 接口与职责

ExperienceGenerator准备提示并解析提议。ExperienceManager提供提议、提交、检索、效用更新、剪枝、保存/加载及嵌入访问。experience_policy计算任务差值信号，synthetic_guard保护生成任务的处理。

## 配置

experience配置生成、嵌入、重排序和记忆，experience.type选择experience注册类别下的工厂，默认为base。配置节缺省、为null或enabled:false时，不导入或构造其实现，而使用空读取/生命周期适配器。engine.evolve_experience独立启用演化，并要求experience配置节存在且启用。嵌入/重排序模型路径使用仓库路径解析器。

## 扩展方式

在experience类别下注册存储工厂，工厂接收config并须满足Agent与Evolver使用的管理器契约。通过experience.type选择。可独立替换engine.evolvers.experience，在复用存储的同时改变提议/验证/更新逻辑。新记忆表示需要同步调整生成解析、检索文档、持久化及Agent快照。

注册与YAML示例见[扩展指南](../../docs/extending.zh-CN.md)。

## 不变条件与验证

保留稳定ID及来源任务关系。测试过期来源、合成来源信息、效用更新、检索以及保存/加载/回滚。纯策略测试应避免加载嵌入模型。

## 源码导航

以下为源码入口。请结合上述契约区分扩展API和实现辅助函数。

| 文件 | 入口 / 职责 |
| --- | --- |
| [__init__.py](__init__.py) | MUSE模块：智能体演化的模块化组件 |
| [experience_generator.py](experience_generator.py) | `ExperienceGenerator` |
| [experience_manager.py](experience_manager.py) | `ExperienceManager` |
| [experience_policy.py](experience_policy.py) | `TaskDeltaUtilitySignals`, `SyntheticExperienceAdmission`, `compute_task_delta_utility_signals`, `recompute_experience_frequencies`, `record_dynamic_experience_retrievals`, `collect_dynamic_experience_ids_by_tid`. 经验验证和检索共享的纯策略辅助函数。 |
| [synthetic_guard.py](synthetic_guard.py) | `is_synthetic_content`, `content_fingerprint`, `constraint_messages`, `parse_constraint_audit`, `audit_constraint_batch`, `constraint_audit_passed`. 仅面向合成内容的准入与适用性契约。 |
