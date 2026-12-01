[English](README.md) | [简体中文](README.zh-CN.md)

# 原则蒸馏与适用性

管理结构化原则、蒸馏、适用性判断、来源信息及验证历史。

## 接口与职责

GeneralPrincipleManager提供提议、提交、运行时适用性判断、活跃原则访问、持久化及缓存失效。config.py解析默认值，principle_policy与verification_history包含策略和历史辅助函数。

## 配置

general_principles配置存储与蒸馏，general_principles.type选择principle注册类别下的工厂，默认为base。配置节缺省、为null或enabled:false时，使用空读取/生命周期适配器，不导入或构造实现。engine.evolve_general_principles启用演化，并要求对应配置节存在且启用。符号集成单独控制交付。

## 扩展方式

在principle类别下注册存储工厂，通过general_principles.type选择。工厂接收config、agent_async_inference_fn和agent_async_batch_inference_fn。提议/接受实验可独立替换engine.evolvers.principle。模式变更需要同步调整解析器、适用性、序列化及集成。保持推理回调可注入，以便不使用模型即可测试解析。

注册与YAML示例见[扩展指南](../../docs/extending.zh-CN.md)。

## 不变条件与验证

原则的提示交付与运行时调用需与存储状态分开追踪。输入变化时使适用性缓存失效，并在快照中保留来源信息。测试格式错误的响应、非活跃原则、持久化和回滚。

## 源码导航

以下为源码入口。请结合上述契约区分扩展API和实现辅助函数。

| 文件 | 入口 / 职责 |
| --- | --- |
| [__init__.py](__init__.py) | MUSE模块：智能体演化的模块化组件 |
| [config.py](config.py) | `resolve_general_principle_config`, `with_resolved_general_principles`. 通用原则的规范配置解析。 |
| [general_principle_manager.py](general_principle_manager.py) | `GeneralPrincipleManager` |
| [principle_distillation.py](principle_distillation.py) | `build_training_usage_contexts_by_experience`, `build_principle_distillation_messages`, `build_principle_repair_messages`, `parse_principle_distillation_json`, `normalize_principle_text`, `build_principle_retrieval_text`. 结构化原则蒸馏的纯策略。 |
| [principle_policy.py](principle_policy.py) | `select_principle_candidates`, `build_principle_judge_pool`, `select_principle_verification_cohorts`, `select_applicable_only_principle_verification_cohort`, `prefilter_principle_judge_tasks`, `select_principle_verification_cohorts`. 原则静态A/B验证的无依赖策略。 |
| [verification_history.py](verification_history.py) | `is_valid_verification_result`, `reconstruct_verification_history`, `schedule_principle_verification`. 无模型依赖、限定于本次运行的保守原则重试策略。 |
