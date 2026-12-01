[English](README.md) | [简体中文](README.zh-CN.md)

# 符号检索与交付

检索经验/原则/工具候选，将其选择并打包到提示预算内，记录已交付资产。

## 接口与职责

SymbolicIntegrationManager构建动态/静态提示并物化资产。RagCandidate和trace模型描述输入/结果。检索、选择、打包、来源信息及上下文缓存分别位于独立模块。

## 配置

context_manager.rag_injection控制交付与预算。动态部署和静态验证具有不同的来源信息要求。

## 扩展方式

选择实验可修改selector/packing，同时保留候选身份和追踪记录。添加资产类型需要同步修改支持的类型集合、检索、渲染、打包及Agent快照。

注册与YAML示例见[扩展指南](../../docs/extending.zh-CN.md)。

## 不变条件与验证

保持token估算与实际预算一致。区分存储、检索、交付和已证实的使用。测试空库、冲突、重复ID、缓存失效、预算耗尽和静态A/B来源信息。

NLI pipeline 通过 `top_k=None` 请求全部类别分数。矛盾过滤评估两个前提方向，并保留配置中的矛盾阈值。

## 源码导航

以下为源码入口。请结合上述契约区分扩展API和实现辅助函数。

| 文件 | 入口 / 职责 |
| --- | --- |
| [__init__.py](__init__.py) | `load_symbolic_integration_manager`. 符号集成的惰性公开导出。 |
| [context_cache.py](context_cache.py) | `KnowledgeRevision`, `SymbolicContextKey`, `SymbolicContextCache` |
| [models.py](models.py) | `RagCandidate`, `RagDrop`, `RagTrace`, `DynamicPromptResult`. 符号上下文交付的带类型候选和审计追踪。 |
| [observability.py](observability.py) | `delivery_anomalies`, `summarize_symbolic_delivery`. 符号交付可观测性的轻量无依赖辅助函数。 |
| [packing.py](packing.py) | `pack_complete_blocks`. 符号资产的原子提示打包。 |
| [provenance.py](provenance.py) | `SymbolicProvenancePolicy`, `provenance_candidate_filter`. 用于符号上下文交付、作用域限定为Trainer的来源观测。 |
| [retrieval.py](retrieval.py) | `retrieve_experiences_and_tools`. 符号资产共享检索原语。 |
| [selector.py](selector.py) | `select_candidates`, `refill_candidates`. 符号RAG候选的类型感知软配额选择。 |
| [static_verification.py](static_verification.py) | `build_closed_book_assets`, `build_isolated_ab_assets`, `build_replacement_ab_assets`. 为严格符号对照/测试rollout准备不可变资产。 |
| [symbolic_integration_manager.py](symbolic_integration_manager.py) | `SymbolicIntegrationManager`. 符号上下文管理器：清晰管理符号上下文资产。 |
