[English](README.md) | [简体中文](README.zh-CN.md)

# 工具挖掘与执行

提取操作图，挖掘重复模式，合成/验证工具，并将选定调用展开为可执行动作。

## 接口与职责

ToolIRAdapter.extract_graph返回OperationGraph。内置适配器处理AppWorld/测试Python轨迹。FunctionalToolsetManager管理挖掘、检索与质量，call_expansion记录规范化执行，execution_validation与fixture_worker验证候选。

## 配置

functional_toolset控制挖掘、存储与检索，functional_toolset.type选择toolset注册类别下的工厂，默认为base。配置节缺省、为null或enabled:false时，挂载空读取/生命周期适配器，不导入或构造实现。engine.evolve_functional_toolset启用演化并要求对应配置节存在且启用，engine.evolvers.toolset独立选择演化逻辑。默认仍不支持BFCL/Multi-Hop Reasoning工具挖掘。

## 扩展方式

在toolset类别下注册存储工厂，通过functional_toolset.type选择。工厂接收config、embed_model_provider和agent_async_inference_fn。新环境需要同时具备动作到IR的转换、可执行工具表示、验证夹具及运行时展开语义。适配这些边界时，应使用自定义toolset Evolver和兼容Agent。对于AppWorld实验，可复用IR，并在自定义Evolver中替换挖掘/合成逻辑。

注册与YAML示例见[扩展指南](../../docs/extending.zh-CN.md)。

## 不变条件与验证

不要将不支持的语法视为有效依赖图。保持训练响应与实际执行动作一致。测试跨任务模式证据、被拒绝的展开、局部名称冲突、序列化及夹具执行。环境兼容性需结合自定义工厂与已验证的动作转IR、执行及验证适配器共同确认。

## 源码导航

以下为源码入口。请结合上述契约区分扩展API和实现辅助函数。

| 文件 | 入口 / 职责 |
| --- | --- |
| [__init__.py](__init__.py) | MUSE模块：智能体演化的模块化组件 |
| [alma_toolset.py](alma_toolset.py) | `reflect_and_update_toolset_design` |
| [api_roles.py](api_roles.py) | `classify_api`, `canonical_operation_families`, `pattern_is_tool_worthy`. 工具挖掘及部署门控使用的确定性AppWorld API角色。 |
| [call_expansion.py](call_expansion.py) | `ExpansionResult`, `ToolCallExpander`. 在环境执行前，将调用展开为UID已发出的工具定义。 |
| [execution_validation.py](execution_validation.py) | `ValidationResult`, `validate_pattern_tool`, `validate_operation_pattern_tool`. 挖掘工具候选的静态及夹具执行验证。 |
| [fixture_worker.py](fixture_worker.py) | `main`. 生成式功能工具夹具的隔离执行worker。 |
| [functional_toolset_manager.py](functional_toolset_manager.py) | `CodeSnippet`, `ToolFunction`, `CodeExtractor`, `CodeAnalyzer`, `ToolGenerator`, `FunctionalToolsetManager`. 工具集管理器：从轨迹提取并管理可复用代码工具。 |
| [ir_adapter.py](ir_adapter.py) | `ToolIRAdapter`, `AppWorldToolIRAdapter`, `get_tool_ir_adapter`. 从轨迹提取Operation IR的环境边界。 |
| [operation_ir.py](operation_ir.py) | `OperationKind`, `SourceSpan`, `SourceCodeBlock`, `OperationNode`, `OperationParseError`, `OperationGraph`. 用于挖掘可复用工具数据流子图的受限操作IR。 |
| [operation_mining.py](operation_mining.py) | `SourceStatementRef`, `OperationPatternOccurrence`, `OperationPattern`, `canonical_operation_signature`, `SemanticSignatureError`, `normalize_semantic_expression`. 跨任务挖掘依赖闭合的操作IR模式。 |
| [operation_synthesis.py](operation_synthesis.py) | `ParameterizationRecord`, `ToolSynthesisResult`, `OperationToolSynthesizer`. 从挖掘出的单个rollout出现实例确定性合成工具。 |
| [retrieval_profile.py](retrieval_profile.py) | `RetrievalConstraint`, `RetrievalProfile`, `CoverageResult`, `build_retrieval_profile`, `finalize_retrieval_profile`, `render_when_to_use`. 由Operation IR模式导出的结构化语义检索描述。 |
| [runtime_observation.py](runtime_observation.py) | `observation_has_execution_error`. 分类环境执行错误，不将空错误字段视为失败。 |
| [trajectory_analysis.py](trajectory_analysis.py) | `TrajectoryAnalysis`, `trajectory_digest`, `TrajectoryAnalysisCache` |
| [utility_policy.py](utility_policy.py) | `normalize_tool_utility_scope`, `is_tool_deployment_result`. 工具部署计数的纯策略边界。 |
