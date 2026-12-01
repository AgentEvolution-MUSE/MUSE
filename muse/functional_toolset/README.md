[English](README.md) | [简体中文](README.zh-CN.md)

# Tool mining and execution

Extract operation graphs, mine repeated patterns, synthesize/validate tools and expand selected calls into executable actions.

## Interfaces and ownership

ToolIRAdapter.extract_graph returns OperationGraph. The built-in adapter handles AppWorld/test Python traces. FunctionalToolsetManager owns mining, retrieval and quality. call_expansion records canonical execution, and execution_validation and fixture_worker validate candidates.

## Configuration

functional_toolset controls mining, storage and retrieval, and functional_toolset.type selects the toolset registry factory, defaulting to base. An absent, null or enabled:false section attaches an empty read/lifecycle adapter without importing or constructing the implementation. engine.evolve_functional_toolset enables evolution and requires an enabled section, while engine.evolvers.toolset independently selects the evolution logic. Default BFCL/Multi-Hop Reasoning tool mining remains unsupported.

## How to extend

Register a store factory under toolset and select functional_toolset.type. The factory receives config, embed_model_provider and agent_async_inference_fn. A new environment needs action-to-IR conversion, executable tool representation, validation fixtures and runtime expansion semantics together. Provide a custom toolset Evolver and compatible Agent when adapting those boundaries. For AppWorld experiments, reuse the IR and replace mining/synthesis in a custom Evolver.

See the [extension guide](../../docs/extending.md) for registration and YAML examples.

## Invariants and validation

Do not treat unsupported syntax as a valid dependency graph. Keep training responses aligned with actions actually executed. Test cross-task pattern evidence, rejected expansions, local-name collisions, serialization and fixture execution. Environment compatibility requires verified action-to-IR, execution and validation adapters alongside the custom factory.

## Source map

These are source entry points. Consult the contracts above to distinguish extension APIs from implementation helpers.

| File | Entry points / responsibility |
| --- | --- |
| [__init__.py](__init__.py) | MUSE Modules - Modular components for agent evolution |
| [alma_toolset.py](alma_toolset.py) | `reflect_and_update_toolset_design` |
| [api_roles.py](api_roles.py) | `classify_api`, `canonical_operation_families`, `pattern_is_tool_worthy`. Deterministic AppWorld API roles for Tool mining and deployment gates. |
| [call_expansion.py](call_expansion.py) | `ExpansionResult`, `ToolCallExpander`. Expand calls to UID-emitted Tool definitions before environment execution. |
| [execution_validation.py](execution_validation.py) | `ValidationResult`, `validate_pattern_tool`, `validate_operation_pattern_tool`. Static and fixture-execution validation for mined Tool candidates. |
| [fixture_worker.py](fixture_worker.py) | `main`. Isolated execution worker for generated Functional Tool fixtures. |
| [functional_toolset_manager.py](functional_toolset_manager.py) | `CodeSnippet`, `ToolFunction`, `CodeExtractor`, `CodeAnalyzer`, `ToolGenerator`, `FunctionalToolsetManager`. Toolset Manager - Extract and manage reusable code tools from trajectories. |
| [ir_adapter.py](ir_adapter.py) | `ToolIRAdapter`, `AppWorldToolIRAdapter`, `get_tool_ir_adapter`. Environment boundary for trajectory-to-Operation-IR extraction. |
| [operation_ir.py](operation_ir.py) | `OperationKind`, `SourceSpan`, `SourceCodeBlock`, `OperationNode`, `OperationParseError`, `OperationGraph`. Restricted operation IR for mining reusable Tool data-flow subgraphs. |
| [operation_mining.py](operation_mining.py) | `SourceStatementRef`, `OperationPatternOccurrence`, `OperationPattern`, `canonical_operation_signature`, `SemanticSignatureError`, `normalize_semantic_expression`. Cross-task mining of dependency-closed operation-IR patterns. |
| [operation_synthesis.py](operation_synthesis.py) | `ParameterizationRecord`, `ToolSynthesisResult`, `OperationToolSynthesizer`. Deterministic Tool synthesis from one mined rollout occurrence. |
| [retrieval_profile.py](retrieval_profile.py) | `RetrievalConstraint`, `RetrievalProfile`, `CoverageResult`, `build_retrieval_profile`, `finalize_retrieval_profile`, `render_when_to_use`. Structured semantic retrieval profiles derived from Operation IR patterns. |
| [runtime_observation.py](runtime_observation.py) | `observation_has_execution_error`. Classify environment execution errors without treating null error fields as failures. |
| [trajectory_analysis.py](trajectory_analysis.py) | `TrajectoryAnalysis`, `trajectory_digest`, `TrajectoryAnalysisCache` |
| [utility_policy.py](utility_policy.py) | `normalize_tool_utility_scope`, `is_tool_deployment_result`. Pure policy boundary for Tool deployment accounting. |
