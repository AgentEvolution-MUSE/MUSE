[English](symbolic_assets.md) | [简体中文](symbolic_assets.zh-CN.md)

# Symbolic Assets

MUSE maintains three persistent symbolic asset types: experience, general principles, and functional tools. Each type captures a different level of reusable knowledge and owns its proposal, verification, utility, and persistence policy.

## Shared Lifecycle

```text
interaction trajectories
        |
        v
component-specific proposal
        |
        v
structural and semantic checks
        |
        v
control/test verification
        |
        v
commit to persistent store
        |
        v
runtime retrieval and feedback
        |
        v
utility update, pruning, or retirement
```

The engine coordinates this lifecycle through `ExperienceEvolver`, `PrincipleEvolver`, and `ToolsetEvolver`. Domain logic remains in the corresponding manager.

Experience and tool refinement form symbolic inner-component updates in the paper. Distillation from experience to principles connects components. The [integration guide](symbolic_integration.md) describes how the resulting assets jointly inform task execution.

## Experience

Implementation: `muse/experience/`

Experience records task-boundary evidence: when a behavior is useful and what action pattern improved an outcome. `ExperienceManager` supports trajectory-based proposal, embedding and reranker retrieval, candidate verification, utility updates, pruning, and persistence.

Experience may retain operational context. It fits lessons broader than one trajectory but narrower than a global rule.

Key files:

- `experience_generator.py`
- `experience_manager.py`
- `experience_policy.py`

## General Principles

Implementation: `muse/general_principles/`

Principles distill broader policy guidance from accepted experience. Structured records separate trigger, action, guard, retrieval text, provenance, and score. Distillation is followed by verification on relevant tasks before promotion.

Because a principle is intentionally general, embedding similarity alone is insufficient for deployment. Runtime applicability checks determine whether its trigger fits the current task. Results are cached to avoid repeated judge calls.

Key files:

- `general_principle_manager.py`
- `principle_policy.py`
- `config.py`

## Functional Tools

Implementation: `muse/functional_toolset/`

Functional tools encode executable workflows mined from successful behavior. The current pipeline constructs tools from operation-level structure:

1. Analyze trajectory code and observations.
2. Construct `OperationIR` while preserving data dependencies.
3. Mine recurring operation patterns.
4. Synthesize a callable function.
5. Validate syntax, API behavior, and execution fixtures.
6. Verify contribution before activation.
7. Expand selected calls at runtime when required.

Runtime observation distinguishes delivery, actual invocation, execution success, and contribution. Invocation and execution records determine runtime success.

Key files:

- `operation_ir.py`
- `operation_mining.py`
- `operation_synthesis.py`
- `execution_validation.py`
- `functional_toolset_manager.py`
- `runtime_observation.py`
- `call_expansion.py`

## Semantic Differences

| Asset | Primary role | Typical specificity | Runtime authority |
| --- | --- | --- | --- |
| Experience | Empirical task-boundary lesson | Medium | Supports decisions with prior evidence |
| Principle | General strategic constraint | Broad | Governs strategy when applicable |
| Tool | Executable workflow and API contract | Operational | Authoritative for executable API facts |

Separate stores retain the scope of each asset type for retrieval, conflict arbitration, rendering, and retirement.

## Configuration

```yaml
experience: {}
general_principles: {}
functional_toolset: {}
```

Each section controls proposal, verification, retrieval, utility, pruning, and persistence for one asset type. Runtime integration is configured separately under `context_manager`.

When tuning:

- separate promotion thresholds from retrieval thresholds.
- keep runtime applicability enabled for broad principles.
- interpret tool runtime metrics only after actual invocations.
- avoid loading stale banks when evaluating a new generation policy.

## Persistence and Debugging

Committed assets should retain stable identity, provenance, score, and creation time. Principles link to source experience. Tools retain API and operation evidence.

For low quality, inspect the source trajectory, candidate, rejection or verification result, committed store, delivery trace, and runtime utility update in that order.

For an accepted asset with no recorded deliveries, inspect retrieval, applicability, and context-capacity decisions. For a frequently delivered asset with poor contribution, inspect whether its guidance fits the task and whether the agent acts on it correctly.

## Extension Boundary

A new asset type must define stable identity, retrieval text, applicability, conflict role, rendering cost, utility signals, persistence, and rollback behavior before joining shared symbolic integration.

