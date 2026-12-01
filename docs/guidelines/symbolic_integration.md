[English](symbolic_integration.md) | [简体中文](symbolic_integration.zh-CN.md)

# Symbolic Integration

`SymbolicIntegrationManager` builds one task-specific context from experience, general principles, and functional tools. It retrieves and delivers assets but does not generate or promote them.

This runtime integration supports inter-component synchronization in the paper. Experience-to-principle distillation belongs to the symbolic managers, while closed-book mastery checks and subsequent pruning are coordinated by the evolution engine. Together, these mechanisms connect symbolic refinement with parametric adaptation.

## Responsibilities

Implementation: `muse/symbolic_integration/`

The subsystem provides:

- cross-store candidate retrieval.
- shared relevance scoring.
- runtime eligibility and applicability gates.
- quota-aware MMR selection.
- role-aware conflict arbitration.
- post-filter diversity refill.
- prompt packing and caching.
- delivery and drop-reason observability.

## Dynamic Selection Flow

```text
task query and environment context
               |
               v
 retrieve candidates by asset type
               |
               v
 relevance and eligibility filtering
               |
               v
 minimum per-type reservations
               |
               v
 global MMR selection under capacity
               |
               v
 conflict and semantic deduplication
               |
               v
 diversity-aware MMR refill
               |
               v
 prompt packing, cache, and trace output
```

### Retrieval and eligibility

Candidate adapters normalize manager records into `RagCandidate`. Retrieval score is only the first gate. Managers may provide stronger eligibility decisions, such as principle trigger applicability or tool compatibility.

Principles pass through a lightweight prefilter and an optional runtime applicability judge. Applicability checks reject rules whose triggers do not match the current task.

### MMR selection

The selector reserves configured minimum capacity per asset type, then fills remaining capacity globally. Maximal Marginal Relevance balances relevance and redundancy.

Selection respects total and per-type limits. If conflict filtering creates a vacancy, `refill_candidates()` recomputes diversity against survivors instead of sorting only by the original ranking score.

### Conflict arbitration

Policy depends on the claim:

- **Executable API facts:** tool contracts take priority over experience claims.
- **Strategic guidance:** the more applicable and better-supported guidance wins. An equally supported direct conflict favors the principle.
- **Non-conflicting detail:** experience may complement a principle or tool.

An optional NLI model detects contradiction after a cheap scope gate. Topical similarity alone is not treated as conflict.

### Rendering and caching

`packing.py` renders selected assets into bounded prompt sections. `SymbolicContextCache` keys entries by task context and knowledge revision so store changes invalidate stale prompts.

The manager returns structured metadata with rendered text. Callers preserve it for runtime accounting and debugging.

## Code Map

| Module | Responsibility |
| --- | --- |
| `models.py` | Candidate, drop, trace, and prompt-result contracts |
| `retrieval.py` | Retrieval adapters and ranking features |
| `selector.py` | Quotas, MMR selection, and diversity-aware refill |
| `static_verification.py` | Static-context compatibility checks |
| `packing.py` | Context-budgeted rendering |
| `context_cache.py` | Revision-aware prompt caching |
| `observability.py` | Delivery traces and diagnostics |
| `symbolic_integration_manager.py` | End-to-end orchestration and conflict resolution |

## Configuration

Runtime controls live under `context_manager.rag_injection` and cover enabled types, retrieval depth, relevance, reranking, MMR, capacity, applicability, conflicts, NLI, rendering mode, and trace logging.

Consult canonical profiles for supported keys. Do not reuse an asset promotion threshold as a runtime retrieval threshold.

## Observability

Inspect retrieved IDs and scores, eligibility results, selected assets, drop reasons, refill decisions, prompt cost, actual tool calls, and downstream contribution.

If one type dominates, identify whether retrieval, quota, applicability, or refill caused it before changing the asset bank.

## Extension Boundary

New asset types should enter through normalized candidate contracts. Do not add type-specific retrieval shortcuts to the agent. Authority and conflict rules must be explicit.

