---
name: muse-development
description: Develop new evolution strategies, component implementations, and environment integrations in the MUSE agent evolution framework while preserving its reference paper configuration and runtime contracts. Intended for MUSE repository development and extension reviews, not for unrelated agent projects or manuscript-only editing.
---

# MUSE development

Treat MUSE as an extensible prototype. Its paper algorithm is one reference implementation, not the definition of every algorithm the framework may support. Follow the requested scope, since a review does not authorize code changes and a new strategy does not automatically require rewriting the engine.

## Establish the checkout and requested change

Find the actual checkout from the working directory or user-supplied path. Verify `launch.py`, `muse/plugins.py`, and `muse/core/evolution_engine.py`, without inferring the repository location from the skill installation directory. Read applicable `AGENTS.md`, inspect `git status --short` and the current branch/HEAD, and preserve unrelated changes.

Read `docs/README.md` and the README of the module being changed. Verify documented behavior against current source. The references in this skill follow repository-relative paths and remain usable when the skill folder is copied elsewhere.

Determine the intended algorithm, environment, active components, acceptance criterion, and comparison protocol from the task and existing configuration. Ask only for information that materially changes implementation and cannot be inferred. Keep numerical evidence grounded in actual experiments.

## Choose the extension boundary

| Requested change | Preferred boundary |
| --- | --- |
| Component order, scheduling or round-level policy | `recipe`, selected by `engine.recipe` |
| Evolution trigger, gap diagnosis or component routing ($\Gamma$) | `metacognitive_gating`, selected by `metacognitive_gating.type` |
| Synthetic task or supervision construction ($\Delta$) | `supervision_generator`, selected by `supervision_generator.type` |
| Candidate generation, verification or component update policy | `evolver`, selected by `engine.evolvers` |
| Experience, principle or tool asset storage/retrieval | `experience`, `principle` or `toolset` factory |
| Weight update objective or optimizer implementation | `model_weight_trainer` factory |
| Interaction semantics | Agent or rollout manager |
| Another interactive benchmark | Environment service adapter, with component-specific adapters as needed |
| Incompatible state representation or lifecycle | Custom engine, with an explicit configuration/lifecycle contract |

Consult [references/extension-contracts.md](references/extension-contracts.md) for factory signatures, configuration examples, and environment limits. Start from `examples/single_pass_recipe.py` for a symbolic recipe. Keep the plugin and YAML of a new algorithm separate from `muse/recipes/muse.py` and `config/appworld/` paper presets unless changing the reference implementation is explicitly requested.

Register a distinct name through `muse.plugins.register` and list the trusted registration module under YAML `plugins`. A string target defers implementation import. Registration alone leaves incompatible record schemas or lifecycles unadapted, so match the actual call signatures of the consumer and preserve asynchronous versus synchronous boundaries.

## Preserve optional assembly and runtime ownership

- Symbolic sections `experience`, `general_principles`, and `functional_toolset` are opt-in. Missing, `null`, or `enabled: false` disables the component, while `{}` explicitly enables the default. Do not construct default managers merely to access an unrelated helper.
- A true evolution route requires its corresponding enabled component. `extends` merges mappings, so child omission preserves inherited values and `null` replaces an inherited component. Inspect the resolved configuration before claiming that a component is disabled.
- Specify `model_weight_trainer.type: base` for the reference trainer. `muse/model_weight_trainer/base.py` is canonical. Old `muse.trainer` imports and `qwen35` selections remain compatibility aliases, not new extension targets.
- `training` still contains task sampling and shared VERL worker settings. Weight-update settings project from `model_weight_trainer` into the internal training dialect. Do not delete actor/optimizer/topology fields based only on their names, because memory-shared inference still consumes backend configuration.
- `ModelRuntimeCoordinator` owns worker lifecycle. `SharedModelRuntimeState` permits memory inference without the MUSE optimizer, reward calculator, or replay store, while the existing VERL backend still requires actor infrastructure. Do not add a second model owner or make symbolic-only runs construct a weight trainer.
- Keep retrieval embeddings independent of an omitted experience store through `symbolic_embedding`. Preserve asset IDs, provenance filters, selection revisions, snapshot/save/load, and offload/reload behavior when changing a store. A nonempty snapshot cannot be restored into a disabled component.

## Implement and verify at the changed boundary

Preserve the stage order, A/B verification, promotion/rollback, checkpoint ownership, seed, and H200 paper settings of the reference algorithm for extensions that do not intentionally change them. Verify active values after inheritance and normalization, since textual YAML diffs alone omit inherited values.

Run the selected configuration through `python launch.py --config PATH --check-config`. This imports trusted plugins and checks configuration and launch-script constraints, without executing the strategy, loading models, or contacting environment services. Add a small local fake-engine or component check for the new behavior and failure/rollback path where relevant. Inspect inherited evolution flags and confirm the configured factory is actually selected. For broader configuration changes, check all retained presets.

Add focused local verification scripts when changing contracts or extension points, and state the exact checks executed.

Inspect the final diff and compile/import affected code as appropriate. Report configuration checks, local behavioral tests, server smoke runs, and full numerical reproduction as separate evidence levels. Report paper-result reproduction only after matching GPU experiments. Do not launch costly experiments, commit, or push merely because the skill was invoked.

## Documentation and delivery

Keep code, comments, YAML, and `SKILL.md` in English. New or changed module READMEs have `README.md` and `README.zh-CN.md` with reciprocal language links, matching code examples, and one source line per prose paragraph. Explain module ownership, constructor/input/result contracts, configuration, extension points, and verification limits, avoiding labeling every helper as a public interface.

Deliver a concise diff-based summary in the language of the conversation, state exactly what was verified, and update relevant module documentation whenever public contracts change.
