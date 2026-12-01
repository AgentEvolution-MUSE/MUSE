[English](README.md) | [简体中文](README.zh-CN.md)

# Extending the optional evolution modules

MUSE provides reference implementations of model weight training, experience memory, principles and toolsets. The framework supplies registration, lifecycle orchestration, rollouts and checkpoint handling, while the `base` implementations supply the reference paper behavior. Choose a new implementation in YAML without editing the paper recipe. See [the general extension guide](extending.md) for environment, recipe and engine extensions.

## Component selection and defaults

| YAML section | Registry category | Reference implementation | Evolution route |
| --- | --- | --- | --- |
| `model_weight_trainer` | `model_weight_trainer` | `MUSEModelWeightTrainer` | `engine.evolve_model` |
| `experience` | `experience` | `ExperienceManager` | `engine.evolve_experience` |
| `general_principles` | `principle` | `GeneralPrincipleManager` | `engine.evolve_general_principles` |
| `functional_toolset` | `toolset` | `FunctionalToolsetManager` | `engine.evolve_functional_toolset` |

Each section selects its factory with `type: base` by default. An absent section, `null`, or `enabled: false` disables that component. An empty mapping explicitly enables the default implementation. Evolution routes default to false, and a true route without its corresponding enabled section raises a configuration error. Keeping a symbolic section while disabling its route allows reusing an existing asset bank without evolving it. For weight updates, both the module and its route must be enabled, and evaluation mode never constructs the weight trainer.

`extends` recursively merges mappings. Omission in a child preserves inherited settings. Setting `experience: null`, for example, disables an inherited component. Legacy `training.type` remains accepted for old weight-trainer configurations, while new configurations specify `model_weight_trainer.type`. Do not configure both dialects with conflicting values.

`training` still contains task sampling and shared VERL worker settings. `model_runtime` contains common model/inference aliases. Memory-shared inference operates through `SharedModelRuntimeState` without constructing the MUSE weight trainer, replay store or reward calculator. The unchanged VERL worker backend still needs actor, optimizer, precision and topology configuration internally, so these active settings remain in the paper presets. `model_weight_trainer` holds update-only settings such as the reward algorithm, replay policy and update epochs.

Disabled symbolic stores rely on explicit empty read/lifecycle adapters. These adapters do not import the default manager, load a bank, create a generator or load a model. They deliberately provide no mutation methods. Restoring a nonempty snapshot into a disabled component is rejected. When experience is absent but tools or principles are enabled, `symbolic_embedding.model` configures the lazy shared retrieval model independently of an experience store.

## Replace storage or generation

```python
from muse.plugins import register
from muse.experience import ExperienceManager

@register("experience", "research_memory")
class ResearchMemory(ExperienceManager):
    def retrieve(self, current_query, top_k=3, rough_k=20, **kwargs):
        # Keep the existing record schema while replacing retrieval policy.
        return super().retrieve(current_query, top_k, rough_k, **kwargs)
```

```yaml
plugins: [my_project.memory]
experience:
  type: research_memory
engine:
  evolve_experience: true
```

This is a fragment to merge into a complete environment/model configuration. A registered experience factory receives `config`. A principle factory receives `config`, `agent_async_inference_fn` and `agent_async_batch_inference_fn`. A toolset factory receives `config`, `embed_model_provider` and `agent_async_inference_fn`. The provider is lazy and must not be called during construction unless the implementation actually needs embeddings. Register a string target such as `register("experience", "research_memory", "my_project.memory:ResearchMemory")` to defer importing the implementation itself.

Subclassing the reference manager is the shortest path to preserving the current contracts. Experience records retain IDs, source task IDs, contents, scores and frequencies, and retrieval accepts a shared query embedding and candidate filter. Principles retain IDs, text, deployment state and applicability metadata. Tools retain names, executable definitions, environment metadata, operation signatures and validation state. The Agent and reference integration code consume these schemas directly. A different asset representation also requires a compatible Agent and integration implementation alongside registration.

All enabled stores participate in offload/reload, selection revision invalidation, save/load and Agent snapshots. Preserve the state fields and lifecycle operations of the reference manager when replacing it. Preserve query encoding and candidate provenance filters when comparing a new retrieval policy with the paper. Module guides list the concrete implementation entry points: [experience](../muse/experience/README.md), [principles](../muse/general_principles/README.md), [toolset](../muse/functional_toolset/README.md), and [symbolic integration](../muse/symbolic_integration/README.md).

## Replace evolution or optimization

Store replacement and evolution policy are separate extension points. Register an `evolver`, then select it under `engine.evolvers.experience`, `principle`, `toolset`, or `model_weight`. Symbolic evolvers receive `EvolverResources`, while weight evolvers receive `ModelWeightEvolverResources`. Preserve their distinct input/result contracts, immutable round context, candidate verification metadata and rollback semantics. See [evolver contracts](../muse/evolvers/README.md).

For another weight optimizer, register a factory under `model_weight_trainer` and select `model_weight_trainer.type`. It receives `config`, `agent`, `run_dir` and `tracker`. The MUSE recipe expects dataset preparation, fitting, saving and snapshot operations, and shared-runtime integration additionally requires actor/ref configuration, tokenizer/processor and worker binding methods. Start from [MUSEModelWeightTrainer](../muse/model_weight_trainer/base.py) and [its developer guide](../muse/model_weight_trainer/README.md). The base implementation inherits shared runtime state, so a custom trainer can override update behavior without duplicating runtime configuration.

Replace the recipe for a different ordering or acceptance schedule. Replace the engine when the algorithm needs a different lifecycle or incompatible state schema. Keep paper presets and the reference recipe stable, and place experimental presets under a separate directory.

## Verification and continued development

Validate the selected YAML with `python launch.py --config PATH --check-config`. Numerical reproduction requires matching data, checkpoints, dependencies, seeds, and full server runs.

For a new strategy, consult [the repository development skill](../skills/README.md) to select an appropriate extension boundary. The skill remains repository-local and focuses strictly on guided implementation tasks.
