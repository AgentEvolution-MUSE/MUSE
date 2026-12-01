"""Public, lazy component registration. Importing this module needs no GPU stack."""
from importlib import import_module


class ComponentRegistry:
    def __init__(self):
        self._entries = {}

    def register(self, kind, name, target):
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Component names must be non-empty strings")
        if not callable(target) and not (isinstance(target, str) and ":" in target):
            raise TypeError("Factory must be callable or a 'module:attribute' string")
        kind = "model_weight_trainer" if kind == "trainer" else kind
        key = (kind, name)
        if key in self._entries:
            raise ValueError(f"Component already registered: {kind}/{name}")
        self._entries[key] = target
        return target

    def names(self, kind):
        kind = "model_weight_trainer" if kind == "trainer" else kind
        return sorted(name for category, name in self._entries if category == kind)

    def resolve(self, kind, name):
        kind = "model_weight_trainer" if kind == "trainer" else kind
        if kind == "model_weight_trainer" and name == "qwen35":
            name = "base"
        try:
            target = self._entries[(kind, name)]
        except KeyError as exc:
            raise ValueError(f"Unknown {kind} {name!r}; available: {self.names(kind)}") from exc
        if isinstance(target, str):
            module, attribute = target.split(":", 1)
            target = getattr(import_module(module), attribute)
        if not callable(target):
            raise TypeError(f"Factory for {kind}/{name} is not callable")
        return target


registry = ComponentRegistry()
_BUILTINS = {
    "agent": {"base": "muse.agents.base_agent:MUSEAgent", "dp": "muse.agents.dp_agent:MUSEDPAgent"},
    "model_weight_trainer": {"base": "muse.model_weight_trainer.base:MUSEModelWeightTrainer"},
    "experience": {"base": "muse.experience.experience_manager:ExperienceManager"},
    "principle": {"base": "muse.general_principles.general_principle_manager:GeneralPrincipleManager"},
    "toolset": {"base": "muse.functional_toolset.functional_toolset_manager:FunctionalToolsetManager"},
    "metacognitive_gating": {"base": "muse.metacognitive_gating.metacognitive_gating_manager:MetacognitiveGatingManager"},
    "supervision_generator": {"base": "muse.supervision_generator.supervision_generation_manager:SupervisionGenerationManager"},
    "engine": {name: "muse.core.evolution_engine:MUSEEvolutionEngine" for name in ("base", "evolution")},
    "recipe": {"muse": "muse.recipes.muse:MUSERecipe"},
    "evolver": {
        "experience": "muse.evolvers.experience_evolver:ExperienceEvolver",
        "principle": "muse.evolvers.principle_evolver:PrincipleEvolver",
        "toolset": "muse.evolvers.toolset_evolver:ToolsetEvolver",
        "model_weight": "muse.evolvers.model_weight_evolver:ModelWeightEvolver",
    },
    "rollout_manager": {
        "sync": "muse.rollout_manager.sync_rollout_manager:SyncRolloutManager",
        "async": "muse.rollout_manager.async_rollout_manager:AsyncRolloutManager",
    },
}
for _kind, _entries in _BUILTINS.items():
    for _name, _target in _entries.items():
        registry.register(_kind, _name, _target)


def register(kind, name, target=None):
    """Register a factory directly or decorate a class; duplicate names are errors."""
    if target is None:
        return lambda factory: registry.register(kind, name, factory)
    return registry.register(kind, name, target)


def load_plugins(config):
    """Import explicitly configured trusted Python modules before factory lookup."""
    modules = config.get("plugins", [])
    if not isinstance(modules, list) or not all(isinstance(m, str) and m for m in modules):
        raise ValueError("plugins must be a list of importable Python module names")
    for module in modules:
        import_module(module)
