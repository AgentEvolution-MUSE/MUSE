from muse.configuration import get_metacognitive_gating_config
from muse.metacognitive_gating.metacognitive_gating_manager import MetacognitiveGatingManager
from muse.plugins import registry


mapping = {
    "base": MetacognitiveGatingManager,
}


def load_metacognitive_gating_manager(config, agent, type: str | None = None):
    if type is None:
        gating_cfg = get_metacognitive_gating_config(config)
        type = gating_cfg.get("type", "base")
    if type in mapping and type not in registry.names("metacognitive_gating"):
        factory = mapping[type]
    else:
        factory = registry.resolve("metacognitive_gating", type)
    return factory(config, agent)


__all__ = [
    "MetacognitiveGatingManager",
    "load_metacognitive_gating_manager",
]
all = __all__
