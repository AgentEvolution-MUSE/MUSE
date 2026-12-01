"""Validate framework selection separately from the built-in MUSE engine contract."""
from muse.assembly import requires_trainer, weight_trainer_enabled
from muse.configuration import (
    get_metacognitive_gating_config,
    resolve_training_temperature,
)
from muse.optional_components import component_enabled
from muse.plugins import load_plugins, registry


def _selection(kind, name):
    if kind == "model_weight_trainer" and name == "qwen35":
        name = "base"
    if not isinstance(name, str) or name not in registry.names(kind):
        raise ValueError(f"Unknown {kind} {name!r}; available: {registry.names(kind)}")


def validate_config(config):
    """Custom engines own their recipe, action and lifecycle configuration dialect."""
    load_plugins(config)
    engine_type = config.get("engine", {}).get("engine_type", "evolution")
    _selection("engine", engine_type)
    if engine_type in {"base", "evolution"}:
        validate_muse_config(config)


def validate_muse_config(config):
    """Validate the services used by MUSEEvolutionEngine, including subclasses."""
    load_plugins(config)
    engine = config.get("engine", {})
    agent = config.get("agent", {})
    metacognitive_cfg = get_metacognitive_gating_config(config)
    sg_cfg = config.get("supervision_generator")
    selections = {
        "recipe": engine.get("recipe", "muse"),
        "agent": agent.get("agent_type", "base"),
        "rollout_manager": engine.get("rollout_manager", "sync"),
        "metacognitive_gating": metacognitive_cfg.get("type", "base"),
    }
    if isinstance(sg_cfg, dict) and sg_cfg.get("enabled", False):
        selections["supervision_generator"] = sg_cfg.get("type", "base")
    if engine.get("evolve_model", False) and engine.get("run_mode") != "evaluation" and not weight_trainer_enabled(config):
        raise ValueError("engine.evolve_model requires an enabled model_weight_trainer section")
    if requires_trainer(config):
        module = config.get("model_weight_trainer")
        if "model_weight_trainer" in config and not component_enabled(config, "model_weight_trainer"):
            raise ValueError("engine.evolve_model requires an enabled model_weight_trainer")
        selections["model_weight_trainer"] = (module or config.get("training", {})).get("type", "base")
    for section, kind, route in (
        ("experience", "experience", "evolve_experience"),
        ("general_principles", "principle", "evolve_general_principles"),
        ("functional_toolset", "toolset", "evolve_functional_toolset"),
    ):
        enabled = component_enabled(config, section)
        if engine.get(route, False) and not enabled:
            raise ValueError(f"engine.{route} requires an enabled {section} section")
        if enabled:
            selections[kind] = config[section].get("type", "base")
    for kind, name in selections.items():
        _selection(kind, name)
    builtin_agent = agent.get("agent_type", "base") in {"base", "dp"}
    if builtin_agent and agent.get("action_format", "python") not in {"python", "text"}:
        raise ValueError("agent.action_format must be python or text")
    resolve_training_temperature(config)
    if engine.get("run_mode", "evolution_once") not in {"evolution_once", "evaluation", "online"}:
        raise ValueError("engine.run_mode must be evolution_once, evaluation or online")
    slots = engine.get("evolvers", {})
    if not isinstance(slots, dict):
        raise ValueError("engine.evolvers must map slots to registered names")
    for slot, name in slots.items():
        if slot not in {"experience", "principle", "toolset", "model_weight"}:
            raise ValueError(f"Unknown evolver slot {slot!r}")
        _selection("evolver", name)
    if config.get("env", {}).get("type") in {"bfcl", "multi_hop_reasoning"}:
        if builtin_agent and agent.get("action_format", "python") != "text":
            raise ValueError("BFCL/Multi-Hop Reasoning require agent.action_format=text")
        default_tool_mining = engine.get("evolve_functional_toolset") and slots.get("toolset", "toolset") == "toolset"
        default_supervision = isinstance(sg_cfg, dict) and sg_cfg.get("enabled", False) and sg_cfg.get("type", "base") == "base"
        if default_tool_mining or default_supervision:
            raise ValueError("BFCL/Multi-Hop Reasoning default tool mining and supervision generation need environment-specific adapters")
