"""Small assembly helpers shared by the launcher and MUSE engine."""


def weight_trainer_enabled(config):
    """Explicit modules opt in; old training.type configurations remain readable."""
    from muse.optional_components import component_enabled
    if "model_weight_trainer" in config:
        return component_enabled(config, "model_weight_trainer")
    return "type" in config.get("training", {})


def requires_model_weight_trainer(config):
    """Only explicitly configured weight evolution constructs the trainer."""
    engine = config.get("engine", {})
    return (engine.get("run_mode", "evolution_once") != "evaluation"
            and bool(engine.get("evolve_model", False))
            and weight_trainer_enabled(config))


# Compatibility for existing engine plugins.
requires_trainer = requires_model_weight_trainer


class LazyComponents:
    """Construct a component at its first use, then retain its state for the run."""
    def __init__(self, factories):
        self.factories = dict(factories)
        self.instances = {}

    def __getitem__(self, name):
        if name not in self.instances:
            self.instances[name] = self.factories[name]()
        return self.instances[name]
