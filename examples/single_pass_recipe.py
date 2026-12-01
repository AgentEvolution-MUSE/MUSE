"""Example plugin: run each enabled symbolic component once, then evaluate."""
from muse.plugins import register


@register("recipe", "single_pass")
class SinglePassRecipe:
    def evolve(self, engine):
        config = engine.config.get("engine", {})
        if config.get("evolve_model"):
            raise ValueError("single_pass illustrates symbolic evolution; disable evolve_model")
        for slot, flag in (("experience", "evolve_experience"),
                           ("principle", "evolve_general_principles"),
                           ("toolset", "evolve_functional_toolset")):
            if config.get(flag, False):
                engine.evolve_component(slot)
        engine.evolve_iteration += 1
        result = engine.run_full_evaluation(evolved=True, stage_label="single_pass")
        engine.last_evolve_iteration = engine.iteration
        engine.metacognitive_gating_manager.reset_window()
        return result
