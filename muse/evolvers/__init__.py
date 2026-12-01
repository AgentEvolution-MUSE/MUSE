from .base import (
    EvolutionRunContext,
    EvolutionStageResult,
    EvolverResources,
    component_rollout_requirements,
)
from .rollout_service import EvolutionRolloutService
from .verification_scheduler import (
    ControlKey,
    VerificationCase,
    VerificationScheduler,
    share_verification_controls,
    stable_asset_revision,
)

__all__ = [
    "EvolutionStageResult",
    "EvolutionRunContext",
    "EvolverResources",
    "component_rollout_requirements",
    "ExperienceEvolver",
    "PrincipleEvolver",
    "ToolsetEvolver",
    "ModelWeightEvolver",
    "ModelWeightEvolverResources",
    "EvolutionRolloutService",
    "ControlKey",
    "VerificationCase",
    "VerificationScheduler",
    "share_verification_controls",
    "stable_asset_revision",
]


def __getattr__(name):
    from importlib import import_module
    modules = {
        "ExperienceEvolver": "experience_evolver",
        "PrincipleEvolver": "principle_evolver",
        "ToolsetEvolver": "toolset_evolver",
        "ModelWeightEvolver": "model_weight_evolver",
        "ModelWeightEvolverResources": "model_weight_evolver",
    }
    if name in modules:
        return getattr(import_module(f"muse.evolvers.{modules[name]}"), name)
    raise AttributeError(name)
