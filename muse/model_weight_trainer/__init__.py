"""Lazy Trainer exports centered on the current VERL runtime."""

from __future__ import annotations

from typing import Any

from muse.configuration import normalize_model_runtime_config
from muse.type_contracts import MUSEAgentRef, TrainerRef

__all__ = [
    "MUSEDataCollator",
    "MUSETrainer",
    "MUSEModelWeightTrainer",
    "MUSEQwenTrainer",
    "MUSEWorker",
    "StepRewardCalculator",
    "PotentialStepRewardCalculator",
    "load_model_weight_trainer",
]


def load_model_weight_trainer(
    config: dict[str, Any],
    agent: MUSEAgentRef,
    run_dir,
    type: str = "base",
    tracker=None,
) -> TrainerRef:
    from muse.plugins import load_plugins, registry
    load_plugins(config)
    trainer_cls = registry.resolve("model_weight_trainer", type)

    return trainer_cls(
        config=normalize_model_runtime_config(config),
        agent=agent,
        run_dir=run_dir,
        tracker=tracker,
    )


def __getattr__(name: str):
    if name == "MUSEDataCollator":
        from muse.model_weight_trainer.data_collector import MUSEDataCollator

        return MUSEDataCollator
    if name in {"MUSETrainer", "MUSEModelWeightTrainer", "MUSEQwenTrainer"}:
        from muse.model_weight_trainer.base import MUSEModelWeightTrainer

        return MUSEModelWeightTrainer
    if name == "MUSEWorker":
        from muse.model_weight_trainer.muse_worker import MUSEWorker

        return MUSEWorker
    if name == "StepRewardCalculator":
        from muse.model_weight_trainer.step_reward_calculator import StepRewardCalculator

        return StepRewardCalculator
    if name == "PotentialStepRewardCalculator":
        from muse.model_weight_trainer.potential_step_reward_calculator import (
            PotentialStepRewardCalculator,
        )

        return PotentialStepRewardCalculator
    if name == "load_model_weight_trainer":
        return load_model_weight_trainer
    raise AttributeError(name)
