"""Business hooks consumed by the generic rollout coordinator."""

from __future__ import annotations

from typing import Mapping, Protocol, TypeVar, runtime_checkable

from muse.rollout_runtime.contracts import RolloutRequest, RolloutState
from muse.rollout_runtime.environment import EnvStepResult
from muse.rollout_runtime.inference import InferenceRequest, InferenceResult
from muse.type_contracts import (
    ActionRef,
    EnvironmentStateRef,
    InferenceOptionValue,
    InferenceOutputRef,
)


AdapterResultT = TypeVar("AdapterResultT")


@runtime_checkable
class RolloutAdapter(Protocol[AdapterResultT]):
    async def env_params(
        self,
        state: RolloutState,
    ) -> Mapping[str, InferenceOptionValue]:
        """Return environment create parameters for this trajectory."""

    async def on_env_initialized(
        self,
        state: RolloutState,
        init_state: EnvironmentStateRef,
    ) -> None:
        """Create business-local state from an environment init response."""

    async def build_inference_request(
        self,
        state: RolloutState,
    ) -> InferenceRequest:
        """Build the next model request for a ready trajectory."""

    async def parse_action(
        self,
        state: RolloutState,
        model_output: InferenceOutputRef,
    ) -> ActionRef | None:
        """Convert a completed model output into an environment action."""

    async def on_observation(
        self,
        state: RolloutState,
        step_result: EnvStepResult,
    ) -> bool:
        """Consume an observation and return whether interaction is complete."""

    async def build_judge_request(
        self,
        state: RolloutState,
    ) -> InferenceRequest | None:
        """Return an optional terminal inference request."""

    async def on_judge_result(
        self,
        state: RolloutState,
        result: InferenceResult,
    ) -> None:
        """Consume a completed terminal judge result."""

    async def finalize(self, state: RolloutState) -> AdapterResultT:
        """Return the mode-specific result payload."""

    async def cleanup(self, request: RolloutRequest) -> None:
        """Release mode-specific context. Implementations must be idempotent."""
