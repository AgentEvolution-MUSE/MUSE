"""Phase-level GPU residency for the VERL training worker.

This controller deliberately does not implement weight synchronization. It
coordinates only legacy phase-level moves. When FSDP2 ``offload_policy`` is
active, PyTorch owns parameter, gradient, and optimizer placement, so this
controller records phase transitions without calling ``actor.to()``.
"""

from __future__ import annotations

from enum import Enum, auto
from typing import Protocol


class _ActorEngine(Protocol):
    _is_offload_param: bool
    engine_config: object


class PhaseResidentActor(Protocol):
    engine: _ActorEngine

    def to(
        self,
        device: str,
        *,
        model: bool,
        optimizer: bool,
        grad: bool,
    ) -> None: ...


class _Phase(Enum):
    UNKNOWN = auto()
    TRAINING = auto()
    ROLLOUT_PREPARED = auto()
    ROLLOUT = auto()


class PhaseResidencyController:
    """Coordinate Actor residency once at each phase boundary."""

    def __init__(self, actor: PhaseResidentActor) -> None:
        if not hasattr(actor.engine, "_is_offload_param"):
            raise RuntimeError(
                "VERL actor engine does not expose _is_offload_param; "
                "phase-resident training is unsupported by this VERL version"
            )
        self._actor = actor
        self._original_param_offload = bool(actor.engine._is_offload_param)
        engine_config = getattr(actor.engine, "engine_config", None)
        self._native_cpu_offload = bool(
            getattr(engine_config, "offload_policy", False)
        )
        self._phase = _Phase.UNKNOWN

    def enter_training(self) -> None:
        if self._phase is _Phase.TRAINING:
            return
        if self._native_cpu_offload:
            self._phase = _Phase.TRAINING
            return
        self._actor.engine._is_offload_param = self._original_param_offload
        self._actor.to(
            "device",
            model=True,
            optimizer=True,
            grad=True,
        )
        self._phase = _Phase.TRAINING

    def prepare_rollout(self) -> None:
        if self._phase in (_Phase.ROLLOUT_PREPARED, _Phase.ROLLOUT):
            return
        if self._native_cpu_offload:
            self._phase = _Phase.ROLLOUT_PREPARED
            return
        self._actor.to(
            "cpu",
            model=False,
            optimizer=True,
            grad=False,
        )
        # ActorRolloutRefWorker.update_weights checks this flag after sending
        # weights and before resuming the rollout KV cache.
        self._actor.engine._is_offload_param = True
        self._phase = _Phase.ROLLOUT_PREPARED

    def finish_rollout(self) -> None:
        if self._phase is not _Phase.ROLLOUT_PREPARED:
            return
        if not self._native_cpu_offload:
            self._actor.engine._is_offload_param = self._original_param_offload
        self._phase = _Phase.ROLLOUT
