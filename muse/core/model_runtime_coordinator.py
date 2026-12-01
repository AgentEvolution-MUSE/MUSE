"""Engine-owned model runtime lifecycle for Agent rollout and VERL training."""

from __future__ import annotations

from typing import Protocol

from muse.type_contracts import (
    ConfigMapping,
    LoggerRef,
    MUSEAgentRef,
    RolloutManagerRef,
    TrainerRef,
)
from muse.model_weight_trainer.verl_runtime_config import resolve_phase_resident_training


class WorkerRuntime(Protocol):
    actor_worker_group: object
    reference_worker_group: object

    @property
    def started(self) -> bool: ...
    def start(self, **kwargs: object) -> None: ...
    def build_rollout_backend(self) -> object: ...
    def activate_rollout_weights(self, global_steps: int) -> None: ...
    def enter_training(self) -> None: ...
    def refresh_reference(self, evolve_iteration: int) -> None: ...
    def release(self) -> None: ...


class ModelRuntimeCoordinator:
    """Own the shared vLLM/VERL runtime below ``EvolutionEngine``.

    Agent remains responsible for rollout semantics and Trainer remains
    responsible for optimization. This service owns only the heavy model
    processes and their rollout/training phase transitions.
    """

    def __init__(
        self,
        *,
        config: ConfigMapping,
        agent: MUSEAgentRef,
        trainer: TrainerRef,
        rollout_manager: RolloutManagerRef,
        logger: LoggerRef,
        runtime: WorkerRuntime | None = None,
        runtime_state: object | None = None,
    ) -> None:
        self.config = config
        self.agent = agent
        self.trainer = trainer
        self.rollout_manager = rollout_manager
        self.logger = logger
        memory_mode = str(config.get("training", {}).get("weight_sync_mode", "checkpoint")).lower() == "memory"
        if runtime_state is None:
            runtime_state = trainer
        if runtime_state is None and memory_mode:
            from muse.model_weight_trainer.model_runtime_state import SharedModelRuntimeState

            runtime_state = SharedModelRuntimeState(config, logger=logger)
        self.runtime_state = runtime_state
        if runtime is None and runtime_state is not None:
            from muse.model_weight_trainer.verl_worker_runtime import VerlWorkerRuntime

            runtime = VerlWorkerRuntime(
                logger=logger,
                device_name=str(getattr(runtime_state, "device_name", "cuda")),
            )
        self.runtime = runtime
        training = config.get("training", {})
        self.weight_sync_mode = str(
            training.get("weight_sync_mode", "checkpoint")
        ).lower()
        self.memory_shared_rollout = self.weight_sync_mode == "memory"
        self._workers_bound = False
        self._backend_bound = False
        self._runtime_start_attempted = False
        self._initialized = False
        self._closed = False
        self._reference_model_path = str(
            self.runtime_state.ref_config.model.path if self.runtime_state is not None else self.agent.model_path
        )
        # The manager retains individual completed trajectories across a rebuild.
        self.rollout_manager.inference_recovery = self._recover_current_rollout

    def _recover_current_rollout(self) -> None:
        self.recover_rollout_runtime(model_path=str(self.agent.model_path))

    def initialize(self) -> None:
        """Start and bind the long-lived memory-shared rollout runtime."""
        if self._initialized:
            return
        if not self.memory_shared_rollout:
            self._initialized = True
            return
        self._validate_memory_mode()
        self.agent.offload_agent()
        try:
            self._start_runtime(use_in_memory_rollout=True)
            self._bind_rollout_backend()
            self._activate_rollout_and_probe(0)
        except Exception:
            self._release_runtime()
            self.agent.reload_agent()
            raise
        self.agent.reload_agent()
        self._initialized = True

    def enter_training(self) -> None:
        """Move a memory-shared runtime from Agent rollout to optimization."""
        if not self.memory_shared_rollout:
            raise RuntimeError(
                "enter_training is only valid for memory weight synchronization"
            )
        self._require_runtime()
        if self.trainer is None:
            raise RuntimeError("weight training is not configured")
        self.agent.offload_agent()
        self.runtime.enter_training()

    def enter_rollout(self, *, global_steps: int) -> None:
        """Publish updated weights in memory and resume Agent rollout."""
        if not self.memory_shared_rollout:
            raise RuntimeError(
                "enter_rollout is only valid for memory weight synchronization"
            )
        self._require_runtime()
        try:
            self._activate_rollout_and_probe(int(global_steps))
        except Exception as error:
            model_path = str(
                self.config.get("agent", {}).get("model_path", "") or ""
            )
            if not model_path:
                raise
            self.logger.warning(
                "[ModelRuntime] Post-wake inference probe failed; rebuilding "
                f"rollout runtime from {model_path}: {error}"
            )
            self.recover_rollout_runtime(model_path=model_path)
            return
        self.agent.reload_agent()

    def recover_rollout_runtime(self, *, model_path: str) -> None:
        """Rebuild a dead rollout backend without changing Symbolic state."""
        normalized_model_path = str(model_path or "").strip()
        if not normalized_model_path:
            raise ValueError("rollout recovery requires a model checkpoint")

        if not self.memory_shared_rollout:
            self.agent.offload_agent()
            self.config.setdefault("agent", {})["model_path"] = (
                normalized_model_path
            )
            self.agent.model_path = normalized_model_path
            self.agent.reload_agent(model_path=normalized_model_path)
            self.rollout_manager.probe_inference_backend()
            return

        ref_model_path = self._reference_model_path
        has_processor = getattr(self.runtime_state, "processor", None) is not None
        recovery_snapshot = {
            "actor_model_path": normalized_model_path,
            "ref_model_path": ref_model_path,
            "tokenizer_path": normalized_model_path,
            "processor_path": (
                normalized_model_path if has_processor else None
            ),
        }

        self.agent.offload_agent()
        self._release_runtime()
        try:
            self.runtime_state.restore_from_snapshot(recovery_snapshot)
            self.config.setdefault("agent", {})["model_path"] = (
                normalized_model_path
            )
            self.agent.model_path = normalized_model_path
            self._start_runtime(use_in_memory_rollout=True)
            self._bind_rollout_backend()
            self._activate_rollout_and_probe(0)
            self.agent.reload_agent(model_path=normalized_model_path)
        except Exception:
            self._release_runtime()
            raise

    def record_checkpoint(self, *, model_path: str) -> None:
        """Track the durable Actor source without changing the live Ref."""
        if self.runtime_state is not None:
            self.runtime_state.actor_config.model.path = model_path
            self.runtime_state.model_path = model_path
        for owner in (self.agent, self.runtime_state):
            for name in ('tokenizer', 'processor'):
                artifact = getattr(owner, name, None)
                if hasattr(artifact, 'name_or_path'):
                    artifact.name_or_path = model_path

    def refresh_reference(self, *, evolve_iteration: int) -> None:
        """Refresh the iteration-base Ref without rebuilding the runtime."""
        if not self.memory_shared_rollout:
            raise RuntimeError(
                "in-memory Ref refresh is only valid for memory sync mode"
            )
        self._require_runtime()
        self.runtime.refresh_reference(int(evolve_iteration))
        active_model_path = str(
            self.config.get("agent", {}).get("model_path", "") or ""
        )
        if active_model_path:
            self._reference_model_path = active_model_path
            self.runtime_state.ref_config.model.path = active_model_path

    def start_checkpoint_training(self, snapshot: ConfigMapping) -> None:
        """Start temporary VERL workers for checkpoint synchronization mode."""
        if self.memory_shared_rollout:
            raise RuntimeError(
                "checkpoint training lifecycle is invalid in memory sync mode"
            )
        if self.trainer is None:
            raise RuntimeError("weight training is not configured")
        self.agent.offload_agent()
        self._release_runtime()
        self.runtime_state.restore_from_snapshot(snapshot)
        try:
            self._start_runtime(use_in_memory_rollout=False)
        except Exception:
            self._release_runtime()
            raise

    def finish_checkpoint_training(self) -> None:
        """Release temporary checkpoint-mode training workers."""
        if self.memory_shared_rollout:
            raise RuntimeError(
                "checkpoint training lifecycle is invalid in memory sync mode"
            )
        self._release_runtime()

    def restore_snapshots(
        self,
        *,
        agent_snapshot: object,
        trainer_snapshot: ConfigMapping,
        model_path: str,
    ) -> None:
        """Restore global-best state across the complete model lifecycle."""
        self.agent.offload_agent()
        self._release_runtime()

        normalized_trainer_snapshot = self._model_anchored_snapshot(
            trainer_snapshot,
            model_path,
        )

        try:
            self.agent.restore_from_snapshot(
                agent_snapshot,
                reload_runtime=False,
            )
            if self.runtime_state is not None:
                self.runtime_state.restore_from_snapshot(normalized_trainer_snapshot)
            self.record_checkpoint(model_path=model_path)
            self._reference_model_path = str(
                normalized_trainer_snapshot.get("ref_model_path") or model_path
            )
            self.config.setdefault("agent", {})["model_path"] = model_path

            if self.memory_shared_rollout:
                self._start_runtime(use_in_memory_rollout=True)
                self._bind_rollout_backend()
                self._activate_rollout_and_probe(0)
            self.agent.reload_agent(model_path=model_path)
        except Exception:
            self._release_runtime()
            raise

    def restore_model_state(
        self,
        *,
        trainer_snapshot: ConfigMapping,
        model_path: str,
    ) -> None:
        """Restore Actor/Ref runtime while preserving Symbolic knowledge."""
        self.agent.offload_agent()
        self._release_runtime()
        normalized_trainer_snapshot = self._model_anchored_snapshot(
            trainer_snapshot,
            model_path,
        )

        try:
            if self.runtime_state is not None:
                self.runtime_state.restore_from_snapshot(normalized_trainer_snapshot)
            self.record_checkpoint(model_path=model_path)
            self._reference_model_path = str(
                normalized_trainer_snapshot.get("ref_model_path") or model_path
            )
            self.config.setdefault("agent", {})["model_path"] = model_path
            self.agent.model_path = model_path

            if self.memory_shared_rollout:
                self._start_runtime(use_in_memory_rollout=True)
                self._bind_rollout_backend()
                self._activate_rollout_and_probe(0)
            self.agent.reload_agent(model_path=model_path)
        except Exception:
            self._release_runtime()
            raise

    @staticmethod
    def _model_anchored_snapshot(
        trainer_snapshot: ConfigMapping,
        model_path: str,
    ) -> dict:
        normalized = dict(trainer_snapshot or {})
        if model_path:
            normalized["actor_model_path"] = model_path
            normalized["ref_model_path"] = model_path
            normalized["tokenizer_path"] = model_path
            if normalized.get("processor_path") is not None:
                normalized["processor_path"] = model_path
        return normalized

    def close(self) -> None:
        if self._closed:
            return
        self._release_runtime()
        self._closed = True

    def _start_runtime(self, *, use_in_memory_rollout: bool) -> None:
        if self.runtime_state is None or self.runtime is None:
            raise RuntimeError("model runtime state is not configured")
        self._runtime_start_attempted = True
        self.runtime.start(
            config=self.runtime_state.config if hasattr(self.runtime_state, "config") else self.config,
            actor_config=self.runtime_state.actor_config,
            ref_config=self.runtime_state.ref_config,
            tokenizer=self.runtime_state.tokenizer,
            use_in_memory_rollout=use_in_memory_rollout,
        )
        self.runtime_state.bind_training_workers(
            self.runtime.actor_worker_group,
            self.runtime.reference_worker_group,
        )
        self._workers_bound = True

    def _bind_rollout_backend(self) -> None:
        self.rollout_manager.bind_inference_backend(
            self.runtime.build_rollout_backend(),
            owner="runtime_coordinator",
        )
        self._backend_bound = True

    def _activate_rollout_and_probe(self, global_steps: int) -> None:
        self.runtime.activate_rollout_weights(int(global_steps))
        self.rollout_manager.probe_inference_backend()

    def _release_runtime(self) -> None:
        active = (
            self._runtime_start_attempted
            or self._workers_bound
            or bool(getattr(self.runtime, "started", False))
        )
        if active:
            if self._backend_bound:
                self.rollout_manager.unbind_inference_backend(
                    owner="runtime_coordinator"
                )
                self._backend_bound = False
            self.runtime_state.unbind_training_workers()
            self._workers_bound = False
            try:
                self.runtime.release()
            finally:
                self._runtime_start_attempted = False

    def _require_runtime(self) -> None:
        if not bool(getattr(self.runtime, "started", False)):
            raise RuntimeError("model runtime is not initialized")

    def _validate_memory_mode(self) -> None:
        rollout_mode = str(
            self.config.get("engine", {}).get("rollout_manager", "sync")
        ).lower()
        if rollout_mode != "async":
            raise ValueError(
                "training.weight_sync_mode=memory requires "
                "engine.rollout_manager=async"
            )
        ref_update_mode = str(
            self.config.get("training", {}).get("ref_update_mode", "base")
        ).lower()
        if ref_update_mode != "base":
            raise ValueError(
                "in-memory rollout requires training.ref_update_mode=base"
            )
        resolve_phase_resident_training(
            self.config.get("training", {}),
            use_in_memory_rollout=True,
        )
