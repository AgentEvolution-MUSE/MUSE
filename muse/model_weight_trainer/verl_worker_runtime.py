"""Engine-runtime-owned Ray/VERL worker lifecycle.

The EvolutionEngine schedules phases, while this service owns creation and
destruction of the trainer resources used by those phases.  Heavy Ray/VERL
imports stay inside ``start``/``release`` so importing the Trainer contracts
does not initialize a distributed runtime.
"""

from __future__ import annotations

import gc
import json
import os
import time
from typing import TYPE_CHECKING, Any, Callable, Protocol, TypeAlias, Union

import torch

from muse.rollout_runtime.verl_lifecycle import VerlRolloutLifecycle
from muse.type_contracts import ConfigMapping, LoggerRef, TokenizerRef
from muse.model_weight_trainer.verl_runtime_config import (
    configure_runtime_logging,
    resolve_phase_resident_training,
    validate_visible_gpu_capacity,
)

if TYPE_CHECKING:
    from verl.trainer.ppo.ray_trainer import ResourcePoolManager


class ActorWorkerGroup(Protocol):
    def init_model(self) -> object: ...
    def enter_muse_training_phase(self) -> object: ...
    def prepare_muse_rollout_phase(self) -> object: ...
    def finish_muse_rollout_phase(self) -> object: ...
    def refresh_muse_reference_from_actor(self) -> object: ...


class WorkerContainer(Protocol):
    def spawn(self, *, prefix_set: list[str]) -> dict[str, ActorWorkerGroup]: ...


WorkerGroupRef: TypeAlias = Union[Any, ActorWorkerGroup]
WorkerContainerRef: TypeAlias = Union[Any, WorkerContainer]
ResourcePoolManagerRef: TypeAlias = Union[Any, "ResourcePoolManager"]


class VerlWorkerRuntime:
    """Own exactly one live VERL worker group and optional rollout server."""

    def __init__(
        self,
        *,
        logger: LoggerRef,
        device_name: str = "cuda",
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.logger = logger
        self._judge_timeout_seconds = 60.0
        self.device_name = device_name
        self.resource_pool_manager: ResourcePoolManagerRef | None = None
        self.worker_container: WorkerContainerRef | None = None
        self.actor_worker_group: WorkerGroupRef | None = None
        self.reference_worker_group: WorkerGroupRef | None = None
        self.rollout_lifecycle: VerlRolloutLifecycle | None = None
        self.phase_resident_training = False
        self._reference_evolve_iteration = 0
        self._clock = clock or time.perf_counter

    @property
    def started(self) -> bool:
        return self.actor_worker_group is not None

    def start(
        self,
        *,
        config: ConfigMapping,
        actor_config: object,
        ref_config: object,
        tokenizer: TokenizerRef,
        use_in_memory_rollout: bool,
    ) -> None:
        if self.started:
            return

        train_config = dict(config.get("training", {}) or {})
        self._judge_timeout_seconds = float(
            (config.get("rollout_runtime", {}) or {}).get("timeouts", {}).get("judge", 120.0)
        )
        runtime_log_level = configure_runtime_logging(train_config)
        self.phase_resident_training = resolve_phase_resident_training(
            train_config,
            use_in_memory_rollout=use_in_memory_rollout,
        )
        validate_visible_gpu_capacity(
            train_config,
            visible_gpu_count=torch.cuda.device_count(),
        )

        import ray
        from omegaconf import OmegaConf
        from verl.single_controller.ray import (
            RayClassWithInitArgs,
            create_colocated_worker_cls,
        )
        from verl.single_controller.ray.base import RayWorkerGroup
        from verl.trainer.ppo.ray_trainer import (
            ResourcePoolManager,
            Role,
        )

        from muse.model_weight_trainer.muse_worker import MUSEWorker

        ray_tmp = os.environ.get(
            "RAY_TMPDIR",
            "/tmp/ray_private_" + os.environ.get("USER", "default"),
        )
        os.makedirs(ray_tmp, exist_ok=True)
        if not ray.is_initialized():
            ray.init(ignore_reinit_error=True)

        role_mapping = {}
        string_to_role = {
            "actor_rollout": Role.ActorRollout,
            "ref": Role.RefPolicy,
            "critic": Role.Critic,
            "reward_model": Role.RewardModel,
        }
        for name, pool_name in dict(train_config.get("mapping", {})).items():
            role = string_to_role.get(str(name))
            if role is not None:
                role_mapping[role] = pool_name
        if Role.ActorRollout not in role_mapping:
            default_pool = next(
                iter(dict(train_config.get("resource_pool", {})))
            )
            role_mapping[Role.ActorRollout] = default_pool
            role_mapping[Role.RefPolicy] = default_pool
            self.logger.info(f"Fallback mapping: Actor/Ref -> {default_pool}")

        manager = ResourcePoolManager(
            resource_pool_spec=train_config.get("resource_pool", {}),
            mapping=role_mapping,
        )
        manager.create_resource_pool()
        pool = manager.get_resource_pool(Role.ActorRollout)

        remote_worker = ray.remote(num_cpus=0, num_gpus=0)(MUSEWorker)
        safe_config = json.loads(
            json.dumps(OmegaConf.to_container(actor_config, resolve=True))
        )
        ref_path = getattr(
            ref_config.model,
            "path",
            getattr(actor_config.model, "path"),
        )
        safe_config["__muse_ref_path__"] = str(ref_path)
        self.logger.info(
            f"[ModelRuntime] Initializing colocated Actor/Ref + async rollout "
            f"(actor={safe_config['model']['path']}, "
            f"ref={safe_config['__muse_ref_path__']}, "
            f"child_log_level={runtime_log_level})"
        )

        worker_args = RayClassWithInitArgs(
            cls=remote_worker,
            config=safe_config,
            role="actor_rollout_ref",
        )
        worker_class = create_colocated_worker_cls(
            class_dict={"actor_rollout_ref": worker_args}
        )
        container = RayWorkerGroup(
            resource_pool=pool,
            ray_cls_with_init=worker_class,
            device_name=self.device_name,
        )
        actor_group = container.spawn(
            prefix_set=["actor_rollout_ref"]
        )["actor_rollout_ref"]
        actor_group.init_model()
        self._prepare_initial_rollout_residency(actor_group)

        rollout_lifecycle = None
        if use_in_memory_rollout:
            lifecycle_config = OmegaConf.create(
                {
                    "actor_rollout_ref": OmegaConf.to_container(
                        actor_config,
                        resolve=True,
                    )
                }
            )
            rollout_lifecycle = VerlRolloutLifecycle.start(
                config=lifecycle_config,
                worker_group=actor_group,
                tokenizer=tokenizer,
                rollout_resource_pool=pool,
            )

        self.resource_pool_manager = manager
        self.worker_container = container
        self.actor_worker_group = actor_group
        self.reference_worker_group = actor_group
        self.rollout_lifecycle = rollout_lifecycle

    def _prepare_initial_rollout_residency(
        self,
        actor_group: WorkerGroupRef,
    ) -> None:
        if self.phase_resident_training:
            actor_group.prepare_muse_rollout_phase()

    def build_rollout_backend(self):
        if self.rollout_lifecycle is None:
            raise RuntimeError("runtime-owned rollout server is not initialized")
        return self.rollout_lifecycle.build_backend(judge_timeout_seconds=self._judge_timeout_seconds)

    def activate_rollout_weights(self, global_steps: int) -> None:
        if self.rollout_lifecycle is None:
            raise RuntimeError("runtime-owned rollout server is not initialized")
        actor_group = self.actor_worker_group
        if not self.phase_resident_training:
            started_at = self._clock()
            self.rollout_lifecycle.activate_weights(global_steps)
            if not self.rollout_lifecycle.is_awake:
                raise RuntimeError(
                    "vLLM weight activation returned without an awake rollout runtime"
                )
            finished_at = self._clock()
            self.logger.info(
                f"[ModelRuntime][phase=rollout] vllm=awake "
                f"update_weights_and_wake={finished_at - started_at:.3f}s "
                f"total={finished_at - started_at:.3f}s"
            )
            return
        if actor_group is None:
            raise RuntimeError("runtime-owned Actor worker is not initialized")
        started_at = self._clock()
        actor_group.prepare_muse_rollout_phase()
        prepared_at = self._clock()
        status = "ok"
        try:
            self.rollout_lifecycle.activate_weights(global_steps)
            if not self.rollout_lifecycle.is_awake:
                raise RuntimeError(
                    "vLLM weight activation returned without an awake rollout runtime"
                )
        except BaseException:
            status = "failed"
            raise
        finally:
            activated_at = self._clock()
            actor_group.finish_muse_rollout_phase()
            finished_at = self._clock()
            self.logger.info(
                f"[ModelRuntime][phase=rollout] "
                f"status={status} vllm="
                f"{'awake' if self.rollout_lifecycle.is_awake else 'asleep'} "
                f"optimizer_offload={prepared_at - started_at:.3f}s "
                f"update_weights_and_wake={activated_at - prepared_at:.3f}s "
                f"flag_finalize={finished_at - activated_at:.3f}s "
                f"total={finished_at - started_at:.3f}s"
            )

    def enter_training(self) -> None:
        started_at = self._clock()
        if self.rollout_lifecycle is not None:
            self.rollout_lifecycle.enter_training()
            if self.rollout_lifecycle.is_awake:
                raise RuntimeError(
                    "vLLM rollout runtime remained awake after entering training"
                )
        rollout_asleep_at = self._clock()
        if self.phase_resident_training:
            actor_group = self.actor_worker_group
            if actor_group is None:
                raise RuntimeError("runtime-owned Actor worker is not initialized")
            actor_group.enter_muse_training_phase()
        training_ready_at = self._clock()
        self.logger.info(
            f"[ModelRuntime][phase=training] vllm=asleep "
            f"vllm_sleep={rollout_asleep_at - started_at:.3f}s "
            f"training_state_load={training_ready_at - rollout_asleep_at:.3f}s "
            f"total={training_ready_at - started_at:.3f}s"
        )

    def refresh_reference(self, evolve_iteration: int) -> None:
        """Make Ref equal to the Actor at this outer Evolution boundary."""
        normalized_iteration = int(evolve_iteration)
        if normalized_iteration == self._reference_evolve_iteration:
            return
        actor_group = self.actor_worker_group
        if actor_group is None:
            raise RuntimeError("runtime-owned Actor/Ref worker is not initialized")
        actor_group.refresh_muse_reference_from_actor()
        self._reference_evolve_iteration = normalized_iteration
        self.logger.info(
            f"[ModelRuntime] Ref advanced to Evolution iteration "
            f"{normalized_iteration}"
        )

    def release(self) -> None:
        import ray

        self.actor_worker_group = None
        self.reference_worker_group = None
        self.worker_container = None
        self.rollout_lifecycle = None
        self.resource_pool_manager = None
        self.phase_resident_training = False
        self._reference_evolve_iteration = 0
        if ray.is_initialized():
            self.logger.warning(
                f"Shutting down Ray runtime to release trainer resources."
            )
            ray.shutdown()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
