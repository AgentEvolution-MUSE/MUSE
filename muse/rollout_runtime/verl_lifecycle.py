"""Lifecycle bridge between MUSE and verl's hybrid trainer/rollout engines."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Protocol, TYPE_CHECKING, TypeAlias, Union

from muse.rollout_runtime.verl_vllm_backend import (
    VerlChoiceLogprobHTTPClient,
    VerlServerClient,
    VerlVLLMBackend,
)
from muse.type_contracts import ConfigMapping, TokenizerRef

if TYPE_CHECKING:
    from omegaconf import DictConfig
    from verl.checkpoint_engine import CheckpointEngineManager
    from verl.workers.rollout.llm_server import LLMServerManager


class VerlWorkerGroup(Protocol):
    """Trainer worker group consumed by verl's server/checkpoint factories."""


class VerlRolloutResourcePool(Protocol):
    """Placement resource pool forwarded unchanged to verl."""


VerlServerManagerRef: TypeAlias = Union[Any, "LLMServerManager"]
VerlCheckpointManagerRef: TypeAlias = Union[Any, "CheckpointEngineManager"]
VerlConfigRef: TypeAlias = Union[Any, ConfigMapping, "DictConfig"]
VerlWorkerGroupRef: TypeAlias = Union[Any, VerlWorkerGroup]
VerlResourcePoolRef: TypeAlias = Union[Any, VerlRolloutResourcePool]






@dataclass
class VerlRolloutLifecycle:
    server_manager: VerlServerManagerRef
    checkpoint_manager: VerlCheckpointManagerRef
    tokenizer: TokenizerRef
    is_awake: bool = False

    @classmethod
    def from_components(
        cls,
        *,
        server_manager: VerlServerManagerRef,
        checkpoint_manager: VerlCheckpointManagerRef,
        tokenizer: TokenizerRef,
    ) -> "VerlRolloutLifecycle":
        return cls(server_manager, checkpoint_manager, tokenizer)

    @classmethod
    def start(
        cls,
        *,
        config: VerlConfigRef,
        worker_group: VerlWorkerGroupRef,
        tokenizer: TokenizerRef,
        rollout_resource_pool: VerlResourcePoolRef | None = None,
    ) -> "VerlRolloutLifecycle":
        # Keep verl imports out of the generic rollout runtime so CPU tests and
        # non-training deployments remain importable.
        from verl.checkpoint_engine import CheckpointEngineManager
        from verl.utils.config import omega_conf_to_dataclass
        from verl.workers.rollout.llm_server import LLMServerManager

        server_manager = LLMServerManager.create(
            config=config,
            worker_group=worker_group,
            rollout_resource_pool=rollout_resource_pool,
        )
        checkpoint_config = omega_conf_to_dataclass(
            config.actor_rollout_ref.rollout.checkpoint_engine
        )
        checkpoint_manager = CheckpointEngineManager(
            config=checkpoint_config,
            trainer=worker_group,
            replicas=server_manager.get_replicas(),
        )
        lifecycle = cls.from_components(
            server_manager=server_manager,
            checkpoint_manager=checkpoint_manager,
            tokenizer=tokenizer,
        )
        lifecycle.sleep_after_start()
        return lifecycle

    @property
    def client(self) -> VerlServerClient:
        return self.server_manager.get_client()

    def build_backend(self, *, judge_timeout_seconds: float = 60.0) -> VerlVLLMBackend:
        choice_client = VerlChoiceLogprobHTTPClient(
            addresses=self.server_manager.get_addresses(),
            model=str(self.server_manager.model_config.path),
            tokenizer=self.tokenizer,
            timeout_seconds=judge_timeout_seconds,
        )
        return VerlVLLMBackend(
            self.client,
            self.tokenizer,
            choice_logprob_client=choice_client,
        )


    def sleep_after_start(self) -> None:
        self.checkpoint_manager.sleep_replicas()
        self.is_awake = False

    def enter_training(self) -> None:
        self.checkpoint_manager.sleep_replicas()
        self.is_awake = False

    def activate_weights(self, global_steps: int) -> None:
        # This is verl's CUDA-IPC/shared-memory path.  It does not read the
        # artifact checkpoint written by MUSEModelWeightTrainer.save_checkpoint().
        self.is_awake = False
        self.checkpoint_manager.update_weights(global_steps)
        self.is_awake = True
