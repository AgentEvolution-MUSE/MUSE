"""Model-parameter evolution owned outside the orchestration Engine."""

from __future__ import annotations
from muse.paths import checkpoint_save_root

from dataclasses import dataclass
import gc
from pathlib import Path
from typing import Callable, Protocol, Sequence

import torch

from muse.rollout_runtime.inference_failures import requires_inference_restart
from muse.type_contracts import (
    ConfigMapping,
    LoggerRef,
    ModelRuntimeCoordinatorRef,
    MUSEAgentRef,
    RolloutRecord,
    TaskRef,
    TrackerRef,
    TrainerRef,
)
from muse.model_weight_trainer.checkpoint_publication import publish_checkpoint_directory
from muse.model_weight_trainer.checkpoint_storage import checkpoint_size, require_checkpoint_space
from muse.core.oracle_supervision import training_task_budget


RolloutResults = dict[str, list[RolloutRecord]]


class TrainingDataCollator(Protocol):
    def process_rollout_results(self, trajectories: object) -> object: ...


TrainingRolloutCollector = Callable[..., RolloutResults]
@dataclass(frozen=True)
class ModelWeightEvolverResources:
    agent: MUSEAgentRef
    config: ConfigMapping
    run_id: str
    logger: LoggerRef
    trainer: TrainerRef
    data_collator: TrainingDataCollator
    tracker: TrackerRef
    model_runtime: ModelRuntimeCoordinatorRef


class ModelWeightEvolver:
    """Own rollout, reward, Trainer switching and checkpoint publication."""

    def __init__(self, resources: ModelWeightEvolverResources) -> None:
        self.agent = resources.agent
        self.config = resources.config
        self.run_id = resources.run_id
        self.logger = resources.logger
        self.trainer = resources.trainer
        self.data_collator = resources.data_collator
        self.tracker = resources.tracker
        self.model_runtime = resources.model_runtime
        self.memory_shared_rollout = self.model_runtime.memory_shared_rollout

    def evolve(
        self,
        *,
        evolve_iteration: int,
        base_model_path: str,
        task_pool: Sequence[TaskRef],
        collect_rollouts: TrainingRolloutCollector,
    ) -> str | None:
        train_cfg = self.config.get("training", {})
        trainer_epochs = int(train_cfg.get("epochs", 4))
        rollout_num = int(train_cfg.get("rollout_num", 8))
        group_size = int(train_cfg.get("group_size", 8))
        if rollout_num > group_size:
            self.logger.warning(
                f"Config Warning: rollout_num ({rollout_num}) > group_size "
                f"({group_size}). {rollout_num - group_size} trajectories "
                "per task will be discarded during training."
            )

        mixed_tasks = tuple(task_pool)
        total_tasks = training_task_budget(
            self.config,
            len(mixed_tasks),
            self.config["engine"].get("max_sampled_task_num", 200),
        )
        if trainer_epochs <= 0:
            return None

        self.logger.info(
            "[Evolution] Starting model-weight cycle "
            f"(Samples: {total_tasks}, Trainer Epochs: {trainer_epochs})"
        )
        save_root_dir = checkpoint_save_root(self.config)
        checkpoint_root = (
            save_root_dir
            if save_root_dir.name == "muse_checkpoints"
            else save_root_dir / "muse_checkpoints"
        )
        run_save_dir = checkpoint_root / f"{self.run_id}_MUSE"
        run_save_dir.mkdir(parents=True, exist_ok=True)
        buffer_path = run_save_dir / "rolling_buffer"

        initial_model_path = Path(str(base_model_path))
        base_ref_model_path = str(initial_model_path)
        candidate_iteration = evolve_iteration + 1
        final_save_path = (
            run_save_dir / f"checkpoint_iter_{candidate_iteration}_final"
        )
        if final_save_path.exists() or final_save_path.is_symlink():
            raise FileExistsError(str(final_save_path))
        model_bytes = max(checkpoint_size(initial_model_path), checkpoint_size(buffer_path))
        additional_copies = 2 if trainer_epochs > 1 and not buffer_path.exists() else 1
        require_checkpoint_space(run_save_dir, model_bytes * additional_copies)

        prior_active_model_path = str(self.agent.model_path)
        if (
            self.memory_shared_rollout
            and prior_active_model_path != base_ref_model_path
        ):
            raise RuntimeError(
                "memory-shared Actor is not anchored to the requested "
                f"global-best model: active={prior_active_model_path!r}, "
                f"best={base_ref_model_path!r}"
            )
        self.config["agent"]["model_path"] = base_ref_model_path
        self.agent.model_path = base_ref_model_path
        current_model_path = base_ref_model_path
        saved_updated_weights = False
        reference_ready = False

        for epoch in range(trainer_epochs):
            require_checkpoint_space(run_save_dir, model_bytes)
            self.logger.info(
                f"RL Training [{epoch + 1}/{trainer_epochs}] from "
                f"{current_model_path}"
            )
            if not self.memory_shared_rollout:
                self.agent.reload_agent(model_path=current_model_path)

            rollout_results = collect_rollouts(
                max_sampled_task_num=total_tasks,
                n_samples_per_task=rollout_num,
                task_pool=mixed_tasks,
                apply_symbolic_provenance_filter=True,
            )
            if not rollout_results:
                self.logger.warning(f"No trajectories collected. Skipping.")
                continue

            rollout_sample_num = sum(
                len(trajectories)
                for trajectories in rollout_results.values()
            )
            self.logger.info(f"Total Rollout Samples: {rollout_sample_num}")

            trainable_trajs = self.trainer.prepare_mixed_dataset(
                rollout_results,
                candidate_iteration,
                epoch,
                balanced=True,
            )
            if not trainable_trajs:
                self.logger.warning(f"No trainable data found. Skipping epoch.")
                continue
            full_dataproto = self.data_collator.process_rollout_results(
                trainable_trajs
            )
            if full_dataproto is None:
                self.logger.warning(f"No DataProto produced. Skipping epoch.")
                continue
            full_dataproto = self._preprocess_rewards_with_recovery(
                full_dataproto, current_model_path=current_model_path
            )

            if self.memory_shared_rollout:
                self.model_runtime.enter_training()
                if not reference_ready:
                    self.model_runtime.refresh_reference(
                        evolve_iteration=evolve_iteration
                    )
                    reference_ready = True

            ref_update_mode = str(
                train_cfg.get("ref_update_mode", "base")
            ).lower()
            if ref_update_mode not in {"base", "current"}:
                self.logger.warning(
                    "Unknown training.ref_update_mode="
                    f"{ref_update_mode!r}; falling back to 'base'."
                )
                ref_update_mode = "base"
            ref_model_path = (
                current_model_path
                if ref_update_mode == "current"
                else base_ref_model_path
            )
            snapshot = {
                "actor_model_path": current_model_path,
                "ref_model_path": ref_model_path,
                "tokenizer_path": base_ref_model_path,
                "processor_path": (
                    base_ref_model_path
                    if hasattr(self.trainer, "processor")
                    else None
                ),
            }
            if not self.memory_shared_rollout:
                self.model_runtime.start_checkpoint_training(snapshot)

            require_checkpoint_space(run_save_dir, model_bytes)
            metrics = self.trainer.fit(
                dataset=full_dataproto,
                trainer_epoch=epoch,
            )
            self.logger.info(
                f"Training iteration {epoch + 1} metrics: {metrics}"
            )
            if self.trainer.save_checkpoint(str(buffer_path)) is False:
                raise RuntimeError("Trainer did not save the updated model checkpoint")
            saved_updated_weights = True
            # Publish the durable recovery source before waking vLLM.  A
            # failed post-wake health probe must rebuild from these freshly
            # trained weights rather than the previous iteration's model.
            current_model_path = str(buffer_path)
            self.agent.model_path = current_model_path
            self.config["agent"]["model_path"] = current_model_path
            if self.memory_shared_rollout:
                self.model_runtime.record_checkpoint(model_path=current_model_path)
                self.model_runtime.enter_rollout(
                    global_steps=int(
                        getattr(self.trainer, "global_rl_step", epoch + 1)
                    )
                )
            else:
                self.model_runtime.finish_checkpoint_training()

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        if not saved_updated_weights:
            self.logger.warning(
                "No updated model checkpoint was saved; keeping the "
                "global-best base model."
            )
            self.agent.model_path = base_ref_model_path
            self.config["agent"]["model_path"] = base_ref_model_path
            self.agent.reload_agent(model_path=base_ref_model_path)
            return None

        return self._publish_final_checkpoint(
            buffer_path=buffer_path,
            final_save_path=final_save_path,
            base_ref_model_path=base_ref_model_path,
        )

    def _preprocess_rewards_with_recovery(self, batch, *, current_model_path: str):
        """Rebuild once, retaining completed potential requests on the same batch."""
        from muse.model_weight_trainer.scoring_retention import retain_scoring_results
        calculator = getattr(getattr(self, "trainer", None), "prm_calculator", None)
        with retain_scoring_results(calculator):
            for attempt_index in range(2):
                try:
                    return self.trainer.preprocess_rewards(batch)
                except Exception as error:
                    if not requires_inference_restart(error) or attempt_index == 1:
                        raise
                    retained = sum(key[0] == 'prefix' for key in
                                   (getattr(calculator, "_retained_scoring_results", {}) or {}))
                    self.logger.warning(
                        f"[PotentialRecovery] retained_prefixes={retained}; rebuilding vLLM and "
                        f"retrying only failed/unfinished scoring requests. attempt=2/2 "
                        f"model={current_model_path} error={type(error).__name__}: {error}"
                    )
                    self.model_runtime.recover_rollout_runtime(model_path=current_model_path)
        raise AssertionError("potential inference retry loop exhausted")


    def _publish_final_checkpoint(
        self,
        *,
        buffer_path: Path,
        final_save_path: Path,
        base_ref_model_path: str,
    ) -> str | None:
        if not buffer_path.exists():
            self.logger.error(f"Buffer path missing; model publication failed.")
            return None
        publish_checkpoint_directory(buffer_path, final_save_path)
        self.agent.model_path = str(final_save_path)
        self.config["agent"]["model_path"] = str(final_save_path)
        if self.memory_shared_rollout:
            self.model_runtime.record_checkpoint(model_path=str(final_save_path))
        if not self.memory_shared_rollout:
            self.trainer.restore_from_snapshot(
                {
                    "actor_model_path": str(final_save_path),
                    "ref_model_path": base_ref_model_path,
                    "tokenizer_path": base_ref_model_path,
                    "processor_path": (
                        base_ref_model_path
                        if hasattr(self.trainer, "processor")
                        else None
                    ),
                }
            )
        self.agent.reload_agent(model_path=str(final_save_path))
        self.logger.info(
            f"Model weight evolution completed: {final_save_path}"
        )
        return str(final_save_path)
