import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple


import torch
from loguru import logger
from omegaconf import OmegaConf
from tqdm import tqdm
from vllm import SamplingParams

from verl import DataProto
from verl.trainer.ppo import core_algos
from verl.trainer.ppo.ray_trainer import apply_kl_penalty, compute_response_mask
from verl.utils.metric import reduce_metrics
from verl.utils import tensordict_utils as tu
from verl.workers.utils.padding import left_right_2_no_padding, no_padding_2_padding
from verl.utils.py_functional import rename_dict

from muse.configuration import resolve_training_temperature
from muse.model_weight_trainer.model_runtime_state import SharedModelRuntimeState
from muse.utils.terminal_style import progress_colour

# MUSE dependencies (retain the original paths)
from muse.model_weight_trainer.step_reward_calculator import (
    StepRewardCalculator,
    compute_group_relative_outcome_advantages,
)
from muse.model_weight_trainer.potential_step_reward_calculator import PotentialStepRewardCalculator
from muse.model_weight_trainer.fused_ppo import (
    assign_ppo_temperature,
)
from muse.model_weight_trainer.replay_store import ReplayStore
from muse.model_weight_trainer.reward_pipeline import RewardPipeline
from muse.model_weight_trainer.advantage_engine import AdvantageEngine
from muse.model_weight_trainer.batch_builder import TrainingBatchBuilder
from muse.model_weight_trainer.trainer_runtime import (
    FitBatchPreparer,
    summarize_attention_lengths,
)

from muse.type_contracts import MUSEAgentRef, TrackerRef

RED = "\033[31m"
RESET = "\033[0m"

# =============================================================================
# 1. MUSE Worker V2 (Adapted for verl 0.8.0.dev0)
# =============================================================================


# =============================================================================
# 2. MUSE Trainer V2 (verl 0.8.0.dev0 Compatible)
# =============================================================================
class MUSEModelWeightTrainer(SharedModelRuntimeState):
    """
    Trainer based on the verl 0.8.0 architecture.
    Accept external DataProto objects and directly invoke Actor/Ref workers for computation and PPO updates.
    """
    def __init__(
        self,
        config: Dict,
        agent: MUSEAgentRef | None = None,
        run_dir: str = ".",
        tracker: TrackerRef | None = None,
    ):
        super().__init__(config)
        self.agent: MUSEAgentRef | None = agent
        self.fit_batch_preparer = FitBatchPreparer(
            rollout_num=self.rollout_num,
            response_mask_fn=compute_response_mask,
            logger=self.logger,
        )

        self.run_dir = (
            Path(run_dir)
            if run_dir
            else Path("DebugEvalRecord/default_muse")
        )
        buffer_folder = self.run_dir / "replay_buffer"
        self.replay_store = ReplayStore(
            buffer_folder,
            self.config.get("training", {}),
            logger=self.logger,
        )
        self.batch_builder = TrainingBatchBuilder(
            config=self.config,
            replay_store=self.replay_store,
            logger=self.logger,
        )

        self.replay_ratio = self.config.get('training', {}).get('replay_ratio', 0.2)

        train_cfg: Dict = self.config.get('training', {})

        step_reward_cfg = self._get_step_reward_config(
            train_cfg.get("algorithm", {})
        )
        step_reward_calculator = str(
            step_reward_cfg.get(
                "step_reward_calculator",
                step_reward_cfg.get("calculator", "prm"),
            )
        ).lower()
        calculator_cls = (
            PotentialStepRewardCalculator
            if step_reward_calculator in {"potential", "self_induced_potential"}
            else StepRewardCalculator
        )
        self.logger.info(
            f'Using step reward calculator: {calculator_cls.__name__}',
        )
        self.prm_calculator = calculator_cls(
            config=self.config,
            agent=agent,
            tokenizer=self.tokenizer,
            run_dir=self.run_dir,
        )


        self.tracker: TrackerRef | None = tracker
        self.reward_pipeline = RewardPipeline(
            calculator=self.prm_calculator,
            relative_outcome_fn=compute_group_relative_outcome_advantages,
            logger=self.logger,
            agent=self.agent,
            tracker=self.tracker,
        )
        self.advantage_engine = AdvantageEngine(
            logger=self.logger,
            relative_outcome_fn=compute_group_relative_outcome_advantages,
        )

    def _get_algorithm_config(self) -> Dict:
        """Return algorithm config for full-config and legacy training-only callers."""
        training_cfg = self.config.get("training")
        if training_cfg is not None:
            return training_cfg.get("algorithm", {})
        return self.config.get("algorithm", {})

    def _get_step_reward_config(self, algo_cfg: Dict = None) -> Dict:
        """Return calculator/trainer config, with potential_config overriding legacy prm_config."""
        if algo_cfg is None:
            algo_cfg = self._get_algorithm_config()
        cfg = dict(algo_cfg.get("prm_config", {}) or {})
        cfg.update(algo_cfg.get("potential_config", {}) or {})
        return cfg



    def _compute_old_log_prob(self, batch: DataProto) -> DataProto:
        # 1. Convert DataProto to TensorDict and apply upstream unpadding (2D -> 1D jagged)
        batch_td = batch.to_tensordict()

        temp_val = resolve_training_temperature(self.config)
        assign_ppo_temperature(
            batch_td,
            temperature=temp_val,
            use_fused_kernels=bool(self.actor_config.model.get("use_fused_kernels", False)),
        )

        batch_td = left_right_2_no_padding(batch_td)

        # 2. Inject worker computation parameters
        tu.assign_non_tensor(
            batch_td,
            calculate_entropy=True,
            compute_loss=False,
        )

        # 3. Run the forward pass
        output = self.actor_wg.compute_log_prob(batch_td)

        # 4. Retrieve variable-length probabilities and apply upstream repadding (1D jagged -> 2D dense)
        entropy = tu.get(output, "entropy")
        log_probs = tu.get(output, "log_probs")

        entropy = no_padding_2_padding(entropy, batch_td)
        log_probs = no_padding_2_padding(log_probs, batch_td)

        # 5. Repack as DataProto
        result = {"old_log_probs": log_probs.float()}
        if entropy is not None:
            result["entropys"] = entropy.float()

        old_log_prob = tu.get_tensordict(result)
        old_log_prob = DataProto.from_tensordict(old_log_prob)
        return old_log_prob

    def _compute_ref_log_prob(self, batch: DataProto) -> DataProto:
        batch_td = batch.to_tensordict()

        temp_val = resolve_training_temperature(self.config)
        assign_ppo_temperature(
            batch_td,
            temperature=temp_val,
            use_fused_kernels=bool(self.actor_config.model.get("use_fused_kernels", False)),
        )

        batch_td = left_right_2_no_padding(batch_td)

        tu.assign_non_tensor(batch_td, calculate_entropy=False, compute_loss=False)
        output = self.ref_wg.compute_ref_log_prob(batch_td)

        log_probs = tu.get(output, "log_probs")
        log_probs = no_padding_2_padding(log_probs, batch_td)

        # Match upstream by storing under "ref_log_prob", or the required key
        ref_log_prob = tu.get_tensordict({"ref_log_prob": log_probs.float()})
        ref_log_prob = DataProto.from_tensordict(ref_log_prob)

        return ref_log_prob

    def _update_actor(self, batch: DataProto) -> DataProto:
        batch_td = batch.to_tensordict()

        temp_val = resolve_training_temperature(self.config)
        assign_ppo_temperature(
            batch_td,
            temperature=temp_val,
            use_fused_kernels=bool(self.actor_config.model.get("use_fused_kernels", False)),
        )

        batch_td = left_right_2_no_padding(batch_td)

        # Extract key parameters to satisfy the internal mini_batch_size is not None assertion
        user_actor_cfg = self.actor_config.get('actor', {})
        ppo_mini_batch_size = int(user_actor_cfg.get("ppo_mini_batch_size", len(batch)))
        ppo_epochs = user_actor_cfg.get("ppo_epochs", 1)

        tu.assign_non_tensor(
            batch_td,
            calculate_entropy=user_actor_cfg.get("calculate_entropy", False) or (user_actor_cfg.get("entropy_coeff", 0.0) != 0.0),
            global_batch_size=ppo_mini_batch_size,
            mini_batch_size=ppo_mini_batch_size,
            epochs=ppo_epochs,
            compute_loss=True,
        )

        actor_output = self.actor_wg.update_actor(batch_td)
        actor_output = tu.get(actor_output, "metrics")

        # Normalize metric names
        actor_output = rename_dict(actor_output, "actor/")
        if "actor/mfu" in actor_output:
            actor_output["perf/mfu/actor"] = actor_output.pop("actor/mfu")

        actor_output = DataProto.from_single_dict(data={}, meta_info={"metrics": actor_output})

        return actor_output




    def remove_replay_tasks(self, task_ids) -> Dict[str, object]:
        """Remove exact Replay task pairs for supervision retirement."""
        return self.batch_builder.remove_replay_tasks(task_ids)

    def restore_replay_tasks(self, rollback_snapshot) -> Dict[str, int]:
        """Restore Replay pairs when supervision retirement rolls back."""
        return self.batch_builder.restore_replay_tasks(rollback_snapshot)

    def prepare_mixed_dataset(
        self,
        rollout_results: Dict[str, List[Dict]],
        current_evo_iter: int,
        training_epoch: int,
        balanced: bool = True,
    ) -> Dict[str, List[Dict]]:
        return self.batch_builder.prepare_mixed_dataset(
            rollout_results,
            current_evo_iter=current_evo_iter,
            training_epoch=training_epoch,
            balanced=balanced,
        )

    def preprocess_rewards(self, batch: DataProto) -> DataProto:
        algo_cfg = self._get_algorithm_config()
        return self.reward_pipeline.preprocess(
            batch,
            algorithm_config=algo_cfg,
            max_interaction_steps=int(
                self.config.get("env", {}).get("max_interaction_steps", 30)
            ),
        )


    def _compute_step_format_penalty(self, batch: DataProto):
        return self.reward_pipeline.compute_step_format_penalty(batch)


    def _compute_prm_scores(self, batch: DataProto) -> torch.Tensor:
        return self.reward_pipeline.compute_step_rewards(batch)


    def _compute_advantages(self, batch: DataProto) -> Tuple[DataProto, Dict]:
        algo_cfg = self._get_algorithm_config()
        return self.advantage_engine.compute_advantages(
            batch,
            algorithm_config=algo_cfg,
            step_reward_config=self._get_step_reward_config(algo_cfg),
            parse_outcome_reward_fn=self._parse_outcome_reward,
            kl_controller_factory=lambda config: core_algos.get_kl_controller(
                OmegaConf.create(config)
            ),
            apply_kl_penalty_fn=apply_kl_penalty,
        )
    @torch.no_grad()
    def _compute_visa_advantages_tensor(
        self,
        step_rewards: torch.Tensor,
        outcome_rewards: torch.Tensor,
        group_ids: torch.Tensor,
        response_mask: torch.Tensor,
        step_ids: torch.Tensor,
        absolute_outcome_directions: torch.Tensor = None,
        step_judgements: torch.Tensor = None,
        step_judgement_mask: torch.Tensor = None,
        step_deltas: torch.Tensor = None,
        step_delta_mask: torch.Tensor = None,
        step_delta_confidences: torch.Tensor = None,
        sequence_response_mask: torch.Tensor = None,
        response_loss_mask: torch.Tensor = None,
        alpha: float = 0.1,
        do_norm: bool = True,
        epsilon: float = 1e-6,
        format_alpha: float = 0,
        step_format_penalty: torch.Tensor = None,
        std_floor: float = 0.05,
        suffix_rms_control: bool = False,
        suffix_rms_target: float = 1.0,
        step_reward_scheme: str = "legacy",
        step_advantage_broadcast_mode: str = "trainable",
        trajectory_direction_mode: str = "group_relative",
        step_reward_budget: float = 1.0,
        relative_gate_kappa: float = 0.5,
        inconsistent_step_weight: float = 0.2,
        neutral_step_weight: float = 0.3,
        min_decisive_steps: int = 0,
        min_decisive_step_ratio: float = 0.0,
        low_decisive_budget_scale: float = 1.0,
        neutral_only_budget_scale: float = 1.0,
        trainer_quality_gate_enabled: bool = False,
        trainer_negative_good_gate: float = 0.7,
        trainer_quality_gate_scale: float = 0.25,
        potential_step_normalize: str = "none",
        potential_step_norm_std_floor: float = 0.05,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        return self.advantage_engine.compute_visa_advantages_tensor(
            step_rewards=step_rewards,
            outcome_rewards=outcome_rewards,
            group_ids=group_ids,
            response_mask=response_mask,
            step_ids=step_ids,
            absolute_outcome_directions=absolute_outcome_directions,
            step_judgements=step_judgements,
            step_judgement_mask=step_judgement_mask,
            step_deltas=step_deltas,
            step_delta_mask=step_delta_mask,
            step_delta_confidences=step_delta_confidences,
            sequence_response_mask=sequence_response_mask,
            response_loss_mask=response_loss_mask,
            alpha=alpha,
            do_norm=do_norm,
            epsilon=epsilon,
            format_alpha=format_alpha,
            step_format_penalty=step_format_penalty,
            std_floor=std_floor,
            suffix_rms_control=suffix_rms_control,
            suffix_rms_target=suffix_rms_target,
            step_reward_scheme=step_reward_scheme,
            step_advantage_broadcast_mode=step_advantage_broadcast_mode,
            trajectory_direction_mode=trajectory_direction_mode,
            step_reward_budget=step_reward_budget,
            relative_gate_kappa=relative_gate_kappa,
            inconsistent_step_weight=inconsistent_step_weight,
            neutral_step_weight=neutral_step_weight,
            min_decisive_steps=min_decisive_steps,
            min_decisive_step_ratio=min_decisive_step_ratio,
            low_decisive_budget_scale=low_decisive_budget_scale,
            neutral_only_budget_scale=neutral_only_budget_scale,
            trainer_quality_gate_enabled=trainer_quality_gate_enabled,
            trainer_negative_good_gate=trainer_negative_good_gate,
            trainer_quality_gate_scale=trainer_quality_gate_scale,
            potential_step_normalize=potential_step_normalize,
            potential_step_norm_std_floor=potential_step_norm_std_floor,
        )

    def _parse_outcome_reward(self, batch: DataProto) -> torch.Tensor:
        return self.reward_pipeline.parse_outcome_reward(
            batch,
            algorithm_config=self._get_algorithm_config(),
            max_interaction_steps=int(
                self.config.get("env", {}).get("max_interaction_steps", 30)
            ),
        )





    def _prepare_fit_minibatch(
        self,
        dataset: DataProto,
        batch_id: int,
        start_idx: int,
        end_idx: int,
    ) -> Optional[DataProto]:
        return self.fit_batch_preparer.prepare(
            dataset,
            batch_id=batch_id,
            start_idx=start_idx,
            end_idx=end_idx,
        )

    def _log_fit_step_metrics(
        self,
        batch_id: int,
        combined_metrics: Dict,
        fit_mode: str,
    ) -> None:
        del fit_mode
        try:
            inner_metrics = {f"Trainer/{k}": v for k, v in combined_metrics.items()}
            inner_metrics["Trainer/Batch_Index"] = batch_id
            inner_metrics["Trainer/Global_RL_Step"] = self.global_rl_step
            self.tracker.log(inner_metrics)
        except Exception:
            pass
        self.global_rl_step += 1

    def _fit_precompute_rollout_old(
        self,
        dataset: DataProto,
        trainer_epoch: int = 0,
    ) -> Dict:
        """Precompute fixed rollout-policy old log-probs for all batches before updates."""
        total_samples = len(dataset)
        num_batches = (total_samples + self.global_batch_size - 1) // self.global_batch_size

        self.logger.info(
            f"Trainer Epoch {trainer_epoch} Starting RL fitting "
            f"(mode=precompute_rollout_old): Samples={total_samples}, "
            f"PPO Epochs={self.epochs}, Total Batches={num_batches}"
        )
        token_profile = summarize_attention_lengths(
            dataset.batch["attention_mask"]
        )
        self.logger.info(
            f"[Trainer token profile] samples={token_profile['samples']} "
            f"min={token_profile['min']} p50={token_profile['p50']} "
            f"p95={token_profile['p95']} max={token_profile['max']} "
            f"padded_width={token_profile['padded_width']}"
        )

        prepared_batches = []
        with tqdm(total=num_batches, desc="RL Precompute", unit="batch", colour=progress_colour("reward")) as pbar:
            for batch_id, start_idx in enumerate(range(0, total_samples, self.global_batch_size)):
                end_idx = min(start_idx + self.global_batch_size, total_samples)
                mini_batch = self._prepare_fit_minibatch(
                    dataset, batch_id, start_idx, end_idx
                )
                if mini_batch is None:
                    pbar.update(1)
                    continue

                self.logger.info(f"📦 Pre-computing fixed rollout-policy RL stats")
                old_log_prob_dp = self._compute_old_log_prob(mini_batch)
                if "entropys" in old_log_prob_dp.batch:
                    old_log_prob_dp.batch.pop("entropys")
                mini_batch = mini_batch.union(old_log_prob_dp)

                ref_log_prob_dp = self._compute_ref_log_prob(mini_batch)
                mini_batch = mini_batch.union(ref_log_prob_dp)

                mini_batch, batch_kl = self._compute_advantages(mini_batch)
                avg_adv = mini_batch.batch["advantages"].mean().item()
                max_adv = mini_batch.batch["advantages"].max().item()
                self.logger.info(
                    f"📊 [Adv Check] Mean Adv: {avg_adv:.4f}, Max Adv: {max_adv:.4f}"
                )
                prepared_batches.append((batch_id, mini_batch, batch_kl))
                pbar.update(1)

        # Actor update phase: from here on, old_log_probs stay fixed to the
        # rollout policy computed in the precompute phase above.
        global_metrics = {}
        with tqdm(total=len(prepared_batches), desc="RL Updating", unit="batch", colour=progress_colour("reward")) as pbar:
            for batch_id, mini_batch, batch_kl in prepared_batches:
                self.logger.info(
                    f"🏋️  [Actor Update] Using fixed old log-probs for Batch {batch_id+1}"
                )
                mini_batch.meta_info["global_token_num"] = torch.sum(
                    mini_batch.batch["attention_mask"], dim=-1
                ).tolist()
                actor_output = self._update_actor(mini_batch)

                metrics_dict = actor_output.meta_info.get("metrics", {})
                step_metrics = reduce_metrics(metrics_dict) if metrics_dict else {}
                combined_metrics = {**batch_kl, **step_metrics}
                global_metrics.update(combined_metrics)

                self._log_fit_step_metrics(
                    batch_id, combined_metrics, "precompute_rollout_old"
                )

                display_metrics = {}
                for k, v in step_metrics.items():
                    key_short = k.split("/")[-1]
                    if any(x in key_short for x in ["loss", "kl", "entropy"]):
                        display_metrics[key_short] = f"{v:.4f}"
                pbar.set_postfix(display_metrics)
                pbar.update(1)

        return global_metrics

    def fit(self, dataset: DataProto, trainer_epoch:int = 0) -> Dict:
        """Fit with fixed rollout-policy log-probs precomputed before updates."""
        assert self.workers_started, (
            "ModelRuntimeCoordinator must bind training workers before fit()!"
        )
        if not hasattr(self, 'global_rl_step'):
            self.global_rl_step = 0

        fit_mode = str(
            self.config.get("training", {}).get(
                "fit_mode", "precompute_rollout_old"
            )
        ).lower()
        if fit_mode == "precompute_rollout_old":
            return self._fit_precompute_rollout_old(dataset, trainer_epoch)
        raise ValueError(
            f"Unknown training.fit_mode={fit_mode!r}; expected "
            "'precompute_rollout_old'."
        )

    def save_checkpoint(self, path) -> bool:
        """Persist a round artifact; rollout weights are refreshed in memory."""
        source_path = str(self.actor_config.model.get("path", self.model_path))
        return self.checkpoint_manager.save_checkpoint(
            path,
            workers_started=self.workers_started,
            actor_worker_group=getattr(self, "actor_wg", None),
            tokenizer=getattr(self, "tokenizer", None),
            processor=getattr(self, "processor", None),
            source_model_path=source_path,
        )


