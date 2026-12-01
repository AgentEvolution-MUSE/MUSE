"""Reward preparation independent from Ray/VERL worker lifecycle."""

from __future__ import annotations

from typing import Callable, Mapping, Optional, Protocol, Sequence, Union

import torch


RewardScore = Union[float, int, Mapping[str, float]]


class RewardBatch(Protocol):
    batch: dict[str, torch.Tensor]
    non_tensor_batch: dict[str, Sequence[RewardScore]]

    def __len__(self) -> int:
        ...


class RewardCalculator(Protocol):
    last_step_judgements: Optional[torch.Tensor]
    last_step_mask: Optional[torch.Tensor]
    last_step_deltas: Optional[torch.Tensor]
    last_step_delta_confidences: Optional[torch.Tensor]
    last_metrics: Mapping[str, float]

    def set_agent(self, agent: object) -> None:
        ...

    def compute_step_rewards(self, dataset: RewardBatch) -> torch.Tensor:
        ...

    def compute_step_format_reward(self, batch: RewardBatch) -> torch.Tensor:
        ...


class RewardTracker(Protocol):
    def log(self, metrics: Mapping[str, float]) -> None:
        ...


class RewardLogger(Protocol):
    def info(self, message: str, *args: object, **kwargs: object) -> None:
        ...

    def warning(self, message: str, *args: object, **kwargs: object) -> None:
        ...

    def error(self, message: str, *args: object, **kwargs: object) -> None:
        ...


RelativeOutcomeFunction = Callable[..., torch.Tensor]


class RewardPipeline:
    """Build token-level reward components before training workers start."""

    def __init__(
        self,
        *,
        calculator: RewardCalculator,
        relative_outcome_fn: RelativeOutcomeFunction,
        logger: RewardLogger,
        agent: Optional[object] = None,
        tracker: Optional[RewardTracker] = None,
    ) -> None:
        self.calculator = calculator
        self.relative_outcome_fn = relative_outcome_fn
        self.logger = logger
        self.agent = agent
        self.tracker = tracker

    def preprocess(
        self,
        batch: RewardBatch,
        *,
        algorithm_config: Mapping[str, object],
        max_interaction_steps: int,
    ) -> RewardBatch:
        self.logger.info(f"Preprocessing rewards (Step-wise & Outcome)...")
        # Establish eligibility before both relative statistics and Potential.
        width = batch.batch["responses"].shape[-1]
        sequence_mask = batch.batch["attention_mask"][:, -width:]
        batch.batch["sequence_response_mask"] = sequence_mask.clone()
        response_mask = sequence_mask.clone()
        if "response_mask" in batch.batch:
            response_mask = response_mask * batch.batch["response_mask"]
        if "loss_mask" in batch.batch:
            response_mask = response_mask * batch.batch["loss_mask"][:, -width:]
        active = response_mask.bool().any(dim=-1)
        insufficient = torch.zeros_like(active)
        for group in torch.unique(batch.batch["group_ids"]):
            members = batch.batch["group_ids"] == group
            if int((active & members).sum().item()) < 2:
                insufficient |= members
        response_mask[insufficient] = 0
        batch.batch["response_mask"] = response_mask
        if "loss_mask" in batch.batch:
            batch.batch["loss_mask"][:, -width:] *= response_mask.to(batch.batch["loss_mask"].dtype)
        else:
            batch.batch["loss_mask"] = torch.zeros_like(batch.batch["attention_mask"])
            batch.batch["loss_mask"][:, -width:] = response_mask
        extras = batch.non_tensor_batch.get("extras", [])
        if self.tracker is not None:
            self.tracker.log({
                "Trainer/integrity/truncated_samples": float(sum(bool(item.get("truncated")) for item in extras)),
                "Trainer/integrity/invalid_mapping_samples": float(sum(
                    any("mapping" in reason for reason in item.get("training_invalid_reasons", []))
                    for item in extras)),
                "Trainer/integrity/inactive_samples": float((~response_mask.bool().any(dim=-1)).sum().item()),
                "Trainer/integrity/insufficient_group_samples": float(insufficient.sum().item()),
            })
        outcome_rewards = self.parse_outcome_reward(
            batch,
            algorithm_config=algorithm_config,
            max_interaction_steps=max_interaction_steps,
        )
        response_mask = batch.batch.get("response_mask")
        active_mask = (
            response_mask.bool().any(dim=-1)
            if response_mask is not None
            else None
        )
        relative_outcomes = self.relative_outcome_fn(
            outcome_rewards.sum(dim=-1),
            batch.batch["group_ids"],
            active_mask=active_mask,
            std_floor=float(algorithm_config.get("std_floor", 0.05)),
            normalize_by_std=bool(
                algorithm_config.get("norm_adv_by_std_in_grpo", True)
            ),
        )
        batch.batch["outcome_rewards"] = outcome_rewards
        batch.batch["group_relative_outcome_advantages"] = relative_outcomes

        step_rewards = torch.zeros_like(outcome_rewards)
        step_format_penalty = torch.zeros_like(outcome_rewards)
        if bool(algorithm_config.get("use_step_reward", False)):
            self.logger.info(f"Step-wise reward enabled. Calculating via Agent...")
            set_agent = getattr(self.calculator, "set_agent", None)
            if callable(set_agent):
                set_agent(self.agent)
            step_rewards = self.compute_step_rewards(batch)
            self._attach_calculator_outputs(batch)
        if bool(algorithm_config.get("use_step_format_penalty", False)):
            self.logger.info(f"Computing Step-wise Format Reward...")
            step_format_penalty = self.compute_step_format_penalty(batch)

        step_rewards = step_rewards * active_mask.unsqueeze(-1)
        step_format_penalty = step_format_penalty * active_mask.unsqueeze(-1)
        if "step_judgement_mask" in batch.batch:
            batch.batch["step_judgement_mask"] &= active_mask.unsqueeze(-1)
        batch.batch["step_rewards"] = step_rewards
        batch.batch["step_format_penalty"] = step_format_penalty
        batch.batch["token_level_scores"] = (
            outcome_rewards + step_rewards + step_format_penalty
        )
        self.logger.info(f"Rewards ready (outcome + step).")
        return batch

    def _attach_calculator_outputs(self, batch: RewardBatch) -> None:
        target_device = batch.batch["responses"].device
        for source_name, target_name in (
            ("last_step_judgements", "step_judgements"),
            ("last_step_mask", "step_judgement_mask"),
            ("last_step_deltas", "step_deltas"),
            ("last_step_delta_confidences", "step_delta_confidences"),
        ):
            value = getattr(self.calculator, source_name, None)
            if value is not None:
                batch.batch[target_name] = value.to(device=target_device)
            elif target_name in batch.batch:
                del batch.batch[target_name]

    def compute_step_format_penalty(self, batch: RewardBatch) -> torch.Tensor:
        try:
            penalty = self.calculator.compute_step_format_reward(batch)
            return penalty.to(batch.batch["responses"].device)
        except Exception as error:
            self.logger.error(
                f'Step Format Reward Calculation Error: {error}', exc_info=True
            )
            return torch.zeros_like(
                batch.batch["responses"], dtype=torch.float32
            )

    def compute_step_rewards(self, batch: RewardBatch) -> torch.Tensor:
        for name in ("step_judgements", "step_judgement_mask", "step_deltas",
                     "step_delta_confidences"):
            if name in batch.batch:
                del batch.batch[name]
        try:
            rewards = self.calculator.compute_step_rewards(dataset=batch)
            rewards = rewards.to(batch.batch["responses"].device)
            if self.tracker is not None and self.calculator.last_metrics:
                try:
                    self.tracker.log(
                        {
                            f"Trainer/potential_judge/{key}": value
                            for key, value in self.calculator.last_metrics.items()
                        }
                    )
                except Exception as error:
                    self.logger.warning(
                        f'Failed to report potential judge metrics: {error}'
                    )
            return rewards
        except Exception as error:
            self.logger.error(f'Potential Calculation Error: {error}', exc_info=True)
            self.calculator.last_step_judgements = None
            self.calculator.last_step_mask = None
            self.calculator.last_step_deltas = None
            self.calculator.last_step_delta_confidences = None
            from muse.rollout_runtime.inference_failures import requires_inference_restart
            if (requires_inference_restart(error)
                    or getattr(self.calculator, "strict_scoring_required", False)):
                raise
            return torch.zeros_like(
                batch.batch["responses"], dtype=torch.float32
            )

    @staticmethod
    def parse_outcome_reward(
        batch: RewardBatch,
        *,
        algorithm_config: Mapping[str, object],
        max_interaction_steps: int,
    ) -> torch.Tensor:
        responses = batch.batch["responses"]
        response_lengths = batch.batch["attention_mask"][
            :, -responses.shape[1] :
        ].sum(dim=1)
        reward_tensor = torch.zeros_like(responses, dtype=torch.float32)
        raw_scores = batch.non_tensor_batch["reward_scores"]
        scores = [
            float(score.get("outcome", 0.0))
            if isinstance(score, Mapping)
            else float(score)
            for score in raw_scores
        ]
        score_tensor = torch.tensor(
            scores, device=reward_tensor.device, dtype=torch.float32
        )
        if bool(algorithm_config.get("outcome_reward_pow_2", False)):
            score_tensor = torch.pow(score_tensor.clamp(min=0, max=1), 2.0)
        if "step_ids" in batch.batch and bool(
            algorithm_config.get("step_penalty", False)
        ):
            step_counts = batch.batch["step_ids"].max(dim=-1).values.float() + 1
            weight = float(algorithm_config.get("step_penalty_weight", 0.02))
            score_tensor = score_tensor - weight * (
                step_counts / max(max_interaction_steps, 1)
            )
        mask = batch.batch.get("response_mask")
        if "loss_mask" in batch.batch:
            loss = batch.batch["loss_mask"][:, -responses.shape[1]:]
            mask = loss if mask is None else mask * loss
        if mask is not None:
            score_tensor *= mask.bool().any(dim=-1)
        indices = (response_lengths - 1).clamp(min=0)
        reward_tensor[
            torch.arange(len(batch), device=reward_tensor.device), indices
        ] = score_tensor
        return reward_tensor
