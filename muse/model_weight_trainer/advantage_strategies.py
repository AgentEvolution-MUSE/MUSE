"""Dependency-light tensor helpers shared by step-level advantage strategies."""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import torch


@dataclass(frozen=True)
class AdvantageGroupContext:
    indices: torch.Tensor
    sequence_mask: torch.Tensor
    trainable_mask: torch.Tensor
    broadcast_mask: torch.Tensor
    active_trajectories: torch.Tensor
    outcome_lengths_mask: torch.Tensor
    lengths: torch.Tensor
    step_ids: torch.Tensor
    step_labels: torch.Tensor


@dataclass(frozen=True)
class PotentialSuffixResult:
    advantages: torch.Tensor
    step_suffix: torch.Tensor
    step_advantages: torch.Tensor
    outcome_advantages: torch.Tensor
    allocated_l1_budgets: list[float]
    allocated_trajectory_count: int
    allocated_step_count: int
    positive_step_count: int
    negative_step_count: int
    positive_negative_suffix_count: int
    negative_positive_suffix_count: int
    norm_group_count: int
    norm_value_count: int
    norm_raw_means: list[float]
    norm_raw_stds: list[float]
    norm_denoms: list[float]
    norm_attenuations: list[float]


class PotentialSuffixStrategy:
    """Compute pure potential suffix returns entirely on tensor axes."""

    def compute(
        self,
        *,
        step_rewards_by_step: torch.Tensor,
        parsed_step_mask: torch.Tensor,
        step_ids: torch.Tensor,
        broadcast_mask: torch.Tensor,
        outcome_advantages: torch.Tensor,
        format_sparse: torch.Tensor | None,
        alpha: float,
        format_alpha: float,
        normalize_mode: str,
        normalize_std_floor: float,
        do_norm: bool,
        epsilon: float,
    ) -> PotentialSuffixResult:
        values_by_step = step_rewards_by_step.clone()
        active_rows = parsed_step_mask.any(dim=-1)
        allocated_l1 = (
            values_by_step.abs().sum(dim=-1)[active_rows]
            .detach()
            .cpu()
            .tolist()
        )
        norm_group_count = 0
        norm_value_count = 0
        norm_raw_means: list[float] = []
        norm_raw_stds: list[float] = []
        norm_denoms: list[float] = []
        norm_attenuations: list[float] = []
        if normalize_mode == "group_turn":
            valid_values = values_by_step[parsed_step_mask]
            if valid_values.numel() > 0:
                raw_mean = valid_values.mean()
                raw_std = (
                    valid_values.std(unbiased=False)
                    if valid_values.numel() > 1
                    else torch.zeros_like(raw_mean)
                )
                denom = torch.sqrt(
                    raw_std.square()
                    + normalize_std_floor**2
                    + epsilon
                )
                values_by_step[parsed_step_mask] = (
                    valid_values - raw_mean
                ) / denom
                attenuation = (
                    raw_std / denom
                    if denom.abs() > epsilon
                    else torch.zeros_like(raw_std)
                )
                norm_group_count = 1
                norm_value_count = int(valid_values.numel())
                norm_raw_means.append(float(raw_mean.item()))
                norm_raw_stds.append(float(raw_std.item()))
                norm_denoms.append(float(denom.item()))
                norm_attenuations.append(float(attenuation.item()))

        suffix_by_step = torch.flip(
            torch.cumsum(torch.flip(values_by_step, dims=[1]), dim=1),
            dims=[1],
        )
        format_by_step = torch.zeros_like(values_by_step)
        if format_sparse is not None and format_alpha > 0:
            format_by_step = last_token_values_by_step(
                token_values=format_sparse,
                step_ids=step_ids,
                broadcast_mask=broadcast_mask,
                step_count=values_by_step.shape[1],
            )
            if do_norm:
                valid_format = format_by_step != 0
                if valid_format.any():
                    format_values = format_by_step[valid_format]
                    if format_values.numel() > 1:
                        format_by_step[valid_format] = (
                            format_values - format_values.mean()
                        ) / (format_values.std(unbiased=False) + epsilon)
                    else:
                        format_by_step[valid_format] = 0
        format_suffix = torch.flip(
            torch.cumsum(torch.flip(format_by_step, dims=[1]), dim=1),
            dims=[1],
        )
        total_by_step = (
            outcome_advantages.unsqueeze(1)
            + alpha * suffix_by_step
            + format_alpha * format_suffix
        )
        advantages = broadcast_step_values(
            step_values=total_by_step,
            step_ids=step_ids,
            broadcast_mask=broadcast_mask,
        )
        token_suffix = broadcast_step_values(
            step_values=suffix_by_step,
            step_ids=step_ids,
            broadcast_mask=broadcast_mask,
        )
        token_outcome = (
            outcome_advantages.unsqueeze(1)
            * broadcast_mask.to(dtype=outcome_advantages.dtype)
        )
        positive = parsed_step_mask & (values_by_step > epsilon)
        negative = parsed_step_mask & (values_by_step < -epsilon)
        return PotentialSuffixResult(
            advantages=advantages,
            step_suffix=token_suffix,
            step_advantages=alpha * token_suffix,
            outcome_advantages=token_outcome,
            allocated_l1_budgets=[float(value) for value in allocated_l1],
            allocated_trajectory_count=int(active_rows.sum().item()),
            allocated_step_count=int(parsed_step_mask.sum().item()),
            positive_step_count=int(positive.sum().item()),
            negative_step_count=int(negative.sum().item()),
            positive_negative_suffix_count=int(
                (positive & (suffix_by_step < 0)).sum().item()
            ),
            negative_positive_suffix_count=int(
                (negative & (suffix_by_step > 0)).sum().item()
            ),
            norm_group_count=norm_group_count,
            norm_value_count=norm_value_count,
            norm_raw_means=norm_raw_means,
            norm_raw_stds=norm_raw_stds,
            norm_denoms=norm_denoms,
            norm_attenuations=norm_attenuations,
        )


def build_group_context(
    *,
    group_id: torch.Tensor,
    group_ids: torch.Tensor,
    sequence_mask: torch.Tensor,
    trainable_response_mask: torch.Tensor,
    step_rewards: torch.Tensor,
    step_ids: torch.Tensor,
    use_sequence_broadcast: bool,
) -> AdvantageGroupContext:
    """Gather one GRPO group without treating mask holes as sequence ends."""
    indices = (group_ids == group_id).nonzero(as_tuple=True)[0]
    group_sequence_mask = sequence_mask[indices]
    group_trainable_mask = trainable_response_mask[indices]
    group_broadcast_mask = (
        group_sequence_mask
        if use_sequence_broadcast
        else group_trainable_mask
    )
    active_trajectories = group_trainable_mask.any(dim=-1)
    sequence_length = step_rewards.shape[1]
    token_positions = (
        torch.arange(
            sequence_length,
            device=step_rewards.device,
            dtype=torch.long,
        ).unsqueeze(0)
        + 1
    )
    lengths = torch.where(
        group_sequence_mask,
        token_positions,
        torch.zeros_like(token_positions),
    ).max(dim=-1).values
    return AdvantageGroupContext(
        indices=indices,
        sequence_mask=group_sequence_mask,
        trainable_mask=group_trainable_mask,
        broadcast_mask=group_broadcast_mask,
        active_trajectories=active_trajectories,
        outcome_lengths_mask=group_sequence_mask,
        lengths=lengths,
        step_ids=step_ids[indices],
        step_labels=step_rewards[indices],
    )


def token_backed_step_mask(
    *,
    step_ids: torch.Tensor,
    broadcast_mask: torch.Tensor,
    step_count: int,
) -> torch.Tensor:
    """Return active step IDs in O(G*L), avoiding a Python loop over K."""
    if step_count <= 0:
        return torch.zeros(
            (step_ids.shape[0], 0),
            device=step_ids.device,
            dtype=torch.bool,
        )
    aligned_ids = step_ids[:, : broadcast_mask.shape[1]]
    valid = (
        broadcast_mask
        & (aligned_ids >= 0)
        & (aligned_ids < step_count)
    )
    safe_ids = aligned_ids.clamp(min=0, max=step_count - 1)
    counts = torch.zeros(
        (aligned_ids.shape[0], step_count),
        device=aligned_ids.device,
        dtype=torch.int32,
    )
    counts.scatter_add_(1, safe_ids, valid.to(dtype=counts.dtype))
    return counts > 0


def last_token_values_by_step(
    *,
    token_values: torch.Tensor,
    step_ids: torch.Tensor,
    broadcast_mask: torch.Tensor,
    step_count: int,
) -> torch.Tensor:
    """Gather each step's final valid token value without Python loops."""
    if step_count <= 0:
        return token_values.new_zeros((token_values.shape[0], 0))
    sequence_length = broadcast_mask.shape[1]
    aligned_ids = step_ids[:, :sequence_length]
    valid = (
        broadcast_mask
        & (aligned_ids >= 0)
        & (aligned_ids < step_count)
    )
    safe_ids = aligned_ids.clamp(min=0, max=step_count - 1)
    positions = torch.arange(
        sequence_length,
        device=step_ids.device,
        dtype=torch.long,
    ).unsqueeze(0).expand_as(aligned_ids)
    sources = torch.where(valid, positions, torch.full_like(positions, -1))
    endpoints = torch.full(
        (aligned_ids.shape[0], step_count),
        -1,
        device=step_ids.device,
        dtype=torch.long,
    )
    endpoints.scatter_reduce_(
        1,
        safe_ids,
        sources,
        reduce="amax",
        include_self=True,
    )
    gathered = token_values[:, :sequence_length].gather(
        1, endpoints.clamp(min=0)
    )
    return torch.where(endpoints >= 0, gathered, torch.zeros_like(gathered))


def broadcast_step_values(
    *,
    step_values: torch.Tensor,
    step_ids: torch.Tensor,
    broadcast_mask: torch.Tensor,
) -> torch.Tensor:
    """Broadcast step-axis values to valid tokens with one tensor gather."""
    step_count = step_values.shape[1]
    if step_count <= 0:
        return step_values.new_zeros(broadcast_mask.shape)
    aligned_ids = step_ids[:, : broadcast_mask.shape[1]]
    valid = (
        broadcast_mask
        & (aligned_ids >= 0)
        & (aligned_ids < step_count)
    )
    gathered = step_values.gather(
        1, aligned_ids.clamp(min=0, max=step_count - 1)
    )
    return torch.where(valid, gathered, torch.zeros_like(gathered))


@dataclass(frozen=True)
class VisaDiagnosticsSnapshot:
    step_ids: torch.Tensor
    response_mask: torch.Tensor
    sequence_mask: torch.Tensor
    trainable_response_mask: torch.Tensor
    final_step_suffix: torch.Tensor
    final_step_suffix_scaled: torch.Tensor
    final_step_advantages: torch.Tensor
    final_outcome_advantages: torch.Tensor
    final_suffix_scales: torch.Tensor
    use_agentevolver_broadcast: bool
    direction_mode: str
    step_reward_scheme: str
    step_judgements: torch.Tensor | None
    step_judgement_mask: torch.Tensor | None
    step_deltas: torch.Tensor | None
    step_delta_mask: torch.Tensor | None
    potential_step_norm_mode: str
    potential_step_norm_floor: float
    epsilon: float
    local_good_step_count: int
    local_bad_step_count: int
    good_step_negative_suffix_count: int
    bad_step_positive_suffix_count: int
    relative_confidences: list[float]
    relative_net_budgets: list[float]
    allocated_l1_budgets: list[float]
    allocation_sum_errors: list[float]
    homogeneous_allocation_count: int
    allocated_trajectory_count: int
    inconsistent_endpoint_count: int
    allocated_endpoint_count: int
    inconsistent_allocation_mass: float
    total_allocation_mass: float
    suffix_direction_mismatch_count: int
    suffix_direction_endpoint_count: int
    group_outcome_stds: list[float]
    group_std_attenuations: list[float]
    step_level_parsed_count: int
    step_level_token_backed_count: int
    decisive_ratios: list[float]
    effective_budget_scales: list[float]
    low_decisive_allocation_count: int
    neutral_only_allocation_count: int
    trainer_quality_checked_count: int
    trainer_quality_gated_count: int
    direction_sign_compared_count: int
    direction_sign_mismatch_count: int
    absolute_positive_direction_count: int
    absolute_negative_direction_count: int
    relative_positive_absolute_negative_count: int
    relative_negative_absolute_positive_count: int
    potential_step_norm_group_count: int
    potential_step_norm_value_count: int
    potential_step_norm_raw_means: list[float]
    potential_step_norm_raw_stds: list[float]
    potential_step_norm_denoms: list[float]
    potential_step_norm_attenuations: list[float]


class VisaDiagnosticsCollector:
    """Build monitoring-only VISA metrics without owning training state."""

    @staticmethod
    def build(snapshot: VisaDiagnosticsSnapshot, logger) -> dict[str, float]:
        step_ids = snapshot.step_ids
        response_mask = snapshot.response_mask
        sequence_mask = snapshot.sequence_mask
        trainable_response_mask = snapshot.trainable_response_mask
        final_step_suffix = snapshot.final_step_suffix
        final_step_suffix_scaled = snapshot.final_step_suffix_scaled
        final_step_advantages = snapshot.final_step_advantages
        final_outcome_advantages = snapshot.final_outcome_advantages
        final_suffix_scales = snapshot.final_suffix_scales
        use_agentevolver_broadcast = snapshot.use_agentevolver_broadcast
        direction_mode = snapshot.direction_mode
        step_reward_scheme = snapshot.step_reward_scheme
        step_judgements = snapshot.step_judgements
        step_judgement_mask = snapshot.step_judgement_mask
        step_deltas = snapshot.step_deltas
        step_delta_mask = snapshot.step_delta_mask
        potential_step_norm_mode = snapshot.potential_step_norm_mode
        potential_step_norm_floor = snapshot.potential_step_norm_floor
        epsilon = snapshot.epsilon
        local_good_step_count = snapshot.local_good_step_count
        local_bad_step_count = snapshot.local_bad_step_count
        good_step_negative_suffix_count = snapshot.good_step_negative_suffix_count
        bad_step_positive_suffix_count = snapshot.bad_step_positive_suffix_count
        relative_confidences = snapshot.relative_confidences
        relative_net_budgets = snapshot.relative_net_budgets
        allocated_l1_budgets = snapshot.allocated_l1_budgets
        allocation_sum_errors = snapshot.allocation_sum_errors
        homogeneous_allocation_count = snapshot.homogeneous_allocation_count
        allocated_trajectory_count = snapshot.allocated_trajectory_count
        inconsistent_endpoint_count = snapshot.inconsistent_endpoint_count
        allocated_endpoint_count = snapshot.allocated_endpoint_count
        inconsistent_allocation_mass = snapshot.inconsistent_allocation_mass
        total_allocation_mass = snapshot.total_allocation_mass
        suffix_direction_mismatch_count = snapshot.suffix_direction_mismatch_count
        suffix_direction_endpoint_count = snapshot.suffix_direction_endpoint_count
        group_outcome_stds = snapshot.group_outcome_stds
        group_std_attenuations = snapshot.group_std_attenuations
        step_level_parsed_count = snapshot.step_level_parsed_count
        step_level_token_backed_count = snapshot.step_level_token_backed_count
        decisive_ratios = snapshot.decisive_ratios
        effective_budget_scales = snapshot.effective_budget_scales
        low_decisive_allocation_count = snapshot.low_decisive_allocation_count
        neutral_only_allocation_count = snapshot.neutral_only_allocation_count
        trainer_quality_checked_count = snapshot.trainer_quality_checked_count
        trainer_quality_gated_count = snapshot.trainer_quality_gated_count
        direction_sign_compared_count = snapshot.direction_sign_compared_count
        direction_sign_mismatch_count = snapshot.direction_sign_mismatch_count
        absolute_positive_direction_count = snapshot.absolute_positive_direction_count
        absolute_negative_direction_count = snapshot.absolute_negative_direction_count
        relative_positive_absolute_negative_count = (
            snapshot.relative_positive_absolute_negative_count
        )
        relative_negative_absolute_positive_count = (
            snapshot.relative_negative_absolute_positive_count
        )
        potential_step_norm_group_count = snapshot.potential_step_norm_group_count
        potential_step_norm_value_count = snapshot.potential_step_norm_value_count
        potential_step_norm_raw_means = snapshot.potential_step_norm_raw_means
        potential_step_norm_raw_stds = snapshot.potential_step_norm_raw_stds
        potential_step_norm_denoms = snapshot.potential_step_norm_denoms
        potential_step_norm_attenuations = snapshot.potential_step_norm_attenuations
        # --- 6. Batch-level diagnostics for SwanLab ---
        # Defaults ensure a monitoring failure never interrupts training.
        visa_metrics = {
            "prm/step_suffix_rms": 0.0,
            "prm/step_suffix_max_abs": 0.0,
            "prm/step_suffix_rms_scaled": 0.0,
            "prm/step_suffix_max_abs_scaled": 0.0,
            "prm/step_suffix_scale_mean": 1.0,
            "prm/step_suffix_scale_min": 1.0,
            "prm/step_adv_rms": 0.0,
            "prm/step_adv_max_abs": 0.0,
            "prm/outcome_adv_rms": 0.0,
            "prm/outcome_adv_max_abs": 0.0,
            "prm/step_outcome_rms_ratio": 0.0,
            "prm/bad_step_positive_suffix_rate": 0.0,
            "prm/good_step_negative_suffix_rate": 0.0,
            "prm/local_bad_step_count": 0.0,
            "prm/local_good_step_count": 0.0,
            "prm/relative_confidence_mean": 0.0,
            "prm/relative_confidence_max": 0.0,
            "prm/net_budget_mean": 0.0,
            "prm/net_budget_abs_mean": 0.0,
            "prm/net_budget_max_abs": 0.0,
            "prm/allocated_l1_budget_mean": 0.0,
            "prm/allocated_l1_budget_max": 0.0,
            "prm/allocation_sum_error_max": 0.0,
            "prm/homogeneous_allocation_rate": 0.0,
            "prm/inconsistent_endpoint_rate": 0.0,
            "prm/inconsistent_allocation_mass_ratio": 0.0,
            "prm/decisive_step_ratio_mean": 0.0,
            "prm/effective_budget_scale_mean": 1.0,
            "prm/low_decisive_allocation_rate": 0.0,
            "prm/neutral_only_allocation_rate": 0.0,
            "prm/trainer_negative_quality_checked_count": 0.0,
            "prm/trainer_negative_quality_gated_rate": 0.0,
            "prm/suffix_direction_mismatch_rate": 0.0,
            "prm/group_outcome_std_mean": 0.0,
            "prm/group_outcome_std_min": 0.0,
            "prm/group_std_attenuation_mean": 0.0,
            "prm/net_budget_positive_rate": 0.0,
            "prm/net_budget_negative_rate": 0.0,
            "prm/net_budget_near_zero_rate": 0.0,
            "prm/step_level_token_backed_rate": 0.0,
            "prm/step_broadcast_agentevolver_enabled": float(
                use_agentevolver_broadcast
            ),
            "prm/step_broadcast_trainable_enabled": float(
                not use_agentevolver_broadcast
            ),
            "prm/trajectory_direction_mode_absolute": float(
                direction_mode == "absolute_outcome"
            ),
            "prm/absolute_positive_direction_rate": 0.0,
            "prm/absolute_negative_direction_rate": 0.0,
            "prm/relative_absolute_direction_mismatch_rate": 0.0,
            "prm/relative_positive_absolute_negative_rate": 0.0,
            "prm/relative_negative_absolute_positive_rate": 0.0,
            "prm/step_level_budget_enabled": float(
                step_reward_scheme in ("relative_budget", "relative_signed_budget")
                and step_judgements is not None
                and step_judgement_mask is not None
            ),
            "prm/step_delta_budget_enabled": float(
                step_reward_scheme == "delta_budget"
                and step_deltas is not None
                and step_delta_mask is not None
            ),
            "prm/step_potential_suffix_enabled": float(
                step_reward_scheme == "potential_suffix"
                and step_deltas is not None
                and step_delta_mask is not None
            ),
            "prm/potential_step_norm_group_turn_enabled": float(
                potential_step_norm_mode == "group_turn"
            ),
            "prm/potential_step_norm_std_floor": float(potential_step_norm_floor),
            "prm/potential_step_norm_group_count": 0.0,
            "prm/potential_step_norm_value_count": 0.0,
            "prm/potential_step_norm_raw_mean_abs": 0.0,
            "prm/potential_step_norm_raw_std_mean": 0.0,
            "prm/potential_step_norm_raw_std_min": 0.0,
            "prm/potential_step_norm_denom_mean": 0.0,
            "prm/potential_step_norm_attenuation_mean": 0.0,
        }
        try:
            # Align L_step to L before constructing a batch-level token mask.
            monitor_step_ids = step_ids[:, :response_mask.shape[1]]
            monitor_broadcast_mask = (
                sequence_mask if use_agentevolver_broadcast else trainable_response_mask
            )
            monitored_mask = monitor_broadcast_mask & (monitor_step_ids >= 0)  # (B, L)

            def _rms_and_max(values: torch.Tensor) -> Tuple[float, float]:
                selected = values[monitored_mask]  # (N_valid_step_tokens,)
                if selected.numel() == 0:
                    return 0.0, 0.0
                rms = torch.sqrt(torch.mean(selected.float().square()))
                max_abs = selected.float().abs().max()
                return float(rms.item()), float(max_abs.item())

            step_suffix_rms, step_suffix_max = _rms_and_max(final_step_suffix)
            step_suffix_scaled_rms, step_suffix_scaled_max = _rms_and_max(final_step_suffix_scaled)
            step_adv_rms, step_adv_max = _rms_and_max(final_step_advantages)
            outcome_adv_rms, outcome_adv_max = _rms_and_max(final_outcome_advantages)
            suffix_scales = final_suffix_scales[monitored_mask].float()
            visa_metrics.update({
                "prm/step_suffix_rms": step_suffix_rms,
                "prm/step_suffix_max_abs": step_suffix_max,
                "prm/step_suffix_rms_scaled": step_suffix_scaled_rms,
                "prm/step_suffix_max_abs_scaled": step_suffix_scaled_max,
                "prm/step_suffix_scale_mean": float(suffix_scales.mean().item()),
                "prm/step_suffix_scale_min": float(suffix_scales.min().item()),
                "prm/step_adv_rms": step_adv_rms,
                "prm/step_adv_max_abs": step_adv_max,
                "prm/outcome_adv_rms": outcome_adv_rms,
                "prm/outcome_adv_max_abs": outcome_adv_max,
                "prm/step_outcome_rms_ratio": step_adv_rms / (outcome_adv_rms + epsilon),
                "prm/bad_step_positive_suffix_rate": (
                    bad_step_positive_suffix_count / max(local_bad_step_count, 1)
                ),
                "prm/good_step_negative_suffix_rate": (
                    good_step_negative_suffix_count / max(local_good_step_count, 1)
                ),
                "prm/local_bad_step_count": float(local_bad_step_count),
                "prm/local_good_step_count": float(local_good_step_count),
                "prm/relative_confidence_mean": (
                    sum(relative_confidences) / max(len(relative_confidences), 1)
                ),
                "prm/relative_confidence_max": max(relative_confidences, default=0.0),
                "prm/net_budget_mean": (
                    sum(relative_net_budgets) / max(len(relative_net_budgets), 1)
                ),
                "prm/net_budget_abs_mean": (
                    sum(abs(x) for x in relative_net_budgets)
                    / max(len(relative_net_budgets), 1)
                ),
                "prm/net_budget_max_abs": max(
                    (abs(x) for x in relative_net_budgets), default=0.0
                ),
                "prm/allocated_l1_budget_mean": (
                    sum(allocated_l1_budgets) / max(len(allocated_l1_budgets), 1)
                ),
                "prm/allocated_l1_budget_max": max(allocated_l1_budgets, default=0.0),
                "prm/allocation_sum_error_max": max(allocation_sum_errors, default=0.0),
                "prm/homogeneous_allocation_rate": (
                    homogeneous_allocation_count / max(allocated_trajectory_count, 1)
                ),
                "prm/inconsistent_endpoint_rate": (
                    inconsistent_endpoint_count / max(allocated_endpoint_count, 1)
                ),
                "prm/inconsistent_allocation_mass_ratio": (
                    inconsistent_allocation_mass / max(total_allocation_mass, epsilon)
                ),
                "prm/decisive_step_ratio_mean": (
                    sum(decisive_ratios) / max(len(decisive_ratios), 1)
                ),
                "prm/effective_budget_scale_mean": (
                    sum(effective_budget_scales)
                    / max(len(effective_budget_scales), 1)
                ),
                "prm/low_decisive_allocation_rate": (
                    low_decisive_allocation_count / max(allocated_trajectory_count, 1)
                ),
                "prm/neutral_only_allocation_rate": (
                    neutral_only_allocation_count / max(allocated_trajectory_count, 1)
                ),
                "prm/trainer_negative_quality_checked_count": float(
                    trainer_quality_checked_count
                ),
                "prm/trainer_negative_quality_gated_rate": (
                    trainer_quality_gated_count
                    / max(trainer_quality_checked_count, 1)
                ),
                "prm/suffix_direction_mismatch_rate": (
                    suffix_direction_mismatch_count
                    / max(suffix_direction_endpoint_count, 1)
                ),
                "prm/group_outcome_std_mean": (
                    sum(group_outcome_stds) / max(len(group_outcome_stds), 1)
                ),
                "prm/group_outcome_std_min": min(group_outcome_stds, default=0.0),
                "prm/group_std_attenuation_mean": (
                    sum(group_std_attenuations) / max(len(group_std_attenuations), 1)
                ),
                "prm/net_budget_positive_rate": (
                    sum(x > epsilon for x in relative_net_budgets)
                    / max(len(relative_net_budgets), 1)
                ),
                "prm/net_budget_negative_rate": (
                    sum(x < -epsilon for x in relative_net_budgets)
                    / max(len(relative_net_budgets), 1)
                ),
                "prm/net_budget_near_zero_rate": (
                    sum(abs(x) <= epsilon for x in relative_net_budgets)
                    / max(len(relative_net_budgets), 1)
                ),
                "prm/step_level_token_backed_rate": (
                    step_level_token_backed_count
                    / max(step_level_parsed_count, 1)
                ),
                "prm/potential_step_norm_group_count": float(
                    potential_step_norm_group_count
                ),
                "prm/potential_step_norm_value_count": float(
                    potential_step_norm_value_count
                ),
                "prm/potential_step_norm_raw_mean_abs": (
                    sum(abs(x) for x in potential_step_norm_raw_means)
                    / max(len(potential_step_norm_raw_means), 1)
                ),
                "prm/potential_step_norm_raw_std_mean": (
                    sum(potential_step_norm_raw_stds)
                    / max(len(potential_step_norm_raw_stds), 1)
                ),
                "prm/potential_step_norm_raw_std_min": min(
                    potential_step_norm_raw_stds,
                    default=0.0,
                ),
                "prm/potential_step_norm_denom_mean": (
                    sum(potential_step_norm_denoms)
                    / max(len(potential_step_norm_denoms), 1)
                ),
                "prm/potential_step_norm_attenuation_mean": (
                    sum(potential_step_norm_attenuations)
                    / max(len(potential_step_norm_attenuations), 1)
                ),
                "prm/step_broadcast_agentevolver_enabled": float(
                    use_agentevolver_broadcast
                ),
                "prm/step_broadcast_trainable_enabled": float(
                    not use_agentevolver_broadcast
                ),
                "prm/trajectory_direction_mode_absolute": float(
                    direction_mode == "absolute_outcome"
                ),
                "prm/absolute_positive_direction_rate": (
                    absolute_positive_direction_count
                    / max(allocated_trajectory_count, 1)
                ),
                "prm/absolute_negative_direction_rate": (
                    absolute_negative_direction_count
                    / max(allocated_trajectory_count, 1)
                ),
                "prm/relative_absolute_direction_mismatch_rate": (
                    direction_sign_mismatch_count
                    / max(direction_sign_compared_count, 1)
                ),
                "prm/relative_positive_absolute_negative_rate": (
                    relative_positive_absolute_negative_count
                    / max(direction_sign_compared_count, 1)
                ),
                "prm/relative_negative_absolute_positive_rate": (
                    relative_negative_absolute_positive_count
                    / max(direction_sign_compared_count, 1)
                ),
            })
        except Exception as e:
            logger.warning(
                "Failed to compute VISA monitoring metrics; continuing training "
                f"with zero-valued metrics. Error: {e}"
            )
        return visa_metrics


@dataclass(frozen=True)
class BudgetAllocationConfig:
    budget: float
    kappa: float
    inconsistent_weight: float
    neutral_weight: float
    signed_budget: bool
    direction_mode: str
    epsilon: float
    min_decisive_steps: int = 0
    min_decisive_ratio: float = 0.0
    low_decisive_scale: float = 1.0
    neutral_only_scale: float = 1.0
    quality_gate_enabled: bool = False
    negative_good_gate: float = 1.0
    quality_gate_scale: float = 1.0
    track_density: bool = True


@dataclass
class BudgetAllocationStats:
    relative_confidences: list[float] = field(default_factory=list)
    relative_net_budgets: list[float] = field(default_factory=list)
    allocated_l1_budgets: list[float] = field(default_factory=list)
    allocation_sum_errors: list[float] = field(default_factory=list)
    decisive_ratios: list[float] = field(default_factory=list)
    effective_budget_scales: list[float] = field(default_factory=list)
    homogeneous_allocation_count: int = 0
    allocated_trajectory_count: int = 0
    inconsistent_endpoint_count: int = 0
    allocated_endpoint_count: int = 0
    inconsistent_allocation_mass: float = 0.0
    total_allocation_mass: float = 0.0
    low_decisive_allocation_count: int = 0
    neutral_only_allocation_count: int = 0
    trainer_quality_checked_count: int = 0
    trainer_quality_gated_count: int = 0
    direction_sign_compared_count: int = 0
    direction_sign_mismatch_count: int = 0
    absolute_positive_direction_count: int = 0
    absolute_negative_direction_count: int = 0
    relative_positive_absolute_negative_count: int = 0
    relative_negative_absolute_positive_count: int = 0


@dataclass(frozen=True)
class BudgetAllocationResult:
    rewards: torch.Tensor
    net_budgets: torch.Tensor


class RelativeBudgetStrategy:
    """Allocate one bounded process budget across parsed step judgements."""

    def allocate_group(
        self,
        *,
        judgements: torch.Tensor,
        valid_mask: torch.Tensor,
        relative_advantages: torch.Tensor,
        absolute_directions: torch.Tensor,
        config: BudgetAllocationConfig,
        stats: BudgetAllocationStats,
        deltas: torch.Tensor | None = None,
    ) -> BudgetAllocationResult:
        rewards = torch.zeros_like(judgements, dtype=relative_advantages.dtype)
        net_budgets = torch.zeros_like(relative_advantages)
        epsilon = config.epsilon
        for index in range(judgements.shape[0]):
            valid = valid_mask[index]
            if not bool(valid.any()):
                continue
            if deltas is None:
                good = valid & (judgements[index] == 2)
                neutral = valid & (judgements[index] == 1)
                bad = valid & (judgements[index] == 0)
            else:
                good = valid & (deltas[index] > epsilon)
                neutral = valid & (deltas[index].abs() <= epsilon)
                bad = valid & (deltas[index] < -epsilon)
            n_good = int(good.sum().item())
            n_neutral = int(neutral.sum().item())
            n_bad = int(bad.sum().item())
            n_decisive = n_good + n_bad
            n_valid = n_decisive + n_neutral
            if n_valid == 0:
                continue

            relative_advantage = relative_advantages[index]
            relative_direction = relative_advantage.sign()
            absolute_direction = absolute_directions[index].sign()
            if absolute_direction > 0:
                stats.absolute_positive_direction_count += 1
            elif absolute_direction < 0:
                stats.absolute_negative_direction_count += 1
            if relative_direction != 0 and absolute_direction != 0:
                stats.direction_sign_compared_count += 1
                if relative_direction != absolute_direction:
                    stats.direction_sign_mismatch_count += 1
                if relative_direction > 0 and absolute_direction < 0:
                    stats.relative_positive_absolute_negative_count += 1
                elif relative_direction < 0 and absolute_direction > 0:
                    stats.relative_negative_absolute_positive_count += 1

            trajectory_direction = (
                absolute_direction
                if config.direction_mode == "absolute_outcome"
                and absolute_direction != 0
                else relative_direction
            )
            confidence = relative_advantage.abs() / (
                relative_advantage.abs() + config.kappa
            )
            decisive_ratio = n_decisive / max(n_valid, 1)
            budget_scale = 1.0
            if n_decisive == 0:
                budget_scale = (
                    0.0 if config.signed_budget else config.neutral_only_scale
                )
                stats.neutral_only_allocation_count += 1
            elif (
                n_decisive < config.min_decisive_steps
                or decisive_ratio < config.min_decisive_ratio
            ):
                budget_scale = config.low_decisive_scale
                stats.low_decisive_allocation_count += 1
            if (
                config.quality_gate_enabled
                and trajectory_direction < -epsilon
                and n_decisive > 0
            ):
                stats.trainer_quality_checked_count += 1
                if n_good / max(n_decisive, 1) > config.negative_good_gate:
                    budget_scale *= config.quality_gate_scale
                    stats.trainer_quality_gated_count += 1

            net_budget = (
                trajectory_direction
                * config.budget
                * confidence
                * budget_scale
            )
            net_budgets[index] = net_budget
            if config.track_density:
                stats.decisive_ratios.append(float(decisive_ratio))
                stats.effective_budget_scales.append(float(budget_scale))
            if sum(value > 0 for value in (n_good, n_neutral, n_bad)) <= 1:
                stats.homogeneous_allocation_count += 1

            if deltas is not None:
                signed_weights = torch.zeros_like(rewards[index])
                signed_weights[valid] = deltas[index, valid]
                inconsistent = (
                    valid & (signed_weights * trajectory_direction < -epsilon)
                    if trajectory_direction != 0
                    else torch.zeros_like(valid)
                )
                weight_l1 = signed_weights[valid].abs().sum()
                if weight_l1 > epsilon and net_budget.abs() > epsilon:
                    rewards[index, valid] = (
                        net_budget.abs() * signed_weights[valid] / weight_l1
                    )
            else:
                if trajectory_direction > 0:
                    consistent, inconsistent = good, bad
                elif trajectory_direction < 0:
                    consistent, inconsistent = bad, good
                else:
                    consistent = valid
                    inconsistent = torch.zeros_like(valid)
                if config.signed_budget:
                    denominator = (
                        consistent.sum().to(rewards.dtype)
                        + config.inconsistent_weight
                        * inconsistent.sum().to(rewards.dtype)
                    )
                    if denominator > epsilon and net_budget.abs() > epsilon:
                        base = net_budget.abs() / denominator
                        if trajectory_direction > 0:
                            rewards[index, good] = base
                            rewards[index, bad] = -config.inconsistent_weight * base
                        elif trajectory_direction < 0:
                            rewards[index, bad] = -base
                            rewards[index, good] = config.inconsistent_weight * base
                else:
                    weights = torch.zeros_like(rewards[index])
                    weights[consistent] = 1.0
                    weights[neutral] = config.neutral_weight
                    weights[inconsistent] = config.inconsistent_weight
                    weight_sum = weights[valid].sum()
                    if weight_sum <= epsilon:
                        weights[valid] = 1.0
                        weight_sum = weights[valid].sum()
                    rewards[index, valid] = net_budget * weights[valid] / weight_sum

            allocated = rewards[index, valid]
            inconsistent_allocated = rewards[index, inconsistent]
            stats.relative_confidences.append(float(confidence.item()))
            stats.relative_net_budgets.append(float(net_budget.item()))
            stats.allocated_l1_budgets.append(float(allocated.abs().sum().item()))
            allocation_total = (
                allocated.abs().sum() if config.signed_budget else allocated.sum()
            )
            target_total = net_budget.abs() if config.signed_budget else net_budget
            stats.allocation_sum_errors.append(
                float((allocation_total - target_total).abs().item())
            )
            stats.inconsistent_endpoint_count += int(inconsistent.sum().item())
            stats.allocated_endpoint_count += n_valid
            stats.inconsistent_allocation_mass += float(
                inconsistent_allocated.abs().sum().item()
            )
            stats.total_allocation_mass += float(allocated.abs().sum().item())
            stats.allocated_trajectory_count += 1
        return BudgetAllocationResult(rewards, net_budgets)


class LegacySparseBudgetStrategy:
    """Adapt sparse token endpoints to the shared relative-budget allocator."""

    def __init__(self) -> None:
        self.relative = RelativeBudgetStrategy()

    def allocate_group(
        self,
        *,
        labels: torch.Tensor,
        sequence_mask: torch.Tensor,
        trainable_mask: torch.Tensor,
        lengths: torch.Tensor,
        active_trajectories: torch.Tensor,
        relative_advantages: torch.Tensor,
        absolute_directions: torch.Tensor,
        judgements: torch.Tensor | None,
        config: BudgetAllocationConfig,
        stats: BudgetAllocationStats,
    ) -> BudgetAllocationResult:
        effective_judgements = torch.full_like(labels, -1, dtype=torch.int8)
        valid_mask = torch.zeros_like(labels, dtype=torch.bool)
        for index in range(labels.shape[0]):
            valid_length = int(lengths[index].item())
            if not bool(active_trajectories[index]) or valid_length <= 0:
                continue
            if judgements is not None:
                row = judgements[index, :valid_length].to(labels.device)
                valid = (
                    (row >= 0)
                    & sequence_mask[index, :valid_length]
                    & trainable_mask[index, :valid_length]
                )
                effective_judgements[index, :valid_length] = row.to(torch.int8)
            else:
                row_labels = labels[index, :valid_length]
                valid = (
                    (row_labels != 0)
                    & sequence_mask[index, :valid_length]
                    & trainable_mask[index, :valid_length]
                )
                effective_judgements[index, :valid_length][row_labels > 0] = 2
                effective_judgements[index, :valid_length][row_labels < 0] = 0
            valid_mask[index, :valid_length] = valid
        legacy_config = replace(
            config,
            min_decisive_steps=0,
            min_decisive_ratio=0.0,
            low_decisive_scale=1.0,
            neutral_only_scale=1.0,
            track_density=False,
        )
        return self.relative.allocate_group(
            judgements=effective_judgements,
            valid_mask=valid_mask,
            relative_advantages=relative_advantages,
            absolute_directions=absolute_directions,
            config=legacy_config,
            stats=stats,
        )
