"""Tensor-only outcome and prefix-potential advantage allocation for MUSE."""

from __future__ import annotations

from typing import Callable, Dict, Mapping, Optional, Protocol, Tuple

import torch

from muse.model_weight_trainer.potential_config import validate_potential_signal_options

from muse.model_weight_trainer.advantage_strategies import (
    BudgetAllocationConfig,
    BudgetAllocationStats,
    build_group_context,
    LegacySparseBudgetStrategy,
    PotentialSuffixStrategy,
    RelativeBudgetStrategy,
    token_backed_step_mask,
    VisaDiagnosticsCollector,
    VisaDiagnosticsSnapshot,
)


class AdvantageLogger(Protocol):
    def debug(self, message: str, *args: object, **kwargs: object) -> None:
        ...

    def warning(self, message: str, *args: object, **kwargs: object) -> None:
        ...


RelativeOutcomeFunction = Callable[..., torch.Tensor]


class AdvantageBatch(Protocol):
    batch: object


OutcomeParser = Callable[[AdvantageBatch], torch.Tensor]
KLControllerFactory = Callable[[object], object]
KLPenaltyFunction = Callable[..., Tuple[AdvantageBatch, Dict[str, float]]]


def _freeze_kl_ctrl_config(value: object) -> object:
    """Convert nested KL-controller configs into a hashable key."""
    if isinstance(value, Mapping):
        return tuple(
            sorted(
                (str(key), _freeze_kl_ctrl_config(item))
                for key, item in value.items()
            )
        )
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_kl_ctrl_config(item) for item in value)
    if isinstance(value, (set, frozenset)):
        return tuple(sorted(repr(_freeze_kl_ctrl_config(item)) for item in value))
    return value


class AdvantageEngine:
    """Compute MUSE token advantages without owning Trainer or Ray state."""

    def __init__(
        self,
        *,
        logger: AdvantageLogger,
        relative_outcome_fn: RelativeOutcomeFunction,
    ) -> None:
        self.logger = logger
        self.relative_outcome_fn = relative_outcome_fn
        self.potential_suffix_strategy = PotentialSuffixStrategy()
        self.relative_budget_strategy = RelativeBudgetStrategy()
        self.legacy_sparse_budget_strategy = LegacySparseBudgetStrategy()
        self._kl_controller: Optional[object] = None
        self._kl_controller_key: Optional[object] = None

    def compute_advantages(
        self,
        batch: AdvantageBatch,
        *,
        algorithm_config: Mapping[str, object],
        step_reward_config: Mapping[str, object],
        parse_outcome_reward_fn: OutcomeParser,
        kl_controller_factory: Optional[KLControllerFactory] = None,
        apply_kl_penalty_fn: Optional[KLPenaltyFunction] = None,
    ) -> Tuple[AdvantageBatch, Dict[str, float]]:
        """Select outcome-only or prefix-potential GRPO mode and attach advantages to a prepared batch."""
        aggregation, scoring_scope = validate_potential_signal_options(
            step_reward_config
        )
        strict_scoring = (
            bool(step_reward_config.get('potential_strict_scoring', False))
        )
        if strict_scoring:
            if not algorithm_config.get("use_step_reward", False):
                raise ValueError("strict potential scoring requires use_step_reward=true")
            if batch.batch.get("baseline_advantages") is not None:
                raise ValueError("strict potential scoring cannot use precomputed baseline advantages")
            deltas = batch.batch.get("step_deltas")
            mask = batch.batch.get("step_judgement_mask")
            if deltas is None or mask is None or deltas.shape != mask.shape:
                raise ValueError("strict potential scoring requires aligned parsed step deltas")
            if not torch.isfinite(deltas[mask.bool()]).all():
                raise ValueError("strict potential scoring requires finite parsed step deltas")
        metrics: Dict[str, float] = {}
        use_kl = bool(algorithm_config.get("use_kl_in_reward", False))
        if use_kl:
            if kl_controller_factory is None or apply_kl_penalty_fn is None:
                raise ValueError("KL callbacks are required when KL reward is enabled")
            original_scores = batch.batch["token_level_scores"].clone()
            kl_ctrl_cfg = algorithm_config["kl_ctrl"]
            ctrl_key = _freeze_kl_ctrl_config(kl_ctrl_cfg)
            if self._kl_controller is None or self._kl_controller_key != ctrl_key:
                self._kl_controller = kl_controller_factory(kl_ctrl_cfg)
                self._kl_controller_key = ctrl_key
            batch, kl_metrics = apply_kl_penalty_fn(
                batch,
                kl_ctrl=self._kl_controller,
                kl_penalty=algorithm_config.get("kl_penalty", "kl"),
            )
            metrics.update(kl_metrics)
            score_delta = original_scores - batch.batch["token_level_scores"]
            if torch.any(score_delta != 0):
                kl_penalty_tensor = score_delta
            elif "token_level_rewards" in batch.batch:
                kl_penalty_tensor = (
                    original_scores - batch.batch["token_level_rewards"]
                )
            else:
                kl_penalty_tensor = score_delta
            batch.batch["token_level_scores"] = original_scores
        else:
            kl_penalty_tensor = torch.zeros_like(
                batch.batch["token_level_scores"]
            )

        use_step_reward = bool(algorithm_config.get("use_step_reward", False))
        use_format = bool(
            algorithm_config.get("use_step_format_penalty", False)
        )
        format_alpha = float(algorithm_config.get("format_alpha", 0.1))
        if not use_step_reward and (not use_format or format_alpha <= 0):
            raw_rewards = batch.batch.get(
                "outcome_rewards", batch.batch["token_level_scores"]
            )
            trajectory_advantages = self.relative_outcome_fn(
                raw_rewards.sum(dim=-1),
                batch.batch["group_ids"],
                active_mask=batch.batch["response_mask"].bool().any(dim=-1),
                std_floor=0.0,
                normalize_by_std=bool(
                    algorithm_config.get("norm_adv_by_std_in_grpo", True)
                ),
            )
            advantages = (
                trajectory_advantages.unsqueeze(-1)
                * batch.batch["response_mask"]
            )
            returns = advantages
        else:
            self.logger.debug(f"Computing MUSE prefix-potential advantages...")
            step_rewards = batch.batch.get("step_rewards")
            outcome_rewards = batch.batch.get("outcome_rewards")
            if step_rewards is None or outcome_rewards is None:
                self.logger.warning(
                    f"Step/Outcome rewards not found in batch, trying fallback parsing..."
                )
                outcome_rewards = parse_outcome_reward_fn(batch)
                step_rewards = torch.zeros_like(outcome_rewards)
            step_format_penalty = batch.batch.get("step_format_penalty")
            if step_format_penalty is None:
                step_format_penalty = torch.zeros_like(outcome_rewards)
            response_loss_mask = None
            if "loss_mask" in batch.batch:
                response_len = batch.batch["responses"].shape[-1]
                response_loss_mask = batch.batch["loss_mask"][:, -response_len:]

            sequence_response_mask = batch.batch.get("sequence_response_mask", batch.batch["response_mask"])
            advantages, visa_metrics = self.compute_visa_advantages_tensor(
                step_rewards=step_rewards,
                step_judgements=batch.batch.get("step_judgements"),
                step_judgement_mask=batch.batch.get("step_judgement_mask"),
                step_deltas=batch.batch.get("step_deltas"),
                potential_scoring_scope=scoring_scope,
                step_delta_mask=batch.batch.get("step_judgement_mask"),
                step_delta_confidences=batch.batch.get("step_delta_confidences"),
                outcome_rewards=outcome_rewards,
                absolute_outcome_directions=batch.batch.get(
                    "absolute_outcome_directions"
                ),
                group_ids=batch.batch["group_ids"],
                response_mask=batch.batch["response_mask"],
                sequence_response_mask=sequence_response_mask,
                response_loss_mask=response_loss_mask,
                step_ids=batch.batch.get("step_ids"),
                alpha=float(step_reward_config.get("alpha", 0.1)),
                do_norm=bool(step_reward_config.get("do_batch_norm", True)),
                step_format_penalty=step_format_penalty,
                format_alpha=format_alpha,
                std_floor=float(algorithm_config.get("std_floor", 0.0)),
                suffix_rms_control=bool(
                    algorithm_config.get("suffix_rms_control", False)
                ),
                suffix_rms_target=float(
                    algorithm_config.get("suffix_rms_target", 1.0)
                ),
                step_reward_scheme=str(
                    step_reward_config.get("step_reward_scheme", "legacy")
                ),
                step_advantage_broadcast_mode=str(
                    step_reward_config.get(
                        "step_advantage_broadcast_mode", "trainable"
                    )
                ),
                trajectory_direction_mode=str(
                    step_reward_config.get(
                        "trajectory_direction_mode", "group_relative"
                    )
                ),
                step_reward_budget=float(
                    step_reward_config.get("step_reward_budget", 1.0)
                ),
                relative_gate_kappa=float(
                    step_reward_config.get("relative_gate_kappa", 0.5)
                ),
                inconsistent_step_weight=float(
                    step_reward_config.get(
                        "inconsistent_step_weight",
                        step_reward_config.get("contrast_budget_ratio", 0.2),
                    )
                ),
                neutral_step_weight=float(
                    step_reward_config.get("neutral_step_weight", 0.3)
                ),
                min_decisive_steps=int(
                    step_reward_config.get("min_decisive_steps", 0)
                ),
                min_decisive_step_ratio=float(
                    step_reward_config.get("min_decisive_step_ratio", 0.0)
                ),
                low_decisive_budget_scale=float(
                    step_reward_config.get("low_decisive_budget_scale", 1.0)
                ),
                neutral_only_budget_scale=float(
                    step_reward_config.get(
                        "neutral_only_budget_scale",
                        step_reward_config.get("low_decisive_budget_scale", 1.0),
                    )
                ),
                trainer_quality_gate_enabled=bool(
                    step_reward_config.get("trainer_quality_gate_enabled", False)
                ),
                trainer_negative_good_gate=float(
                    step_reward_config.get("trainer_negative_good_gate", 0.7)
                ),
                trainer_quality_gate_scale=float(
                    step_reward_config.get("trainer_quality_gate_scale", 0.25)
                ),
                potential_step_normalize=str(
                    step_reward_config.get("potential_step_normalize", "none")
                ),
                potential_step_norm_std_floor=float(
                    step_reward_config.get(
                        "potential_step_norm_std_floor", 0.0
                    )
                ),
            )
            metrics.update(visa_metrics)
            returns = advantages

        if use_kl:
            advantages = advantages - kl_penalty_tensor
        batch.batch["advantages"] = advantages
        batch.batch["returns"] = returns
        return batch, metrics

    @torch.no_grad()
    def compute_visa_advantages_tensor(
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
        potential_scoring_scope: str = "prefix",
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute token-level advantages group by group.

        Tensor shapes:
            B: number of trajectories in the batch.
            L: padded response length used by reward/advantage tensors.
            G: number of trajectories in the current GRPO group.

            step_rewards:          (B, L), legacy sparse GOOD/BAD endpoint rewards.
            step_judgements:       (B, K), optional step-level codes:
                                   GOOD=2, NEUTRAL=1, BAD=0, missing=-1.
            step_judgement_mask:   (B, K), true for real trajectory steps.
            step_deltas:           (B, K), optional local value deltas in [-1, 1].
            step_delta_mask:       (B, K), true for parsed delta steps.
            step_delta_confidences:(B, K), optional confidence in [0, 1].
            outcome_rewards:       (B, L), sparse trajectory reward, normally stored at the final valid response token.
            absolute_outcome_directions: (B,), optional +1/-1 trajectory sign
                                   from rollout success/failure. Used only when
                                   trajectory_direction_mode="absolute_outcome".
            group_ids:             (B,), group identifier for each trajectory.
            response_mask:         (B, L), mask used by the actor update. In
                                   current fit() this is the trainable response mask.
            sequence_response_mask:(B, L), 1 for every non-padding response
                                   token, including env/user observations. This
                                   defines sequence boundaries for suffix sums.
            response_loss_mask:    (B, L), optional 1 for trainable response tokens. Env/user observation tokens should be 0 here.
            step_ids:              (B, L_step), step index for action tokens and -1 elsewhere. It currently padded to the configured maximum response length and could be larger than L.
            step_format_penalty:   (B, L), optional sparse format reward.

        Processing order:
            1. Normalize outcome rewards within each group, using std_floor to suppress unreliable differences in low-variance groups.
            2. In potential_suffix mode, use parsed potential differences
               directly as bounded local rewards and compute their suffix
               return. In delta_budget mode, allocate bounded process budget
               directly by normalized ``delta * confidence`` weights. In
               relative_budget mode, allocate one bounded signed budget
               across the padded step axis (B, K), using three-way judgments
               only as weights. In relative_signed_budget mode, keep the same
               per-trajectory L1 budget but let locally inconsistent GOOD/BAD
               judgments receive the opposite sign.
               trajectory_direction_mode controls only the sign of this process
               budget: "group_relative" uses sign(A_out), while
               "absolute_outcome" uses the rollout success/failure sign.
               The magnitude/confidence still uses |A_out| either way.
               The optional trainer-side quality gate is deliberately small:
               for relative-negative trajectories only, if the judge marks too
               many decisive steps as GOOD, shrink the dense step budget and
               leave the outcome advantage untouched.
               For potential_suffix, potential_step_normalize="group_turn"
               optionally z-scores all active/token-backed potential deltas in
               the current query group before suffix propagation, applying
               group-turn normalization while keeping the legacy raw
               delta path available with "none".
            3. Compute suffix advantages on the step axis. No token endpoint is
               involved and no step z-score/RMS is needed.
            4. Add the trajectory outcome to each step advantage, then use
               step_ids once to broadcast (B, K) values to tokens. By default
               this is restricted to trainable response tokens; setting
               step_advantage_broadcast_mode="agentevolver" mirrors the
               reference ADCA implementation and trusts step_ids directly.
               Legacy modes retain the old sparse endpoint implementation.

        Returns:
            final_advantages: (B, L), token-level advantages consumed by PPO.
            visa_metrics: scalar diagnostics reported to Tracker.
        """
        if potential_scoring_scope != "prefix":
            raise ValueError("MUSE supports prefix potential scoring only")
        device = step_rewards.device
        B, L = step_rewards.shape
        if sequence_response_mask is None:
            sequence_mask = response_mask[:, :L].bool()
        else:
            sequence_mask = sequence_response_mask[:, :L].bool()
        if response_loss_mask is None:
            trainable_response_mask = sequence_mask & response_mask[:, :L].bool()
        else:
            trainable_response_mask = (
                sequence_mask & response_loss_mask[:, :L].bool()
            )
        broadcast_mode = str(step_advantage_broadcast_mode or "trainable").lower()
        use_agentevolver_broadcast = broadcast_mode in {
            "agentevolver",
            "agent_evolver",
            "step_ids",
            "step_id",
        }
        potential_step_norm_mode = str(potential_step_normalize or "none").lower()
        if potential_step_norm_mode not in {"none", "group_turn"}:
            self.logger.warning(
                f"Unknown potential_step_normalize={potential_step_normalize!r}; "
                "falling back to none."
            )
            potential_step_norm_mode = "none"
        potential_step_norm_floor = max(float(potential_step_norm_std_floor), 0.0)

        # Compute this once for the complete batch with the same shared helper
        # used before PRM inference. This is the only trajectory direction used
        # by both the outcome advantage and relative step-budget allocation.
        outcome_active_mask = trainable_response_mask.any(dim=-1)
        relative_outcome_values = self.relative_outcome_fn(
            outcome_rewards.sum(dim=-1),
            group_ids,
            active_mask=outcome_active_mask,
            std_floor=std_floor,
            normalize_by_std=do_norm,
            epsilon=epsilon,
        )
        direction_mode = str(trajectory_direction_mode or "group_relative").lower()
        if direction_mode not in {"group_relative", "absolute_outcome"}:
            self.logger.warning(
                f"Unknown trajectory_direction_mode={trajectory_direction_mode!r}; "
                "falling back to group_relative."
            )
            direction_mode = "group_relative"
        if absolute_outcome_directions is None:
            absolute_direction_values = torch.zeros(
                B, device=device, dtype=step_rewards.dtype
            )
        else:
            absolute_direction_values = absolute_outcome_directions.to(
                device=device, dtype=step_rewards.dtype
            )[:B]

        # Training output and monitoring buffers, all aligned to reward shape
        # (B, L). The monitoring buffers never participate in the PPO loss.
        final_advantages = torch.zeros_like(step_rewards)
        final_step_suffix = torch.zeros_like(step_rewards)
        final_step_suffix_scaled = torch.zeros_like(step_rewards)
        final_step_advantages = torch.zeros_like(step_rewards)
        final_outcome_advantages = torch.zeros_like(step_rewards)
        final_suffix_scales = torch.ones_like(step_rewards)

        # Step-count diagnostics for whether an undiscounted suffix return
        # reverses the local PRM label. These are counts over step endpoints,
        # not tokens, so long textual actions do not dominate the rates.
        local_good_step_count = 0
        local_bad_step_count = 0
        good_step_negative_suffix_count = 0
        bad_step_positive_suffix_count = 0
        budget_stats = BudgetAllocationStats()
        suffix_direction_mismatch_count = 0
        suffix_direction_endpoint_count = 0
        group_outcome_stds = []
        group_std_attenuations = []
        step_level_parsed_count = 0
        step_level_token_backed_count = 0
        potential_step_norm_group_count = 0
        potential_step_norm_value_count = 0
        potential_step_norm_raw_means = []
        potential_step_norm_raw_stds = []
        potential_step_norm_denoms = []
        potential_step_norm_attenuations = []

        negative_good_gate = min(
            max(float(trainer_negative_good_gate), 0.0),
            1.0,
        )
        quality_gate_scale = min(
            max(float(trainer_quality_gate_scale), 0.0),
            1.0,
        )

        unique_groups = torch.unique(group_ids)  # (num_groups,)

        for gid in unique_groups:
            context = build_group_context(
                group_id=gid,
                group_ids=group_ids,
                sequence_mask=sequence_mask,
                trainable_response_mask=trainable_response_mask,
                step_rewards=step_rewards,
                step_ids=step_ids,
                use_sequence_broadcast=use_agentevolver_broadcast,
            )
            indices = context.indices
            G = len(indices)
            g_mask = context.sequence_mask
            g_train_mask = context.trainable_mask
            g_broadcast_mask = context.broadcast_mask
            active_trajectories = context.active_trajectories

            # --- 1. Process outcome rewards (per trajectory) ---
            # Collapse each sparse outcome row to one scalar trajectory score.
            # outcome_rewards[indices]: (G, L) -> g_outcome_vals: (G,).
            g_outcome_vals = outcome_rewards[indices].sum(dim=-1)

            g_outcome_std = relative_outcome_values[indices]
            g_absolute_dirs = absolute_direction_values[indices]
            active_outcomes = g_outcome_vals[active_trajectories]
            if do_norm and active_outcomes.numel() > 1:
                o_std = active_outcomes.std(unbiased=False)
                group_outcome_stds.append(float(o_std.item()))
                if std_floor > 0:
                    o_denom = torch.sqrt(o_std.square() + std_floor ** 2 + epsilon)
                    group_std_attenuations.append(float((o_std / o_denom).item()))
                else:
                    group_std_attenuations.append(1.0)

            # --- 2. Convert local step signals into bounded trajectory budgets ---
            # The calculator's positive/negative endpoint values are treated as
            # labels only. Their original magnitude (normally +/-0.2) does not
            # enter the relative-budget calculation.
            g_step_labels = context.step_labels            # (G, L)
            g_step_map = torch.zeros_like(g_step_labels)   # (G, L)
            lengths = context.lengths
            g_step_ids = context.step_ids                  # (G, L_step)
            # Retain each trajectory's signed process budget for suffix
            # diagnostics later in this group.
            g_net_budgets = torch.zeros(
                G, device=device, dtype=g_step_labels.dtype
            )  # (G,)

            use_delta_budget = (
                step_reward_scheme == "delta_budget"
                and step_deltas is not None
                and step_delta_mask is not None
            )
            use_potential_suffix = (
                step_reward_scheme == "potential_suffix"
                and step_deltas is not None
                and step_delta_mask is not None
            )
            use_step_level_budget = (
                use_potential_suffix
                or
                use_delta_budget
                or (
                    step_reward_scheme in ("relative_budget", "relative_signed_budget")
                    and step_judgements is not None
                    and step_judgement_mask is not None
                )
            )

            if use_step_level_budget:
                # ============================================================
                # Primary relative-budget path: all reward construction and
                # suffix operations happen on the step axis (G, K). Token
                # positions are consulted only once, during final broadcast.
                # ============================================================
                if use_delta_budget or use_potential_suffix:
                    g_raw_deltas = step_deltas[indices].to(
                        device=device, dtype=g_step_labels.dtype
                    )
                    g_delta_confidences = (
                        step_delta_confidences[indices].to(
                            device=device, dtype=g_step_labels.dtype
                        )
                        if step_delta_confidences is not None
                        else torch.ones_like(g_raw_deltas)
                    )
                    if use_potential_suffix:
                        g_effective_deltas = g_raw_deltas.clamp(-1.0, 1.0)
                    else:
                        g_effective_deltas = (
                            g_raw_deltas.clamp(-1.0, 1.0)
                            * g_delta_confidences.clamp(0.0, 1.0)
                        )
                    g_declared_step_mask = step_delta_mask[indices].to(
                        device=device, dtype=torch.bool
                    )
                    K = g_effective_deltas.shape[1]
                    g_judgements = torch.full(
                        (G, K), 1, device=device, dtype=torch.int8
                    )
                    g_judgements[g_effective_deltas > epsilon] = 2
                    g_judgements[g_effective_deltas < -epsilon] = 0
                else:
                    g_judgements = step_judgements[indices].to(device=device)  # (G, K)
                    g_declared_step_mask = step_judgement_mask[indices].to(
                        device=device, dtype=torch.bool
                    )  # (G, K)
                    g_effective_deltas = None
                    K = g_judgements.shape[1]
                # A parsed step can receive budget only if at least one
                # trainable action token carries that step id. Otherwise its
                # allocation could never be broadcast and the effective token
                # budget would silently shrink.
                g_token_backed_step_mask = token_backed_step_mask(
                    step_ids=g_step_ids,
                    broadcast_mask=g_broadcast_mask,
                    step_count=K,
                )
                active_step_mask = active_trajectories.unsqueeze(1)
                g_parsed_step_mask = (
                    g_declared_step_mask
                    & (g_judgements >= 0)
                    & g_token_backed_step_mask
                    & active_step_mask
                )
                parsed_declared_mask = (
                    g_declared_step_mask
                    & (g_judgements >= 0)
                    & active_step_mask
                )
                step_level_parsed_count += int(parsed_declared_mask.sum().item())
                step_level_token_backed_count += int(g_parsed_step_mask.sum().item())
                g_step_rewards_by_step = torch.zeros(
                    (G, K), device=device, dtype=g_step_labels.dtype
                )

                if use_potential_suffix:
                    potential_values = torch.where(
                        g_parsed_step_mask,
                        g_effective_deltas,
                        torch.zeros_like(g_effective_deltas),
                    )
                    potential_result = self.potential_suffix_strategy.compute(
                        step_rewards_by_step=potential_values,
                        parsed_step_mask=g_parsed_step_mask,
                        step_ids=g_step_ids,
                        broadcast_mask=g_broadcast_mask,
                        outcome_advantages=g_outcome_std,
                        format_sparse=(
                            step_format_penalty[indices]
                            if step_format_penalty is not None
                            else None
                        ),
                        alpha=alpha,
                        format_alpha=format_alpha,
                        normalize_mode=potential_step_norm_mode,
                        normalize_std_floor=potential_step_norm_floor,
                        do_norm=do_norm,
                        epsilon=epsilon,
                    )
                    budget_stats.allocated_l1_budgets.extend(
                        potential_result.allocated_l1_budgets
                    )
                    budget_stats.allocated_trajectory_count += (
                        potential_result.allocated_trajectory_count
                    )
                    potential_step_norm_group_count += (
                        potential_result.norm_group_count
                    )
                    potential_step_norm_value_count += (
                        potential_result.norm_value_count
                    )
                    potential_step_norm_raw_means.extend(
                        potential_result.norm_raw_means
                    )
                    potential_step_norm_raw_stds.extend(
                        potential_result.norm_raw_stds
                    )
                    potential_step_norm_denoms.extend(
                        potential_result.norm_denoms
                    )
                    potential_step_norm_attenuations.extend(
                        potential_result.norm_attenuations
                    )
                    local_good_step_count += (
                        potential_result.positive_step_count
                    )
                    local_bad_step_count += (
                        potential_result.negative_step_count
                    )
                    good_step_negative_suffix_count += (
                        potential_result.positive_negative_suffix_count
                    )
                    bad_step_positive_suffix_count += (
                        potential_result.negative_positive_suffix_count
                    )
                    final_advantages[indices] = potential_result.advantages
                    final_step_suffix[indices] = potential_result.step_suffix
                    final_step_suffix_scaled[indices] = (
                        potential_result.step_suffix
                    )
                    final_step_advantages[indices] = (
                        potential_result.step_advantages
                    )
                    final_outcome_advantages[indices] = (
                        potential_result.outcome_advantages
                    )
                    continue
                allocation = self.relative_budget_strategy.allocate_group(
                    judgements=g_judgements,
                    valid_mask=g_parsed_step_mask,
                    relative_advantages=g_outcome_std,
                    absolute_directions=g_absolute_dirs,
                    config=BudgetAllocationConfig(
                        budget=max(float(step_reward_budget), 0.0),
                        kappa=max(float(relative_gate_kappa), epsilon),
                        inconsistent_weight=min(
                            max(float(inconsistent_step_weight), 0.0),
                            1.0,
                        ),
                        neutral_weight=min(
                            max(float(neutral_step_weight), 0.0),
                            1.0,
                        ),
                        signed_budget=step_reward_scheme
                        in ("relative_signed_budget", "delta_budget"),
                        direction_mode=direction_mode,
                        epsilon=epsilon,
                        min_decisive_steps=max(int(min_decisive_steps), 0),
                        min_decisive_ratio=min(
                            max(float(min_decisive_step_ratio), 0.0),
                            1.0,
                        ),
                        low_decisive_scale=min(
                            max(float(low_decisive_budget_scale), 0.0),
                            1.0,
                        ),
                        neutral_only_scale=min(
                            max(float(neutral_only_budget_scale), 0.0),
                            1.0,
                        ),
                        quality_gate_enabled=trainer_quality_gate_enabled,
                        negative_good_gate=negative_good_gate,
                        quality_gate_scale=quality_gate_scale,
                    ),
                    stats=budget_stats,
                    deltas=g_effective_deltas if use_delta_budget else None,
                )
                g_step_rewards_by_step = allocation.rewards
                g_net_budgets = allocation.net_budgets

                # Step-level suffix: (G, K). Missing judgments contribute zero
                # locally but earlier steps still receive later parsed rewards.
                g_step_suffix_by_step = torch.flip(
                    torch.cumsum(
                        torch.flip(g_step_rewards_by_step, dims=[1]),
                        dim=1,
                    ),
                    dims=[1],
                )

                # Preserve the optional format reward without returning to a
                # token-level suffix. Read one sparse format endpoint per step,
                # normalize endpoint values as before, then suffix on K.
                g_format_by_step = torch.zeros_like(g_step_rewards_by_step)
                if step_format_penalty is not None and format_alpha > 0:
                    g_format_sparse = step_format_penalty[indices]
                    for i in range(G):
                        valid_len = int(lengths[i].item())
                        for sid in range(K):
                            step_token_mask = (
                                (g_step_ids[i, :valid_len] == sid)
                                & g_broadcast_mask[i, :valid_len]
                            )
                            positions = torch.where(step_token_mask)[0]
                            if len(positions) > 0:
                                end_idx = positions[-1]
                                g_format_by_step[i, sid] = g_format_sparse[i, end_idx]
                    if do_norm:
                        valid_format = g_format_by_step != 0
                        if valid_format.any():
                            values = g_format_by_step[valid_format]
                            if values.numel() > 1:
                                g_format_by_step[valid_format] = (
                                    values - values.mean()
                                ) / (values.std(unbiased=False) + epsilon)
                            else:
                                g_format_by_step[valid_format] = 0
                g_format_suffix_by_step = torch.flip(
                    torch.cumsum(
                        torch.flip(g_format_by_step, dims=[1]),
                        dim=1,
                    ),
                    dims=[1],
                )

                # Outcome is trajectory-level and therefore applies equally to
                # every action step. Only this final step advantage is broadcast
                # to response tokens.
                g_total_adv_by_step = (
                    g_outcome_std.unsqueeze(1)
                    + alpha * g_step_suffix_by_step
                    + format_alpha * g_format_suffix_by_step
                )  # (G, K)

                token_advantages = torch.zeros_like(g_step_labels)  # (G, L)
                for i in range(G):
                    valid_len = int(lengths[i].item())
                    if valid_len <= 0:
                        continue
                    global_idx = int(indices[i].item())
                    for sid in range(K):
                        step_token_mask = (
                            (g_step_ids[i, :valid_len] == sid)
                            & g_broadcast_mask[i, :valid_len]
                        )
                        if not step_token_mask.any():
                            continue

                        total_adv = g_total_adv_by_step[i, sid]
                        step_suffix = g_step_suffix_by_step[i, sid]
                        token_advantages[i, :valid_len][step_token_mask] = total_adv
                        final_step_suffix[global_idx, :valid_len][
                            step_token_mask
                        ] = step_suffix
                        final_step_suffix_scaled[global_idx, :valid_len][
                            step_token_mask
                        ] = step_suffix
                        final_step_advantages[global_idx, :valid_len][
                            step_token_mask
                        ] = alpha * step_suffix
                        final_outcome_advantages[global_idx, :valid_len][
                            step_token_mask
                        ] = g_outcome_std[i]

                        judgement = int(g_judgements[i, sid].item())
                        if judgement == 2:
                            local_good_step_count += 1
                            if step_suffix < 0:
                                good_step_negative_suffix_count += 1
                        elif judgement == 0:
                            local_bad_step_count += 1
                            if step_suffix > 0:
                                bad_step_positive_suffix_count += 1

                        trajectory_net_budget = g_net_budgets[i]
                        if trajectory_net_budget.abs() > epsilon:
                            suffix_direction_endpoint_count += 1
                            if step_suffix * trajectory_net_budget < -epsilon:
                                suffix_direction_mismatch_count += 1

                final_advantages[indices] = (
                    token_advantages * g_broadcast_mask
                )
                # The group is complete. Skip the legacy token-endpoint path.
                continue

            if step_reward_scheme in ("relative_budget", "relative_signed_budget"):
                legacy_judgements = (
                    step_judgements[indices]
                    if step_judgements is not None
                    else None
                )
                allocation = self.legacy_sparse_budget_strategy.allocate_group(
                    labels=g_step_labels,
                    sequence_mask=g_mask,
                    trainable_mask=g_train_mask,
                    lengths=lengths,
                    active_trajectories=active_trajectories,
                    relative_advantages=g_outcome_std,
                    absolute_directions=g_absolute_dirs,
                    judgements=legacy_judgements,
                    config=BudgetAllocationConfig(
                        budget=max(float(step_reward_budget), 0.0),
                        kappa=max(float(relative_gate_kappa), epsilon),
                        inconsistent_weight=min(
                            max(float(inconsistent_step_weight), 0.0),
                            1.0,
                        ),
                        neutral_weight=min(
                            max(float(neutral_step_weight), 0.0),
                            1.0,
                        ),
                        signed_budget=(
                            step_reward_scheme == "relative_signed_budget"
                        ),
                        direction_mode=direction_mode,
                        epsilon=epsilon,
                        quality_gate_enabled=trainer_quality_gate_enabled,
                        negative_good_gate=negative_good_gate,
                        quality_gate_scale=quality_gate_scale,
                        track_density=False,
                    ),
                    stats=budget_stats,
                )
                g_step_map = allocation.rewards
                g_net_budgets = allocation.net_budgets
            elif do_norm:
                # Only normalize real sparse step endpoints. Padding and the intentional zeros between endpoints must not enter statistics.
                # Therefore GOOD and BAD rewards must both be non-zero.
                g_step_map = g_step_labels.clone()
                valid_value_mask = (g_step_map != 0) & g_mask & g_train_mask  # (G, L)

                if valid_value_mask.any():
                    vals = g_step_map[valid_value_mask]  # (num_step_endpoints,)
                    if len(vals) > 1:
                        s_mean = vals.mean()
                        s_std = vals.std(unbiased=False) + epsilon
                        # Write normalized values back only at step endpoints.
                        g_step_map[valid_value_mask] = (g_step_map[valid_value_mask] - s_mean) / s_std
                    else:
                        g_step_map[valid_value_mask] = g_step_map[valid_value_mask] - vals.mean()

            else:
                g_step_map = g_step_labels.clone()

            # --- 2.1 Step-only suffix monitoring / legacy RMS control ---
            # g_step_suffix_raw keeps suffix sums at response positions:
            #   S[t] = sum_{u=t}^{valid_len-1} normalized_step_reward[u].
            # Because rewards are sparse, the meaningful value for a step is S at that step's final token.
            suffix_scale = torch.tensor(1.0, device=device, dtype=g_step_map.dtype)
            g_step_suffix_raw = torch.zeros_like(g_step_map)        # (G, L)
            g_step_token_suffix_raw = torch.zeros_like(g_step_map)  # (G, L)
            try:
                for i in range(G):
                    valid_len = lengths[i].item()
                    if valid_len <= 0:
                        continue

                    traj_step_r = g_step_map[i, :valid_len]  # (valid_len,)
                    g_step_suffix_raw[i, :valid_len] = torch.flip(
                        torch.cumsum(torch.flip(traj_step_r, dims=[0]), dim=0),
                        dims=[0],
                    )

                    # Broadcast each step-end suffix value to trainable action
                    # tokens belonging to that step.  If step_ids accidentally
                    # cover env/user observation tokens, response_loss_mask
                    # removes them here.
                    curr_step_ids = g_step_ids[i, :valid_len]  # (valid_len,)
                    valid_steps = torch.unique(curr_step_ids)
                    valid_steps = valid_steps[valid_steps >= 0]
                    for sid in valid_steps:
                        step_mask_slice = (
                            (curr_step_ids == sid) & g_train_mask[i, :valid_len]
                        )  # (valid_len,)
                        step_indices = torch.where(step_mask_slice)[0]  # (step_token_count,)
                        if len(step_indices) == 0:
                            continue
                        end_idx = step_indices[-1]
                        g_step_token_suffix_raw[i, :valid_len][step_mask_slice] = (
                            g_step_suffix_raw[i, end_idx]
                        )

                # step_ids may be padded beyond L, so align it before combining
                # masks. suffix_values contains every valid step token in group.
                group_step_token_mask = (
                    g_mask & g_train_mask & (g_step_ids[:, :L] >= 0)
                )  # (G, L)
                suffix_values = g_step_token_suffix_raw[group_step_token_mask]  # (N_step_tokens,)
                # relative_budget has an explicit per-trajectory bound. Applying
                # a group RMS scale here would make its effective budget vary by
                # group again, so RMS remains available only for legacy mode.
                if (
                    step_reward_scheme not in ("relative_budget", "relative_signed_budget")
                    and suffix_rms_control
                    and suffix_values.numel() > 0
                ):
                    target = max(float(suffix_rms_target), epsilon)
                    suffix_rms = torch.sqrt(suffix_values.float().square().mean())
                    # One scalar for the whole group:
                    #   scale = target / sqrt(raw_rms^2 + target^2)
                    # The scaled RMS approaches target smoothly from below.
                    suffix_scale = target / torch.sqrt(suffix_rms.square() + target ** 2)
                    suffix_scale = suffix_scale.to(dtype=g_step_map.dtype)
            except Exception as e:
                self.logger.warning(
                    "Failed to apply suffix RMS control; continuing with "
                    f"suffix_scale=1. Error: {e}"
                )
                suffix_scale = torch.tensor(1.0, device=device, dtype=g_step_map.dtype)

            # Scaling sparse rewards before suffix sum is equivalent to scaling
            # the suffix result because suffix sum is a linear operation.
            g_step_map_scaled = g_step_map * suffix_scale  # (G, L)

            # --- 2.5. Process format rewards (per step) ---
            if step_format_penalty is not None and format_alpha > 0:
                g_format_map = step_format_penalty[indices].clone()  # (G, L)
                if do_norm:
                    valid_format_mask = (g_format_map != 0) & g_mask & g_train_mask  # (G, L)
                    if valid_format_mask.any():
                        f_vals = g_format_map[valid_format_mask]  # (num_format_endpoints,)
                        if len(f_vals) > 1:
                            f_mean = f_vals.mean()
                            f_std = f_vals.std(unbiased=False) + epsilon
                            g_format_map[valid_format_mask] = (g_format_map[valid_format_mask] - f_mean) / f_std
                        else:
                            g_format_map[valid_format_mask] = g_format_map[valid_format_mask] - f_vals.mean()

                # Sparse reward map before outcome injection: (G, L).
                combined_rewards = g_step_map_scaled * alpha + g_format_map * format_alpha
            else:
                combined_rewards = g_step_map_scaled * alpha  # (G, L)

            # --- 3. Inject one normalized outcome reward per trajectory ---
            for i, local_idx in enumerate(indices):
                if not active_trajectories[i]:
                    continue
                # Prefer the original sparse outcome position. For a zero
                # outcome, fall back to the final valid response token.
                end_pos = (outcome_rewards[local_idx] != 0).nonzero()
                if len(end_pos) > 0:
                    last_idx = end_pos[-1].item()
                else:
                    last_idx = max(0, lengths[i].item() - 1)

                # Adding outcome at the end makes it propagate to all earlier
                # steps through the suffix sum below.
                combined_rewards[i, last_idx] += g_outcome_std[i]

            # --- 4. Suffix sum ---
            g_advantages = torch.zeros_like(combined_rewards)  # (G, L)

            for i in range(G):
                valid_len = lengths[i].item()
                if valid_len <= 0: continue

                # Ignore padding. traj_adv[t] is the return from token t to the
                # end, but only values at step endpoints are used below.
                traj_r = combined_rewards[i, :valid_len]  # (valid_len,)
                traj_adv = torch.flip(torch.cumsum(torch.flip(traj_r, dims=[0]), dim=0), dims=[0])
                g_advantages[i, :valid_len] = traj_adv

            g_step_suffix_scaled = g_step_suffix_raw * suffix_scale  # (G, L)

            # --- 5. Broadcast step-end advantages to step tokens ---
            token_advantages = torch.zeros_like(g_advantages)  # (G, L)

            for i in range(G):
                valid_len = lengths[i].item()
                if valid_len <= 0: continue
                global_idx = int(indices[i].item())

                curr_step_ids = g_step_ids[i, :valid_len]  # (valid_len,)
                curr_advs = g_advantages[i, :valid_len]    # (valid_len,)

                # -1 marks non-step/padding positions.  Some tokenizer-derived
                # step_ids can still cover env/user observation tokens, so the
                # trainable response mask is also required.
                unique_steps = torch.unique(curr_step_ids)
                valid_steps = unique_steps[unique_steps >= 0]

                for sid in valid_steps:
                    step_mask_slice = (
                        (curr_step_ids == sid) & g_train_mask[i, :valid_len]
                    )  # (valid_len,)

                    # Use the return at the step's final token, then assign the
                    # same scalar to every token in that step.
                    step_indices = torch.where(step_mask_slice)[0]
                    if len(step_indices) > 0:
                        end_idx = step_indices[-1]
                        adv_val = curr_advs[end_idx]

                        token_advantages[i, :valid_len][step_mask_slice] = adv_val

                        # Fill monitoring buffers using the same token mask as
                        # the actual PPO advantage, so their RMS is comparable.
                        step_suffix_raw_val = g_step_suffix_raw[i, end_idx]
                        step_suffix_scaled_val = g_step_suffix_scaled[i, end_idx]
                        local_step_reward = g_step_labels[i, end_idx]
                        if local_step_reward > 0:
                            local_good_step_count += 1
                            if step_suffix_scaled_val < 0:
                                good_step_negative_suffix_count += 1
                        elif local_step_reward < 0:
                            local_bad_step_count += 1
                            if step_suffix_scaled_val > 0:
                                bad_step_positive_suffix_count += 1
                        # Under direction-consistent allocation every suffix
                        # should preserve the trajectory's net process-reward
                        # direction. Unlike GOOD/BAD-vs-suffix diagnostics,
                        # this remains meaningful for both positive and
                        # negative trajectories.
                        trajectory_net_budget = g_net_budgets[i]
                        if trajectory_net_budget.abs() > epsilon:
                            suffix_direction_endpoint_count += 1
                            if (
                                step_suffix_scaled_val * trajectory_net_budget
                            ) < -epsilon:
                                suffix_direction_mismatch_count += 1
                        final_step_suffix[global_idx, :valid_len][step_mask_slice] = step_suffix_raw_val
                        final_step_suffix_scaled[global_idx, :valid_len][step_mask_slice] = step_suffix_scaled_val
                        final_step_advantages[global_idx, :valid_len][step_mask_slice] = alpha * step_suffix_scaled_val
                        final_outcome_advantages[global_idx, :valid_len][step_mask_slice] = g_outcome_std[i]
                        final_suffix_scales[global_idx, :valid_len][step_mask_slice] = suffix_scale

            # Scatter this group back into the batch-level output: (B, L).
            final_advantages[indices] = token_advantages * trainable_response_mask[indices]

        visa_metrics = VisaDiagnosticsCollector.build(
            VisaDiagnosticsSnapshot(
                step_ids=step_ids,
                response_mask=response_mask,
                sequence_mask=sequence_mask,
                trainable_response_mask=trainable_response_mask,
                final_step_suffix=final_step_suffix,
                final_step_suffix_scaled=final_step_suffix_scaled,
                final_step_advantages=final_step_advantages,
                final_outcome_advantages=final_outcome_advantages,
                final_suffix_scales=final_suffix_scales,
                use_agentevolver_broadcast=use_agentevolver_broadcast,
                direction_mode=direction_mode,
                step_reward_scheme=step_reward_scheme,
                step_judgements=step_judgements,
                step_judgement_mask=step_judgement_mask,
                step_deltas=step_deltas,
                step_delta_mask=step_delta_mask,
                potential_step_norm_mode=potential_step_norm_mode,
                potential_step_norm_floor=potential_step_norm_floor,
                epsilon=epsilon,
                local_good_step_count=local_good_step_count,
                local_bad_step_count=local_bad_step_count,
                good_step_negative_suffix_count=good_step_negative_suffix_count,
                bad_step_positive_suffix_count=bad_step_positive_suffix_count,
                relative_confidences=budget_stats.relative_confidences,
                relative_net_budgets=budget_stats.relative_net_budgets,
                allocated_l1_budgets=budget_stats.allocated_l1_budgets,
                allocation_sum_errors=budget_stats.allocation_sum_errors,
                homogeneous_allocation_count=(
                    budget_stats.homogeneous_allocation_count
                ),
                allocated_trajectory_count=(
                    budget_stats.allocated_trajectory_count
                ),
                inconsistent_endpoint_count=(
                    budget_stats.inconsistent_endpoint_count
                ),
                allocated_endpoint_count=budget_stats.allocated_endpoint_count,
                inconsistent_allocation_mass=(
                    budget_stats.inconsistent_allocation_mass
                ),
                total_allocation_mass=budget_stats.total_allocation_mass,
                suffix_direction_mismatch_count=suffix_direction_mismatch_count,
                suffix_direction_endpoint_count=suffix_direction_endpoint_count,
                group_outcome_stds=group_outcome_stds,
                group_std_attenuations=group_std_attenuations,
                step_level_parsed_count=step_level_parsed_count,
                step_level_token_backed_count=step_level_token_backed_count,
                decisive_ratios=budget_stats.decisive_ratios,
                effective_budget_scales=budget_stats.effective_budget_scales,
                low_decisive_allocation_count=(
                    budget_stats.low_decisive_allocation_count
                ),
                neutral_only_allocation_count=(
                    budget_stats.neutral_only_allocation_count
                ),
                trainer_quality_checked_count=(
                    budget_stats.trainer_quality_checked_count
                ),
                trainer_quality_gated_count=(
                    budget_stats.trainer_quality_gated_count
                ),
                direction_sign_compared_count=(
                    budget_stats.direction_sign_compared_count
                ),
                direction_sign_mismatch_count=(
                    budget_stats.direction_sign_mismatch_count
                ),
                absolute_positive_direction_count=(
                    budget_stats.absolute_positive_direction_count
                ),
                absolute_negative_direction_count=(
                    budget_stats.absolute_negative_direction_count
                ),
                relative_positive_absolute_negative_count=(
                    budget_stats.relative_positive_absolute_negative_count
                ),
                relative_negative_absolute_positive_count=(
                    budget_stats.relative_negative_absolute_positive_count
                ),
                potential_step_norm_group_count=potential_step_norm_group_count,
                potential_step_norm_value_count=potential_step_norm_value_count,
                potential_step_norm_raw_means=potential_step_norm_raw_means,
                potential_step_norm_raw_stds=potential_step_norm_raw_stds,
                potential_step_norm_denoms=potential_step_norm_denoms,
                potential_step_norm_attenuations=(
                    potential_step_norm_attenuations
                ),
            ),
            self.logger,
        )
        return final_advantages, visa_metrics
