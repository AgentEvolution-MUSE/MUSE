"""Replay-aware trajectory group preparation for Trainer input."""

from __future__ import annotations

import random
from typing import Iterable, Mapping, Protocol, Sequence

from muse.model_weight_trainer.replay_policy import (
    REPLAY_SCHEMA_VERSION,
    replay_semantic_identity_matches,
)
from muse.model_weight_trainer.sample_cloning import clone_result_with_zero_loss
from muse.model_weight_trainer.sample_integrity import validate_result_samples
from muse.utils import balance_and_pad_batch, get_result_traj_semantic_fingerprint


Trajectory = dict[str, object]
TrajectoryGroups = dict[str, list[Trajectory]]


class ReplayStorePort(Protocol):
    def update(self, results: TrajectoryGroups, iteration: int) -> dict[str, int]:
        ...

    def build_pool(self) -> TrajectoryGroups:
        ...

    def remove_tasks(self, task_ids: Iterable[str]) -> dict[str, object]:
        ...

    def restore_tasks(self, snapshot: object) -> dict[str, int]:
        ...


class BatchBuilderLogger(Protocol):
    def info(self, message: str, *args: object, **kwargs: object) -> None:
        ...

    def debug(self, message: str, *args: object, **kwargs: object) -> None:
        ...


class TrainingBatchBuilder:
    """Prepare fresh/replay trajectory groups without owning Trainer runtime."""

    def __init__(
        self,
        *,
        config: Mapping[str, object],
        replay_store: ReplayStorePort,
        logger: BatchBuilderLogger,
    ) -> None:
        raw_training = config.get("training", {})
        self.training_config = (
            dict(raw_training) if isinstance(raw_training, Mapping) else {}
        )
        self.replay_store = replay_store
        self.logger = logger

    def update_replay_buffer(
        self,
        rollout_results: TrajectoryGroups,
        current_evo_iter: int,
    ) -> None:
        stats = self.replay_store.update(rollout_results, current_evo_iter)
        self.logger.info(
            f"💑 [Replay] Added: {stats['added']} | "
            f"Duplicates Ignored: {stats['duplicates']} | "
            f"Invalid training excluded: {stats.get('invalid_training', 0)} | "
            f"Pruned (Top-K): {stats['top_k_pruned']} | "
            f"Pruned (Global Capacity): {stats['global_pruned']} | "
            f"Tasks stored: {stats['tasks']} | Total stored: {stats['samples']}"
        )

    def remove_replay_tasks(self, task_ids: Iterable[str]) -> dict[str, object]:
        return self.replay_store.remove_tasks(task_ids)

    def restore_replay_tasks(self, snapshot: object) -> dict[str, int]:
        return self.replay_store.restore_tasks(snapshot)

    @staticmethod
    def make_zero_loss_replay(result: Trajectory) -> Trajectory:
        dummy = clone_result_with_zero_loss(result, marker="replay_zero_loss")
        dummy["is_replay"] = True
        return dummy

    @staticmethod
    def select_contrasting_replay(
        candidates: Sequence[Trajectory],
        max_real: int,
        min_score_range: float,
    ) -> list[Trajectory]:
        if max_real < 2 or len(candidates) < 2:
            return []
        ordered = sorted(
            candidates,
            key=lambda item: float(item.get("score", 0.0)),
            reverse=True,
        )
        if (
            float(ordered[0].get("score", 0.0))
            - float(ordered[-1].get("score", 0.0))
            < min_score_range
        ):
            return []
        selected = [ordered[0], ordered[-1]]
        selected.extend(ordered[1:-1][: max_real - 2])
        return selected[:max_real]

    def prepare_mixed_dataset(
        self,
        rollout_results: TrajectoryGroups,
        *,
        current_evo_iter: int,
        training_epoch: int,
        balanced: bool = True,
    ) -> TrajectoryGroups:
        if not rollout_results:
            return rollout_results

        for items in rollout_results.values():
            for item in items:
                if item.get("training_sample"):
                    validate_result_samples(item)

        fresh = {task_id: list(items) for task_id, items in rollout_results.items()}
        mixed = {task_id: list(items) for task_id, items in rollout_results.items()}
        cfg = self.training_config
        total_tasks = len(rollout_results)
        rollout_num = int(cfg.get("rollout_num", 8))
        group_size = int(cfg.get("group_size", 8))
        replay_ratio = float(cfg.get("replay_ratio", 0.2))
        min_score_range = float(cfg.get("min_group_score_range", 1e-6))
        replay_score_range = float(cfg.get("min_replay_score_range", 0.1))
        configured_non_current_ratio = float(
            cfg.get("non_current_replay_ratio", 0.1)
        )
        non_current_ratio = max(
            0.0, min(configured_non_current_ratio, replay_ratio / 2.0)
        )
        max_current_replay = int(cfg.get("max_current_replay_per_group", 4))
        max_per_task = int(cfg.get("max_replay_per_task", 4))
        replay_n = int(total_tasks * rollout_num * replay_ratio)

        non_current_groups: TrajectoryGroups = {}
        current_replay_count = 0
        non_current_real_count = 0
        non_current_zero_groups = 0
        if current_evo_iter > 0 and training_epoch > 0 and replay_n > 0:
            replay_pool = self.replay_store.build_pool()
            current_task_ids = set(mixed)
            non_current_group_cap = min(
                int(total_tasks * non_current_ratio),
                replay_n // max(1, group_size),
            )
            non_current_real_budget = replay_n // 2
            non_current_task_ids = [
                task_id for task_id in replay_pool if task_id not in current_task_ids
            ]
            random.shuffle(non_current_task_ids)
            valid_non_current: list[tuple[str, list[Trajectory]]] = []
            invalid_non_current: list[tuple[str, Trajectory]] = []
            for task_id in non_current_task_ids:
                candidates = replay_pool[task_id]
                selected = self.select_contrasting_replay(
                    candidates,
                    max_real=min(max_per_task, group_size),
                    min_score_range=replay_score_range,
                )
                if selected:
                    valid_non_current.append((task_id, selected))
                elif candidates:
                    invalid_non_current.append((task_id, candidates[0]))

            selected_non_current = (
                list(valid_non_current) + list(invalid_non_current)
            )[:non_current_group_cap]
            for task_id, selected_or_template in selected_non_current:
                if isinstance(selected_or_template, list):
                    remaining = non_current_real_budget - non_current_real_count
                    real_group = selected_or_template[: max(0, remaining)]
                    if len(real_group) < 2:
                        template = selected_or_template[0]
                        replay_group = [
                            self.make_zero_loss_replay(template)
                            for _ in range(group_size)
                        ]
                        non_current_zero_groups += 1
                    else:
                        replay_group = list(real_group)
                        non_current_real_count += len(real_group)
                        template = real_group[0]
                        replay_group.extend(
                            self.make_zero_loss_replay(template)
                            for _ in range(group_size - len(replay_group))
                        )
                else:
                    replay_group = [
                        self.make_zero_loss_replay(selected_or_template)
                        for _ in range(group_size)
                    ]
                    non_current_zero_groups += 1
                non_current_groups[task_id] = replay_group[:group_size]

            remaining_budget = max(0, replay_n - non_current_real_count)
            current_candidates = [
                task_id for task_id in current_task_ids if replay_pool.get(task_id)
            ]
            random.shuffle(current_candidates)
            for task_id in current_candidates:
                if remaining_budget <= 0:
                    break
                current_hashes = {
                    get_result_traj_semantic_fingerprint(item)
                    for item in mixed[task_id]
                }
                current_record = next(
                    (
                        item
                        for item in fresh.get(task_id, [])
                        if item.get("task_id") == task_id
                    ),
                    {},
                )
                current_record = {
                    **current_record,
                    "replay_schema_version": REPLAY_SCHEMA_VERSION,
                }
                historical = [
                    item
                    for item in replay_pool[task_id]
                    if replay_semantic_identity_matches(
                        task_id, item, current_record
                    )
                    and get_result_traj_semantic_fingerprint(item)
                    not in current_hashes
                ]
                per_group_limit = min(
                    max_current_replay,
                    max_per_task,
                    group_size // 2,
                    remaining_budget,
                )
                selected = historical[:per_group_limit]
                if selected:
                    mixed[task_id].extend(selected)
                    current_replay_count += len(selected)
                    remaining_budget -= len(selected)

            self.logger.info(
                f"♻️  [Replay] Budget={replay_n} | current={current_replay_count} | "
                f"non-current-real={non_current_real_count} | "
                f"non-current-groups={len(non_current_groups)}/{non_current_group_cap} | "
                f"zero-loss-groups={non_current_zero_groups}"
            )

        trainable = (
            balance_and_pad_batch(
                mixed,
                target_size=group_size,
                mode="neural",
                min_score_range=min_score_range,
                zero_loss_padding=True,
            )
            if balanced
            else mixed
        )
        trainable.update(non_current_groups)
        self.logger.info(f"💾 [Replay] Updating buffer with new trajectories...")
        self.update_replay_buffer(fresh, current_evo_iter)
        sample_count = sum(len(items) for items in trainable.values())
        self.logger.debug(f"Total Trainable Samples: {sample_count}")
        return trainable
