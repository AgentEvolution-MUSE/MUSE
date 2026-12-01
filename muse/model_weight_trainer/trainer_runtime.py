"""Trainer-local batch preparation without owning VERL workers."""

from __future__ import annotations

import math
from typing import Callable, MutableMapping, Optional, Protocol, Union

import torch


class FitBatch(Protocol):
    batch: MutableMapping[str, torch.Tensor]
    non_tensor_batch: MutableMapping[str, object]

    def __len__(self) -> int:
        ...

    def __getitem__(self, index: Union[slice, list[int]]) -> "FitBatch":
        ...


class FitBatchLogger(Protocol):
    def warning(self, message: str, *args: object, **kwargs: object) -> None:
        ...

    def error(self, message: str, *args: object, **kwargs: object) -> None:
        ...


ResponseMaskFunction = Callable[[FitBatch], torch.Tensor]


def summarize_attention_lengths(
    attention_mask: torch.Tensor,
) -> dict[str, int]:
    """Summarize real token counts without transferring the full batch."""
    if attention_mask.ndim != 2:
        raise ValueError("attention_mask must be a rank-2 tensor")
    lengths = attention_mask.detach().sum(dim=-1).to("cpu", dtype=torch.long)
    if lengths.numel() == 0:
        return {
            "samples": 0,
            "min": 0,
            "p50": 0,
            "p95": 0,
            "max": 0,
            "padded_width": int(attention_mask.shape[-1]),
        }
    ordered = torch.sort(lengths).values

    def nearest_rank(fraction: float) -> int:
        rank = max(1, math.ceil(fraction * len(ordered)))
        return int(ordered[rank - 1].item())

    return {
        "samples": int(len(ordered)),
        "min": int(ordered[0].item()),
        "p50": nearest_rank(0.50),
        "p95": nearest_rank(0.95),
        "max": int(ordered[-1].item()),
        "padded_width": int(attention_mask.shape[-1]),
    }


class FitBatchPreparer:
    """Enforce complete unique GRPO groups and trainable response masks."""

    def __init__(
        self,
        *,
        rollout_num: int,
        response_mask_fn: ResponseMaskFunction,
        logger: FitBatchLogger,
    ) -> None:
        self.rollout_num = rollout_num
        self.response_mask_fn = response_mask_fn
        self.logger = logger

    def prepare(
        self,
        dataset: FitBatch,
        *,
        batch_id: int,
        start_idx: int,
        end_idx: int,
    ) -> Optional[FitBatch]:
        try:
            mini_batch = dataset[start_idx:end_idx]
        except Exception as error:
            self.logger.error(
                f"Slicing error {start_idx}:{end_idx}: {error}"
            )
            return None

        current_size = len(mini_batch)
        if current_size % self.rollout_num != 0:
            valid_length = (
                current_size // self.rollout_num
            ) * self.rollout_num
            if valid_length == 0:
                return None
            mini_batch = mini_batch[:valid_length]
        if len(mini_batch) == 0:
            return None

        group_ids = mini_batch.batch.get("group_ids")
        task_ids = mini_batch.non_tensor_batch.get("task_ids")
        if group_ids is None:
            self.logger.warning(
                f"Skipping batch {batch_id}: group_ids are missing."
            )
            return None

        keep_indices: list[int] = []
        seen_group_ids: set[int] = set()
        for group_start in range(0, len(mini_batch), self.rollout_num):
            group_end = group_start + self.rollout_num
            block_group_ids = group_ids[group_start:group_end]
            unique_group_ids = torch.unique(block_group_ids)
            group_id_ok = unique_group_ids.numel() == 1
            block_task_ids = None
            task_id_ok = True
            if task_ids is not None:
                block_task_ids = task_ids[group_start:group_end]
                task_id_ok = len(set(block_task_ids.tolist())) == 1
            group_id = (
                int(unique_group_ids[0].item()) if group_id_ok else None
            )
            duplicate_group = (
                group_id_ok and group_id in seen_group_ids
            )
            if group_id_ok and task_id_ok and not duplicate_group:
                keep_indices.extend(range(group_start, group_end))
                seen_group_ids.add(group_id)
                continue
            self.logger.warning(
                "Dropping malformed GRPO group: "
                f"batch={batch_id}, offset={group_start}, "
                f"group_ids={block_group_ids.detach().cpu().tolist()}, "
                "task_ids="
                f"{block_task_ids.tolist() if block_task_ids is not None else None}, "
                f"duplicate_group={duplicate_group}"
            )

        if len(keep_indices) != len(mini_batch):
            mini_batch = mini_batch[keep_indices]
        if len(mini_batch) == 0:
            self.logger.warning(
                f"Skipping batch {batch_id}: no complete GRPO groups remain."
            )
            return None

        if "response_mask" not in mini_batch.batch:
            mini_batch.batch["response_mask"] = self.response_mask_fn(
                mini_batch
            )
        if "sequence_response_mask" not in mini_batch.batch:
            mini_batch.batch["sequence_response_mask"] = mini_batch.batch[
                "response_mask"
            ].clone()

        response_length = mini_batch.batch["responses"].shape[-1]
        if response_length > 0 and "loss_mask" in mini_batch.batch:
            response_loss_mask = mini_batch.batch["loss_mask"][
                :, -response_length:
            ]
            mini_batch.batch["response_mask"] = (
                mini_batch.batch["response_mask"].bool()
                & response_loss_mask.bool()
            ).to(mini_batch.batch["response_mask"].dtype)

        if mini_batch.batch["response_mask"].sum().item() == 0:
            self.logger.warning(
                f"Skipping batch {batch_id}: all trajectories are zero-loss dummies."
            )
            return None
        return mini_batch
