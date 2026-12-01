"""Single-pass tensor assembly for ragged MUSE rollout samples."""

from __future__ import annotations

from typing import Any, Sequence

import torch


def collate_sample_tensors(
    samples: Sequence[Any],
    *,
    step_ids: Sequence[Sequence[int]],
    pad_token_id: int,
    max_prompt_len: int,
    max_response_len: int,
) -> dict[str, torch.Tensor]:
    if not samples:
        raise ValueError("samples must not be empty")
    if len(samples) != len(step_ids):
        raise ValueError("step_ids must align one-to-one with samples")

    batch_size = len(samples)
    prompt_lengths = [len(sample.prompt_ids) for sample in samples]
    response_lengths = [len(sample.response_ids) for sample in samples]
    prompt_width = max(prompt_lengths)
    response_width = max(response_lengths)
    if prompt_width > max_prompt_len:
        raise RuntimeError(
            f"Sample prompt length {prompt_width} exceeds limit."
        )
    if response_width > max_response_len:
        raise RuntimeError(
            f"Sample response length {response_width} exceeds limit."
        )

    prompt_ids = torch.full(
        (batch_size, prompt_width), pad_token_id, dtype=torch.int
    )
    prompt_attention = torch.zeros((batch_size, prompt_width), dtype=torch.int)
    prompt_position = torch.zeros((batch_size, prompt_width), dtype=torch.int)
    prompt_loss = torch.zeros((batch_size, prompt_width), dtype=torch.int)
    prompt_experience = torch.zeros((batch_size, prompt_width), dtype=torch.int)

    response_ids = torch.full(
        (batch_size, response_width), pad_token_id, dtype=torch.int
    )
    response_attention = torch.zeros(
        (batch_size, response_width), dtype=torch.int
    )
    response_loss = torch.zeros((batch_size, response_width), dtype=torch.int)
    response_experience = torch.zeros(
        (batch_size, response_width), dtype=torch.int
    )
    padded_step_ids = torch.full(
        (batch_size, max_response_len), -1, dtype=torch.long
    )

    raw_group_ids: list[int] = []
    group_ids_are_int = True
    for row, (sample, sample_step_ids, prompt_len, response_len) in enumerate(
        zip(samples, step_ids, prompt_lengths, response_lengths)
    ):
        if len(sample_step_ids) != response_len:
            raise ValueError(
                f"step_ids length {len(sample_step_ids)} does not match "
                f"response length {response_len} at row {row}"
            )
        prompt_start = prompt_width - prompt_len
        prompt_slice = slice(prompt_start, prompt_width)
        response_slice = slice(0, response_len)

        prompt_ids[row, prompt_slice] = torch.as_tensor(
            sample.prompt_ids, dtype=torch.int
        )
        prompt_attention[row, prompt_slice] = torch.as_tensor(
            sample.prompt_attention_mask, dtype=torch.int
        )
        prompt_position[row, prompt_slice] = torch.as_tensor(
            sample.prompt_position_ids, dtype=torch.int
        )
        prompt_loss[row, prompt_slice] = torch.as_tensor(
            sample.prompt_loss_mask, dtype=torch.int
        )
        response_ids[row, response_slice] = torch.as_tensor(
            sample.response_ids, dtype=torch.int
        )
        response_attention[row, response_slice] = torch.as_tensor(
            sample.response_attention_mask, dtype=torch.int
        )
        response_loss[row, response_slice] = torch.as_tensor(
            sample.response_loss_mask, dtype=torch.int
        )
        padded_step_ids[row, response_slice] = torch.as_tensor(
            sample_step_ids, dtype=torch.long
        )

        discard_experience = bool(
            sample.extras.get("add_exp", False)
            and sample.extras.get("task_train_expmode") == "discard"
        )
        if discard_experience:
            prompt_experience[row, prompt_slice] = 1
            response_experience[row, response_slice] = 1

        try:
            raw_group_ids.append(int(sample.data_id))
        except (TypeError, ValueError):
            group_ids_are_int = False
            raw_group_ids.append(0)

    if not group_ids_are_int:
        raw_group_ids = [
            hash(str(sample.data_id)) % 1000000007 for sample in samples
        ]
    group_ids = torch.tensor(raw_group_ids, dtype=torch.long)
    # Preserve the legacy arange promotion: response and full position ids are int64.
    delta = torch.arange(1, response_width + 1).unsqueeze(0)
    response_position = prompt_position[:, -1:] + delta

    input_ids = torch.cat((prompt_ids, response_ids), dim=-1)
    attention_mask = torch.cat((prompt_attention, response_attention), dim=-1)
    position_ids = torch.cat((prompt_position, response_position), dim=-1)
    loss_mask = torch.cat((prompt_loss, response_loss), dim=-1)
    exp_mask = torch.cat((prompt_experience, response_experience), dim=-1)
    return {
        "prompts": prompt_ids,
        "responses": response_ids,
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "position_ids": position_ids,
        "loss_mask": loss_mask,
        "exp_mask": exp_mask,
        "step_ids": padded_step_ids,
        "group_ids": group_ids,
    }
