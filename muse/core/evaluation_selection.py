from __future__ import annotations

from collections.abc import Sequence
from typing import TypeVar


TaskT = TypeVar("TaskT")


def select_evaluation_tasks(
    tasks: Sequence[TaskT],
    max_tasks: int | None,
) -> list[TaskT]:
    if max_tasks is None:
        return list(tasks)
    limit = int(max_tasks)
    if limit <= 0:
        raise ValueError("evaluation.max_tasks must be greater than zero")
    return list(tasks[:limit])
