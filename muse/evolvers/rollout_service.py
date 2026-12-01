from __future__ import annotations

import uuid
from typing import Any, Sequence

from tqdm import tqdm

from muse.type_contracts import LoggerRef, RolloutManagerRef, TaskRef

from .base import str_to_data_id


class EvolutionRolloutService:
    """Run Evolver verification rollouts without referencing the Engine."""

    def __init__(
        self,
        *,
        config: dict,
        rollout_manager: RolloutManagerRef,
        eval_batch_size: int,
        env_type: str,
        logger: LoggerRef,
    ) -> None:
        self.config = config
        self.rollout_manager = rollout_manager
        self.eval_batch_size = int(eval_batch_size)
        self.env_type = env_type
        self.logger = logger

    async def evaluate_tasks(
        self,
        task_ids: Sequence[str] | None = None,
        task_infos: list[dict] | None = None,
        task_pool: Sequence[TaskRef] | None = None,
        is_eval: bool = True,
        temperature: float | None = None,
        **_unused: Any,
    ) -> list[dict]:
        if not task_ids and not task_infos:
            return []
        if task_infos is None:
            task_map = {
                task.task_id: task
                for task in (task_pool or ())
            }
            task_infos = []
            for task_id in task_ids or ():
                task_obj = task_map.get(task_id)
                if task_obj is None:
                    from muse.legacy.schema.task import Task

                    task_obj = Task(task_id=task_id, env_type=self.env_type)
                env_task_id = (task_obj.metadata or {}).get(
                    "source_task_id", task_id
                )
                task_infos.append(
                    {
                        "task_id": task_id,
                        "task_obj": task_obj,
                        "env_task_id": env_task_id,
                        "data_id": str_to_data_id(task_id),
                        "rollout_id": 0,
                        "rollout_uid": (
                            f"{task_id}_evolve_eval_{uuid.uuid4().hex[:6]}"
                        ),
                    }
                )

        if self.logger is not None:
            self.logger.info(
                f"Starting Evolver Evaluation for {len(task_infos)} trajectories..."
            )
        with tqdm(
            total=len(task_infos),
            desc="Evolution Evaluation",
            unit="traj",
            position=0,
            leave=True,
        ) as progress:
            return list(
                await self.rollout_manager.async_run_rollout(
                    task_infos,
                    is_eval=is_eval,
                    pbar=progress,
                    temperature=temperature,
                )
            )
