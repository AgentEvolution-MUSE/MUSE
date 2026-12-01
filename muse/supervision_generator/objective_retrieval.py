"""
Retrieve generated objectives by source_task_id to inject a "do not repeat objectives already generated for this seed" instruction during summarization.

Match AgentEvolver NaiveTaskObjectiveRetrieval without relying on specific environment/app keywords,
supporting task diversity control in any environment.

Extension: inject each seed's **oracle training task query** at initialization (the initial oracle tasks
in the paper's Omega_past), alongside synthetic objectives generated this round in Old Objectives.
"""

from typing import List, Optional
from abc import ABC, abstractmethod

from muse.legacy.schema.task import Task, TaskObjective

ORACLE_REF_META_KEY = "is_oracle_reference"


class TaskObjectiveRetrieval(ABC):
    """Retrieve generated objectives by seed task for the summarization prompt's non-repetition instruction."""

    @abstractmethod
    def retrieve_objectives(self, source_task_id: str) -> List[TaskObjective]:
        """Return objectives already generated for this seed (for the summarization prompt)."""
        ...

    @abstractmethod
    def add_objective(self, objective: TaskObjective) -> None:
        """Add newly generated objectives to retrieval, grouped by source_task_id."""
        ...

    @abstractmethod
    def reset(self) -> None:
        """Clear retrieval before a new generation round."""
        ...


class NaiveTaskObjectiveRetrieval(TaskObjectiveRetrieval):
    """
    Store/retrieve by source_task_id, matching AgentEvolver.
    For trajectories from the same seed, inject previously generated objectives to avoid duplicates.

    If oracle_tasks is supplied at construction, prepend the corresponding training query for each seed as a read-only anchor,
    then append synthetic TaskObjectives generated for that seed in the current round.
    """

    def __init__(self, oracle_tasks: Optional[List[Task]] = None) -> None:
        self._mp: dict[str, List[TaskObjective]] = {}
        self._oracle: dict[str, List[TaskObjective]] = {}
        if oracle_tasks:
            for t in oracle_tasks:
                q = (t.query or "").strip()
                if not q:
                    continue
                md = {**(t.metadata or {}), ORACLE_REF_META_KEY: True}
                oracle_obj = TaskObjective(
                    task=Task(
                        task_id=t.task_id,
                        env_type=t.env_type,
                        open_query=t.open_query,
                        query=q,
                        ground_truth=t.ground_truth,
                        evaluator=t.evaluator,
                        metadata=md,
                    ),
                    confidence=None,
                )
                # Align with Explorer traj.task_id = str(seed) to avoid lookup failures from int/str or other type mismatches
                self._oracle[str(t.task_id)] = [oracle_obj]

    def retrieve_objectives(self, source_task_id: str) -> List[TaskObjective]:
        key = str(source_task_id)
        out: List[TaskObjective] = []
        out.extend(self._oracle.get(key, []))
        out.extend(self._mp.get(key, []))
        return out

    def add_objective(self, objective: TaskObjective) -> None:
        sid = (objective.task.metadata or {}).get("source_task_id")
        if sid is None:
            return
        if (objective.task.metadata or {}).get(ORACLE_REF_META_KEY):
            return
        key = str(sid)
        if key not in self._mp:
            self._mp[key] = []
        self._mp[key].append(objective)

    def reset(self) -> None:
        self._mp = {}
