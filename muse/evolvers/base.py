from __future__ import annotations

import copy
from dataclasses import dataclass, field
import hashlib
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence, Union

from muse.type_contracts import (
    ArtifactWriterRef,
    ConfigMapping,
    EvolutionCandidateRef,
    EvolutionRolloutServiceRef,
    JsonValue,
    LoggerRef,
    MUSEAgentRef,
    TaskInfoRecord,
    TaskRef,
)

from .verification_scheduler import (
    share_verification_controls,
    stable_asset_revision,
)
def str_to_data_id(task_id: str) -> int:
    digest = hashlib.sha256(task_id.encode("utf-8")).hexdigest()
    return int(digest[:15], 16)


@dataclass(frozen=True)
class EvolutionStageResult:
    component: str
    changed: bool
    status: str
    payload: Dict[
        str,
        Union[Any, JsonValue, TaskRef, EvolutionCandidateRef],
    ] = field(default_factory=dict)


@dataclass(frozen=True)
class EvolverResources:
    agent: MUSEAgentRef
    config: ConfigMapping
    run_dir: Path
    logger: LoggerRef
    rollout_service: EvolutionRolloutServiceRef
    artifact_writer: ArtifactWriterRef | None = None


@dataclass(frozen=True)
class EvolutionRunContext:
    task_pool: Sequence[TaskRef]
    evolve_iteration: int = 0
    deployment_iteration: int = 0


def component_rollout_requirements(*, rollout_num: int) -> dict[str, int]:
    """Return independent exploration budgets for every symbolic Evolver."""
    budget = max(0, int(rollout_num))
    return {
        "experience": budget,
        "principle": budget,
        "toolset": budget,
    }


class ComponentEvolver:
    """Base for component-owned evolution with no Engine back-reference."""

    def __init__(self, resources: EvolverResources):
        self.agent = resources.agent
        self.config = resources.config
        self.run_dir = resources.run_dir
        self.logger = resources.logger
        self.rollout_service = resources.rollout_service
        self.artifact_writer = resources.artifact_writer

    def component_config(
        self,
        current_name: str,
        legacy_name: str | None = None,
    ) -> Mapping[str, Any]:
        current = self.config.get(current_name)
        if isinstance(current, Mapping):
            return current
        if legacy_name is not None:
            legacy = self.config.get(legacy_name)
            if isinstance(legacy, Mapping):
                return legacy
        return {}

    def materialize_static_ab_assets(
        self,
        task_obj: TaskRef,
        candidate_type: str,
        candidate: EvolutionCandidateRef,
    ) -> tuple[
        dict[str, list[EvolutionCandidateRef]],
        dict[str, list[EvolutionCandidateRef]],
    ]:
        from muse.symbolic_integration.static_verification import (
            build_isolated_ab_assets,
        )

        query = self.agent.symbolic_integration_manager.extract_task_query(
            task_obj, None
        )
        base_assets, _trace = (
            self.agent.symbolic_integration_manager.materialize_dynamic_assets(
                query,
                self.agent.experience_manager,
                self.agent.general_principle_manager,
                self.agent.functional_toolset_manager,
            )
        )
        return build_isolated_ab_assets(
            base_assets,
            candidate_type,
            candidate,
        )

    @staticmethod
    def with_rollout_query(
        task_obj: TaskRef,
        rollout_results: Sequence[Mapping[str, Any]],
    ) -> TaskRef:
        """Return a task copy carrying the query observed during discovery."""
        if str(getattr(task_obj, "query", "") or "").strip():
            return task_obj
        for result in rollout_results or ():
            if not isinstance(result, Mapping):
                continue
            task_query = str(
                result.get("task_query") or result.get("query") or ""
            ).strip()
            if not task_query:
                continue
            hydrated_task = copy.deepcopy(task_obj)
            hydrated_task.query = task_query
            return hydrated_task
        return task_obj

    def share_verification_controls(
        self,
        task_infos: list[TaskInfoRecord],
        *,
        module_type: str,
        temperature: float,
        model_revision: str,
    ) -> list[TaskInfoRecord]:
        return share_verification_controls(
            task_infos,
            module_type=module_type,
            model_revision=str(model_revision),
            temperature=temperature,
        )

    @staticmethod
    def static_asset_revision(
        task_obj: TaskRef,
        static_assets: object,
    ) -> str:
        """Hash one immutable A/B asset snapshot before repetition fan-out."""
        return stable_asset_revision(
            {
                "assets": static_assets,
                "query": getattr(task_obj, "query", None),
            }
        )
