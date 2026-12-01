"""
Core Supervision Generation manager
============================

Top-level scheduler orchestrating the Explorer -> Summarizer -> TaskFilter pipeline.
Generate synthetic tasks once before training to increase training-data diversity.

Core design decisions:
    - Generate synthetic tasks once before training
    - Local vLLM model, avoiding external API dependencies
    - Strict environment validation filters for quality control
    - Progressive bootstrapping:
      Train on original tasks for the initial rounds, then enable synthesis after the model improves
"""

import copy
import json
import math
import os
import random
import asyncio
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Collection, Dict, List, Mapping, Optional, Sequence, TypeAlias, Union
from loguru import logger

from muse.supervision_generator.env_profile import EnvProfile
from muse.supervision_generator.env_profile_resolver import resolve_env_profile
from muse.supervision_generator.coverage_planner import BalancedAnchorPlanner
from muse.supervision_generator.candidate_preselector import (
    StructureCoveragePreselector,
    summarize_candidate_distribution,
)
from muse.supervision_generator.candidate_difficulty_prior import (
    QueryDifficultyPriorRunner,
)
from muse.supervision_generator.explorer import Explorer, ExplorationTrajectory
from muse.supervision_generator.summarizer import Summarizer
from muse.supervision_generator.task_filter import TaskFilter
from muse.supervision_generator.objective_retrieval import NaiveTaskObjectiveRetrieval
from muse.supervision_generator.task_pool_selector import TaskPoolSelector
from muse.supervision_generator.consumer_router import (
    SyntheticTaskConsumerRouter,
)
from muse.supervision_generator.supervision_generation_quality_config import SupervisionGenerationQualityConfig
from muse.supervision_generator.mastery_tracker import (
    PoolRetirementConfig,
    SyntheticTaskMasteryTracker,
)
from muse.supervision_generator.synthetic_rotation import (
    SyntheticRotationConfig,
    SyntheticRotationSelector,
)
from muse.supervision_generator.soft_pool_lifecycle import (
    RETIRED_MASTERED,
    RETIRED_NO_VALUE,
    SoftPoolLifecycle,
    SoftPoolLifecycleConfig,
)
from muse.legacy.schema.task import Task, TaskObjective
from muse.env_manager.env_manager import MUSEEnvironmentManager
from muse.supervision_generator.inference_port import SupervisionInferencePort
from muse.model_weight_trainer.replay_policy import ReplayTaskRemovalSnapshot
from muse.type_contracts import JsonValue
from muse.utils.phase_progress import (
    SequentialPhaseProgress,
    SwitchableStageProgress,
)
from muse.utils.terminal_style import log_semantic, progress_colour
from vllm import SamplingParams


SupervisionValue: TypeAlias = Union[
    Any,
    JsonValue,
    Task,
    TaskObjective,
    ExplorationTrajectory,
    ReplayTaskRemovalSnapshot,
    Sequence[Task],
]
SupervisionRecord: TypeAlias = Dict[str, SupervisionValue]
SupervisionMapping: TypeAlias = Mapping[str, SupervisionValue]
SupervisionTaskRef: TypeAlias = Union[Any, Task]


_POOL_REFRESH_KEYS = frozenset(
    {
        "enabled",
        "trigger",
        "strategy",
        "old_pool_candidate_ratio",
        "max_old_pool_retention_ratio",
        "max_attempts",
        "min_pool_size",
        "min_test_sr_delta",
        "min_refresh_interval_evolutions",
        "replenish_on_shortage",
        "replenish_min_pool_size",
        "replenish_min_interval_evolutions",
        "random_seed_stride",
    }
)
_STALE_VALIDATION_EXACT_FIELDS = frozenset(
    {
        "best_known_trajectory",
        "canonical_query",
        "canonical_query_alignment_reason",
        "canonical_query_hash",
        "challenge_frontier_selected",
        "composition",
        "composition_bucket",
        "composition_dependency_edges",
        "composition_domains",
        "difficulty_features",
        "difficulty_bucket",
        "gt_traj",
        "gt_traj_score",
        "learnability_gap",
        "score_learnability_gap",
        "success_rate_gap",
        "min_learnability_gap",
        "max_learnability_gap",
        "normal_frontier_selected",
        "original_ground_truth",
        "original_query",
        "grounded_reference_fallback_accepted",
        "query_leakage_reasons",
        "query_rewritten",
        "reference_rewrite_evidence",
        "reference_solution_source",
        "source_family",
    }
)
_STALE_VALIDATION_PREFIXES = (
    "canonical_",
    "free_",
    "frontier_",
    "grounded_reference_fallback_",
    "gt_traj_",
    "guided_",
    "query_replay_",
    "query_rewritten_gt_",
    "reference_discovery_",
    "rewrite_query_alignment_",
    "selection_",
    "validation_",
)
_SENSITIVE_REFRESH_DIAGNOSTIC_KEYS = frozenset(
    {
        "api_key",
        "access_token",
        "messages",
        "observation",
        "observations",
        "password",
        "prompt",
        "prompts",
        "raw_observation",
        "raw_observations",
        "response",
        "responses",
        "secret",
        "token",
        "trajectories",
        "trajectory",
    }
)


@dataclass(frozen=True)
class PoolRefreshRequest:
    model_path: str
    evolve_iteration: int
    test_metric: Optional[float]
    reason: str = "promoted_model"


@dataclass(frozen=True)
class SupervisionMaintenancePlan:
    """Cheap, side-effect-free SG maintenance actions for one evolution."""

    probe_soft_pool: bool = False
    retire_mastered: bool = False
    refresh_pool: bool = False

    @property
    def has_actions(self) -> bool:
        return bool(
            self.probe_soft_pool
            or self.retire_mastered
            or self.refresh_pool
        )


@dataclass
class PoolBuildResult:
    selected_tasks: List[Task]
    selected_objectives: List[TaskObjective]
    diagnostics: SupervisionRecord


@dataclass(frozen=True)
class _PoolRefreshConfig:
    enabled: bool
    trigger: str
    strategy: str
    old_pool_candidate_ratio: float
    max_old_pool_retention_ratio: float
    max_attempts: int
    min_pool_size: int
    min_test_sr_delta: float
    min_refresh_interval_evolutions: int
    replenish_on_shortage: bool
    replenish_min_pool_size: int
    replenish_min_interval_evolutions: int
    random_seed_stride: int

    @classmethod
    def from_supervision_generator_config(
        cls,
        supervision_generator_config: SupervisionMapping,
        max_synthetic_tasks: int,
    ) -> "_PoolRefreshConfig":
        raw_value = supervision_generator_config.get("pool_refresh", {})
        if not isinstance(raw_value, Mapping):
            raise ValueError("supervision_generator.pool_refresh must be a mapping")
        raw = dict(raw_value)
        unknown = sorted(set(raw) - _POOL_REFRESH_KEYS)
        if unknown:
            raise ValueError(
                "supervision_generator.pool_refresh contains unsupported key(s): "
                + ", ".join(str(key) for key in unknown)
            )

        enabled = raw.get("enabled", False)
        if not isinstance(enabled, bool):
            raise ValueError("supervision_generator.pool_refresh.enabled must be a boolean")

        trigger = raw.get("trigger", "promote")
        if trigger != "promote":
            raise ValueError(
                "supervision_generator.pool_refresh.trigger must be 'promote'"
            )

        strategy = raw.get("strategy", "persistent_merge")
        if strategy not in {"persistent_merge", "revalidate_merge"}:
            raise ValueError(
                "supervision_generator.pool_refresh.strategy must be "
                "'persistent_merge' or 'revalidate_merge'"
            )

        if strategy == "persistent_merge":
            old_candidate_ratio = 0.0
            max_old_retention_ratio = 0.0
        else:
            old_candidate_ratio = _refresh_number(
                raw,
                "old_pool_candidate_ratio",
                0.30,
            )
            if not 0.0 <= old_candidate_ratio <= 0.30:
                raise ValueError(
                    "supervision_generator.pool_refresh.old_pool_candidate_ratio "
                    "must be in [0, 0.30]"
                )

            max_old_retention_ratio = _refresh_number(
                raw,
                "max_old_pool_retention_ratio",
                0.25,
            )
            if not 0.0 <= max_old_retention_ratio <= 0.25:
                raise ValueError(
                    "supervision_generator.pool_refresh.max_old_pool_retention_ratio "
                    "must be in [0, 0.25]"
                )

        max_attempts = _refresh_positive_int(raw, "max_attempts", 1)
        if max_attempts != 1:
            raise ValueError(
                "supervision_generator.pool_refresh.max_attempts must be exactly 1 "
                "because pool refresh uses a single-pass build"
            )

        min_pool_size = _refresh_positive_int(raw, "min_pool_size", 10)
        if enabled and (
            isinstance(max_synthetic_tasks, bool)
            or not isinstance(max_synthetic_tasks, int)
            or min_pool_size > max_synthetic_tasks
        ):
            raise ValueError(
                "supervision_generator.pool_refresh.min_pool_size must not exceed "
                "supervision_generator.max_synthetic_tasks"
            )

        min_test_sr_delta = _refresh_number(
            raw,
            "min_test_sr_delta",
            0.0,
        )
        if not 0.0 <= min_test_sr_delta <= 1.0:
            raise ValueError(
                "supervision_generator.pool_refresh.min_test_sr_delta must be "
                "in [0, 1]"
            )

        replenish_on_shortage = raw.get("replenish_on_shortage", False)
        if not isinstance(replenish_on_shortage, bool):
            raise ValueError(
                "supervision_generator.pool_refresh.replenish_on_shortage "
                "must be a boolean"
            )
        replenish_min_pool_size = _refresh_positive_int(
            raw, "replenish_min_pool_size", min_pool_size,
        )
        if (
            enabled
            and replenish_on_shortage
            and replenish_min_pool_size > max_synthetic_tasks
        ):
            raise ValueError(
                "supervision_generator.pool_refresh.replenish_min_pool_size "
                "must not exceed supervision_generator.max_synthetic_tasks"
            )

        return cls(
            enabled=enabled,
            trigger=trigger,
            strategy=strategy,
            old_pool_candidate_ratio=old_candidate_ratio,
            max_old_pool_retention_ratio=max_old_retention_ratio,
            max_attempts=max_attempts,
            min_pool_size=min_pool_size,
            min_test_sr_delta=min_test_sr_delta,
            min_refresh_interval_evolutions=_refresh_nonnegative_int(
                raw,
                "min_refresh_interval_evolutions",
                0,
            ),
            replenish_on_shortage=replenish_on_shortage,
            replenish_min_pool_size=replenish_min_pool_size,
            replenish_min_interval_evolutions=_refresh_nonnegative_int(
                raw, "replenish_min_interval_evolutions", 1,
            ),
            random_seed_stride=_refresh_positive_int(
                raw,
                "random_seed_stride",
                1009,
            ),
        )


def _refresh_number(
    section: SupervisionMapping,
    name: str,
    default: float,
) -> float:
    value = section.get(name, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(
            f"supervision_generator.pool_refresh.{name} must be a finite number"
        )
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(
            f"supervision_generator.pool_refresh.{name} must be a finite number"
        )
    return result


def _refresh_positive_int(
    section: SupervisionMapping,
    name: str,
    default: int,
) -> int:
    value = section.get(name, default)
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(
            f"supervision_generator.pool_refresh.{name} must be a positive integer"
        )
    return value


def _refresh_nonnegative_int(
    section: SupervisionMapping,
    name: str,
    default: int,
) -> int:
    value = section.get(name, default)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(
            f"supervision_generator.pool_refresh.{name} must be a "
            "non-negative integer"
        )
    return value


def _metacognitive_controlled_maintenance_enabled(
    config: Mapping[str, Any],
) -> bool:
    supervision_config = config.get("supervision_generator", {})
    if not isinstance(supervision_config, Mapping):
        raise ValueError("supervision_generation config must be a mapping")
    controlled_maintenance = supervision_config.get(
        "metacognitive_controlled_maintenance",
        False,
    )
    if not isinstance(controlled_maintenance, bool):
        raise ValueError(
            "supervision_generator."
            "metacognitive_controlled_maintenance must be a boolean"
        )
    metacognitive_config = config.get("metacognitive_gating")
    if metacognitive_config is None:
        metacognitive_config = config.get("metacognitive_trigger", {})
    if not isinstance(metacognitive_config, Mapping):
        raise ValueError("metacognitive_gating config must be a mapping")
    return bool(
        controlled_maintenance
        and metacognitive_config.get("enabled", False)
    )


def _sanitize_refresh_diagnostics(value: SupervisionValue) -> SupervisionValue:
    if isinstance(value, Mapping):
        sanitized = {}
        for key, item in value.items():
            key_text = str(key)
            normalized_key = key_text.strip().lower()
            if (
                normalized_key in _SENSITIVE_REFRESH_DIAGNOSTIC_KEYS
                or normalized_key.endswith(
                    ("_api_key", "_password", "_secret", "_token")
                )
            ):
                continue
            sanitized[key_text] = _sanitize_refresh_diagnostics(item)
        return sanitized
    if isinstance(value, (list, tuple)):
        return [_sanitize_refresh_diagnostics(item) for item in value]
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    return f"<{type(value).__name__}>"


def _metric_float(value: SupervisionValue) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0.0
    result = float(value)
    return result if math.isfinite(result) else 0.0


def _metric_int(value: SupervisionValue) -> int:
    return int(_metric_float(value))


def _task_metadata(task: SupervisionTaskRef) -> SupervisionMapping:
    metadata = getattr(task, "metadata", None)
    return metadata if isinstance(metadata, Mapping) else {}


def _mean_task_metadata(tasks: Sequence[SupervisionTaskRef], key: str) -> float:
    values = []
    for task in tasks:
        value = _task_metadata(task).get(key)
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
        ):
            continue
        values.append(float(value))
    return sum(values) / len(values) if values else 0.0


def _task_metadata_distribution(
    tasks: Sequence[SupervisionTaskRef],
    key: str,
) -> Dict[str, int]:
    values = []
    for task in tasks:
        value = _task_metadata(task).get(key)
        if value is not None and str(value):
            values.append(str(value))
    return dict(sorted(Counter(values).items()))


def _source_family_distribution(tasks: Sequence[SupervisionTaskRef]) -> Dict[str, int]:
    values = []
    for task in tasks:
        metadata = _task_metadata(task)
        source_family = (
            metadata.get("source_family")
            or metadata.get("source_task_id")
            or getattr(task, "task_id", None)
        )
        if source_family is not None and str(source_family):
            values.append(str(source_family))
    return dict(sorted(Counter(values).items()))


class SupervisionGenerationManager:
    """
    Core manager of the Supervision Generation module.

    Orchestrate the full synthetic-task generation pipeline:
        1. Exploration: free agent exploration of the environment
        2. Summarization: derive tasks from exploration trajectories
        3. Filtering: environment validation + deduplication
        4. Mixing: combine synthetic and original training tasks

    Args:
        env_client: Environment interaction client
        env_type: Environment type identifier
        config: Global configuration dictionary
        env_profile: Environment description configuration (optional)

    Usage:
        manager = SupervisionGenerationManager(env_client, "appworld", config)
        synthetic_tasks = manager.generate_synthetic_tasks(
            agent=agent,
            source_task_ids=train_task_ids,
        )
        mixed_tasks = manager.mix_tasks(original_tasks, synthetic_tasks)
    """

    def __init__(
        self,
        # env_client,
        env_manager: MUSEEnvironmentManager,
        env_type: str,
        config: Dict,
        env_profile: Optional[EnvProfile] = None,
    ):
        # self.env_client = env_client
        self.env_manager = env_manager
        self.env_type = env_type
        self.config = config
        q_cfg: Dict = config.get("supervision_generator", {})
        if not isinstance(q_cfg, Mapping):
            raise ValueError("supervision_generation config must be a mapping")
        self.metacognitive_controlled_maintenance_configured = (
            q_cfg.get("metacognitive_controlled_maintenance", False)
        )
        self.metacognitive_controlled_maintenance = (
            _metacognitive_controlled_maintenance_enabled(config)
        )
        self.inference_mode = str(
            q_cfg.get("inference_mode", "native_async")
        ).strip().lower()
        self.independent_requests = bool(
            q_cfg.get("independent_requests", True)
        )
        if self.inference_mode != "native_async":
            raise ValueError(
                "supervision_generator.inference_mode must be 'native_async'"
            )
        if not self.independent_requests:
            raise ValueError(
                "supervision_generator.independent_requests must be true"
            )
        self.quality_config = SupervisionGenerationQualityConfig.from_config(
            env_type, q_cfg
        )

        self.env_profile, self.env_profile_source = resolve_env_profile(
            env_type=env_type,
            supervision_generator_config=q_cfg,
            explicit_profile=env_profile,
        )

        operation_count = sum(
            len(entity.operations) for entity in self.env_profile.entities
        )
        logger.info(
            f"[SG][EnvProfile] source={self.env_profile_source}"
        )
        logger.info(
            f"[SG][EnvProfile] entities={len(self.env_profile.entities)}, "
            f"operations={operation_count}"
        )
        logger.info(
            "[SG][EnvProfile] task_preference: "
            f"entities={self.env_profile.task_preference.num_entities}, "
            f"operations={self.env_profile.task_preference.num_operations}, "
            f"difficulty={self.env_profile.task_preference.difficulty}"
        )
        if self.env_profile_source == "default":
            logger.warning(
                f"[SG][EnvProfile] No explicit, file, or prelude profile was "
                "available; using the default empty environment profile."
            )

        # Initialize submodules
        self.explorer = Explorer(
            # env_client=env_client,
            env_manager = env_manager,
            env_type=env_type,
            env_profile=self.env_profile,
            config=config,
        )
        self.summarizer = Summarizer(
            env_profile=self.env_profile,
            env_type=env_type,
            config=config,
        )
        self.coverage_planner = BalancedAnchorPlanner.from_env_profile(
            self.env_profile,
            q_cfg,
        )
        self.candidate_preselector = (
            StructureCoveragePreselector.from_supervision_generator_config(q_cfg)
        )
        self.task_filter = TaskFilter(
            # env_client=env_client,
            env_manager = env_manager,
            env_type=env_type,
            config=config,
        )

        # Management parameters
        self.num_explore_tasks: int = q_cfg.get("num_explore_tasks", 16)
        self.enable_env_filter: bool = q_cfg.get("enable_env_filter", True)
        self.progress_enabled: bool = bool(q_cfg.get("progress_enabled", True))
        self.max_synthetic_tasks: int = q_cfg.get("max_synthetic_tasks", 200)
        self.candidate_oversample_ratio = float(
            q_cfg.get("candidate_oversample_ratio", 3.0)
        )
        self.max_candidates_per_evolution = int(
            q_cfg.get("max_candidates_per_evolution", 256)
        )
        if (
            not math.isfinite(self.candidate_oversample_ratio)
            or self.candidate_oversample_ratio < 1.0
        ):
            raise ValueError(
                "supervision_generator.candidate_oversample_ratio must be finite and >= 1"
            )
        if self.max_candidates_per_evolution < 1:
            raise ValueError(
                "supervision_generator.max_candidates_per_evolution must be positive"
            )
        self.synthetic_mix_ratio: float = q_cfg.get("synthetic_mix_ratio", 0.3)
        self.synthetic_mix_mode = q_cfg.get("synthetic_mix_mode", "ratio")
        if self.synthetic_mix_mode not in ("ratio", "all_eligible"):
            raise ValueError("supervision_generator.synthetic_mix_mode must be ratio or all_eligible")
        self.consumer_router = (
            SyntheticTaskConsumerRouter.from_supervision_generator_config(
                q_cfg
            )
        )
        self.last_consumer_routing_diagnostics: Dict[str, Any] = {}
        self.min_model_iteration: int = q_cfg.get("min_model_iteration", 0)
        self.debug_tasks_file: str = q_cfg.get("debug_tasks_file", "final_synthetic_tasks_debug_snapshot.json")
        # Mixing strategy: True gives synthetic_count = int(n_original * ratio); otherwise apply the original MUSE formula
        self.mix_strategy_ratio_style: bool = q_cfg.get("mix_strategy_ratio_style", False)
        # Exploration repetitions per seed (matching AgentEvolver task_q = tasks * n); >1 produces multiple trajectories per seed, with retrieval preventing duplicate summarized tasks
        self.explore_repeat_per_task: int = q_cfg.get("explore_repeat_per_task", 1)
        if (
            isinstance(self.explore_repeat_per_task, bool)
            or not isinstance(self.explore_repeat_per_task, int)
            or self.explore_repeat_per_task < 1
        ):
            raise ValueError(
                "supervision_generator.explore_repeat_per_task must be a positive "
                "integer"
            )
        # Whether to explore all seeds (matching AgentEvolver: no sampling, seed diversity equals training-set diversity); False randomly samples num_explore_tasks seeds
        self.use_all_seeds_for_exploration: bool = q_cfg.get("use_all_seeds_for_exploration", True)

        refresh_config = _PoolRefreshConfig.from_supervision_generator_config(
            q_cfg,
            self.max_synthetic_tasks,
        )
        self.refresh_enabled = refresh_config.enabled
        self.refresh_trigger = refresh_config.trigger
        self.refresh_strategy = refresh_config.strategy
        self.old_pool_candidate_ratio = refresh_config.old_pool_candidate_ratio
        self.max_old_pool_retention_ratio = (
            refresh_config.max_old_pool_retention_ratio
        )
        self.refresh_max_attempts = refresh_config.max_attempts
        self.min_refreshed_pool_size = refresh_config.min_pool_size
        self.refresh_min_test_sr_delta = refresh_config.min_test_sr_delta
        self.refresh_min_evolution_interval = (
            refresh_config.min_refresh_interval_evolutions
        )
        self.replenish_on_shortage = refresh_config.replenish_on_shortage
        self.replenish_min_pool_size = refresh_config.replenish_min_pool_size
        self.replenish_min_interval_evolutions = (
            refresh_config.replenish_min_interval_evolutions
        )
        self.random_seed_stride = refresh_config.random_seed_stride
        self.base_seed = 24
        two_stage_config = q_cfg.get("two_stage_filter", {})
        if not isinstance(two_stage_config, Mapping):
            raise ValueError("supervision_generator.two_stage_filter must be a mapping")
        two_stage_enabled = two_stage_config.get("enabled", False)
        if self.refresh_enabled and two_stage_enabled is not True:
            raise ValueError(
                "supervision_generator.two_stage_filter.enabled must be true when "
                "adaptive pool refresh is enabled"
            )
        if self.refresh_enabled and q_cfg.get("use_llm_filter") is not True:
            raise ValueError(
                "supervision_generator.use_llm_filter must be true when adaptive "
                "pool refresh is enabled"
            )
        self.adaptive_selection_enabled = self.refresh_enabled
        self.task_pool_selector = (
            TaskPoolSelector.from_supervision_generator_config(q_cfg)
            if self.adaptive_selection_enabled
            else None
        )

        # Cache
        self._synthetic_tasks: Optional[List[Task]] = None
        self._synthetic_task_objectives: Optional[List[TaskObjective]] = None
        self._archived_synthetic_tasks: List[List[Task]] = []
        self._pending_refresh: Optional[PoolRefreshRequest] = None
        self._last_replenishment_requested_iteration: Optional[int] = None
        self.last_refresh_attempt_evolve_iteration: Optional[int] = None
        self.last_successful_refresh_test_sr: Optional[float] = None
        self.last_refresh_gate_diagnostics: SupervisionRecord = {}
        self.pool_version = 0
        self.pool_model_path: Optional[str] = None
        self.generated_at_evolve_iteration: Optional[int] = None
        self.refresh_status = "idle"
        self.last_refresh_attempt_count = 0
        self.last_old_task_ratio = 0.0
        self.last_mean_gap = 0.0
        self.last_mean_free_std = 0.0
        self.last_composition_counts = {
            "single_domain": 0,
            "two_domain": 0,
            "three_or_more_domain": 0,
        }
        self.active_pool_seed = self.base_seed
        self.active_pool_dir: Optional[str] = None
        self._refresh_attempt_sequence = 0
        self.pool_retirement_config = (
            PoolRetirementConfig.from_supervision_generator_config(q_cfg)
        )
        self.mastery_tracker = SyntheticTaskMasteryTracker(
            self.pool_retirement_config
        )
        self.synthetic_rotation_config = (
            SyntheticRotationConfig.from_supervision_generator_config(q_cfg)
        )
        self.synthetic_rotation_selector = SyntheticRotationSelector(
            self.synthetic_rotation_config,
        )
        self.last_rotation_diagnostics: SupervisionRecord = {}
        self.soft_pool_lifecycle_config = (
            SoftPoolLifecycleConfig.from_supervision_generator_config(q_cfg)
        )
        self.soft_pool_lifecycle = SoftPoolLifecycle(
            self.soft_pool_lifecycle_config
        )
        self.last_soft_pool_diagnostics: SupervisionRecord = {}
        self._retired_task_ids: set[str] = set()
        self._retired_canonical_query_hashes: set[str] = set()
        self._retired_task_archive: Dict[str, SupervisionRecord] = {}
        self._retirement_registry_path: Optional[Path] = None
        self.last_retirement_diagnostics: SupervisionRecord = {}

    def configure_retirement_state(
        self,
        save_root: Union[str, Path],
    ) -> None:
        """Bind mastery and retired-ID state to the current experiment."""
        root = Path(save_root)
        self.mastery_tracker.state_path = (
            root / "synthetic_task_mastery.json"
        )
        self._retirement_registry_path = (
            root / "retired_synthetic_tasks.json"
        )
        self.soft_pool_lifecycle.state_path = (
            root / "synthetic_candidate_reservoir.json"
        )
        if self.soft_pool_lifecycle_config.enabled:
            self.soft_pool_lifecycle.load()
        if not self.pool_retirement_config.enabled:
            return
        self.mastery_tracker.load()
        if self._retirement_registry_path.exists():
            payload = json.loads(
                self._retirement_registry_path.read_text(encoding="utf-8")
            )
            task_ids = payload.get("task_ids", [])
            if not isinstance(task_ids, list):
                raise ValueError("invalid retired synthetic task registry")
            self._retired_task_ids = {
                str(task_id) for task_id in task_ids if str(task_id)
            }
            canonical_hashes = payload.get("canonical_query_hashes", [])
            if isinstance(canonical_hashes, list):
                self._retired_canonical_query_hashes = {
                    str(query_hash)
                    for query_hash in canonical_hashes
                    if str(query_hash)
                }
            archive = payload.get("tasks", {})
            if isinstance(archive, Mapping):
                self._retired_task_archive = {
                    str(task_id): dict(record)
                    for task_id, record in archive.items()
                    if isinstance(record, Mapping)
                }
                # Backward-compatible recovery for registries written before
                # canonical hashes became a first-class retirement key.
                for record in self._retired_task_archive.values():
                    task_payload = record.get("task", {})
                    if not isinstance(task_payload, Mapping):
                        continue
                    metadata = task_payload.get("metadata", {})
                    if not isinstance(metadata, Mapping):
                        continue
                    query_hash = str(
                        metadata.get("canonical_query_hash", "")
                    )
                    if query_hash:
                        self._retired_canonical_query_hashes.add(query_hash)

    def _collect_soft_pool_candidates(
        self,
        objectives: Sequence[TaskObjective],
        validation_results: Sequence[SupervisionMapping],
    ) -> SupervisionRecord:
        """Persist guided-feasible candidates without changing active tasks."""
        lifecycle = getattr(self, "soft_pool_lifecycle", None)
        if lifecycle is None:
            diagnostics: SupervisionRecord = {
                "enabled": False,
                "ingested_count": 0,
                "state_counts": {},
            }
            self.last_soft_pool_diagnostics = diagnostics
            return diagnostics
        tasks = [
            objective.task
            for objective in objectives
            if getattr(objective, "task", None) is not None
        ]
        diagnostics = dict(lifecycle.ingest(tasks, validation_results))
        diagnostics["enabled"] = bool(lifecycle.config.enabled)
        if lifecycle.config.enabled:
            lifecycle.save()
        self.last_soft_pool_diagnostics = diagnostics
        return diagnostics

    async def async_probe_soft_pool(
        self,
        *,
        agent: Any,
        **kwargs: Any,
    ) -> SupervisionRecord:
        """Probe held soft-pool tasks through Agent's shared async Broker."""
        return await self.probe_soft_pool(
            inference=SupervisionInferencePort(agent),
            **kwargs,
        )

    async def probe_soft_pool(
        self,
        *,
        inference: SupervisionInferencePort,
        evolve_iteration: int,
        model_path: str,
    ) -> SupervisionRecord:
        """Run bounded query-only probes and update the active training view."""
        diagnostics: SupervisionRecord = {
            "enabled": False,
            "selected_count": 0,
            "complete_count": 0,
            "incomplete_count": 0,
            "activated_count": 0,
            "retired_mastered_count": 0,
            "retired_no_value_count": 0,
        }
        lifecycle = getattr(self, "soft_pool_lifecycle", None)
        if lifecycle is None or not lifecycle.config.enabled:
            self.last_soft_pool_diagnostics = diagnostics
            return diagnostics
        diagnostics["enabled"] = True
        tasks = lifecycle.select_probe_tasks(evolve_iteration, model_path)
        diagnostics["selected_count"] = len(tasks)
        results: Mapping[str, Any] = {}
        if tasks:
            try:
                results = await self.task_filter.async_verify_mastery_free_rollouts(
                    tasks,
                    inference=inference,
                    rollout_count=lifecycle.config.probe_rollouts_per_task,
                )
            except Exception as exc:
                diagnostics["incomplete_count"] = len(tasks)
                diagnostics["probe_exception_type"] = type(exc).__name__
                diagnostics["state_counts"] = lifecycle.state_counts()
                self.last_soft_pool_diagnostics = diagnostics
                logger.warning(
                    "[SG][SoftPool] Query-only probe failed with "
                    f"{type(exc).__name__}; retaining all task states."
                )
                return diagnostics

        previous_lifecycle = lifecycle.snapshot()
        previous_tasks = self._synthetic_tasks
        previous_objectives = self._synthetic_task_objectives
        previous_retired_ids = set(
            getattr(self, "_retired_task_ids", set())
        )
        previous_retired_hashes = set(
            getattr(self, "_retired_canonical_query_hashes", set())
        )
        previous_archive = copy.deepcopy(
            getattr(self, "_retired_task_archive", {})
        )
        active_path = self._active_pool_tasks_path()
        registry_path = getattr(self, "_retirement_registry_path", None)
        reservoir_path = lifecycle.state_path

        def _existing_bytes(path: Optional[Path]) -> Optional[bytes]:
            return path.read_bytes() if path is not None and path.exists() else None

        previous_file_bytes = {
            "active_pool": (active_path, _existing_bytes(active_path)),
            "retirement_registry": (
                registry_path,
                _existing_bytes(registry_path),
            ),
            "soft_pool_reservoir": (
                reservoir_path,
                _existing_bytes(reservoir_path),
            ),
        }

        previous_active_ids = {
            str(task.task_id)
            for task in (self._synthetic_tasks or [])
            if getattr(task, "task_id", None)
        }
        for task in tasks:
            task_id = str(task.task_id)
            result = dict(results.get(task_id, {}) or {})
            raw_scores = result.get("scores", [])
            scores = raw_scores if isinstance(raw_scores, Sequence) else []
            record = lifecycle.record_probe(
                task_id,
                scores,
                complete=bool(result.get("complete", False)),
                evolve_iteration=evolve_iteration,
                model_path=model_path,
            )
            if record.get("complete") is True:
                diagnostics["complete_count"] += 1
            else:
                diagnostics["incomplete_count"] += 1

        decisions = lifecycle.retirement_decisions()
        retirement_counts = lifecycle.apply_retirement_decisions(decisions)
        diagnostics["retired_mastered_count"] = retirement_counts[
            RETIRED_MASTERED
        ]
        diagnostics["retired_no_value_count"] = retirement_counts[
            RETIRED_NO_VALUE
        ]

        retired_ids = set(decisions)
        retained_tasks = [
            task
            for task in (self._synthetic_tasks or [])
            if str(task.task_id) not in retired_ids
        ]
        retained_ids = {str(task.task_id) for task in retained_tasks}
        retained_objectives = [
            objective
            for objective in (self._synthetic_task_objectives or [])
            if str(objective.task.task_id) in retained_ids
        ]
        available_slots = max(
            0,
            int(getattr(self, "max_synthetic_tasks", len(retained_tasks)))
            - len(retained_tasks),
        )
        activated = []
        # Reconcile the complete reservoir frontier, not only tasks promoted by
        # this probe. This lets first-pass frontier tasks that previously lost
        # an active-pool slot enter training when capacity becomes available.
        for task in lifecycle.frontier_tasks():
            task_id = str(task.task_id)
            if (
                available_slots <= 0
                or task_id in retained_ids
                or task_id in retired_ids
            ):
                continue
            task_copy = task
            retained_tasks.append(task_copy)
            retained_objectives.append(
                TaskObjective(
                    task=task_copy,
                    confidence=float(
                        (getattr(task_copy, "metadata", None) or {}).get(
                            "confidence", 0.0
                        )
                        or 0.0
                    ),
                    reward=(getattr(task_copy, "metadata", None) or {}).get(
                        "free_score_mean"
                    ),
                )
            )
            retained_ids.add(task_id)
            activated.append(task_id)
            available_slots -= 1

        self._synthetic_tasks = retained_tasks
        self._synthetic_task_objectives = retained_objectives
        diagnostics["activated_count"] = len(
            set(activated) - previous_active_ids
        )

        mastered_ids = {
            task_id
            for task_id, reason in decisions.items()
            if reason == RETIRED_MASTERED
        }
        if mastered_ids:
            self._retired_task_ids = set(
                getattr(self, "_retired_task_ids", set())
            ) | mastered_ids
            retired_hashes = {
                self._canonical_query_hash(lifecycle.task(task_id))
                for task_id in mastered_ids
                if lifecycle.task(task_id) is not None
                and self._canonical_query_hash(lifecycle.task(task_id))
            }
            self._retired_canonical_query_hashes = set(
                getattr(self, "_retired_canonical_query_hashes", set())
            ) | retired_hashes
            archive = copy.deepcopy(
                getattr(self, "_retired_task_archive", {})
            )
            for task_id in sorted(mastered_ids):
                retired_task = lifecycle.task(task_id)
                archive[task_id] = {
                    "task": (
                        self._serialize_task(retired_task)
                        if retired_task is not None
                        else {"task_id": task_id}
                    ),
                    "retired_at_evolve_iteration": int(evolve_iteration),
                    "retired_with_model_path": str(model_path),
                    "retirement_reason": RETIRED_MASTERED,
                    "soft_pool": lifecycle.entry(task_id) or {},
                }
            self._retired_task_archive = archive

        try:
            lifecycle.save()
            self._save_active_pool_tasks_atomic()
            if mastered_ids:
                self._save_retirement_registry()
        except Exception as exc:
            lifecycle.restore_snapshot(previous_lifecycle)
            self._synthetic_tasks = previous_tasks
            self._synthetic_task_objectives = previous_objectives
            self._retired_task_ids = previous_retired_ids
            self._retired_canonical_query_hashes = previous_retired_hashes
            self._retired_task_archive = previous_archive
            diagnostics["persistence_failure"] = True
            diagnostics["persistence_exception_type"] = type(exc).__name__
            diagnostics["activated_count"] = 0
            diagnostics["retired_mastered_count"] = 0
            diagnostics["retired_no_value_count"] = 0
            for label, (path, prior_bytes) in previous_file_bytes.items():
                if path is None:
                    continue
                try:
                    if prior_bytes is None:
                        if path.exists():
                            path.unlink()
                    else:
                        restore_path = path.with_name(
                            f".{path.name}.restore-{os.getpid()}"
                        )
                        restore_path.write_bytes(prior_bytes)
                        os.replace(restore_path, path)
                except Exception as restore_exc:
                    diagnostics[f"{label}_restore_failed"] = True
                    diagnostics[f"{label}_restore_exception_type"] = (
                        type(restore_exc).__name__
                    )
            diagnostics["state_counts"] = lifecycle.state_counts()
            self.last_soft_pool_diagnostics = diagnostics
            logger.warning(
                "[SG][SoftPool] Persistence failed with "
                f"{type(exc).__name__}; restored reservoir and active pool."
            )
            return diagnostics
        diagnostics["state_counts"] = lifecycle.state_counts()
        self.last_soft_pool_diagnostics = diagnostics
        logger.info(
            "[SG][SoftPool] "
            f"probed={len(tasks)} activated={len(activated)} "
            f"retired_mastered={diagnostics['retired_mastered_count']} "
            f"retired_no_value={diagnostics['retired_no_value_count']}"
        )
        return diagnostics

    def _save_retirement_registry(self) -> None:
        path = getattr(self, "_retirement_registry_path", None)
        if path is None:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = path.with_name(f".{path.name}.tmp")
        temp_path.write_text(
            json.dumps(
                {
                    "schema_version": 2,
                    "task_ids": sorted(self._retired_task_ids),
                    "canonical_query_hashes": sorted(
                        getattr(
                            self,
                            "_retired_canonical_query_hashes",
                            set(),
                        )
                    ),
                    "tasks": getattr(self, "_retired_task_archive", {}),
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        temp_path.replace(path)

    @property
    def has_synthetic_tasks(self) -> bool:
        """Whether synthetic tasks have already been generated."""
        return self._synthetic_tasks is not None and len(self._synthetic_tasks) > 0

    async def async_probe_active_pool_mastery(
        self,
        *,
        agent: Any,
        **kwargs: Any,
    ) -> SupervisionRecord:
        """Probe active synthetic tasks through Agent's shared async Broker."""
        return await self.probe_active_pool_mastery(
            inference=SupervisionInferencePort(agent),
            **kwargs,
        )

    async def probe_active_pool_mastery(
        self,
        *,
        inference: SupervisionInferencePort,
        evolve_iteration: int,
        model_path: str,
    ) -> SupervisionRecord:
        """Record one SG-owned mastery round at an Evolution boundary.

        This method only probes and persists mastery evidence. Active-pool and
        Replay mutations remain owned by the next maintenance transaction.
        """
        diagnostics: SupervisionRecord = {
            "enabled": False,
            "selected_count": 0,
            "recorded_task_count": 0,
            "complete_count": 0,
            "incomplete_count": 0,
            "candidate_count": 0,
        }
        config = self.pool_retirement_config
        active_tasks = list(getattr(self, "_synthetic_tasks", None) or [])
        if not config.enabled or not active_tasks:
            self.last_mastery_probe_diagnostics = diagnostics
            return diagnostics

        diagnostics["enabled"] = True
        diagnostics["selected_count"] = len(active_tasks)
        rollout_count = int(config.evolution_probe_rollouts)
        try:
            results = await self.task_filter.async_verify_mastery_free_rollouts(
                active_tasks,
                inference=inference,
                rollout_count=rollout_count,
            )
        except Exception as exc:
            diagnostics["incomplete_count"] = len(active_tasks)
            diagnostics["error_type"] = type(exc).__name__
            self.last_mastery_probe_diagnostics = diagnostics
            logger.warning(
                "[SG][MasteryProbe] Query-only probe failed with "
                f"{type(exc).__name__}; preserving prior mastery evidence."
            )
            return diagnostics

        rollout_results: Dict[str, List[SupervisionMapping]] = {}
        for task in active_tasks:
            task_id = str(task.task_id)
            result = dict(results.get(task_id, {}) or {})
            raw_scores = result.get("scores", [])
            scores = [
                float(score)
                for score in raw_scores
                if isinstance(score, (int, float))
                and not isinstance(score, bool)
                and math.isfinite(float(score))
            ] if isinstance(raw_scores, Sequence) else []
            rollout_results[task_id] = [
                {"score": score, "execution_valid": True}
                for score in scores
            ]

        recorded = self._record_mastery_rollout_results(
            rollout_results,
            evolve_iteration=int(evolve_iteration),
            model_path=str(model_path),
            expected_rollouts=rollout_count,
        )
        diagnostics["recorded_task_count"] = int(
            recorded["recorded_task_count"]
        )
        diagnostics["complete_count"] = int(
            recorded["complete_round_count"]
        )
        diagnostics["incomplete_count"] = (
            diagnostics["recorded_task_count"] - diagnostics["complete_count"]
        )
        active_ids = [str(task.task_id) for task in active_tasks]
        diagnostics["candidate_count"] = len(
            self.mastery_tracker.retirement_candidate_ids(active_ids)
        )
        self.last_mastery_probe_diagnostics = diagnostics
        logger.info(
            "[SG][MasteryProbe] evolution={} selected={} complete={} "
            "incomplete={} candidates={}",
            int(evolve_iteration),
            diagnostics["selected_count"],
            diagnostics["complete_count"],
            diagnostics["incomplete_count"],
            diagnostics["candidate_count"],
        )
        return diagnostics

    def _record_mastery_rollout_results(
        self,
        results_by_task: Mapping[str, Sequence[SupervisionMapping]],
        *,
        evolve_iteration: int,
        model_path: str,
        expected_rollouts: int,
    ) -> Dict[str, int]:
        """Persist SG-owned synthetic mastery evidence without inspecting Replay."""
        diagnostics = {
            "recorded_task_count": 0,
            "complete_round_count": 0,
            "full_score_round_count": 0,
            "stable_success_rate_round_count": 0,
        }
        if not self.pool_retirement_config.enabled:
            return diagnostics

        active_ids = {
            str(task.task_id)
            for task in (self._synthetic_tasks or [])
            if getattr(task, "task_id", None)
        }
        if not active_ids:
            return diagnostics

        for task_id, results in results_by_task.items():
            task_id = str(task_id)
            if task_id not in active_ids:
                continue
            if not isinstance(results, Sequence):
                continue
            sampled_round = self.mastery_tracker.record_sampled_round(
                task_id,
                results,
                evolve_iteration=evolve_iteration,
                model_path=model_path,
                expected_rollouts=expected_rollouts,
            )
            diagnostics["recorded_task_count"] += 1
            diagnostics["complete_round_count"] += int(
                sampled_round["complete"]
            )
            diagnostics["full_score_round_count"] += int(
                sampled_round.get("full_score", False)
            )
            if self.pool_retirement_config.mode == "success_rate":
                stable_round = (
                    bool(sampled_round.get("complete", False))
                    and float(sampled_round.get("success_rate", 0.0))
                    >= self.pool_retirement_config.success_rate_min
                    and float(sampled_round.get("mean_score", 0.0))
                    >= self.pool_retirement_config.history_mean_score_min
                )
                diagnostics["stable_success_rate_round_count"] += int(
                    stable_round
                )
        self.mastery_tracker.save()
        return diagnostics

    async def _verify_retirement_candidates(
        self,
        active_tasks: Sequence[Task],
        *,
        inference: SupervisionInferencePort,
    ) -> tuple[set[str], SupervisionRecord]:
        """Confirm mastery candidates without entering task synthesis filters."""
        diagnostics: SupervisionRecord = {
            "candidate_count": 0,
            "verified_count": 0,
            "verification_failed_count": 0,
            "verification_incomplete_count": 0,
            "verification_ability_failed_count": 0,
            "verification_results": {},
        }
        config = self.pool_retirement_config
        if not config.enabled:
            return set(), diagnostics

        task_by_id = {
            str(task.task_id): task
            for task in active_tasks
            if getattr(task, "task_id", None)
        }
        candidate_ids = self.mastery_tracker.retirement_candidate_ids(
            task_by_id.keys()
        )
        diagnostics["candidate_count"] = len(candidate_ids)
        if not candidate_ids:
            return set(), diagnostics

        candidates = [task_by_id[task_id] for task_id in candidate_ids]
        try:
            results = await self.task_filter.async_verify_mastery_free_rollouts(
                candidates,
                inference=inference,
                rollout_count=config.verification_rollouts,
            )
        except Exception as exc:
            diagnostics["verification_failed_count"] = len(candidate_ids)
            diagnostics["error_type"] = type(exc).__name__
            logger.warning(
                "[SG][Retirement] Query-only verification failed with "
                f"{type(exc).__name__}; keeping all candidate tasks."
            )
            return set(), diagnostics

        confirmed: set[str] = set()
        for task_id in candidate_ids:
            result = dict(results.get(task_id, {}) or {})
            if not bool(result.get("complete", False)):
                diagnostics["verification_failed_count"] += 1
                diagnostics["verification_incomplete_count"] += 1
                diagnostics["verification_results"][task_id] = result
                continue
            try:
                mean_score = float(result.get("mean_score", 0.0))
            except (TypeError, ValueError):
                diagnostics["verification_failed_count"] += 1
                diagnostics["verification_incomplete_count"] += 1
                diagnostics["verification_results"][task_id] = result
                continue
            if config.mode == "success_rate":
                raw_scores = result.get("scores", [])
                scores = [
                    float(score)
                    for score in raw_scores
                    if isinstance(score, (int, float))
                    and not isinstance(score, bool)
                    and math.isfinite(float(score))
                ]
                if len(scores) != config.verification_rollouts:
                    diagnostics["verification_failed_count"] += 1
                    diagnostics["verification_incomplete_count"] += 1
                    result["complete"] = False
                    diagnostics["verification_results"][task_id] = result
                    continue
                success_count = sum(
                    score >= config.success_score_threshold
                    for score in scores
                )
                success_rate = success_count / len(scores)
                result["success_count"] = success_count
                result["success_rate"] = success_rate
                result["success_score_threshold"] = (
                    config.success_score_threshold
                )
                verified = bool(
                    math.isfinite(mean_score)
                    and success_rate
                    >= config.verification_success_rate_min
                    and mean_score >= config.verification_mean_score_min
                )
                if verified:
                    confirmed.add(task_id)
                else:
                    diagnostics["verification_failed_count"] += 1
                    diagnostics["verification_ability_failed_count"] += 1
                    self.mastery_tracker.mark_verification_failure(task_id)
            elif (
                math.isfinite(mean_score)
                and mean_score >= config.verification_mean_score_min
            ):
                confirmed.add(task_id)
            else:
                diagnostics["verification_failed_count"] += 1
            diagnostics["verification_results"][task_id] = result
        if (
            config.mode == "success_rate"
            and diagnostics["verification_ability_failed_count"]
        ):
            self.mastery_tracker.save()
        diagnostics["verified_count"] = len(confirmed)
        return confirmed, diagnostics

    def _active_pool_tasks_path(self) -> Optional[Path]:
        """Return the persisted task list backing the current active pool."""
        active_pool_dir = getattr(self, "active_pool_dir", None)
        if active_pool_dir:
            return Path(active_pool_dir) / "final_synthetic_tasks_for_training.json"
        registry_path = getattr(self, "_retirement_registry_path", None)
        if registry_path is not None:
            return Path(registry_path).parent / "final_synthetic_tasks_for_training.json"
        return None

    def _save_active_pool_tasks_atomic(self) -> Optional[Path]:
        """Persist the active task list without entering task synthesis."""
        path = self._active_pool_tasks_path()
        if path is None:
            return None
        path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = path.with_name(f".{path.name}.tmp-{os.getpid()}")
        try:
            temp_path.write_text(
                json.dumps(
                    [
                        self._serialize_task(task)
                        for task in (self._synthetic_tasks or [])
                    ],
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
            os.replace(temp_path, path)
        finally:
            if temp_path.exists():
                temp_path.unlink()
        return path

    async def async_retire_mastered_tasks(
        self,
        *,
        agent: Any,
        **kwargs: Any,
    ) -> SupervisionRecord:
        """Retire mastered tasks through Agent's shared async Broker."""
        return await self.retire_mastered_tasks(
            inference=SupervisionInferencePort(agent),
            **kwargs,
        )

    async def retire_mastered_tasks(
        self,
        *,
        inference: SupervisionInferencePort,
        evolve_iteration: int,
        model_path: str,
        replay_task_remover: Optional[
            Callable[[Collection[str]], Mapping[str, Any]]
        ] = None,
        replay_task_restorer: Optional[
            Callable[[ReplayTaskRemovalSnapshot], Mapping[str, int]]
        ] = None,
    ) -> SupervisionRecord:
        """Retire mastered tasks independently of synthetic-pool refresh.

        Replay cleanup, the active pool, and the retirement registry form one
        transaction. Any persistence failure restores all three views.
        """
        diagnostics: SupervisionRecord = {
            "candidate_count": 0,
            "verified_count": 0,
            "retired_task_count": 0,
            "replay_cleanup_failed": False,
            "replay_cleanup_succeeded": False,
            "replay_cleanup_stats": {},
        }
        active_tasks = list(getattr(self, "_synthetic_tasks", None) or [])
        if not self.pool_retirement_config.enabled or not active_tasks:
            self.last_retirement_diagnostics = diagnostics
            return diagnostics

        confirmed_ids, verification = await self._verify_retirement_candidates(
            active_tasks,
            inference=inference,
        )
        diagnostics.update(verification)
        diagnostics["retired_task_count"] = 0
        if not confirmed_ids:
            self.mastery_tracker.save()
            self.last_retirement_diagnostics = diagnostics
            return diagnostics

        if replay_task_remover is None or replay_task_restorer is None:
            diagnostics["replay_cleanup_failed"] = True
            diagnostics["replay_cleanup_error"] = (
                "replay_transaction_callbacks_unavailable"
            )
            self.mastery_tracker.save()
            self.last_retirement_diagnostics = diagnostics
            return diagnostics

        try:
            cleanup_result = dict(replay_task_remover(confirmed_ids) or {})
            replay_rollback_snapshot = cleanup_result.pop(
                "_rollback_snapshot",
                None,
            )
        except Exception as exc:
            diagnostics["replay_cleanup_failed"] = True
            diagnostics["replay_cleanup_exception_type"] = type(exc).__name__
            self.mastery_tracker.save()
            self.last_retirement_diagnostics = diagnostics
            logger.warning(
                "[SG][Retirement] Replay cleanup failed with "
                f"{type(exc).__name__}; keeping candidate tasks."
            )
            return diagnostics

        previous_state = self._capture_active_pool_state()
        previous_retired_ids = set(getattr(self, "_retired_task_ids", set()))
        previous_retired_hashes = set(
            getattr(self, "_retired_canonical_query_hashes", set())
        )
        previous_archive = copy.deepcopy(
            getattr(self, "_retired_task_archive", {})
        )
        active_path = self._active_pool_tasks_path()
        registry_path = getattr(self, "_retirement_registry_path", None)
        soft_lifecycle = getattr(self, "soft_pool_lifecycle", None)
        soft_lifecycle_enabled = bool(
            soft_lifecycle is not None and soft_lifecycle.config.enabled
        )
        previous_soft_snapshot = (
            soft_lifecycle.snapshot() if soft_lifecycle_enabled else None
        )
        soft_state_path = (
            soft_lifecycle.state_path if soft_lifecycle_enabled else None
        )
        previous_active_bytes = (
            active_path.read_bytes()
            if active_path is not None and active_path.exists()
            else None
        )
        previous_registry_bytes = (
            registry_path.read_bytes()
            if registry_path is not None and registry_path.exists()
            else None
        )
        previous_soft_state_bytes = (
            soft_state_path.read_bytes()
            if soft_state_path is not None and soft_state_path.exists()
            else None
        )

        retired_tasks = {
            str(task.task_id): task
            for task in active_tasks
            if str(task.task_id) in confirmed_ids
        }
        retired_hashes = {
            self._canonical_query_hash(task)
            for task in retired_tasks.values()
            if self._canonical_query_hash(task)
        }
        retained_tasks = [
            task
            for task in active_tasks
            if str(task.task_id) not in confirmed_ids
        ]
        retained_objects = {id(task) for task in retained_tasks}
        retained_objectives = [
            objective
            for objective in (self._synthetic_task_objectives or [])
            if id(objective.task) in retained_objects
        ]

        self._synthetic_tasks = retained_tasks
        self._synthetic_task_objectives = retained_objectives
        self._retired_task_ids = previous_retired_ids | set(confirmed_ids)
        self._retired_canonical_query_hashes = previous_retired_hashes | retired_hashes
        retirement_archive = copy.deepcopy(previous_archive)
        for task_id in sorted(confirmed_ids):
            task = retired_tasks.get(task_id)
            retirement_archive[task_id] = {
                "task": (
                    self._serialize_task(task)
                    if task is not None
                    else {"task_id": task_id}
                ),
                "retired_at_evolve_iteration": int(evolve_iteration),
                "retired_with_model_path": str(model_path),
                "mastery": self.mastery_tracker.task_state(task_id),
                "verification": dict(
                    verification.get("verification_results", {}).get(task_id, {})
                ),
                "replay_cleanup": cleanup_result,
            }
        self._retired_task_archive = retirement_archive

        try:
            self._save_active_pool_tasks_atomic()
            self.mastery_tracker.save()
            self._save_retirement_registry()
            if soft_lifecycle_enabled:
                soft_lifecycle.apply_retirement_decisions(
                    {
                        task_id: RETIRED_MASTERED
                        for task_id in confirmed_ids
                    }
                )
                soft_lifecycle.save()
        except Exception as exc:
            self._restore_active_pool_state(previous_state)
            self._retired_task_ids = previous_retired_ids
            self._retired_canonical_query_hashes = previous_retired_hashes
            self._retired_task_archive = previous_archive
            if soft_lifecycle_enabled and previous_soft_snapshot is not None:
                soft_lifecycle.restore_snapshot(previous_soft_snapshot)
            diagnostics["persistence_failure"] = True
            diagnostics["persistence_exception_type"] = type(exc).__name__
            diagnostics["replay_cleanup_rolled_back"] = False

            for path, previous_bytes, label in (
                (active_path, previous_active_bytes, "active_pool"),
                (registry_path, previous_registry_bytes, "retirement_registry"),
                (
                    soft_state_path,
                    previous_soft_state_bytes,
                    "soft_pool_reservoir",
                ),
            ):
                if path is None:
                    continue
                try:
                    if previous_bytes is None:
                        if path.exists():
                            path.unlink()
                    else:
                        restore_temp = path.with_name(
                            f".{path.name}.restore-{os.getpid()}"
                        )
                        restore_temp.write_bytes(previous_bytes)
                        os.replace(restore_temp, path)
                except Exception as restore_exc:
                    diagnostics[f"{label}_restore_failed"] = True
                    diagnostics[f"{label}_restore_exception_type"] = (
                        type(restore_exc).__name__
                    )

            if replay_rollback_snapshot is not None:
                try:
                    rollback_stats = dict(
                        replay_task_restorer(replay_rollback_snapshot) or {}
                    )
                    diagnostics["replay_cleanup_rolled_back"] = True
                    diagnostics["replay_rollback_stats"] = rollback_stats
                except Exception as restore_exc:
                    diagnostics["replay_rollback_failed"] = True
                    diagnostics["replay_rollback_exception_type"] = (
                        type(restore_exc).__name__
                    )
            else:
                diagnostics["replay_rollback_unavailable"] = True
            self.last_retirement_diagnostics = diagnostics
            logger.warning(
                "[SG][Retirement] Persistence failed with "
                f"{type(exc).__name__}; restored the active pool."
            )
            return diagnostics

        diagnostics["replay_cleanup_succeeded"] = True
        diagnostics["replay_cleanup_stats"] = cleanup_result
        diagnostics["retired_task_count"] = len(confirmed_ids)
        self.last_retirement_diagnostics = diagnostics
        logger.info(
            "[SG][Retirement] Retired {} mastered synthetic task(s); "
            "{} task(s) remain active.",
            len(confirmed_ids),
            len(retained_tasks),
        )
        return diagnostics

    @property
    def has_pending_refresh(self) -> bool:
        return self._pending_refresh is not None

    def plan_maintenance(
        self,
        *,
        evolve_iteration: int,
        model_path: str,
    ) -> SupervisionMaintenancePlan:
        """Inspect SG-owned state and select independent maintenance actions.

        This method only reads lifecycle state. In particular, it never probes,
        retires, refreshes, persists, or mutates the active task pool.
        """
        active_tasks = list(getattr(self, "_synthetic_tasks", None) or [])
        active_task_ids = {
            str(task.task_id)
            for task in active_tasks
        }

        retire_mastered = False
        retirement_config = getattr(
            self,
            "pool_retirement_config",
            None,
        )
        mastery_tracker = getattr(self, "mastery_tracker", None)
        if (
            retirement_config is not None
            and retirement_config.enabled
            and mastery_tracker is not None
            and active_task_ids
        ):
            retire_mastered = bool(
                mastery_tracker.retirement_candidate_ids(active_task_ids)
            )

        probe_soft_pool = False
        lifecycle = getattr(self, "soft_pool_lifecycle", None)
        if lifecycle is not None and lifecycle.config.enabled:
            has_probe_candidates = bool(
                lifecycle.select_probe_tasks(
                    evolve_iteration,
                    model_path,
                )
            )
            has_retirement_decisions = bool(
                lifecycle.retirement_decisions()
            )
            available_slots = max(
                0,
                int(
                    getattr(
                        self,
                        "max_synthetic_tasks",
                        len(active_tasks),
                    )
                )
                - len(active_task_ids),
            )
            has_inactive_frontier = bool(
                available_slots > 0
                and any(
                    str(task.task_id) not in active_task_ids
                    for task in lifecycle.frontier_tasks()
                )
            )
            probe_soft_pool = bool(
                has_probe_candidates
                or has_retirement_decisions
                or has_inactive_frontier
            )

        return SupervisionMaintenancePlan(
            probe_soft_pool=probe_soft_pool,
            retire_mastered=retire_mastered,
            refresh_pool=bool(
                getattr(self, "_pending_refresh", None) is not None
            ),
        )

    def request_refresh(
        self,
        model_path: str,
        evolve_iteration: int,
        test_metric: float,
    ) -> bool:
        if not self.refresh_enabled or not model_path:
            return False
        current_test_sr = float(test_metric)
        if not math.isfinite(current_test_sr):
            raise ValueError("pool refresh test_metric must be finite")
        anchor = getattr(
            self,
            "last_successful_refresh_test_sr",
            None,
        )
        threshold = float(
            getattr(self, "refresh_min_test_sr_delta", 0.0)
        )
        test_sr_delta = (
            None
            if anchor is None
            else current_test_sr - float(anchor)
        )
        delta_reached = bool(
            anchor is None
            or (
                test_sr_delta is not None
                and test_sr_delta + 1e-12 >= threshold
            )
        )
        configured_min_interval = int(
            getattr(self, "refresh_min_evolution_interval", 0)
        )
        controlled_maintenance = (
            _metacognitive_controlled_maintenance_enabled(
                getattr(self, "config", {}) or {}
            )
        )
        min_interval = (
            configured_min_interval
            if controlled_maintenance
            else 0
        )
        generated_at = getattr(
            self,
            "generated_at_evolve_iteration",
            None,
        )
        evolutions_since_last_refresh = (
            None
            if generated_at is None
            else int(evolve_iteration) - int(generated_at)
        )
        interval_reached = bool(
            min_interval == 0
            or evolutions_since_last_refresh is None
            or evolutions_since_last_refresh >= min_interval
        )
        requested = bool(delta_reached and interval_reached)
        if not delta_reached:
            reason = "delta_below_threshold"
        elif not interval_reached:
            reason = "interval_below_minimum"
        elif anchor is None:
            reason = "first_refresh"
        else:
            reason = "gates_reached"
        self.last_refresh_gate_diagnostics = {
            "current_test_sr": current_test_sr,
            "last_successful_refresh_test_sr": anchor,
            "test_sr_delta": test_sr_delta,
            "min_test_sr_delta": threshold,
            "evolutions_since_last_refresh": (
                evolutions_since_last_refresh
            ),
            "configured_min_refresh_interval_evolutions": (
                configured_min_interval
            ),
            "min_refresh_interval_evolutions": min_interval,
            "metacognitive_controlled_maintenance": (
                controlled_maintenance
            ),
            "interval_reached": interval_reached,
            "requested": requested,
            "skipped_by_delta": not delta_reached,
            "skipped_by_interval": not interval_reached,
            "decision": "requested" if requested else "skipped",
            "reason": reason,
        }
        logger.info(
            "[SG][RefreshGate] current_test_sr="
            f"{current_test_sr:.6f} "
            "last_successful_refresh_test_sr="
            f"{anchor if anchor is not None else 'none'} "
            "test_sr_delta="
            f"{test_sr_delta if test_sr_delta is not None else 'none'} "
            f"min_test_sr_delta={threshold:.6f} "
            "evolutions_since_last_refresh="
            f"{evolutions_since_last_refresh if evolutions_since_last_refresh is not None else 'none'} "
            "configured_min_refresh_interval_evolutions="
            f"{configured_min_interval} "
            f"min_refresh_interval_evolutions={min_interval} "
            "metacognitive_controlled_maintenance="
            f"{controlled_maintenance} "
            f"decision={'requested' if requested else 'skipped'} "
            f"reason={reason}"
        )
        if not requested:
            return False
        request = PoolRefreshRequest(
            model_path=str(model_path),
            evolve_iteration=int(evolve_iteration),
            test_metric=current_test_sr,
        )
        if request == self._pending_refresh:
            return True
        self._pending_refresh = request
        return True

    def request_replenishment(
        self,
        model_path: str,
        evolve_iteration: int,
        active_consumers: Optional[Collection[str]] = None,
    ) -> bool:
        """Queue a normal filtered build when an active consumer lacks tasks.

        Call after probing/retirement so routing observes the current active
        pool. An empty initialized pool is eligible; initial generation remains
        responsible for an uninitialized pool. Existing refresh requests win.
        Shortage has its own cooldown, independent of promotion and SR delta.
        """
        if (
            not getattr(self, "refresh_enabled", False)
            or not getattr(self, "replenish_on_shortage", False)
            or not model_path
            or self._synthetic_tasks is None
            or self._pending_refresh is not None
        ):
            return False
        consumers = (
            ("trainer", "symbolic")
            if active_consumers is None
            else tuple(sorted(set(active_consumers)))
        )
        eligible_counts = {
            consumer: len(
                self.consumer_router.select(self._synthetic_tasks, consumer)
            )
            for consumer in consumers
        }
        minimum = self.replenish_min_pool_size
        shortage = any(count < minimum for count in eligible_counts.values())
        # Even zero configuration permits at most one request per evolution.
        interval = max(1, self.replenish_min_interval_evolutions)
        previous_iterations = [
            value
            for value in (
                getattr(self, "generated_at_evolve_iteration", None),
                getattr(self, "last_refresh_attempt_evolve_iteration", None),
                getattr(self, "_last_replenishment_requested_iteration", None),
            )
            if value is not None
        ]
        elapsed = (
            int(evolve_iteration) - max(previous_iterations)
            if previous_iterations else None
        )
        interval_reached = elapsed is None or elapsed >= interval
        requested = shortage and interval_reached
        reason = (
            "pool_sufficient" if not shortage
            else "consumer_pool_shortage" if interval_reached
            else "replenishment_interval_below_minimum"
        )
        self.last_refresh_gate_diagnostics = {
            "eligible_counts": eligible_counts,
            "replenish_min_pool_size": minimum,
            "min_refresh_interval_evolutions": interval,
            "evolutions_since_last_refresh": elapsed,
            "interval_reached": interval_reached,
            "requested": requested,
            "skipped_by_delta": False,
            "skipped_by_interval": shortage and not interval_reached,
            "decision": "requested" if requested else "skipped",
            "reason": reason,
        }
        logger.info(
            f"[SG][ReplenishmentGate] eligible={eligible_counts} "
            f"minimum={minimum} interval={interval} elapsed={elapsed} "
            f"decision={'requested' if requested else 'skipped'} reason={reason}"
        )
        if not requested:
            return False
        self._last_replenishment_requested_iteration = int(evolve_iteration)
        self._pending_refresh = PoolRefreshRequest(
            model_path=str(model_path),
            evolve_iteration=int(evolve_iteration),
            test_metric=None,
            reason="consumer_pool_shortage",
        )
        return True

    def _sample_previous_candidates(
        self,
        new_candidate_count: int,
        refresh_seed: int,
        previous_tasks: Optional[Sequence[Task]] = None,
    ) -> List[Task]:
        if new_candidate_count <= 0 or self.old_pool_candidate_ratio <= 0.0:
            return []
        candidates = (
            self._synthetic_tasks
            if previous_tasks is None
            else previous_tasks
        )
        if not candidates:
            return []

        limit = math.floor(
            new_candidate_count
            * self.old_pool_candidate_ratio
            / (1.0 - self.old_pool_candidate_ratio)
        )
        if limit <= 0:
            return []

        grouped: Dict[str, List[Task]] = {}
        for index, task in enumerate(candidates):
            metadata = getattr(task, "metadata", None)
            source_task_id = (
                metadata.get("source_task_id")
                if isinstance(metadata, Mapping)
                else None
            )
            source_family = source_task_id or getattr(task, "task_id", None)
            if source_family is None:
                source_family = f"missing-source-{index}"
            grouped.setdefault(str(source_family), []).append(task)

        rng = random.Random(refresh_seed)
        source_families = list(grouped)
        rng.shuffle(source_families)
        for tasks in grouped.values():
            rng.shuffle(tasks)

        selected: List[Task] = []
        group_offsets = {source_family: 0 for source_family in source_families}
        while len(selected) < min(limit, len(candidates)):
            progressed = False
            for source_family in source_families:
                offset = group_offsets[source_family]
                family_tasks = grouped[source_family]
                if offset >= len(family_tasks):
                    continue
                task_copy = copy.deepcopy(family_tasks[offset])
                group_offsets[source_family] = offset + 1
                self._clear_previous_validation_metadata(task_copy)
                selected.append(task_copy)
                progressed = True
                if len(selected) >= limit:
                    break
            if not progressed:
                break
        return selected

    def _clear_previous_validation_metadata(self, task: Task) -> None:
        metadata = dict(getattr(task, "metadata", None) or {})
        for key in list(metadata):
            if key in _STALE_VALIDATION_EXACT_FIELDS or key.startswith(
                _STALE_VALIDATION_PREFIXES
            ):
                metadata.pop(key)
        metadata["candidate_origin"] = "previous"
        metadata["validation_input_query"] = str(task.query or "")
        task.metadata = metadata

    def get_funnel_metrics(self) -> Dict[str, Union[int, float]]:
        """Return zero-safe synthesis funnel metrics for experiment tracking."""
        summary_stats = (
            getattr(
                getattr(self, "summarizer", None),
                "last_summary_stats",
                {},
            )
            or {}
        )
        validation_results = (
            getattr(
                getattr(self, "task_filter", None),
                "last_validation_results",
                [],
            )
            or []
        )
        composition_counts = getattr(
            self,
            "last_composition_counts",
            {},
        )
        if not isinstance(composition_counts, Mapping):
            composition_counts = {}
        active_tasks = list(getattr(self, "_synthetic_tasks", None) or [])
        structural_counts: Counter[str] = Counter()
        for task in active_tasks:
            metadata = _task_metadata(task)
            composition = metadata.get("composition")
            declared = metadata.get("difficulty_features")
            structural_level = None
            if isinstance(composition, Mapping):
                structural_level = composition.get("structural_level")
            if not structural_level and isinstance(declared, Mapping):
                structural_level = declared.get("structural_level")
            if structural_level in {"medium", "hard", "very_hard"}:
                structural_counts[str(structural_level)] += 1
        pool_target = max(
            0,
            _metric_int(
                getattr(
                    self,
                    "max_synthetic_tasks",
                    getattr(self, "min_refreshed_pool_size", 0),
                )
            ),
        )
        refresh_gate = dict(
            getattr(self, "last_refresh_gate_diagnostics", {}) or {}
        )
        refresh_delta = refresh_gate.get("test_sr_delta")
        if not isinstance(refresh_delta, (int, float)) or isinstance(
            refresh_delta,
            bool,
        ):
            refresh_delta = 0.0
        refresh_anchor = getattr(
            self,
            "last_successful_refresh_test_sr",
            None,
        )
        if not isinstance(refresh_anchor, (int, float)) or isinstance(
            refresh_anchor,
            bool,
        ):
            refresh_anchor = 0.0
        free_rollouts = max(
            1,
            _metric_int(
                getattr(
                    getattr(self, "task_filter", None),
                    "free_rollouts",
                    6,
                )
            ),
        )
        free_success_histogram = self._free_success_histogram(
            validation_results,
            free_rollouts=free_rollouts,
        )
        slot_metric_labels = {
            "dynamic_selection": "Dynamic_Selection",
            "set_or_aggregation": "Set_Or_Aggregation",
            "conditional_cross_app": "Conditional_Cross_App",
            "state_verification": "State_Verification",
        }
        slot_planned = summary_stats.get("slot_planned_distribution", {})
        if not isinstance(slot_planned, Mapping):
            slot_planned = {}
        slot_parsed = summary_stats.get("slot_parsed_distribution", {})
        if not isinstance(slot_parsed, Mapping):
            slot_parsed = {}
        slot_accepted = summary_stats.get("slot_accepted_distribution", {})
        if not isinstance(slot_accepted, Mapping):
            slot_accepted = {}
        slot_skipped = summary_stats.get("slot_skipped_distribution", {})
        if not isinstance(slot_skipped, Mapping):
            slot_skipped = {}
        difficulty_metric_labels = {
            "medium": "Medium",
            "hard": "Hard",
            "very_hard": "Very_Hard",
        }
        difficulty_distributions = {}
        for stage in ("planned", "parsed", "accepted", "skipped"):
            values = summary_stats.get(
                f"difficulty_{stage}_distribution",
                {},
            )
            difficulty_distributions[stage] = (
                values if isinstance(values, Mapping) else {}
            )
        rotation = getattr(self, "last_rotation_diagnostics", {}) or {}
        if not isinstance(rotation, Mapping):
            rotation = {}
        rotation_buckets = rotation.get("bucket_counts", {})
        if not isinstance(rotation_buckets, Mapping):
            rotation_buckets = {}
        selected_rotation_buckets = rotation.get(
            "selected_bucket_counts",
            {},
        )
        if not isinstance(selected_rotation_buckets, Mapping):
            selected_rotation_buckets = {}
        transfer_preferred_count = sum(
            1
            for task in active_tasks
            if _metric_float(
                _task_metadata(task).get("transfer_quality_score", 0.0)
            )
            > 0.0
        )
        return {
            "Middle/SupervisionGeneration_Parsed_Candidate_Count": int(
                summary_stats.get("parsed_candidate_count", 0)
            ),
            "Middle/SupervisionGeneration_Grounding_Rejected_Count": int(
                summary_stats.get("grounding_rejected_count", 0)
            ),
            "Middle/SupervisionGeneration_Grounded_Accepted_Count": int(
                summary_stats.get("grounded_accepted_count", 0)
            ),
            "Middle/SupervisionGeneration_Guided_Feasible_Count": sum(
                1 for result in validation_results if result.get("guided_feasible")
            ),
            "Middle/SupervisionGeneration_Query_Only_Frontier_Count": sum(
                1 for result in validation_results if result.get("frontier_selected")
            ),
            "Middle/SupervisionGeneration_Synthetic_Pool_Size": len(
                getattr(self, "_synthetic_tasks", None) or []
            ),
            "Middle/SupervisionGeneration_Pool_Version": max(
                0,
                _metric_int(getattr(self, "pool_version", 0)),
            ),
            "Middle/SupervisionGeneration_Refresh_Attempts": max(
                0,
                _metric_int(
                    getattr(self, "last_refresh_attempt_count", 0)
                ),
            ),
            "Middle/SupervisionGeneration_Refresh_Success": int(
                getattr(self, "refresh_status", "idle") == "success"
            ),
            "Middle/SupervisionGeneration_Pool_Size": len(
                getattr(self, "_synthetic_tasks", None) or []
            ),
            "Middle/SupervisionGeneration_Old_Task_Ratio": _metric_float(
                getattr(self, "last_old_task_ratio", 0.0)
            ),
            "Middle/SupervisionGeneration_Mean_Learnability_Gap": _metric_float(
                getattr(self, "last_mean_gap", 0.0)
            ),
            "Middle/SupervisionGeneration_Mean_Free_Uncertainty": _metric_float(
                getattr(self, "last_mean_free_std", 0.0)
            ),
            "Middle/SupervisionGeneration_Single_Domain_Count": max(
                0,
                _metric_int(composition_counts.get("single_domain", 0)),
            ),
            "Middle/SupervisionGeneration_Two_Domain_Count": max(
                0,
                _metric_int(composition_counts.get("two_domain", 0)),
            ),
            "Middle/SupervisionGeneration_Three_Plus_Domain_Count": max(
                0,
                _metric_int(
                    composition_counts.get("three_or_more_domain", 0)
                ),
            ),
            "Middle/SupervisionGeneration_Pool_Target": pool_target,
            "Middle/SupervisionGeneration_Below_Target": int(
                bool(active_tasks)
                and pool_target > 0
                and len(active_tasks) < pool_target
            ),
            "Middle/SupervisionGeneration_Structural_Medium_Count": structural_counts.get(
                "medium",
                0,
            ),
            "Middle/SupervisionGeneration_Structural_Hard_Count": structural_counts.get(
                "hard",
                0,
            ),
            "Middle/SupervisionGeneration_Structural_Very_Hard_Count": (
                structural_counts.get("very_hard", 0)
            ),
            "Middle/SupervisionGeneration_Transfer_Preferred_Count": (
                transfer_preferred_count
            ),
            "Middle/SupervisionGeneration_Rotation_Selected_Count": _metric_int(
                rotation.get("selected_count", 0)
            ),
            "Middle/SupervisionGeneration_Rotation_Rested_Count": _metric_int(
                rotation.get("rested_count", 0)
            ),
            **{
                f"Middle/SupervisionGeneration_Rotation_{bucket.title()}_Count": (
                    _metric_int(rotation_buckets.get(bucket, 0))
                )
                for bucket in (
                    "cold_start",
                    "frontier",
                    "hard_audit",
                    "mastery_audit",
                )
            },
            **{
                (
                    "Middle/SupervisionGeneration_Rotation_Selected_"
                    f"{bucket.title()}_Count"
                ): _metric_int(selected_rotation_buckets.get(bucket, 0))
                for bucket in (
                    "cold_start",
                    "frontier",
                    "hard_audit",
                    "mastery_audit",
                )
            },
            **{
                f"Middle/SupervisionGeneration_Slot_{label}_Planned": max(
                    0,
                    _metric_int(slot_planned.get(slot, 0)),
                )
                for slot, label in slot_metric_labels.items()
            },
            **{
                f"Middle/SupervisionGeneration_Slot_{label}_Parsed": max(
                    0,
                    _metric_int(slot_parsed.get(slot, 0)),
                )
                for slot, label in slot_metric_labels.items()
            },
            **{
                f"Middle/SupervisionGeneration_Slot_{label}_Accepted": max(
                    0,
                    _metric_int(slot_accepted.get(slot, 0)),
                )
                for slot, label in slot_metric_labels.items()
            },
            **{
                f"Middle/SupervisionGeneration_Slot_{label}_Skipped": max(
                    0,
                    _metric_int(slot_skipped.get(slot, 0)),
                )
                for slot, label in slot_metric_labels.items()
            },
            **{
                (
                    f"Middle/SupervisionGeneration_Difficulty_{label}_"
                    f"{stage.title()}"
                ): max(
                    0,
                    _metric_int(
                        difficulty_distributions[stage].get(level, 0)
                    ),
                )
                for stage in ("planned", "parsed", "accepted", "skipped")
                for level, label in difficulty_metric_labels.items()
            },
            **{
                (
                    "Middle/SupervisionGeneration_Free_Success_"
                    f"{success_count}_of_{free_rollouts}_Count"
                ): count
                for success_count, count in (
                    (
                        index,
                        free_success_histogram.get(
                            f"{index}/{free_rollouts}",
                            0,
                        ),
                    )
                    for index in range(free_rollouts + 1)
                )
            },
            "Middle/SupervisionGeneration_Retirement_Candidate_Count": _metric_int(
                getattr(self, "last_retirement_diagnostics", {}).get(
                    "candidate_count",
                    0,
                )
            ),
            "Middle/SupervisionGeneration_Retired_Task_Count": _metric_int(
                getattr(self, "last_retirement_diagnostics", {}).get(
                    "retired_task_count",
                    0,
                )
            ),
            "Middle/SupervisionGeneration_Retirement_Verified_Count": _metric_int(
                getattr(self, "last_retirement_diagnostics", {}).get(
                    "verified_count",
                    0,
                )
            ),
            "Middle/SupervisionGeneration_Retirement_Verification_Failed_Count": (
                _metric_int(
                    getattr(self, "last_retirement_diagnostics", {}).get(
                        "verification_failed_count",
                        0,
                    )
                )
            ),
            "Middle/SupervisionGeneration_Retirement_Verification_Incomplete_Count": (
                _metric_int(
                    getattr(self, "last_retirement_diagnostics", {}).get(
                        "verification_incomplete_count",
                        0,
                    )
                )
            ),
            "Middle/SupervisionGeneration_Retirement_Replay_Trajectories_Removed": (
                _metric_int(
                    getattr(self, "last_retirement_diagnostics", {})
                    .get("replay_cleanup_stats", {})
                    .get("removed_trajectory_count", 0)
                )
            ),
            "Middle/SupervisionGeneration_Retirement_Replay_Samples_Removed": (
                _metric_int(
                    getattr(self, "last_retirement_diagnostics", {})
                    .get("replay_cleanup_stats", {})
                    .get("removed_training_sample_count", 0)
                )
            ),
            "Middle/SupervisionGeneration_Refresh_Test_SR_Delta": float(
                refresh_delta
            ),
            "Middle/SupervisionGeneration_Refresh_Min_Test_SR_Delta": float(
                getattr(self, "refresh_min_test_sr_delta", 0.0)
            ),
            "Middle/SupervisionGeneration_Refresh_Requested": int(
                bool(refresh_gate.get("requested", False))
            ),
            "Middle/SupervisionGeneration_Refresh_Skipped_By_Delta": int(
                bool(refresh_gate.get("skipped_by_delta", False))
            ),
            "Middle/SupervisionGeneration_Last_Successful_Refresh_Test_SR": float(
                refresh_anchor
            ),
        }

    def _record_active_pool_diagnostics(
        self,
        result: PoolBuildResult,
    ) -> None:
        tasks = list(result.selected_tasks or [])
        previous_count = sum(
            1
            for task in tasks
            if _task_metadata(task).get("candidate_origin") == "previous"
        )
        self.last_old_task_ratio = (
            min(1.0, previous_count / len(tasks)) if tasks else 0.0
        )
        self.last_mean_gap = _mean_task_metadata(
            tasks,
            "learnability_gap",
        )
        self.last_mean_free_std = _mean_task_metadata(
            tasks,
            "free_score_std",
        )

        counts = {
            bucket: sum(
                1
                for task in tasks
                if _task_metadata(task).get("composition_bucket") == bucket
            )
            for bucket in (
                "single_domain",
                "two_domain",
                "three_or_more_domain",
            )
        }
        self.last_composition_counts = counts

    def _clear_active_pool_diagnostics(self) -> None:
        self.last_old_task_ratio = 0.0
        self.last_mean_gap = 0.0
        self.last_mean_free_std = 0.0
        self.last_composition_counts = {
            "single_domain": 0,
            "two_domain": 0,
            "three_or_more_domain": 0,
        }

    def should_activate(self, current_iteration: int) -> bool:
        """
        Determine whether to activate Supervision Generation.

        Based on progressive bootstrapping:
        enable only after the model has trained for enough rounds,
        avoiding low-quality tasks from the weaker initial model.

        Args:
            current_iteration: Current evolution iteration
        """
        return current_iteration >= self.min_model_iteration

    def _compute_tasks_hash(self, source_task_ids: List[str]) -> str:
        """For checkpoint consistency validation."""
        import hashlib
        combined = "|".join(f"{tid}" for tid in source_task_ids)
        return hashlib.md5(combined.encode()).hexdigest()

    def _candidate_validation_budget(self) -> int:
        return int(self._candidate_budget_diagnostics()["effective_budget"])

    def _candidate_budget_diagnostics(self) -> Dict[str, int]:
        oversample_limit = math.ceil(
            self.max_synthetic_tasks * self.candidate_oversample_ratio
        )
        selector = getattr(self, "candidate_preselector", None)
        selector_config = getattr(selector, "config", None)
        selector_enabled = bool(
            getattr(selector_config, "enabled", False)
        )
        preselection_limit = (
            int(getattr(selector_config, "target_size"))
            if selector_enabled
            else int(self.max_candidates_per_evolution)
        )
        effective_budget = min(
            int(self.max_candidates_per_evolution),
            int(oversample_limit),
            preselection_limit,
        )
        return {
            "max_candidates_per_evolution": int(
                self.max_candidates_per_evolution
            ),
            "max_synthetic_tasks_x_oversample": int(oversample_limit),
            "candidate_preselection_target_size": int(preselection_limit),
            "effective_budget": int(effective_budget),
        }

    def _plan_exploration_anchors(
        self,
        task_ids: Sequence[str],
        refresh_seed: int,
    ):
        planner = getattr(self, "coverage_planner", None)
        if planner is None:
            return [None] * len(task_ids), {
                "enabled": False,
                "scheduled_run_count": 0,
                "scheduled_anchor_distribution": {},
            }
        anchors = planner.plan(task_ids, seed=refresh_seed)
        return anchors, planner.diagnostics(anchors)

    @staticmethod
    def _trajectory_coverage_diagnostics(
        trajectories: Sequence[ExplorationTrajectory],
    ) -> SupervisionRecord:
        scheduled: Counter[str] = Counter()
        observed_anchors: Counter[str] = Counter()
        successful_anchors: Counter[str] = Counter()
        observed_domains: Counter[str] = Counter()
        successful_domains: Counter[str] = Counter()
        dependency_pairs: Counter[str] = Counter()
        reminder_count = 0
        for trajectory in trajectories:
            metadata = getattr(trajectory, "metadata", None) or {}
            anchor = str(
                metadata.get("coverage_anchor_domain", "")
            ).strip().lower()
            if anchor:
                scheduled[anchor] += 1
                if metadata.get("coverage_anchor_observed"):
                    observed_anchors[anchor] += 1
                if metadata.get("coverage_anchor_successful"):
                    successful_anchors[anchor] += 1
            observed_domains.update(
                str(domain).strip().lower()
                for domain in metadata.get(
                    "observed_business_domains",
                    [],
                )
                if str(domain).strip()
            )
            successful_domains.update(
                str(domain).strip().lower()
                for domain in metadata.get(
                    "successful_business_domains",
                    [],
                )
                if str(domain).strip()
            )
            for edge in metadata.get(
                "successful_dependency_edges",
                [],
            ):
                if (
                    isinstance(edge, (list, tuple))
                    and len(edge) == 2
                    and all(str(item).strip() for item in edge)
                ):
                    dependency_pairs[
                        f"{str(edge[0]).strip().lower()}->"
                        f"{str(edge[1]).strip().lower()}"
                    ] += 1
            reminder_count += int(
                bool(metadata.get("anchor_reminder_emitted"))
            )
        anchor_rates = {
            anchor: {
                "scheduled": count,
                "observed": observed_anchors[anchor],
                "successful": successful_anchors[anchor],
                "observed_rate": (
                    observed_anchors[anchor] / count if count else 0.0
                ),
                "successful_rate": (
                    successful_anchors[anchor] / count if count else 0.0
                ),
            }
            for anchor, count in sorted(scheduled.items())
        }
        return {
            "scheduled_anchor_distribution": dict(sorted(scheduled.items())),
            "observed_anchor_distribution": dict(
                sorted(observed_anchors.items())
            ),
            "successful_anchor_distribution": dict(
                sorted(successful_anchors.items())
            ),
            "anchor_rates": anchor_rates,
            "observed_business_domain_distribution": dict(
                sorted(observed_domains.items())
            ),
            "successful_business_domain_distribution": dict(
                sorted(successful_domains.items())
            ),
            "successful_dependency_pair_distribution": dict(
                sorted(dependency_pairs.items())
            ),
            "anchor_reminder_count": reminder_count,
        }

    @staticmethod
    def _validation_coverage_by_stage(
        validation_results: Sequence[SupervisionMapping],
        objectives: Sequence[TaskObjective],
    ) -> SupervisionRecord:
        metadata_by_task_id = {
            str(objective.task.task_id): dict(
                getattr(objective.task, "metadata", None) or {}
            )
            for objective in objectives
        }
        anchors_by_stage: Dict[str, Counter[str]] = {}
        domains_by_stage: Dict[str, Counter[str]] = {}
        support_domains = {"supervisor", "api_docs"}
        for result in validation_results:
            stage = str(result.get("failure_stage", "")).strip()
            if not stage:
                continue
            metadata = metadata_by_task_id.get(
                str(result.get("task_id", "")),
                {},
            )
            anchor = str(
                metadata.get("coverage_anchor_domain", "")
            ).strip().lower()
            if anchor and anchor not in support_domains:
                anchors_by_stage.setdefault(stage, Counter())[anchor] += 1

            raw_domains = metadata.get(
                "successful_business_domains",
                [],
            )
            if not raw_domains:
                difficulty = metadata.get("difficulty_features", {})
                if isinstance(difficulty, Mapping):
                    raw_domains = difficulty.get(
                        "business_domains",
                        [],
                    )
            if not isinstance(raw_domains, (list, tuple, set)):
                raw_domains = []
            domains = {
                str(domain).strip().lower()
                for domain in raw_domains
                if str(domain).strip().lower() not in support_domains
            }
            stage_domains = domains_by_stage.setdefault(stage, Counter())
            for domain in domains:
                stage_domains[domain] += 1

        return {
            "anchor_distribution_by_stage": {
                stage: dict(sorted(counts.items()))
                for stage, counts in sorted(anchors_by_stage.items())
            },
            "domain_distribution_by_stage": {
                stage: dict(sorted(counts.items()))
                for stage, counts in sorted(domains_by_stage.items())
            },
        }

    @staticmethod
    def _free_success_histogram(
        validation_results: Sequence[SupervisionMapping],
        *,
        free_rollouts: int,
    ) -> Dict[str, int]:
        rollout_count = max(1, int(free_rollouts))
        histogram = {
            f"{index}/{rollout_count}": 0
            for index in range(rollout_count + 1)
        }
        for result in validation_results:
            if not result.get("guided_feasible"):
                continue
            value = result.get("free_success_count")
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                continue
            success_count = max(0, min(rollout_count, int(value)))
            histogram[f"{success_count}/{rollout_count}"] += 1
        return histogram

    @staticmethod
    def _generation_slot_funnel(
        validation_results: Sequence[SupervisionMapping],
        objectives: Sequence[TaskObjective],
        summary_stats: SupervisionMapping,
    ) -> Dict[str, Dict[str, int]]:
        metadata_by_task_id = {
            str(objective.task.task_id): dict(
                getattr(objective.task, "metadata", None) or {}
            )
            for objective in objectives
        }

        def summary_distribution(key: str) -> Dict[str, int]:
            raw = summary_stats.get(key, {})
            if not isinstance(raw, Mapping):
                return {}
            return {
                str(name): max(0, _metric_int(count))
                for name, count in sorted(raw.items())
            }

        guided: Counter[str] = Counter()
        selected: Counter[str] = Counter()
        too_easy: Counter[str] = Counter()
        failure_stages: Dict[str, Counter[str]] = {}
        for result in validation_results:
            metadata = metadata_by_task_id.get(
                str(result.get("task_id", "")),
                {},
            )
            slot = str(metadata.get("generation_slot") or "unassigned")
            if result.get("guided_feasible"):
                guided[slot] += 1
            if result.get("frontier_selected"):
                selected[slot] += 1
            stage = str(result.get("failure_stage") or "")
            if stage:
                failure_stages.setdefault(stage, Counter())[slot] += 1
            if stage == "free_too_easy":
                too_easy[slot] += 1

        return {
            "planned": summary_distribution("slot_planned_distribution"),
            "parsed": summary_distribution("slot_parsed_distribution"),
            "grounded_accepted": summary_distribution(
                "slot_accepted_distribution"
            ),
            "skipped": summary_distribution("slot_skipped_distribution"),
            "guided_feasible": dict(sorted(guided.items())),
            "frontier_selected": dict(sorted(selected.items())),
            "free_too_easy": dict(sorted(too_easy.items())),
            "free_too_easy_rate": {
                slot: too_easy.get(slot, 0) / count
                for slot, count in sorted(guided.items())
                if count > 0
            },
            "failure_stage_distribution": {
                stage: dict(sorted(counts.items()))
                for stage, counts in sorted(failure_stages.items())
            },
        }

    async def _preselect_new_candidates(
        self,
        objectives: Sequence[TaskObjective],
        inference: SupervisionInferencePort,
    ):
        values = list(objectives)
        difficulty_diagnostics: SupervisionRecord = {
            "enabled": False,
            "candidate_count": len(values),
        }
        if (
            bool(
                getattr(
                    getattr(self, "task_filter", None),
                    "grounded_canonical",
                    False,
                )
            )
            and values
        ):
            difficulty_diagnostics = await QueryDifficultyPriorRunner().async_attach(
                values,
                inference,
            )
        budget = self._candidate_validation_budget()
        selector = getattr(self, "candidate_preselector", None)
        if selector is None or not selector.config.enabled:
            selected = self._cap_new_candidates(values)
            return selected, {
                "enabled": False,
                "strategy": "confidence_only_legacy",
                "target_size": budget,
                "reservoir_count": len(values),
                "preselected_count": len(selected),
                "reservoir_distribution": (
                    summarize_candidate_distribution(values)
                ),
                "preselected_distribution": (
                    summarize_candidate_distribution(selected)
                ),
                "query_difficulty_prior": difficulty_diagnostics,
            }
        target_size = min(budget, selector.config.target_size)
        result = selector.select(values, target_size=target_size)
        diagnostics = dict(result.diagnostics)
        diagnostics["query_difficulty_prior"] = difficulty_diagnostics
        return list(result.selected), diagnostics

    async def _build_pool_attempt(
        self,
        *,
        inference: SupervisionInferencePort,
        source_task_ids,
        oracle_tasks,
        previous_tasks,
        attempt_dir,
        refresh_seed,
        resume_file: Optional[str] = None,
    ) -> PoolBuildResult:
        """
        Build one candidate pool without mutating the active pool.

        Generate synthetic training tasks once, before model-weight training.
        Support resume_file recovery: with matching hashes, restore the checkpoint and rerun only filtering.

        Pipeline: exploration -> summarization -> filtering; skip exploration and summarization when resume_file exists and tasks_hash matches.

        oracle_tasks: Available oracle training tasks, potentially a subset of exploration source_task_ids; summarization Old Objectives contains only
        the oracle queries for each seed (initial labeled tasks in the paper's Omega_past), avoiding duplication of existing training objectives.
        """
        start_time = time.time()
        progress_owner = SequentialPhaseProgress(
            enabled=self.progress_enabled,
            colour=progress_colour("sg"),
        )
        self.task_filter.last_validation_results = []
        save_dir = str(attempt_dir) if attempt_dir is not None else None
        if save_dir:
            Path(save_dir).mkdir(parents=True, exist_ok=True)
        rng = random.Random(refresh_seed)
        current_tasks_hash = self._compute_tasks_hash(source_task_ids)
        task_objectives: Optional[List[TaskObjective]] = None
        all_trajectories: List[ExplorationTrajectory] = []
        valid_trajectories: List[ExplorationTrajectory] = []
        num_to_explore = 0
        valid_traj_count = 0
        resumed_from_checkpoint = False
        anchor_schedule_diagnostics: SupervisionRecord = {}
        trajectory_coverage_diagnostics: SupervisionRecord = {}
        preselection_diagnostics: SupervisionRecord = {}

        # Attempt checkpoint recovery of post-summarization results only, skipping exploration and summarization
        if resume_file and Path(resume_file).exists():
            try:
                with open(resume_file, "r", encoding="utf-8") as f:
                    checkpoint = json.load(f)
                if checkpoint.get("tasks_hash") == current_tasks_hash and checkpoint.get("step") == "summarized":
                    raw = checkpoint.get("task_objectives", [])
                    task_objectives = []
                    for obj in raw:
                        t = obj.get("task", {})
                        task = Task(
                            task_id=t.get("task_id", ""),
                            env_type=t.get("env_type", self.env_type),
                            open_query=t.get("open_query", True),
                            query=t.get("query"),
                            ground_truth=t.get("ground_truth"),
                            evaluator=t.get("evaluator", "env"),
                            metadata=t.get("metadata", {}),
                        )
                        task_objectives.append(TaskObjective(task=task, confidence=obj.get("confidence"), reward=obj.get("reward")))
                    resumed_from_checkpoint = True
                    logger.info(f"[SG] Resumed from checkpoint: {len(task_objectives)} pre-filter objectives")
            except Exception as e:
                logger.warning(f"[SG] Failed to load checkpoint {resume_file}: {e}")

        if task_objectives is None:
            logger.info(
                f"[SG] ====== Starting Supervision Generation Pipeline ======\n"
                f"  Source tasks: {len(source_task_ids)}\n"
                f"  Explore tasks: {self.num_explore_tasks}\n"
                f"  Explore scheduling: independent async requests\n"
                f"  Env filter: {self.enable_env_filter}\n"
                f"  Max synthetic: {self.max_synthetic_tasks}"
            )

            # Phase 1: Exploration (matching AgentEvolver: all seeds or a sample; optionally repeat each seed n times and shuffle)
            logger.info(f"[SG] Phase 1: Environment Exploration")
            if self.use_all_seeds_for_exploration:
                # Explore all seeds without sampling: seed diversity equals training-set diversity
                num_to_explore = len(source_task_ids)
                explore_task_ids = list(source_task_ids) * max(1, self.explore_repeat_per_task)
                rng.shuffle(explore_task_ids)
                logger.info(f"[SG] Using all {num_to_explore} seeds, repeat={self.explore_repeat_per_task}, total runs: {len(explore_task_ids)}")
            else:
                num_to_explore = min(self.num_explore_tasks, len(source_task_ids))
                explore_task_ids = rng.sample(
                    list(source_task_ids),
                    num_to_explore,
                )
                explore_task_ids *= max(1, self.explore_repeat_per_task)
                rng.shuffle(explore_task_ids)
                logger.info(f"[SG] Sampled {num_to_explore} seeds, repeat={self.explore_repeat_per_task}, total runs: {len(explore_task_ids)}")
            coverage_anchors, anchor_schedule_diagnostics = (
                self._plan_exploration_anchors(
                    explore_task_ids,
                    refresh_seed=refresh_seed,
                )
            )
            if oracle_tasks:
                oracle_keys = {str(t.task_id) for t in oracle_tasks}
                missing = [tid for tid in explore_task_ids if str(tid) not in oracle_keys]
                if missing:
                    examples = list(dict.fromkeys(str(x) for x in missing))[:15]
                    logger.info(
                        "[SG] Exploring environments without Oracle objectives: "
                        f"{len(missing)} run(s); no Oracle Old Objectives will be provided. "
                        f"Examples: {examples}"
                    )
            all_trajectories = []

            with progress_owner.phase(
                total=len(explore_task_ids),
                desc="SG Explore",
                unit="traj",
            ) as explore_progress:
                all_trajectories = await self.explorer.async_explore_batch(
                    task_ids=explore_task_ids,
                    coverage_anchors=coverage_anchors,
                    on_completed=lambda _trajectory: explore_progress.update(1),
                )

            valid_trajectories = [
                trajectory
                for trajectory in all_trajectories
                if trajectory.num_agent_steps > 0
            ]
            valid_traj_count = len(valid_trajectories)
            logger.info(f"[SG] Exploration done. Valid trajectories: {valid_traj_count}/{len(all_trajectories)}")

            if valid_traj_count == 0:
                logger.warning(f"[SG] No valid exploration trajectories. Aborting pipeline.")
                return PoolBuildResult(
                    [],
                    [],
                    {
                        "failure": "no_valid_trajectories",
                        "refresh_seed": refresh_seed,
                        "valid_trajectory_count": 0,
                        "total_trajectory_count": len(all_trajectories),
                    },
                )

            # Diagnostics: save trajectory samples before summarization to inspect whether model-visible trajectories distinguish apps such as Venmo and Spotify
            if save_dir:
                self._save_trajectory_samples_for_debug(save_dir, all_trajectories)

            # Phase 2: Summarization (per seed: inject oracle training queries and synthetic objectives already generated this round into the non-repetition instruction)
            logger.info(f"[SG] Phase 2: Task Summarization")
            retrieval = NaiveTaskObjectiveRetrieval(oracle_tasks=oracle_tasks)
            with progress_owner.phase(
                total=len(valid_trajectories),
                desc="SG Summarize",
                unit="traj",
            ) as summarize_progress:
                task_objectives = await self.summarizer.async_summarize_batch(
                    trajectories=valid_trajectories,
                    inference=inference,
                    old_objectives=None,
                    retrieval=retrieval,
                    progress=summarize_progress,
                )
            trajectory_coverage_diagnostics = (
                self._trajectory_coverage_diagnostics(all_trajectories)
            )
            logger.info(f"[SG] Summarization done. Generated {len(task_objectives)} candidate tasks")

            if resume_file and task_objectives:
                try:
                    Path(resume_file).parent.mkdir(parents=True, exist_ok=True)
                    checkpoint_data = {
                        "tasks_hash": current_tasks_hash,
                        "step": "summarized",
                        "task_objectives": [
                            {
                                "task": obj.task.model_dump() if hasattr(obj.task, "model_dump") else obj.task.dict(),
                                "confidence": obj.confidence,
                                "reward": getattr(obj, "reward", None),
                            }
                            for obj in task_objectives
                        ],
                    }
                    with open(resume_file, "w", encoding="utf-8") as f:
                        json.dump(checkpoint_data, f, indent=2, ensure_ascii=False)
                    logger.info(f"[SG] Checkpoint saved to {resume_file}")
                except Exception as e:
                    logger.warning(f"[SG] Failed to save checkpoint: {e}")

        if not task_objectives:
            logger.warning(f"[SG] No tasks generated from summarization (or empty checkpoint). Aborting.")
            return PoolBuildResult(
                [],
                [],
                {
                    "failure": "no_new_candidates",
                    "refresh_seed": refresh_seed,
                    "valid_trajectory_count": valid_traj_count,
                    "total_trajectory_count": len(all_trajectories),
                    "resumed_from_checkpoint": resumed_from_checkpoint,
                },
            )

        adaptive_selection_enabled = bool(
            getattr(self, "adaptive_selection_enabled", False)
        )
        uncapped_new_candidate_count = len(task_objectives)
        new_objectives, preselection_diagnostics = (
            await self._preselect_new_candidates(
                task_objectives,
                inference=inference,
            )
        )
        if adaptive_selection_enabled:
            for objective in new_objectives:
                task = getattr(objective, "task", None)
                if task is None:
                    continue
                metadata = dict(getattr(task, "metadata", None) or {})
                metadata["candidate_origin"] = "new"
                task.metadata = metadata
        previous_candidates = []
        if previous_tasks is not None:
            previous_candidates = self._sample_previous_candidates(
                new_candidate_count=len(new_objectives),
                refresh_seed=refresh_seed,
                previous_tasks=previous_tasks,
            )
        previous_objectives = [
            TaskObjective(task=task, confidence=None, reward=None)
            for task in previous_candidates
        ]
        task_objectives = new_objectives + previous_objectives

        # Save pre-filter candidate tasks for comparison and debugging
        if save_dir:
            self._save_pre_filter_tasks(save_dir, task_objectives)

        preselected_domains = preselection_diagnostics.get(
            "preselected_distribution",
            {},
        ).get("domain_distribution", {})
        logger.info(
            f"[SG] Candidate reservoir/preselection: "
            f"{uncapped_new_candidate_count} -> {len(new_objectives)}; "
            f"domains={preselected_domains}"
        )

        # =====================================================================
        # Phase 3: Filtering
        # =====================================================================
        run_full_filter = (
            adaptive_selection_enabled
            or previous_tasks is not None
            or self.enable_env_filter
        )
        if run_full_filter:
            logger.info(f"[SG] Phase 3: Environment Validation Filtering")
            filter_progress = SwitchableStageProgress(
                enabled=self.progress_enabled,
                colour=progress_colour("sg"),
            )
            filtered_objectives = await self.task_filter.async_filter(
                task_objectives=task_objectives,
                inference=inference,
                oracle_tasks=oracle_tasks,
                progress=filter_progress,
            )
        else:
            logger.info(f"[SG] Phase 3: Skipping env filter (disabled)")
            # Deduplication + oracle near-duplicate filtering (matching the initial full-filter stages, without environment validation)
            filtered_objectives = self.task_filter._dedup_filter(task_objectives)
            filtered_objectives = self.task_filter._oracle_near_dup_filter(
                filtered_objectives, oracle_tasks
            )

        soft_pool_diagnostics: SupervisionRecord = {
            "enabled": False,
            "ingested_count": 0,
            "state_counts": {},
        }
        if run_full_filter:
            soft_pool_diagnostics = self._collect_soft_pool_candidates(
                task_objectives,
                self.task_filter.last_validation_results or [],
            )
            if soft_pool_diagnostics.get("enabled") is True:
                frontier_ids = {
                    str(task.task_id)
                    for task in self.soft_pool_lifecycle.frontier_tasks()
                }
                filtered_objectives = [
                    objective
                    for objective in filtered_objectives
                    if str(objective.task.task_id) in frontier_ids
                ]

        # Truncate to the maximum count
        if not run_full_filter and len(filtered_objectives) > self.max_synthetic_tasks:
            # Retain the best tasks in descending confidence order
            filtered_objectives.sort(
                key=lambda t: t.confidence if t.confidence else 0.0,
                reverse=True
            )
            filtered_objectives = filtered_objectives[: self.max_synthetic_tasks]

        # Extract Task objects
        if run_full_filter and adaptive_selection_enabled:
            selection = self.task_pool_selector.select(
                candidates=filtered_objectives,
                target_size=self.max_synthetic_tasks,
                refresh_seed=refresh_seed,
            )
            filtered_objectives = list(selection.selected)
            selection_diagnostics = dict(selection.diagnostics)
        else:
            selection_diagnostics = {
                "requested": self.max_synthetic_tasks,
                "selected": len(filtered_objectives),
                "eligible": len(filtered_objectives),
                "refresh_seed": refresh_seed,
                "selection_mode": (
                    "legacy_filtered"
                    if run_full_filter
                    else "legacy_filter_disabled"
                ),
            }

        synthetic_tasks = [obj.task for obj in filtered_objectives]

        post_obj = [TaskObjective(task=t, confidence=None) for t in synthetic_tasks]
        final_candidate_distribution = summarize_candidate_distribution(
            post_obj
        )
        validation_coverage_by_stage = (
            self._validation_coverage_by_stage(
                self.task_filter.last_validation_results or [],
                task_objectives,
            )
        )
        summary_stats = dict(
            getattr(self.summarizer, "last_summary_stats", {}) or {}
        )
        generation_slot_funnel = self._generation_slot_funnel(
            self.task_filter.last_validation_results or [],
            task_objectives,
            summary_stats,
        )
        free_success_histogram = self._free_success_histogram(
            self.task_filter.last_validation_results or [],
            free_rollouts=max(
                1,
                _metric_int(getattr(self.task_filter, "free_rollouts", 6)),
            ),
        )
        logger.info(
            f"[SG] Final post-filter domain distribution: {final_candidate_distribution.get('domain_distribution', {})}",
        )

        # Save final post-filter tasks for comparison and debugging, including an empty result
        if save_dir:
            self._save_post_filter_tasks(save_dir, synthetic_tasks)
        # Save per-task environment validation results (success, reward, etc.)
        if save_dir and run_full_filter and getattr(self.task_filter, "last_validation_results", None):
            self._save_validation_results(save_dir, self.task_filter.last_validation_results)

        # Cache results
        elapsed = time.time() - start_time
        log_semantic(
            logger,
            "report",
            f"[SG] ====== Supervision Generation Pipeline Complete ======\n"
            f"  Explored: {num_to_explore} tasks\n"
            f"  Trajectories: {valid_traj_count} valid\n"
            f"  Candidates: {len(task_objectives)}\n"
            f"  Final: {len(synthetic_tasks)} tasks\n"
            f"  Time: {elapsed:.1f}s",
            report=True,
        )

        return PoolBuildResult(
            selected_tasks=synthetic_tasks,
            selected_objectives=filtered_objectives,
            diagnostics={
                "new_candidate_count": len(new_objectives),
                "uncapped_new_candidate_count": uncapped_new_candidate_count,
                "candidate_budget": self._candidate_validation_budget(),
                "candidate_budget_limits": (
                    self._candidate_budget_diagnostics()
                ),
                "previous_candidate_count": len(previous_objectives),
                "valid_trajectory_count": valid_traj_count,
                "total_trajectory_count": len(all_trajectories),
                "resumed_from_checkpoint": resumed_from_checkpoint,
                "soft_pool_lifecycle": soft_pool_diagnostics,
                "failure_stage_distribution": dict(
                    Counter(
                        str(result.get("failure_stage"))
                        for result in (
                            self.task_filter.last_validation_results or []
                        )
                        if result.get("failure_stage")
                    )
                ),
                "judge_batch_metrics": dict(
                    self.task_filter.last_judge_batch_metrics
                ),
                "exploration_coverage": {
                    **anchor_schedule_diagnostics,
                    **trajectory_coverage_diagnostics,
                },
                "candidate_preselection": preselection_diagnostics,
                "final_candidate_distribution": (
                    final_candidate_distribution
                ),
                "validation_coverage_by_stage": (
                    validation_coverage_by_stage
                ),
                "generation_slot_funnel": generation_slot_funnel,
                "free_success_histogram": free_success_histogram,
                **selection_diagnostics,
            },
        )

    def _cap_new_candidates(
        self,
        objectives: Sequence[TaskObjective],
    ) -> List[TaskObjective]:
        candidate_budget = self._candidate_validation_budget()
        values = list(objectives)
        if len(values) <= candidate_budget:
            return values
        values.sort(
            key=lambda objective: float(
                getattr(objective, "confidence", None) or 0.0
            ),
            reverse=True,
        )
        logger.info(
            "[SG] Capping one-shot candidates before validation: "
            f"{len(values)} -> {candidate_budget}"
        )
        return values[:candidate_budget]

    async def async_generate_synthetic_tasks(self, *, agent, **kwargs) -> List[Task]:
        """Generate supervision through Agent's shared async Broker."""
        return await self.generate_synthetic_tasks(
            inference=SupervisionInferencePort(agent),
            **kwargs,
        )

    async def generate_synthetic_tasks(
        self,
        inference: SupervisionInferencePort,
        source_task_ids: List[str],
        save_dir: Optional[str] = None,
        resume_file: Optional[str] = None,
        oracle_tasks: Optional[List[Task]] = None,
        generator_model_path: Optional[str] = None,
        evolve_iteration: int = 0,
    ) -> List[Task]:
        """Generate and activate the initial synthetic task pool."""
        adaptive_selection_enabled = bool(
            getattr(self, "adaptive_selection_enabled", False)
        )
        pool_dir = (
            Path(save_dir) / "pool_000"
            if save_dir and adaptive_selection_enabled
            else Path(save_dir) if save_dir else None
        )
        attempt_dir = (
            pool_dir / "attempt_1"
            if pool_dir is not None and adaptive_selection_enabled
            else pool_dir
        )
        if attempt_dir is not None:
            attempt_dir.mkdir(parents=True, exist_ok=True)
        result = await self._build_pool_attempt(
            inference=inference,
            source_task_ids=source_task_ids,
            oracle_tasks=oracle_tasks,
            previous_tasks=None,
            attempt_dir=attempt_dir,
            refresh_seed=self.base_seed,
            resume_file=resume_file,
        )
        result.diagnostics = dict(result.diagnostics or {})
        result.diagnostics.setdefault("attempt_index", 1)
        result.diagnostics.setdefault("refresh_seed", self.base_seed)

        configured_model_path = (
            (getattr(self, "config", {}) or {}).get("agent", {}).get(
                "model_path"
            )
        )
        model_path = str(
            generator_model_path
            or configured_model_path
            or getattr(self, "pool_model_path", None)
            or ""
        )
        if adaptive_selection_enabled:
            self._annotate_pool_provenance(
                result.selected_tasks,
                pool_version=0,
                evolve_iteration=int(evolve_iteration),
                model_path=model_path,
                refresh_attempt=1,
            )

        previous_state = self._capture_active_pool_state()
        self._synthetic_tasks = list(result.selected_tasks)
        self._synthetic_task_objectives = list(result.selected_objectives)
        self.pool_version = 0
        self.pool_model_path = model_path or None
        self.generated_at_evolve_iteration = int(evolve_iteration)
        self.refresh_status = "success" if result.selected_tasks else "failed"
        self._record_active_pool_diagnostics(result)
        self.active_pool_seed = self.base_seed
        if adaptive_selection_enabled and pool_dir is not None:
            self.active_pool_dir = str(pool_dir)
            request = PoolRefreshRequest(
                model_path=model_path,
                evolve_iteration=int(evolve_iteration),
                test_metric=None,
                reason="initial_generation",
            )
            try:
                self._save_refresh_manifest(
                    pool_dir,
                    request,
                    [result.diagnostics],
                    self.refresh_status,
                    pool_version=0,
                    refresh_sequence=0,
                    selected_task_count=len(result.selected_tasks),
                )
            except Exception:
                self._restore_active_pool_state(previous_state)
                raise
        return self._synthetic_tasks

    async def async_refresh_synthetic_tasks(self, *, agent, **kwargs) -> List[Task]:
        """Refresh supervision through Agent's shared async Broker."""
        return await self.refresh_synthetic_tasks(
            inference=SupervisionInferencePort(agent),
            **kwargs,
        )

    async def refresh_synthetic_tasks(
        self,
        *,
        inference: SupervisionInferencePort,
        source_task_ids: List[str],
        oracle_tasks: List[Task],
        save_root: Union[str, Path],
        replay_task_remover: Optional[
            Callable[[Collection[str]], Mapping[str, int]]
        ] = None,
        replay_task_restorer: Optional[
            Callable[[ReplayTaskRemovalSnapshot], Mapping[str, int]]
        ] = None,
    ) -> List[Task]:
        request = self._pending_refresh
        if request is None:
            return list(self._synthetic_tasks or [])

        self.last_refresh_attempt_evolve_iteration = request.evolve_iteration
        previous_state = self._capture_active_pool_state()
        previous_snapshot = copy.deepcopy(self._synthetic_tasks or [])
        next_version = self.pool_version + 1
        refresh_sequence = self._next_refresh_sequence(save_root)
        pool_dir = Path(save_root) / f"pool_{refresh_sequence:03d}"
        refresh_seed = (
            self.base_seed
            + refresh_sequence * self.random_seed_stride
        )
        attempts: List[SupervisionRecord] = []
        self.last_refresh_attempt_count = 1
        result: Optional[PoolBuildResult] = None
        replay_rollback_snapshot: Optional[ReplayTaskRemovalSnapshot] = None
        replay_cleanup_succeeded = False
        replay_cleanup_rolled_back = False
        confirmed_retirement_ids, retirement_diagnostics = (
            await self._verify_retirement_candidates(
                previous_snapshot,
                inference=inference,
            )
        )
        retired_ids = set(getattr(self, "_retired_task_ids", set()))
        retired_query_hashes = set(
            getattr(self, "_retired_canonical_query_hashes", set())
        )

        try:
            result = await self._build_pool_attempt(
                inference=inference,
                source_task_ids=source_task_ids,
                oracle_tasks=oracle_tasks,
                previous_tasks=(
                    previous_snapshot
                    if self.refresh_strategy == "revalidate_merge"
                    else None
                ),
                attempt_dir=pool_dir / "attempt_1",
                refresh_seed=refresh_seed,
            )
            replay_cleanup_succeeded = False
            replay_cleanup_stats: SupervisionRecord = {}
            if confirmed_retirement_ids:
                rollback_required = (
                    self.pool_retirement_config.mode == "success_rate"
                )
                if replay_task_remover is None or (
                    rollback_required and replay_task_restorer is None
                ):
                    retirement_diagnostics["replay_cleanup_failed"] = True
                    retirement_diagnostics["replay_cleanup_error"] = (
                        "replay_transaction_callbacks_unavailable"
                    )
                    confirmed_retirement_ids = set()
                else:
                    try:
                        cleanup_result = dict(
                            replay_task_remover(confirmed_retirement_ids) or {}
                        )
                        replay_rollback_snapshot = cleanup_result.pop(
                            "_rollback_snapshot",
                            None,
                        )
                        replay_cleanup_stats = cleanup_result
                        replay_cleanup_succeeded = True
                    except Exception as exc:
                        retirement_diagnostics["replay_cleanup_failed"] = True
                        retirement_diagnostics[
                            "replay_cleanup_exception_type"
                        ] = type(exc).__name__
                        confirmed_retirement_ids = set()
                        logger.warning(
                            "[SG][Retirement] Replay cleanup failed with "
                            f"{type(exc).__name__}; keeping candidate tasks."
                        )

            effective_retired_ids = retired_ids | confirmed_retirement_ids
            confirmed_retirement_hashes = {
                self._canonical_query_hash(task)
                for task in previous_snapshot
                if str(task.task_id) in confirmed_retirement_ids
                and self._canonical_query_hash(task)
            }
            effective_retired_query_hashes = (
                retired_query_hashes | confirmed_retirement_hashes
            )
            if effective_retired_ids or effective_retired_query_hashes:
                result = self._exclude_task_ids(
                    result,
                    effective_retired_ids,
                    excluded_canonical_query_hashes=(
                        effective_retired_query_hashes
                    ),
                )
            if (
                self.refresh_strategy == "persistent_merge"
                and (
                    result.selected_tasks
                    or confirmed_retirement_ids
                )
            ):
                result = self._merge_persistent_pool(
                    [
                        task
                        for task in previous_snapshot
                        if str(task.task_id) not in effective_retired_ids
                        and self._canonical_query_hash(task)
                        not in effective_retired_query_hashes
                    ],
                    result,
                )
            retirement_diagnostics["replay_cleanup_succeeded"] = (
                replay_cleanup_succeeded
            )
            retirement_diagnostics["replay_cleanup_stats"] = (
                replay_cleanup_stats
            )
            retirement_diagnostics["retired_task_count"] = len(
                confirmed_retirement_ids
            )
            diagnostics = dict(result.diagnostics or {})
            diagnostics.setdefault("attempt_index", 1)
            diagnostics.setdefault("refresh_seed", refresh_seed)
            diagnostics["target_pool_size"] = self.max_synthetic_tasks
            diagnostics["actual_selected_task_count"] = len(
                result.selected_tasks
            )
            diagnostics["below_target"] = (
                len(result.selected_tasks) < self.max_synthetic_tasks
            )
            diagnostics["retirement"] = retirement_diagnostics
            result.diagnostics = diagnostics
            attempts.append(diagnostics)
        except Exception as exc:
            attempts.append(
                _sanitize_refresh_diagnostics(
                    {
                        "attempt_index": 1,
                        "refresh_seed": refresh_seed,
                        "failure": "build_exception",
                        "exception_type": type(exc).__name__,
                    }
                )
            )
            logger.warning(
                "[SG] Pool refresh build raised "
                f"{type(exc).__name__}; keeping the previous pool."
            )

        if result is not None and (
            result.selected_tasks or confirmed_retirement_ids
        ):
            diagnostics = result.diagnostics
            selected_task_count = len(result.selected_tasks)
            diagnostics["min_activation_pool_size"] = (
                self.min_refreshed_pool_size
            )
            diagnostics["below_min_activation_pool_size"] = (
                selected_task_count < self.min_refreshed_pool_size
            )
            if selected_task_count < self.min_refreshed_pool_size:
                logger.warning(
                    "[SG] Pool refresh selected "
                    f"{selected_task_count} task(s), below min_pool_size="
                    f"{self.min_refreshed_pool_size}; activating the non-empty "
                    "aligned pool and retaining the shortfall as diagnostics."
                )
            if not self._pool_build_result_is_aligned(result):
                diagnostics["failure"] = "task_objective_misalignment"
                logger.warning(
                    f"[SG] Pool refresh produced misaligned tasks and "
                    "objectives; keeping the previous pool."
                )
            else:
                try:
                    self._activate_pool(
                        result,
                        request,
                        next_version,
                        pool_dir=pool_dir,
                    )
                    self._save_refresh_manifest(
                        pool_dir,
                        request,
                        attempts,
                        "success",
                        pool_version=next_version,
                        refresh_sequence=refresh_sequence,
                        selected_task_count=len(result.selected_tasks),
                    )
                except Exception as exc:
                    self._restore_active_pool_state(previous_state)
                    if (
                        replay_cleanup_succeeded
                        and replay_rollback_snapshot is not None
                        and replay_task_restorer is not None
                    ):
                        try:
                            rollback_stats = dict(
                                replay_task_restorer(
                                    replay_rollback_snapshot
                                )
                                or {}
                            )
                            replay_cleanup_rolled_back = True
                            retirement_diagnostics[
                                "replay_cleanup_rolled_back"
                            ] = True
                            retirement_diagnostics[
                                "replay_rollback_stats"
                            ] = rollback_stats
                        except Exception as rollback_exc:
                            retirement_diagnostics[
                                "replay_rollback_failed"
                            ] = True
                            retirement_diagnostics[
                                "replay_rollback_exception_type"
                            ] = type(rollback_exc).__name__
                    diagnostics.update(
                        _sanitize_refresh_diagnostics(
                            {
                                "persistence_failure": True,
                                "persistence_exception_type": type(exc).__name__,
                                "activation_rolled_back": True,
                            }
                        )
                    )
                    logger.warning(
                        "[SG] Pool refresh persistence failed with "
                        f"{type(exc).__name__}; keeping the previous pool."
                    )
                else:
                    previous_retirement_diagnostics = copy.deepcopy(
                        getattr(self, "last_retirement_diagnostics", {})
                    )
                    previous_retirement_archive = copy.deepcopy(
                        getattr(self, "_retired_task_archive", {})
                    )
                    self._retired_task_ids = (
                        retired_ids | confirmed_retirement_ids
                    )
                    self._retired_canonical_query_hashes = (
                        retired_query_hashes
                        | confirmed_retirement_hashes
                    )
                    self.last_retirement_diagnostics = dict(
                        retirement_diagnostics
                    )
                    previous_by_id = {
                        str(task.task_id): task
                        for task in previous_snapshot
                    }
                    retirement_archive = copy.deepcopy(
                        previous_retirement_archive
                    )
                    for task_id in confirmed_retirement_ids:
                        task = previous_by_id.get(task_id)
                        retirement_archive[task_id] = {
                            "task": (
                                self._serialize_task(task)
                                if task is not None
                                else {"task_id": task_id}
                            ),
                            "retired_at_evolve_iteration": (
                                request.evolve_iteration
                            ),
                            "retired_with_model_path": request.model_path,
                            "mastery": self.mastery_tracker.task_state(task_id),
                            "verification": dict(
                                retirement_diagnostics.get(
                                    "verification_results",
                                    {},
                                ).get(task_id, {})
                            ),
                            "replay_cleanup": replay_cleanup_stats,
                        }
                    self._retired_task_archive = retirement_archive
                    try:
                        if self.pool_retirement_config.enabled:
                            self.mastery_tracker.save()
                            self._save_retirement_registry()
                    except Exception as exc:
                        self._retired_task_ids = retired_ids
                        self._retired_canonical_query_hashes = (
                            retired_query_hashes
                        )
                        self._retired_task_archive = (
                            previous_retirement_archive
                        )
                        self.last_retirement_diagnostics = (
                            previous_retirement_diagnostics
                        )
                        self._restore_active_pool_state(previous_state)
                        diagnostics.update(
                            _sanitize_refresh_diagnostics(
                                {
                                    "persistence_failure": True,
                                    "persistence_exception_type": (
                                        type(exc).__name__
                                    ),
                                    "retirement_registry_failure": True,
                                    "activation_rolled_back": True,
                                }
                            )
                        )
                        logger.warning(
                            "[SG] Retirement registry persistence failed "
                            f"with {type(exc).__name__}; keeping the "
                            "previous pool."
                        )
                    else:
                        self._pending_refresh = None
                        return list(self._synthetic_tasks)

        if (
            replay_cleanup_succeeded
            and not replay_cleanup_rolled_back
            and replay_rollback_snapshot is not None
            and replay_task_restorer is not None
        ):
            try:
                replay_task_restorer(replay_rollback_snapshot)
                replay_cleanup_rolled_back = True
            except Exception as exc:
                logger.error(
                    f'[SG][Retirement] Replay rollback failed with {type(exc).__name__}.',
                )
        self._restore_active_pool_state(previous_state)
        self.refresh_status = "failed_kept_previous"
        try:
            self._save_refresh_manifest(
                pool_dir,
                request,
                attempts,
                self.refresh_status,
                pool_version=next_version,
                refresh_sequence=refresh_sequence,
                selected_task_count=0,
            )
        except Exception as exc:
            logger.warning(
                "[SG] Failed to persist terminal pool refresh state with "
                f"{type(exc).__name__}; the previous pool remains active."
            )
        self._pending_refresh = None
        return list(self._synthetic_tasks or [])

    @staticmethod
    def _exclude_task_ids(
        result: PoolBuildResult,
        excluded_task_ids: Collection[str],
        *,
        excluded_canonical_query_hashes: Collection[str] = (),
    ) -> PoolBuildResult:
        """Remove retired identities while preserving task/objective alignment."""
        excluded = {str(task_id) for task_id in excluded_task_ids}
        excluded_hashes = {
            str(query_hash)
            for query_hash in excluded_canonical_query_hashes
            if str(query_hash)
        }
        if not excluded and not excluded_hashes:
            return result
        tasks = [
            task
            for task in result.selected_tasks
            if str(task.task_id) not in excluded
            and SupervisionGenerationManager._canonical_query_hash(task)
            not in excluded_hashes
        ]
        retained_objects = {id(task) for task in tasks}
        objectives = [
            objective
            for objective in result.selected_objectives
            if id(objective.task) in retained_objects
        ]
        diagnostics = dict(result.diagnostics or {})
        diagnostics["retired_id_excluded_count"] = (
            len(result.selected_tasks) - len(tasks)
        )
        return PoolBuildResult(tasks, objectives, diagnostics)

    @staticmethod
    def _canonical_query_hash(task: Task) -> str:
        metadata = getattr(task, "metadata", None) or {}
        if not isinstance(metadata, Mapping):
            return ""
        return str(metadata.get("canonical_query_hash", ""))

    def _next_refresh_sequence(self, save_root: Union[str, Path]) -> int:
        sequence = max(
            int(getattr(self, "_refresh_attempt_sequence", 0)),
            int(getattr(self, "pool_version", 0)),
        ) + 1
        root = Path(save_root)
        while (root / f"pool_{sequence:03d}").exists():
            sequence += 1
        self._refresh_attempt_sequence = sequence
        return sequence

    @staticmethod
    def _pool_build_result_is_aligned(result: PoolBuildResult) -> bool:
        return len(result.selected_tasks) == len(result.selected_objectives) and all(
            task is objective.task
            for task, objective in zip(
                result.selected_tasks,
                result.selected_objectives,
            )
        )

    def _capture_active_pool_state(self) -> SupervisionRecord:
        return {
            "synthetic_tasks": self._synthetic_tasks,
            "synthetic_task_objectives": self._synthetic_task_objectives,
            "archive_length": len(self._archived_synthetic_tasks),
            "pool_version": self.pool_version,
            "pool_model_path": getattr(self, "pool_model_path", None),
            "last_successful_refresh_test_sr": getattr(
                self,
                "last_successful_refresh_test_sr",
                None,
            ),
            "generated_at_evolve_iteration": getattr(
                self,
                "generated_at_evolve_iteration",
                None,
            ),
            "refresh_status": getattr(self, "refresh_status", "idle"),
            "active_pool_seed": getattr(
                self,
                "active_pool_seed",
                getattr(self, "base_seed", 24),
            ),
            "active_pool_dir": getattr(self, "active_pool_dir", None),
            "last_old_task_ratio": getattr(
                self,
                "last_old_task_ratio",
                0.0,
            ),
            "last_mean_gap": getattr(self, "last_mean_gap", 0.0),
            "last_mean_free_std": getattr(
                self,
                "last_mean_free_std",
                0.0,
            ),
            "last_composition_counts": dict(
                getattr(self, "last_composition_counts", {}) or {}
            ),
        }

    def _restore_active_pool_state(self, state: SupervisionMapping) -> None:
        self._synthetic_tasks = state["synthetic_tasks"]
        self._synthetic_task_objectives = state["synthetic_task_objectives"]
        del self._archived_synthetic_tasks[state["archive_length"] :]
        self.pool_version = state["pool_version"]
        self.pool_model_path = state["pool_model_path"]
        self.last_successful_refresh_test_sr = state.get(
            "last_successful_refresh_test_sr"
        )
        self.generated_at_evolve_iteration = state[
            "generated_at_evolve_iteration"
        ]
        self.refresh_status = state["refresh_status"]
        self.active_pool_seed = state["active_pool_seed"]
        self.active_pool_dir = state["active_pool_dir"]
        self.last_old_task_ratio = state["last_old_task_ratio"]
        self.last_mean_gap = state["last_mean_gap"]
        self.last_mean_free_std = state["last_mean_free_std"]
        self.last_composition_counts = state["last_composition_counts"]

    def _activate_pool(
        self,
        result: PoolBuildResult,
        request: PoolRefreshRequest,
        next_version: int,
        *,
        pool_dir: Optional[Path] = None,
    ) -> None:
        refresh_attempt = int(result.diagnostics.get("attempt_index", 1))
        self._annotate_pool_provenance(
            result.selected_tasks,
            pool_version=next_version,
            evolve_iteration=request.evolve_iteration,
            model_path=request.model_path,
            refresh_attempt=refresh_attempt,
        )
        self._archived_synthetic_tasks.append(
            copy.deepcopy(self._synthetic_tasks or [])
        )
        self._synthetic_tasks = list(result.selected_tasks)
        self._synthetic_task_objectives = list(result.selected_objectives)
        self.pool_version = next_version
        self.pool_model_path = request.model_path
        if (
            request.test_metric is not None
            and math.isfinite(float(request.test_metric))
            and 0.0 <= float(request.test_metric) <= 1.0
        ):
            self.last_successful_refresh_test_sr = float(
                request.test_metric
            )
        self.generated_at_evolve_iteration = request.evolve_iteration
        self.refresh_status = "success"
        self.active_pool_dir = str(pool_dir) if pool_dir is not None else None
        self._record_active_pool_diagnostics(result)
        self.active_pool_seed = int(
            result.diagnostics.get(
                "refresh_seed",
                self.base_seed + next_version * self.random_seed_stride,
            )
        )

    @staticmethod
    def _annotate_pool_provenance(
        tasks: Sequence[Task],
        *,
        pool_version: int,
        evolve_iteration: int,
        model_path: str,
        refresh_attempt: int,
    ) -> None:
        for task in tasks:
            metadata = dict(getattr(task, "metadata", None) or {})
            if metadata.get("candidate_origin") not in {"new", "previous"}:
                metadata["candidate_origin"] = "new"
            metadata.setdefault("pool_version", int(pool_version))
            metadata.setdefault(
                "generated_at_evolve_iteration",
                int(evolve_iteration),
            )
            metadata.setdefault("generator_model_path", str(model_path))
            metadata.setdefault("refresh_attempt", int(refresh_attempt))
            metadata["active_pool_version"] = int(pool_version)
            task.metadata = metadata

    @staticmethod
    def _persistent_task_quality(task: Task) -> tuple[float, ...]:
        metadata = dict(getattr(task, "metadata", None) or {})
        composition = metadata.get("composition")
        if not isinstance(composition, Mapping):
            composition = {}

        def number(value: SupervisionValue, default: float = 0.0) -> float:
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
            ):
                return default
            return float(value)

        dependency_count = number(
            composition.get("data_dependencies")
        ) + number(composition.get("control_dependencies"))
        success_rate_bucket_priority = 0.0
        if metadata.get("frontier_metric") == "success_rate":
            success_rate_bucket_priority = {
                "regular": 2.0,
                "challenge": 1.0,
            }.get(str(metadata.get("frontier_kind")), 0.0)
        return (
            success_rate_bucket_priority,
            number(metadata.get("selection_priority"), -1.0),
            number(
                metadata.get(
                    "guided_score_mean",
                    metadata.get("guided_outcome_mean"),
                ),
                -1.0,
            ),
            number(composition.get("meaningful_actions"), 0.0),
            dependency_count,
            number(metadata.get("confidence"), 0.0),
            -number(metadata.get("free_score_std"), 1.0),
        )

    def _merge_persistent_pool(
        self,
        previous_tasks: Sequence[Task],
        new_result: PoolBuildResult,
    ) -> PoolBuildResult:
        """Merge validated new tasks into history without revalidating history."""
        combined: List[Task] = []
        index_by_id: Dict[str, int] = {}
        previous_ids = {
            str(task.task_id)
            for task in previous_tasks
            if getattr(task, "task_id", None)
        }
        duplicate_count = 0
        duplicate_replaced_count = 0

        for task in previous_tasks:
            task_copy = copy.deepcopy(task)
            metadata = dict(getattr(task_copy, "metadata", None) or {})
            metadata["candidate_origin"] = "previous"
            task_copy.metadata = metadata
            task_id = str(task_copy.task_id)
            if task_id in index_by_id:
                duplicate_count += 1
                continue
            index_by_id[task_id] = len(combined)
            combined.append(task_copy)

        for task in new_result.selected_tasks:
            task_copy = copy.deepcopy(task)
            metadata = dict(getattr(task_copy, "metadata", None) or {})
            metadata["candidate_origin"] = "new"
            task_copy.metadata = metadata
            task_id = str(task_copy.task_id)
            existing_index = index_by_id.get(task_id)
            if existing_index is None:
                index_by_id[task_id] = len(combined)
                combined.append(task_copy)
                continue
            duplicate_count += 1
            existing = combined[existing_index]
            if self._persistent_task_quality(
                task_copy
            ) >= self._persistent_task_quality(existing):
                combined[existing_index] = task_copy
                duplicate_replaced_count += 1

        capacity = max(0, int(self.max_synthetic_tasks))
        capacity_evicted_count = max(0, len(combined) - capacity)
        if capacity_evicted_count:
            ranked_indexes = sorted(
                range(len(combined)),
                key=lambda index: (
                    self._persistent_task_quality(combined[index]),
                    str(combined[index].task_id),
                ),
                reverse=True,
            )
            retained_indexes = set(ranked_indexes[:capacity])
            combined = [
                task
                for index, task in enumerate(combined)
                if index in retained_indexes
            ]

        active_ids = {str(task.task_id) for task in combined}
        retained_previous_count = len(active_ids.intersection(previous_ids))
        new_pool_entry_count = len(active_ids - previous_ids)
        diagnostics = dict(new_result.diagnostics or {})
        diagnostics.update(
            {
                "persistent_merge": True,
                "previous_pool_size": len(previous_tasks),
                "new_validated_count": len(new_result.selected_tasks),
                "retained_previous_count": retained_previous_count,
                "new_pool_entry_count": new_pool_entry_count,
                "duplicate_task_count": duplicate_count,
                "duplicate_replaced_count": duplicate_replaced_count,
                "capacity_evicted_count": capacity_evicted_count,
                "active_pool_size": len(combined),
            }
        )
        objectives = [
            TaskObjective(
                task=task,
                confidence=float(
                    (getattr(task, "metadata", None) or {}).get(
                        "confidence",
                        0.0,
                    )
                    or 0.0
                ),
                reward=(getattr(task, "metadata", None) or {}).get(
                    "free_score_mean"
                ),
            )
            for task in combined
        ]
        return PoolBuildResult(
            selected_tasks=combined,
            selected_objectives=objectives,
            diagnostics=diagnostics,
        )

    def _save_refresh_manifest(
        self,
        pool_dir: Path,
        request: PoolRefreshRequest,
        attempts: List[SupervisionRecord],
        refresh_status: str,
        *,
        pool_version: int,
        refresh_sequence: int,
        selected_task_count: int,
    ) -> None:
        pool_dir.mkdir(parents=True, exist_ok=True)
        selected_tasks = (
            list(self._synthetic_tasks or [])
            if refresh_status == "success"
            else []
        )
        origin_distribution = _task_metadata_distribution(
            selected_tasks,
            "candidate_origin",
        )
        difficulty_distribution = _task_metadata_distribution(
            selected_tasks,
            "difficulty_bucket",
        )
        composition_distribution = _task_metadata_distribution(
            selected_tasks,
            "composition_bucket",
        )
        source_family_distribution = _source_family_distribution(
            selected_tasks
        )
        latest_attempt = dict(attempts[-1]) if attempts else {}

        def latest_mapping(key: str) -> SupervisionRecord:
            value = latest_attempt.get(key, {})
            return dict(value) if isinstance(value, Mapping) else {}

        new_candidate_count = _metric_int(
            latest_attempt.get(
                "new_candidate_count",
                origin_distribution.get("new", 0),
            )
        )
        previous_candidate_count = _metric_int(
            latest_attempt.get(
                "previous_candidate_count",
                origin_distribution.get("previous", 0),
            )
        )
        eligible_candidate_count = _metric_int(
            latest_attempt.get(
                "eligible",
                latest_attempt.get("selected", selected_task_count),
            )
        )
        rejection_distribution: Counter[str] = Counter()
        failure_stage_distribution: Counter[str] = Counter()
        judge_batch_metrics: SupervisionRecord = {}
        for attempt in attempts:
            failure = attempt.get("failure")
            if failure:
                failure_stage_distribution[str(failure)] += 1
            rejections = attempt.get("rejection_distribution", {})
            if isinstance(rejections, Mapping):
                for reason, count in rejections.items():
                    rejection_distribution[str(reason)] += max(
                        0,
                        _metric_int(count),
                    )
            stages = attempt.get("failure_stage_distribution", {})
            if isinstance(stages, Mapping):
                for stage, count in stages.items():
                    failure_stage_distribution[str(stage)] += max(
                        0, _metric_int(count)
                    )
            attempt_judge_metrics = attempt.get("judge_batch_metrics", {})
            if isinstance(attempt_judge_metrics, Mapping):
                judge_batch_metrics.update(attempt_judge_metrics)
        candidate_counts = {
            "new": max(0, new_candidate_count),
            "previous": max(0, previous_candidate_count),
            "eligible": max(0, eligible_candidate_count),
            "selected": max(0, int(selected_task_count)),
        }
        manifest = {
            "pool_version": pool_version,
            "refresh_sequence": refresh_sequence,
            "model_path": request.model_path,
            "evolve_iteration": request.evolve_iteration,
            "test_metric": request.test_metric,
            "last_successful_refresh_test_sr": getattr(
                self,
                "last_successful_refresh_test_sr",
                None,
            ),
            "refresh_gate": dict(
                getattr(self, "last_refresh_gate_diagnostics", {}) or {}
            ),
            "reason": request.reason,
            "refresh_status": refresh_status,
            "attempt_count": len(attempts),
            "selected_task_count": selected_task_count,
            "candidate_count": (
                candidate_counts["new"] + candidate_counts["previous"]
            ),
            "candidate_counts": candidate_counts,
            "candidate_origin_distribution": origin_distribution,
            "difficulty_distribution": difficulty_distribution,
            "composition_distribution": composition_distribution,
            "source_family_distribution": source_family_distribution,
            "failure_stage_distribution": dict(
                sorted(failure_stage_distribution.items())
            ),
            "rejection_distribution": dict(
                sorted(rejection_distribution.items())
            ),
            "quality_config": self.quality_config.snapshot(),
            "judge_batch_metrics": judge_batch_metrics,
            "exploration_coverage": latest_mapping(
                "exploration_coverage"
            ),
            "candidate_preselection": latest_mapping(
                "candidate_preselection"
            ),
            "final_candidate_distribution": latest_mapping(
                "final_candidate_distribution"
            ),
            "validation_coverage_by_stage": latest_mapping(
                "validation_coverage_by_stage"
            ),
            "generation_slot_funnel": latest_mapping(
                "generation_slot_funnel"
            ),
            "free_success_histogram": latest_mapping(
                "free_success_histogram"
            ),
            "candidate_budget_limits": latest_mapping(
                "candidate_budget_limits"
            ),
            "generated_at": datetime.now(timezone.utc).strftime(
                "%Y-%m-%dT%H:%M:%SZ"
            ),
        }
        attempts_payload = {
            "pool_version": pool_version,
            "refresh_sequence": refresh_sequence,
            "refresh_status": refresh_status,
            "attempts": _sanitize_refresh_diagnostics(attempts),
        }
        manifest_temp = pool_dir / ".manifest.json.tmp"
        attempts_temp = pool_dir / ".refresh_attempts.json.tmp"
        tasks_temp = pool_dir / ".final_synthetic_tasks_for_training.json.tmp"
        tasks_temp.write_text(
            json.dumps(
                [self._serialize_task(task) for task in selected_tasks],
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        attempts_temp.write_text(
            json.dumps(attempts_payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        manifest_temp.write_text(
            json.dumps(
                _sanitize_refresh_diagnostics(manifest),
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        tasks_temp.replace(
            pool_dir / "final_synthetic_tasks_for_training.json"
        )
        attempts_temp.replace(pool_dir / "refresh_attempts.json")
        manifest_temp.replace(pool_dir / "manifest.json")

    @staticmethod
    def _serialize_task(task: Task) -> SupervisionRecord:
        return {
            "task_id": getattr(task, "task_id", ""),
            "env_type": getattr(task, "env_type", None),
            "open_query": getattr(task, "open_query", False),
            "query": getattr(task, "query", None),
            "ground_truth": getattr(task, "ground_truth", None),
            "evaluator": getattr(task, "evaluator", "env"),
            "metadata": dict(getattr(task, "metadata", None) or {}),
        }

    def _objectives_aligned_to_tasks(
        self,
        tasks: Sequence[Task],
    ) -> List[TaskObjective]:
        cached_by_id = {
            str(objective.task.task_id): objective
            for objective in (self._synthetic_task_objectives or [])
            if getattr(getattr(objective, "task", None), "task_id", None)
        }
        objectives = []
        for task in tasks:
            cached = cached_by_id.get(str(task.task_id))
            confidence = getattr(cached, "confidence", None)
            if (
                isinstance(confidence, bool)
                or not isinstance(confidence, (int, float))
                or not math.isfinite(float(confidence))
            ):
                confidence = (getattr(task, "metadata", None) or {}).get(
                    "confidence"
                )
            if (
                isinstance(confidence, bool)
                or not isinstance(confidence, (int, float))
                or not math.isfinite(float(confidence))
            ):
                confidence = 0.0
            objectives.append(
                TaskObjective(
                    task=task,
                    confidence=float(confidence),
                    reward=getattr(cached, "reward", None),
                )
            )
        return objectives

    @staticmethod
    def _has_complete_frontier_metadata(task: Task) -> bool:
        metadata = getattr(task, "metadata", None)
        if not isinstance(metadata, Mapping):
            return False
        for key in (
            "free_score_mean",
            "free_score_std",
            "learnability_gap",
            "guided_score_best",
            "guided_score_mean",
        ):
            value = metadata.get(key)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
            ):
                return False
        free_scores = metadata.get("free_scores")
        return (
            isinstance(free_scores, (list, tuple))
            and bool(free_scores)
            and all(
                not isinstance(value, bool)
                and isinstance(value, (int, float))
                and math.isfinite(float(value))
                for value in free_scores
            )
        )

    @classmethod
    def _has_complete_adaptive_metadata(cls, task: Task) -> bool:
        metadata = getattr(task, "metadata", None)
        return bool(
            cls._has_complete_frontier_metadata(task)
            and isinstance(metadata, Mapping)
            and metadata.get("candidate_origin") in {"new", "previous"}
        )

    @staticmethod
    def _compatibility_select_tasks(
        tasks: Sequence[Task],
        target_size: int,
        refresh_seed: int,
    ) -> List[Task]:
        ordered = sorted(
            enumerate(tasks),
            key=lambda item: (str(item[1].task_id), item[0]),
        )
        random.Random(refresh_seed).shuffle(ordered)
        selected_indexes = {
            index
            for index, _ in ordered[:target_size]
        }
        return [
            task
            for index, task in enumerate(tasks)
            if index in selected_indexes
        ]

    def mix_tasks(
        self,
        original_tasks: List[Task],
        synthetic_tasks: Optional[List[Task]] = None,
        *,
        evolve_iteration: Optional[int] = None,
        consumer: Optional[str] = None,
    ) -> List[Task]:
        """
        Mix synthetic tasks with original training tasks.

        Mixing strategy:
        - Control the synthetic-task proportion through synthetic_mix_ratio
        - all_eligible consumes every valid pool task that passes consumer/metadata checks
        - Reduce the actual proportion if synthetic tasks are insufficient
        - Shuffle to avoid training bias

        Args:
            original_tasks: Original training tasks
            synthetic_tasks: Synthetic tasks (optional; defaults to the cache)
            evolve_iteration: Current evolution index for deterministic rotation
            consumer: ``trainer`` or ``symbolic``; empty retains legacy shared-pool behavior

        Returns:
            List[Task]: Mixed task list
        """
        if synthetic_tasks is None:
            synthetic_tasks = self._synthetic_tasks if self._synthetic_tasks is not None else []

        if not synthetic_tasks:
            logger.info(f"[SG] No synthetic tasks to mix. Using original tasks only.")
            return original_tasks

        available_before_routing = len(synthetic_tasks)
        synthetic_tasks = self.consumer_router.select(
            synthetic_tasks,
            consumer,
        )
        self.last_consumer_routing_diagnostics = {
            "enabled": self.consumer_router.enabled,
            "consumer": consumer or "legacy_shared",
            "available": available_before_routing,
            "eligible": len(synthetic_tasks),
            "rejected": available_before_routing - len(synthetic_tasks),
        }
        if not synthetic_tasks:
            logger.info(
                f"[SG][Routing] consumer={consumer or 'legacy_shared'} "
                f"eligible=0/{available_before_routing}; using original tasks only."
            )
            return original_tasks
        if self.consumer_router.enabled:
            logger.info(
                f"[SG][Routing] consumer={consumer} "
                f"eligible={len(synthetic_tasks)}/{available_before_routing}"
            )

        n_original = len(original_tasks)
        if getattr(self, "synthetic_mix_mode", "ratio") == "all_eligible":
            # Pool construction/retirement and consumer routing still govern
            # eligibility. Do not shrink consumption with the Oracle label budget.
            if getattr(self, "adaptive_selection_enabled", False):
                eligible = [task for task in synthetic_tasks if self._has_complete_adaptive_metadata(task)]
                rejected = len(synthetic_tasks) - len(eligible)
                if rejected:
                    logger.warning(f"[SG] All-eligible mixing rejected {rejected} tasks with incomplete adaptive metadata")
                synthetic_tasks = eligible
            self.last_rotation_diagnostics = {
                "mode": "all_eligible", "selected_count": len(synthetic_tasks),
                "rested_count": 0,
            }
            mixed = list(original_tasks) + list(synthetic_tasks)
            random.shuffle(mixed)
            logger.info(
                f"[SG] Mixed tasks (all_eligible): {n_original} original + "
                f"{len(synthetic_tasks)} synthetic = {len(mixed)} total"
            )
            return mixed
        if self.mix_strategy_ratio_style:
            desired_synthetic = int(n_original * self.synthetic_mix_ratio)
        else:
            # Current MUSE formula: expected synthetic count = original count * ratio / (1 - ratio)
            desired_synthetic = int(n_original * self.synthetic_mix_ratio / max(1e-6, 1 - self.synthetic_mix_ratio))
        actual_synthetic = min(desired_synthetic, len(synthetic_tasks))

        if actual_synthetic < desired_synthetic:
            logger.info(
                f"[SG] Not enough synthetic tasks. "
                f"Desired: {desired_synthetic}, Available: {len(synthetic_tasks)}"
            )

        rotation_config = getattr(self, "synthetic_rotation_config", None)
        rotation_selector = getattr(
            self,
            "synthetic_rotation_selector",
            None,
        )
        if (
            rotation_config is not None
            and rotation_config.enabled
            and rotation_selector is not None
        ):
            mastery_tracker = getattr(self, "mastery_tracker", None)
            mastery_states = {
                str(task.task_id): (
                    mastery_tracker.task_state(str(task.task_id))
                    if mastery_tracker is not None
                    else {}
                )
                for task in synthetic_tasks
                if getattr(task, "task_id", None)
            }
            rotation = rotation_selector.select(
                synthetic_tasks,
                mastery_states=mastery_states,
                ratio_budget=actual_synthetic,
                evolve_iteration=(
                    int(evolve_iteration)
                    if evolve_iteration is not None
                    else int(getattr(self, "generated_at_evolve_iteration", -1) or -1)
                ),
            )
            synthetic_tasks = list(rotation.selected)
            actual_synthetic = len(synthetic_tasks)
            self.last_rotation_diagnostics = dict(rotation.diagnostics)
            logger.info(
                f"[SG][Rotation] selected={len(rotation.selected)} rested={len(rotation.rested)} buckets={rotation.diagnostics.get('selected_bucket_counts', {})}",
            )

        adaptive_selection_enabled = bool(
            getattr(self, "adaptive_selection_enabled", False)
        )
        if adaptive_selection_enabled:
            eligible_tasks = [
                task
                for task in synthetic_tasks
                if self._has_complete_adaptive_metadata(task)
            ]
            rejected_count = len(synthetic_tasks) - len(eligible_tasks)
            if rejected_count:
                logger.warning(
                    "[SG] Adaptive mixing is failing closed for "
                    f"{rejected_count} synthetic task(s) with incomplete "
                    "frontier or origin metadata."
                )
            selection_candidates = self._objectives_aligned_to_tasks(
                eligible_tasks
            )
            selection = self.task_pool_selector.select(
                selection_candidates,
                target_size=actual_synthetic,
                refresh_seed=self.active_pool_seed,
            )
            selected_synthetic = [
                objective.task for objective in selection.selected
            ]
            if len(selected_synthetic) < actual_synthetic:
                logger.warning(
                    "[SG] Adaptive constraints selected "
                    f"{len(selected_synthetic)} of {actual_synthetic} "
                    "requested synthetic tasks."
                )
        elif actual_synthetic < len(synthetic_tasks):
            logger.warning(
                "[SG] Using deterministic compatibility mixing for "
                f"{actual_synthetic} of {len(synthetic_tasks)} legacy tasks."
            )
            selected_synthetic = self._compatibility_select_tasks(
                synthetic_tasks,
                actual_synthetic,
                self.active_pool_seed,
            )
        else:
            selected_synthetic = list(synthetic_tasks)

        mixed = list(original_tasks) + list(selected_synthetic)
        random.shuffle(mixed)

        actual_ratio = len(selected_synthetic) / max(1, len(mixed))
        logger.info(
            f"[SG] Mixed tasks: {n_original} original + "
            f"{len(selected_synthetic)} synthetic = {len(mixed)} total "
            f"(ratio: {actual_ratio:.1%})"
        )

        return mixed

    # =========================================================================
    # Persistence
    # =========================================================================

    def _save_trajectory_samples_for_debug(
        self, save_dir: str, trajectories: List[ExplorationTrajectory]
    ) -> None:
        """Save raw trajectories and the successful evidence actually supplied to the Summarizer separately."""
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)
        max_chars = getattr(self.summarizer, "trajectory_max_chars", 8000)
        mask_steps = getattr(self.summarizer, "mask_trajectory_user_steps", 2)
        use_only_exploration = getattr(
            self.summarizer, "use_only_exploration_steps_for_summary", True
        )
        # Save the first 3 trajectories plus 1 middle trajectory if the total exceeds 4.
        indices = [0, 1, 2]
        if len(trajectories) > 4:
            indices.append(len(trajectories) // 2)
        summary_lines = []
        for i in indices:
            if i >= len(trajectories):
                continue
            t = trajectories[i]
            if t.num_agent_steps == 0:
                continue
            raw_text = t.to_text(
                max_chars=max_chars,
                mask_first_user_steps=mask_steps,
                use_only_exploration_steps=use_only_exploration,
            )
            safe_id = (t.task_id or f"idx{i}").replace("/", "_").replace("\\", "_")
            raw_file = save_path / (
                f"trajectory_sample_{i}_source_{safe_id}_raw.txt"
            )
            evidence_file = save_path / (
                f"trajectory_sample_{i}_source_{safe_id}_"
                "successful_evidence.txt"
            )
            with open(raw_file, "w", encoding="utf-8") as f:
                f.write(
                    f"# source_task_id: {t.task_id}\n"
                    f"# steps: {len(t.steps)}, "
                    f"agent_steps: {t.num_agent_steps}\n"
                    f"# chars: {len(raw_text)}\n\n"
                )
                f.write(raw_text)

            evidence = self.summarizer.build_successful_workflow_evidence(t)
            if evidence is None:
                evidence_text = raw_text
                successful_actions = 0
                business_actions = 0
                support_actions = 0
                failed_actions = 0
                domains = ()
                edges = ()
                components = ()
                composition_parse_error = None
                skipped = False
            else:
                evidence_text = evidence.to_prompt_text()[:max_chars]
                successful_actions = len(evidence.successful_actions)
                business_actions = len(evidence.business_actions)
                support_actions = len(evidence.support_actions)
                failed_actions = len(evidence.failed_actions)
                domains = evidence.business_domains
                edges = evidence.dependency_edges
                components = evidence.connected_components
                composition_parse_error = evidence.composition_parse_error
                skipped = not evidence.has_business_workflow
            with open(evidence_file, "w", encoding="utf-8") as f:
                f.write(
                    f"# source_task_id: {t.task_id}\n"
                    "# content: actual successful workflow evidence sent "
                    "to Summarizer\n"
                    f"# chars: {len(evidence_text)}\n\n"
                )
                f.write(evidence_text)

            edge_text = ",".join(
                f"{producer}->{consumer}" for producer, consumer in edges
            )
            component_text = ",".join(
                "+".join(component) for component in components
            )
            summary_lines.append(
                f"[{i}] source={t.task_id} raw_chars={len(raw_text)} "
                f"evidence_chars={len(evidence_text)} "
                f"successful_actions={successful_actions} "
                f"business_actions={business_actions} "
                f"support_actions={support_actions} "
                f"failed_actions={failed_actions} "
                f"business_domains={','.join(domains)} "
                f"dependency_edges={edge_text} "
                f"connected_components={component_text} "
                f"composition_parse_error={composition_parse_error!r} "
                f"skipped={skipped} "
                f"raw_file={raw_file.name} "
                f"evidence_file={evidence_file.name}"
            )
        if summary_lines:
            summary_file = save_path / "trajectory_samples_summary.txt"
            with open(summary_file, "w", encoding="utf-8") as f:
                f.write(
                    "Trajectory debug samples: raw exploration and the "
                    "successful workflow evidence actually used by "
                    "Summarizer are stored separately.\n\n"
                )
                f.write("\n".join(summary_lines))
            logger.info(f"[SG] Trajectory samples saved to {save_path} (see trajectory_samples_summary.txt)")

    def _save_pre_filter_tasks(self, save_dir: str, task_objectives: List[TaskObjective]) -> None:
        """Save pre-filter candidates after summarization and before environment validation for comparison and debugging."""
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)
        tasks_data = []
        for obj in task_objectives:
            t = obj.task
            tasks_data.append({
                "task_id": t.task_id,
                "env_type": t.env_type,
                "open_query": t.open_query,
                "query": t.query,
                "ground_truth": t.ground_truth,
                "evaluator": t.evaluator,
                "metadata": {**(t.metadata or {}), "confidence": obj.confidence},
            })
        out_file = save_path / "synthetic_tasks_pre_filter.json"
        payload = {
            "meta": {
                "description": "Candidates before env validation (after summarization and dedup)",
                "count": len(tasks_data),
                "saved_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            },
            "tasks": tasks_data,
        }
        with open(out_file, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        logger.info(f"[SG] Pre-filter tasks saved to {out_file} ({len(tasks_data)} tasks)")

    def _save_post_filter_tasks(self, save_dir: str, synthetic_tasks: List[Task]) -> None:
        """Save final tasks that passed environment validation for comparison and debugging, including an empty result."""
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)
        tasks_data = [
            {
                "task_id": t.task_id,
                "env_type": t.env_type,
                "open_query": t.open_query,
                "query": t.query,
                "ground_truth": t.ground_truth,
                "evaluator": t.evaluator,
                "metadata": t.metadata,
            }
            for t in synthetic_tasks
        ]
        out_file = save_path / "synthetic_tasks_post_filter.json"
        payload = {
            "meta": {
                "description": "Final tasks after env validation (passed success_threshold)",
                "count": len(tasks_data),
                "saved_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            },
            "tasks": tasks_data,
        }
        with open(out_file, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        logger.info(f"[SG] Post-filter tasks saved to {out_file} ({len(tasks_data)} tasks)")

    def _save_validation_results(self, save_dir: str, results: List[Dict]) -> None:
        """Save per-task environment validation outcomes (passed, reward, etc.) for filter-result analysis."""
        if not results:
            return
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)
        out_file = save_path / "synthetic_tasks_validation_results.json"
        is_two_stage = any("frontier_selected" in result for result in results)
        if is_two_stage:
            passed_count = sum(
                1 for result in results if result.get("frontier_selected")
            )
            guided_feasible_count = sum(
                1 for result in results if result.get("guided_feasible")
            )
            description = (
                "Per-task two-stage validation: guided feasibility followed by "
                "query-only frontier selection"
            )
            threshold_note = (
                "selected iff guided replay is feasible and query-only mean score "
                "falls in the configured frontier interval with sufficient gap"
            )
        else:
            passed_count = sum(1 for result in results if result.get("success"))
            guided_feasible_count = None
            description = "Per-task env/LLM validation result after validation"
            threshold_note = (
                "legacy branch; see success/llm_score and configured thresholds"
            )
        payload = {
            "meta": {
                "description": description,
                "total": len(results),
                "passed": passed_count,
                "guided_feasible": guided_feasible_count,
                "selection_field": "frontier_selected" if is_two_stage else "success",
                "success_threshold_note": threshold_note,
                "saved_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            },
            "results": results,
        }
        with open(out_file, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        logger.info(f"[SG] Validation results saved to {out_file} ({passed_count}/{len(results)} passed)")

    def save_synthetic_tasks(self, save_dir: str) -> str:
        """
        Save synthetic tasks to disk.

        Args:
            save_dir: Output directory

        Returns:
            str: Saved file path
        """
        if not self._synthetic_tasks:
            logger.warning(f"[SG] No synthetic tasks to save.")
            return ""

        save_path = Path(save_dir)
        if bool(getattr(self, "adaptive_selection_enabled", False)):
            active_pool_dir = getattr(self, "active_pool_dir", None)
            save_path = (
                Path(active_pool_dir)
                if active_pool_dir
                else save_path / f"pool_{int(self.pool_version):03d}"
            )
        save_path.mkdir(parents=True, exist_ok=True)

        # Save the task list
        tasks_file = save_path / "final_synthetic_tasks_for_training.json"
        tasks_data = [
            self._serialize_task(task) for task in self._synthetic_tasks
        ]

        with open(tasks_file, "w", encoding="utf-8") as f:
            json.dump(tasks_data, f, indent=2, ensure_ascii=False)

        # Also save a debug file with metadata for inspecting generation quality and debugging
        debug_file = save_path / self.debug_tasks_file
        debug_payload = {
            "meta": {
                "generated_at": datetime.now(timezone.utc).strftime(
                    "%Y-%m-%dT%H:%M:%SZ"
                ),
                "count": len(tasks_data),
                "save_dir": str(save_path),
                "pool_version": int(getattr(self, "pool_version", 0)),
                "generated_at_evolve_iteration": int(
                    getattr(self, "generated_at_evolve_iteration", 0)
                ),
                "generator_model_path": str(
                    getattr(self, "pool_model_path", None) or ""
                ),
            },
            "tasks": tasks_data,
        }
        with open(debug_file, "w", encoding="utf-8") as f:
            json.dump(debug_payload, f, indent=2, ensure_ascii=False)
        logger.info(f"[SG] Debug tasks written to {debug_file}")

        logger.info(f"[SG] Saved {len(tasks_data)} synthetic tasks to {tasks_file}")
        return str(tasks_file)

    def load_synthetic_tasks(self, file_path: str) -> List[Task]:
        """
        Load synthetic tasks from disk.

        Args:
            file_path: JSON file path or output directory (prefer the training file,
                with compatibility for legacy synthetic_tasks.json)

        Returns:
            List[Task]: Loaded synthetic tasks
        """
        path = Path(file_path)
        if path.is_dir():
            final_path = path / "final_synthetic_tasks_for_training.json"
            legacy_path = path / "synthetic_tasks.json"
            path = final_path if final_path.exists() else legacy_path
        if not path.exists():
            raise FileNotFoundError(f"[SG] Synthetic tasks file not found: {path}")
        with open(path, "r", encoding="utf-8") as f:
            tasks_data: List[Dict] = json.load(f)

        tasks = []
        for item in tasks_data:
            task = Task(
                task_id=item["task_id"],
                env_type=item.get("env_type", self.env_type),
                open_query=item.get("open_query", False),
                query=item.get("query", None),
                ground_truth=item.get("ground_truth", None),
                evaluator=item.get("evaluator", "env"),
                metadata=item.get("metadata", {}),
            )
            tasks.append(task)

        if bool(getattr(self, "adaptive_selection_enabled", False)):
            manifest_path = path.parent / "manifest.json"
            if manifest_path.exists():
                try:
                    manifest_payload = json.loads(
                        manifest_path.read_text(encoding="utf-8")
                    )
                except (OSError, json.JSONDecodeError, TypeError):
                    manifest_payload = {}
                restored_test_sr = manifest_payload.get(
                    "last_successful_refresh_test_sr"
                )
                if (
                    not isinstance(restored_test_sr, bool)
                    and isinstance(restored_test_sr, (int, float))
                    and math.isfinite(float(restored_test_sr))
                    and 0.0 <= float(restored_test_sr) <= 1.0
                ):
                    self.last_successful_refresh_test_sr = float(
                        restored_test_sr
                    )
            first_metadata = _task_metadata(tasks[0]) if tasks else {}
            path_version = 0
            if path.parent.name.startswith("pool_"):
                try:
                    path_version = int(path.parent.name.removeprefix("pool_"))
                except ValueError:
                    path_version = 0
            metadata_version = first_metadata.get("pool_version")
            pool_version = (
                int(metadata_version)
                if isinstance(metadata_version, int)
                and not isinstance(metadata_version, bool)
                else path_version
            )
            metadata_iteration = first_metadata.get(
                "generated_at_evolve_iteration"
            )
            evolve_iteration = (
                int(metadata_iteration)
                if isinstance(metadata_iteration, int)
                and not isinstance(metadata_iteration, bool)
                else 0
            )
            configured_model_path = (
                (getattr(self, "config", {}) or {})
                .get("agent", {})
                .get("model_path")
            )
            model_path = str(
                first_metadata.get("generator_model_path")
                or configured_model_path
                or ""
            )
            for task in tasks:
                metadata = dict(getattr(task, "metadata", None) or {})
                metadata.setdefault("pool_version", pool_version)
                metadata.setdefault(
                    "generated_at_evolve_iteration",
                    evolve_iteration,
                )
                metadata.setdefault("generator_model_path", model_path)
                metadata.setdefault("refresh_attempt", 1)
                metadata.setdefault("candidate_origin", "new")
                task.metadata = metadata
            self.pool_version = pool_version
            self.pool_model_path = model_path or None
            self.generated_at_evolve_iteration = evolve_iteration
            self.active_pool_dir = (
                str(path.parent)
                if path.parent.name.startswith("pool_")
                else None
            )
            self.refresh_status = "loaded"

        retired_ids = set(getattr(self, "_retired_task_ids", set()))
        retired_query_hashes = set(
            getattr(self, "_retired_canonical_query_hashes", set())
        )
        if retired_ids or retired_query_hashes:
            tasks = [
                task
                for task in tasks
                if str(task.task_id) not in retired_ids
                and self._canonical_query_hash(task)
                not in retired_query_hashes
            ]
        configured_capacity = getattr(self, "max_synthetic_tasks", None)
        if (
            isinstance(configured_capacity, int)
            and not isinstance(configured_capacity, bool)
            and configured_capacity >= 0
            and len(tasks) > configured_capacity
        ):
            loaded_count = len(tasks)
            tasks = sorted(
                tasks,
                key=lambda task: (
                    self._persistent_task_quality(task),
                    str(task.task_id),
                ),
                reverse=True,
            )[:configured_capacity]
            logger.warning(
                "[SG] Loaded synthetic pool exceeds max_synthetic_tasks; "
                f"quality-capped {loaded_count} -> {len(tasks)}."
            )
        self._synthetic_tasks = tasks
        self._synthetic_task_objectives = []
        for task in tasks:
            confidence = (task.metadata or {}).get("confidence")
            if (
                isinstance(confidence, bool)
                or not isinstance(confidence, (int, float))
                or not math.isfinite(float(confidence))
            ):
                confidence = 0.0
            self._synthetic_task_objectives.append(
                TaskObjective(
                    task=task,
                    confidence=float(confidence),
                    reward=None,
                )
            )
        self.active_pool_seed = getattr(
            self,
            "active_pool_seed",
            getattr(self, "base_seed", 24),
        )
        logger.info(f"[SG] Loaded {len(tasks)} synthetic tasks from {file_path}")
        return tasks

    def get_stats(self) -> Dict:
        """Return current statistics for the Supervision Generation module."""
        return {
            "total_synthetic_tasks": len(self._synthetic_tasks) if self._synthetic_tasks else 0,
            "has_synthetic": self.has_synthetic_tasks,
            "config": {
                "num_explore_tasks": self.num_explore_tasks,
                "inference_mode": self.inference_mode,
                "enable_env_filter": self.enable_env_filter,
                "max_synthetic_tasks": self.max_synthetic_tasks,
                "synthetic_mix_ratio": self.synthetic_mix_ratio,
                "min_model_iteration": self.min_model_iteration,
            },
        }
