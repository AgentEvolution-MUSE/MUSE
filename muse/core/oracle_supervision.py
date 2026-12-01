"""Fixed task-label budgets, independent from unlabeled environment access."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
import math


@dataclass(frozen=True)
class OracleSupervisionSelection:
    all_task_ids: tuple[str, ...]
    oracle_task_ids: tuple[str, ...]
    exploration_task_ids: tuple[str, ...]
    fraction: float
    seed: int
    exploration_scope: str

    def record(self) -> dict:
        return {
            "budget_unit": "distinct_original_training_tasks",
            "selection_method": "sha256_seed_task_id_prefix_floor" if self.fraction < 1 else "all",
            "requested_fraction": self.fraction,
            "actual_fraction": len(self.oracle_task_ids) / max(1, len(self.all_task_ids)),
            "seed": self.seed,
            "exploration_scope": self.exploration_scope,
            "all_training_task_count": len(self.all_task_ids),
            "oracle_task_count": len(self.oracle_task_ids),
            "exploration_task_count": len(self.exploration_task_ids),
            "all_training_task_ids": list(self.all_task_ids),
            "oracle_task_ids": list(self.oracle_task_ids),
            "exploration_task_ids": list(self.exploration_task_ids),
        }


def select_oracle_supervision(task_ids: Sequence[str], config: Mapping) -> OracleSupervisionSelection:
    raw = config.get("training", {}).get("oracle_supervision", {})
    if not isinstance(raw, Mapping):
        raise ValueError("training.oracle_supervision must be a mapping")
    unknown = set(raw) - {"fraction", "seed", "exploration_scope"}
    if unknown:
        raise ValueError(f"Unknown training.oracle_supervision keys: {sorted(unknown)}")
    fraction = raw.get("fraction", 1.0)
    if (isinstance(fraction, bool) or not isinstance(fraction, (int, float))
            or not math.isfinite(fraction) or not 0 < fraction <= 1):
        raise ValueError("training.oracle_supervision.fraction must be in (0, 1]")
    seed = raw.get("seed", 24)
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("training.oracle_supervision.seed must be an integer")
    scope = raw.get("exploration_scope", "oracle_subset")
    if scope not in ("all_train", "oracle_subset"):
        raise ValueError("training.oracle_supervision.exploration_scope must be all_train or oracle_subset")

    ids = tuple(str(tid) for tid in task_ids)
    if len(set(ids)) != len(ids):
        raise ValueError("Training task IDs must be unique for an Oracle task budget")
    if fraction < 1:
        sg = config.get("supervision_generator", {})
        if sg.get("include_seed_query_in_exploration", False):
            raise ValueError("Limited Oracle supervision requires masked exploration seed queries")
        if sg.get("cache_path") or sg.get("resume_checkpoint_path"):
            raise ValueError("Limited Oracle supervision requires fresh SG generation; cache/resume Oracle provenance is unverified")
        count = math.floor(len(ids) * fraction)
        if count == 0:
            raise ValueError("Oracle fraction selects zero tasks; increase fraction or training split size")
        ranked = sorted(ids, key=lambda tid: (
            hashlib.sha256(f"{seed}\0{tid}".encode("utf-8")).hexdigest(), tid,
        ))
        oracles = tuple(ranked[:count])
        ids = tuple(sorted(ids))
    else:
        # Preserve legacy task order when the budget is unrestricted.
        oracles = ids
    return OracleSupervisionSelection(
        ids, oracles, ids if scope == "all_train" else oracles,
        float(fraction), seed, scope,
    )


def training_task_budget(config: Mapping, pool_size: int, requested: int = 200) -> int:
    """Resolve the final rollout budget without silently truncating full-pool runs."""
    use_all = config.get("engine", {}).get("use_all_train_tasks", False)
    if not isinstance(use_all, bool):
        raise ValueError("engine.use_all_train_tasks must be a boolean")
    return pool_size if use_all else min(pool_size, max(0, int(requested)))
