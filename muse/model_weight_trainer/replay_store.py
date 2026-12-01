"""Persistent, source-aware Replay state owned outside the Trainer loop."""

from __future__ import annotations

import json
import pickle
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Mapping

from muse.model_weight_trainer.replay_policy import (
    REPLAY_SCHEMA_VERSION,
    infer_task_source,
    is_replay_eligible,
    persist_replay_buffers_atomic,
    prune_replay_pairs,
    remove_replay_task_pairs,
    restore_replay_task_pairs,
    snapshot_replay_task_pairs,
)
from muse.utils import get_result_traj_semantic_fingerprint
from muse.model_weight_trainer.sample_integrity import validate_result_samples


class ReplayStore:
    """Keep paired Replay metadata/samples loaded once and persisted atomically."""

    def __init__(
        self,
        buffer_folder: Path,
        training_config: Mapping[str, Any],
        *,
        logger: Any,
    ) -> None:
        self.training_config = training_config
        self.logger = logger
        self.buffer_folder = Path(buffer_folder)
        self.buffer_folder.mkdir(parents=True, exist_ok=True)
        self.metadata_path = self.buffer_folder / "trajectories.json"
        self.training_sample_path = self.buffer_folder / "training_samples.pkl"
        self.trajectories: Dict[str, List[Dict]] = defaultdict(list)
        self.training_samples: Dict[str, List[Dict]] = defaultdict(list)
        self._load_attempted = False
        self._load_error: str | None = None
        self._revision = 0
        self._pool_cache_revision = -1
        self._pool_cache: Dict[str, List[Dict]] = {}
        self._audited_invalid: set[tuple] = set()

    def _changed(self) -> None:
        self._revision += 1
        self._pool_cache_revision = -1
        self._pool_cache = {}

    def ensure_loaded(self) -> bool:
        """Load paired files at most once for this Store lifetime."""
        if self._load_attempted:
            return bool(self.trajectories and self.training_samples)
        self._load_attempted = True
        metadata_exists = self.metadata_path.exists()
        samples_exist = self.training_sample_path.exists()
        if metadata_exists != samples_exist:
            self._load_error = "Replay persistence is incomplete; expected both paired files"
            self.logger.error(self._load_error)
            return False
        if not metadata_exists:
            return False
        self.logger.info(f"📨 [Replay] Loading buffers from disk...")
        try:
            with self.metadata_path.open("r", encoding="utf-8") as handle:
                trajectories = json.load(handle)
            with self.training_sample_path.open("rb") as handle:
                training_samples = pickle.load(handle)
        except Exception as exc:
            self._load_error = f"Failed to load replay buffers: {exc}"
            self.logger.error(self._load_error)
            return False
        self.trajectories = defaultdict(list, trajectories)
        self.training_samples = defaultdict(list, training_samples)
        self._changed()
        self.logger.info(f"Loaded {len(self.trajectories)} tasks from replay.")
        return bool(self.trajectories and self.training_samples)

    def _persist(self) -> None:
        persist_replay_buffers_atomic(
            self.trajectories,
            self.training_samples,
            metadata_path=self.metadata_path,
            training_sample_path=self.training_sample_path,
        )

    def _record_invalid(self, task_id, result, iteration):
        samples = result.get("training_sample") or []
        key = (str(task_id), iteration, tuple(
            (str(getattr(sample, "rollout_uid", id(sample))),
             str(getattr(sample, "extras", {}))) for sample in samples
        ))
        if key in self._audited_invalid:
            return
        folder = self.buffer_folder.parent / "training_integrity"
        folder.mkdir(parents=True, exist_ok=True)
        record = {
            "task_id": task_id, "iteration": iteration,
            "raw_score": result.get("score"), "success": result.get("success"),
            "trajectory": result.get("trajectory", []),
            "samples": [
                {"rollout_uid": getattr(sample, "rollout_uid", None),
                 "messages": getattr(sample, "messages", []),
                 "reward_scores": getattr(sample, "reward_scores", None),
                 "extras": getattr(sample, "extras", {})}
                for sample in samples
            ],
        }
        with (folder / "excluded_samples.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        self._audited_invalid.add(key)

    def update(
        self,
        rollout_results: Mapping[str, List[Dict]],
        current_evo_iter: int,
    ) -> Dict[str, int]:
        """Admit, deduplicate, bound, and persist new Replay candidates."""
        self.ensure_loaded()
        if self._load_error is not None:
            raise RuntimeError(self._load_error)
        cfg = self.training_config
        max_per_task = int(cfg.get("max_replay_per_task", 4))
        original_min_score = float(cfg.get("original_replay_min_score", 0.6))
        synthetic_min_score = float(cfg.get("synthetic_replay_min_score", 0.9))
        added_count = duplicate_count = top_k_pruned = invalid_count = 0

        for task_id, trajectories in rollout_results.items():
            existing_hashes = {
                get_result_traj_semantic_fingerprint(record)
                for record in self.trajectories.get(task_id, [])
            }
            for trajectory in trajectories:
                if not validate_result_samples(trajectory):
                    invalid_count += 1
                    self._record_invalid(task_id, trajectory, current_evo_iter)
                    continue
                score = float(trajectory.get("score", 0.0))
                success = bool(trajectory.get("success", False))
                task_source = infer_task_source(task_id, trajectory)
                candidate = {
                    **trajectory,
                    "replay_schema_version": REPLAY_SCHEMA_VERSION,
                }
                if not is_replay_eligible(
                    task_id,
                    candidate,
                    original_min_score=original_min_score,
                    synthetic_min_score=synthetic_min_score,
                ):
                    continue
                fingerprint = get_result_traj_semantic_fingerprint(trajectory)
                if fingerprint in existing_hashes:
                    duplicate_count += 1
                    continue
                training_sample = trajectory.get("training_sample")
                if training_sample is None:
                    continue

                existing_hashes.add(fingerprint)
                sample_uid = (
                    f"{task_id}_{int(time.time() * 1000)}_"
                    f"{random.randint(0, 9999)}_score_{score}"
                )
                semantic_fields = {
                    "replay_schema_version": REPLAY_SCHEMA_VERSION,
                    "source_task_id": trajectory.get("source_task_id"),
                    "canonical_query_hash": trajectory.get("canonical_query_hash"),
                    "pool_version": trajectory.get("pool_version"),
                }
                self.training_samples[task_id].append({
                    "sample_uid": sample_uid,
                    "training_sample": training_sample,
                    "score": score,
                    "success": success,
                    "task_source": task_source,
                    **semantic_fields,
                })
                self.trajectories[task_id].append({
                    "sample_uid": sample_uid,
                    "task_id": task_id,
                    "trajectory": trajectory.get("trajectory", []),
                    "_trajectory_semantic_fingerprint": fingerprint,
                    "score": score,
                    "success": success,
                    "task_source": task_source,
                    "source_iter": current_evo_iter,
                    **semantic_fields,
                })
                added_count += 1

            if len(self.trajectories[task_id]) > max_per_task:
                paired = list(zip(
                    self.trajectories[task_id],
                    self.training_samples[task_id],
                ))
                paired.sort(
                    key=lambda item: (
                        item[0]["score"],
                        -len(item[0]["trajectory"]),
                        item[0].get("source_iter", 0),
                    ),
                    reverse=True,
                )
                if max_per_task >= 2 and len(paired) > max_per_task:
                    kept = paired[: max_per_task - 1] + [paired[-1]]
                else:
                    kept = paired[:max_per_task]
                top_k_pruned += len(paired) - len(kept)
                self.trajectories[task_id] = [item[0] for item in kept]
                self.training_samples[task_id] = [item[1] for item in kept]

        bounded_trajectories, bounded_samples, capacity = prune_replay_pairs(
            self.trajectories,
            self.training_samples,
            max_tasks=int(cfg.get("max_replay_tasks", 512)),
            max_samples=int(cfg.get("max_replay_samples", 2048)),
        )
        self.trajectories = defaultdict(list, bounded_trajectories)
        self.training_samples = defaultdict(list, bounded_samples)
        global_pruned = int(capacity["pruned_samples"])
        if added_count or global_pruned:
            self._changed()
            self._persist()

        return {
            "added": added_count,
            "invalid_training": invalid_count,
            "duplicates": duplicate_count,
            "top_k_pruned": top_k_pruned,
            "global_pruned": global_pruned,
            "tasks": len(self.trajectories),
            "samples": sum(len(items) for items in self.trajectories.values()),
        }

    def remove_tasks(self, task_ids) -> Dict[str, Any]:
        requested = {str(task_id) for task_id in task_ids}
        if not requested:
            return {
                "requested_task_count": 0,
                "removed_task_count": 0,
                "removed_trajectory_count": 0,
                "removed_training_sample_count": 0,
            }
        self.ensure_loaded()
        if self._load_error is not None:
            raise RuntimeError(self._load_error)
        rollback_snapshot = snapshot_replay_task_pairs(
            self.trajectories,
            self.training_samples,
            requested,
        )
        kept_trajectories, kept_samples, stats = remove_replay_task_pairs(
            self.trajectories,
            self.training_samples,
            requested,
        )
        self.trajectories = defaultdict(list, kept_trajectories)
        self.training_samples = defaultdict(list, kept_samples)
        self._changed()
        self._persist()
        stats["_rollback_snapshot"] = rollback_snapshot
        return stats

    def restore_tasks(self, rollback_snapshot) -> Dict[str, int]:
        restored_trajectories, restored_samples = restore_replay_task_pairs(
            self.trajectories,
            self.training_samples,
            rollback_snapshot,
        )
        self.trajectories = defaultdict(list, restored_trajectories)
        self.training_samples = defaultdict(list, restored_samples)
        self._changed()
        self._persist()
        return {
            "restored_task_count": len(rollback_snapshot.trajectories),
            "restored_trajectory_count": sum(
                len(records) for records in rollback_snapshot.trajectories.values()
            ),
            "restored_training_sample_count": sum(
                len(records)
                for records in rollback_snapshot.training_samples.values()
            ),
        }

    def build_pool(self) -> Dict[str, List[Dict]]:
        """Build a score-sorted training view once per Store revision."""
        if not self.ensure_loaded():
            return {}
        if self._pool_cache_revision == self._revision:
            return self._pool_cache

        pool: Dict[str, List[Dict]] = defaultdict(list)
        original_min_score = float(
            self.training_config.get("original_replay_min_score", 0.6)
        )
        synthetic_min_score = float(
            self.training_config.get("synthetic_replay_min_score", 0.9)
        )
        for task_id, samples in self.training_samples.items():
            metadata = self.trajectories.get(task_id, [])
            paired_count = min(len(samples), len(metadata))
            if paired_count != len(samples) or paired_count != len(metadata):
                self.logger.warning(
                    f"[Replay] Buffer length mismatch for task {task_id}: "
                    f"samples={len(samples)}, metadata={len(metadata)}; "
                    f"using first {paired_count}."
                )
            for index in range(paired_count):
                sample = samples[index]
                meta = metadata[index]
                policy_record = {**meta, **sample}
                if not validate_result_samples(sample):
                    self._record_invalid(task_id, policy_record, meta.get("source_iter"))
                    continue
                if not is_replay_eligible(
                    task_id,
                    policy_record,
                    original_min_score=original_min_score,
                    synthetic_min_score=synthetic_min_score,
                ):
                    continue
                pool[task_id].append({
                    "task_id": task_id,
                    "trajectory": meta.get("trajectory", []),
                    "_trajectory_semantic_fingerprint": meta.get(
                        "_trajectory_semantic_fingerprint"
                    ),
                    "score": float(sample.get("score", meta.get("score", 0.0))),
                    "success": sample.get(
                        "success",
                        meta.get("success", sample.get("score", 0.0) >= 0.6),
                    ),
                    "task_source": infer_task_source(task_id, policy_record),
                    "replay_schema_version": meta.get("replay_schema_version"),
                    "source_task_id": meta.get("source_task_id"),
                    "canonical_query_hash": meta.get("canonical_query_hash"),
                    "pool_version": meta.get("pool_version"),
                    "training_sample": sample.get("training_sample"),
                    "is_replay": True,
                })
        for records in pool.values():
            records.sort(key=lambda item: item.get("score", 0.0), reverse=True)
        self._pool_cache = dict(pool)
        self._pool_cache_revision = self._revision
        return self._pool_cache
