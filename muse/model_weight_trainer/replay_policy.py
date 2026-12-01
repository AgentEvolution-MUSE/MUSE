"""Source-aware replay eligibility and bounded semantic replay retention."""

import json
import os
from dataclasses import dataclass
from pathlib import Path
import pickle
from typing import Any, Collection, Dict, List, Mapping, Tuple, TypeAlias, Union
import uuid

from muse.type_contracts import JsonValue, TaskRef


ORIGINAL_SOURCE = "original"
SYNTHETIC_SOURCE = "synthetic"
REPLAY_SCHEMA_VERSION = 2

ReplayValue: TypeAlias = Union[Any, JsonValue, TaskRef]
ReplayRecord: TypeAlias = Dict[str, ReplayValue]
ReplayBuffer: TypeAlias = Mapping[str, List[ReplayRecord]]
MutableReplayBuffer: TypeAlias = Dict[str, List[ReplayRecord]]


@dataclass(frozen=True)
class ReplayTaskRemovalSnapshot:
    trajectories: MutableReplayBuffer
    training_samples: MutableReplayBuffer


def snapshot_replay_task_pairs(
    trajectory_buffer: ReplayBuffer,
    training_sample_buffer: ReplayBuffer,
    task_ids: Collection[str],
) -> ReplayTaskRemovalSnapshot:
    """Capture exact paired records needed to roll back a task removal."""
    requested = {str(task_id) for task_id in task_ids}
    trajectories: MutableReplayBuffer = {}
    training_samples: MutableReplayBuffer = {}
    for task_id in requested:
        task_trajectories = list(trajectory_buffer.get(task_id, []))
        task_samples = list(training_sample_buffer.get(task_id, []))
        if len(task_trajectories) != len(task_samples):
            raise ValueError(
                f"Replay length mismatch for task {task_id}: "
                f"trajectories={len(task_trajectories)}, "
                f"samples={len(task_samples)}"
            )
        if task_id in trajectory_buffer or task_id in training_sample_buffer:
            trajectories[task_id] = task_trajectories
            training_samples[task_id] = task_samples
    return ReplayTaskRemovalSnapshot(
        trajectories=trajectories,
        training_samples=training_samples,
    )


def restore_replay_task_pairs(
    trajectory_buffer: ReplayBuffer,
    training_sample_buffer: ReplayBuffer,
    snapshot: ReplayTaskRemovalSnapshot,
) -> tuple[
    MutableReplayBuffer,
    MutableReplayBuffer,
]:
    """Restore a removal snapshot without overwriting recreated records."""
    restored_trajectories = {
        str(task_id): list(records)
        for task_id, records in trajectory_buffer.items()
    }
    restored_samples = {
        str(task_id): list(records)
        for task_id, records in training_sample_buffer.items()
    }
    for task_id in snapshot.trajectories:
        if task_id in restored_trajectories or task_id in restored_samples:
            raise ValueError(
                f"Replay task {task_id} already exists during rollback"
            )
        restored_trajectories[task_id] = list(
            snapshot.trajectories[task_id]
        )
        restored_samples[task_id] = list(
            snapshot.training_samples[task_id]
        )
    return restored_trajectories, restored_samples


def remove_replay_task_pairs(
    trajectory_buffer: ReplayBuffer,
    training_sample_buffer: ReplayBuffer,
    task_ids: Collection[str],
) -> tuple[
    MutableReplayBuffer,
    MutableReplayBuffer,
    Dict[str, int],
]:
    """Return paired Replay buffers with exact task IDs removed."""
    requested = {str(task_id) for task_id in task_ids}
    for task_id in requested:
        trajectories = trajectory_buffer.get(task_id, [])
        samples = training_sample_buffer.get(task_id, [])
        if len(trajectories) != len(samples):
            raise ValueError(
                f"Replay length mismatch for task {task_id}: "
                f"trajectories={len(trajectories)}, samples={len(samples)}"
            )

    removed_ids = {
        task_id
        for task_id in requested
        if task_id in trajectory_buffer or task_id in training_sample_buffer
    }
    removed_trajectory_count = sum(
        len(trajectory_buffer.get(task_id, []))
        for task_id in removed_ids
    )
    removed_training_sample_count = sum(
        len(training_sample_buffer.get(task_id, []))
        for task_id in removed_ids
    )
    kept_trajectories = {
        str(task_id): list(records)
        for task_id, records in trajectory_buffer.items()
        if str(task_id) not in requested
    }
    kept_samples = {
        str(task_id): list(records)
        for task_id, records in training_sample_buffer.items()
        if str(task_id) not in requested
    }
    return (
        kept_trajectories,
        kept_samples,
        {
            "requested_task_count": len(requested),
            "removed_task_count": len(removed_ids),
            "removed_trajectory_count": removed_trajectory_count,
            "removed_training_sample_count": (
                removed_training_sample_count
            ),
        },
    )


def persist_replay_buffers_atomic(
    trajectory_buffer: ReplayBuffer,
    training_sample_buffer: ReplayBuffer,
    *,
    metadata_path: Path,
    training_sample_path: Path,
) -> None:
    """Persist paired Replay files with temporary files and rollback backups."""
    metadata_path = Path(metadata_path)
    training_sample_path = Path(training_sample_path)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    training_sample_path.parent.mkdir(parents=True, exist_ok=True)
    token = f"{os.getpid()}-{uuid.uuid4().hex}"
    metadata_temp = metadata_path.with_name(
        f".{metadata_path.name}.tmp-{token}"
    )
    sample_temp = training_sample_path.with_name(
        f".{training_sample_path.name}.tmp-{token}"
    )
    metadata_backup = metadata_path.with_name(
        f".{metadata_path.name}.bak-{token}"
    )
    sample_backup = training_sample_path.with_name(
        f".{training_sample_path.name}.bak-{token}"
    )
    had_metadata = metadata_path.exists()
    had_samples = training_sample_path.exists()
    try:
        metadata_temp.write_text(
            json.dumps(
                trajectory_buffer,
                ensure_ascii=False,
                separators=(",", ":"),
            ),
            encoding="utf-8",
        )
        with sample_temp.open("wb") as handle:
            pickle.dump(
                training_sample_buffer,
                handle,
                protocol=pickle.HIGHEST_PROTOCOL,
            )
            handle.flush()
            os.fsync(handle.fileno())
        if had_metadata:
            os.replace(metadata_path, metadata_backup)
        if had_samples:
            os.replace(training_sample_path, sample_backup)
        os.replace(metadata_temp, metadata_path)
        os.replace(sample_temp, training_sample_path)
    except Exception:
        if metadata_backup.exists():
            os.replace(metadata_backup, metadata_path)
        elif not had_metadata and metadata_path.exists():
            metadata_path.unlink()
        if sample_backup.exists():
            os.replace(sample_backup, training_sample_path)
        elif not had_samples and training_sample_path.exists():
            training_sample_path.unlink()
        raise
    finally:
        for path in (
            metadata_temp,
            sample_temp,
            metadata_backup,
            sample_backup,
        ):
            if path.exists():
                path.unlink()


def infer_task_source(task_id: str, record: Mapping[str, ReplayValue]) -> str:
    """Return an explicit task source, with legacy synthetic-ID fallback."""
    source = str(record.get("task_source", "")).strip().lower()
    if source in {ORIGINAL_SOURCE, SYNTHETIC_SOURCE}:
        return source
    return SYNTHETIC_SOURCE if str(task_id).startswith("synth_") else ORIGINAL_SOURCE


def is_replay_eligible(
    task_id: str,
    record: Mapping[str, ReplayValue],
    original_min_score: float = 0.6,
    synthetic_min_score: float = 0.9,
) -> bool:
    """Apply independent original/synthetic replay admission policies."""
    try:
        score = float(record.get("score", 0.0))
    except (TypeError, ValueError):
        score = 0.0

    if infer_task_source(task_id, record) == SYNTHETIC_SOURCE:
        if not has_valid_synthetic_semantic_identity(task_id, record):
            return False
        return score >= float(synthetic_min_score)
    return bool(record.get("success", False)) or score >= float(original_min_score)


def has_valid_synthetic_semantic_identity(
    task_id: str,
    record: Mapping[str, ReplayValue],
) -> bool:
    """Reject legacy/colliding synthetic replay records fail-closed."""
    try:
        schema_version = int(record.get("replay_schema_version", 0))
    except (TypeError, ValueError):
        return False
    source_task_id = str(record.get("source_task_id", "")).strip()
    query_hash = str(record.get("canonical_query_hash", "")).strip()
    if (
        schema_version < REPLAY_SCHEMA_VERSION
        or not source_task_id
        or not query_hash
    ):
        return False
    return str(task_id) == f"synth_{source_task_id}_{query_hash}"


def replay_semantic_identity_matches(
    task_id: str,
    replay_record: Mapping[str, ReplayValue],
    current_record: Mapping[str, ReplayValue],
) -> bool:
    """Return whether current and historical synthetic tasks are identical."""
    if infer_task_source(task_id, current_record) != SYNTHETIC_SOURCE:
        return infer_task_source(task_id, replay_record) == ORIGINAL_SOURCE
    if not has_valid_synthetic_semantic_identity(task_id, replay_record):
        return False
    if not has_valid_synthetic_semantic_identity(task_id, current_record):
        return False
    return (
        str(replay_record.get("source_task_id"))
        == str(current_record.get("source_task_id"))
        and str(replay_record.get("canonical_query_hash"))
        == str(current_record.get("canonical_query_hash"))
    )


def _pair_quality(
    pair: Tuple[Mapping[str, ReplayValue], Mapping[str, ReplayValue]],
) -> tuple:
    record, _ = pair
    try:
        score = float(record.get("score", 0.0))
    except (TypeError, ValueError):
        score = 0.0
    try:
        source_iter = int(record.get("source_iter", 0))
    except (TypeError, ValueError):
        source_iter = 0
    trajectory = record.get("trajectory", [])
    trajectory_length = len(trajectory) if isinstance(trajectory, list) else 0
    return score, source_iter, -trajectory_length


def prune_replay_pairs(
    trajectory_buffer: ReplayBuffer,
    training_sample_buffer: ReplayBuffer,
    *,
    max_tasks: int,
    max_samples: int,
) -> tuple[
    MutableReplayBuffer,
    MutableReplayBuffer,
    Dict[str, int],
]:
    """Bound replay globally while preserving one strong sample per task."""
    max_tasks = max(0, int(max_tasks))
    max_samples = max(0, int(max_samples))
    paired_by_task: Dict[
        str,
        List[Tuple[ReplayRecord, ReplayRecord]],
    ] = {}
    original_samples = 0
    for task_id, records in trajectory_buffer.items():
        samples = training_sample_buffer.get(task_id, [])
        paired = list(zip(list(records), list(samples)))
        if not paired:
            continue
        paired.sort(key=_pair_quality, reverse=True)
        paired_by_task[str(task_id)] = paired
        original_samples += len(paired)

    effective_task_limit = min(max_tasks, max_samples)
    ranked_tasks = sorted(
        paired_by_task,
        key=lambda task_id: (
            _pair_quality(paired_by_task[task_id][0]),
            task_id,
        ),
        reverse=True,
    )
    kept_task_ids = ranked_tasks[:effective_task_limit]

    selected: Dict[
        str,
        List[Tuple[ReplayRecord, ReplayRecord]],
    ] = {
        task_id: [paired_by_task[task_id][0]]
        for task_id in kept_task_ids
    }
    remaining = [
        (task_id, pair)
        for task_id in kept_task_ids
        for pair in paired_by_task[task_id][1:]
    ]
    remaining.sort(
        key=lambda item: (_pair_quality(item[1]), item[0]),
        reverse=True,
    )
    remaining_slots = max(0, max_samples - len(selected))
    for task_id, pair in remaining[:remaining_slots]:
        selected[task_id].append(pair)

    kept_trajectories = {
        task_id: [record for record, _ in pairs]
        for task_id, pairs in selected.items()
    }
    kept_samples = {
        task_id: [sample for _, sample in pairs]
        for task_id, pairs in selected.items()
    }
    kept_sample_count = sum(len(items) for items in kept_trajectories.values())
    return kept_trajectories, kept_samples, {
        "pruned_tasks": len(paired_by_task) - len(kept_trajectories),
        "pruned_samples": original_samples - kept_sample_count,
        "kept_tasks": len(kept_trajectories),
        "kept_samples": kept_sample_count,
    }
