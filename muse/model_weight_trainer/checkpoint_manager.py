"""Checkpoint artifact persistence for :class:`MUSEModelWeightTrainer`.

This module deliberately owns only durable artifacts and rollback metadata.
Live vLLM weight synchronization remains a runtime concern and must not load
the checkpoint written here.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import shutil
from typing import Mapping, Optional, Protocol, Union

from muse.model_weight_trainer.checkpoint_storage import (
    checkpoint_size, require_checkpoint_space, staged_checkpoint, validate_checkpoint_weights,
)


class CheckpointWorkerGroup(Protocol):
    """Minimal worker-group surface needed for checkpoint persistence."""

    def save_checkpoint(self, path: str) -> None:
        ...


class PretrainedArtifact(Protocol):
    """Tokenizer/processor surface used by Hugging Face artifacts."""

    def save_pretrained(self, path: str) -> None:
        ...


class CheckpointLogger(Protocol):
    def info(self, message: str, *args: object, **kwargs: object) -> None:
        ...

    def warning(self, message: str, *args: object, **kwargs: object) -> None:
        ...


@dataclass(frozen=True)
class TrainerRestorePlan:
    """Runtime-neutral instructions used by the Trainer facade on rollback."""

    actor_model_path: Optional[str]
    ref_model_path: Optional[str]
    tokenizer_model_path: Optional[str]
    reload_processor: bool


class TrainerCheckpointManager:
    """Save durable Trainer artifacts without owning training workers."""

    def __init__(self, logger: CheckpointLogger) -> None:
        self._logger = logger

    def save_checkpoint(
        self,
        path: Union[str, Path],
        *,
        workers_started: bool,
        actor_worker_group: Optional[CheckpointWorkerGroup],
        tokenizer: Optional[PretrainedArtifact],
        processor: Optional[PretrainedArtifact],
        source_model_path: Optional[Union[str, Path]],
    ) -> bool:
        """Persist the current actor and its non-weight model artifacts."""
        if not workers_started or actor_worker_group is None:
            return False

        target = Path(path)
        required_bytes = max(checkpoint_size(source_model_path), checkpoint_size(target))
        require_checkpoint_space(target.parent, required_bytes)
        self._logger.info(f'Saving Rolling Checkpoint to {target}...')
        with staged_checkpoint(target, replace_existing=True) as staging:
            staging_text = str(staging)
            actor_worker_group.save_checkpoint(staging_text)
            if tokenizer is not None:
                tokenizer.save_pretrained(staging_text)
            if processor is not None:
                processor.save_pretrained(staging_text)
            self._copy_missing_json_artifacts(source_model_path, staging)
            validate_checkpoint_weights(staging)
        self._logger.info(f'Checkpoint and model artifacts published to {target}')
        return True

    def _copy_missing_json_artifacts(
        self,
        source_model_path: Optional[Union[str, Path]],
        target: Path,
    ) -> None:
        if source_model_path is None:
            return
        source = Path(source_model_path)
        if not source.exists():
            return
        try:
            for source_file in source.glob("*.json"):
                if source_file.name.startswith("pytorch_model") or source_file.name.endswith(".index.json"):
                    continue
                target_file = target / source_file.name
                if source_file.is_file() and not target_file.exists():
                    shutil.copy2(source_file, target_file)
            self._logger.info(f"Successfully copied fallback configuration files.")
        except Exception as error:
            self._logger.warning(f'Fallback config copy failed: {error}')
            raise

    def create_snapshot(
        self,
        *,
        actor_model_path: Optional[str],
        ref_model_path: Optional[str],
        has_processor: bool,
    ) -> dict[str, Optional[str]]:
        """Build serializable rollback metadata without touching the runtime."""
        return {
            "actor_model_path": actor_model_path,
            "ref_model_path": ref_model_path,
            "tokenizer_path": actor_model_path,
            "processor_path": actor_model_path if has_processor else None,
        }

    def restore_plan(
        self,
        snapshot: Mapping[str, Optional[str]],
    ) -> TrainerRestorePlan:
        actor_path = snapshot.get("actor_model_path")
        return TrainerRestorePlan(
            actor_model_path=actor_path,
            ref_model_path=snapshot.get("ref_model_path"),
            tokenizer_model_path=snapshot.get("tokenizer_path") or actor_path,
            reload_processor=bool(snapshot.get("processor_path")),
        )
