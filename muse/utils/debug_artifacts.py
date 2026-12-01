"""Stable DebugEvalRecord subdirectory layout and JSON serialization."""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any, Optional, Sequence

from muse.type_contracts import ArtifactWriterRef


def write_evaluation_artifacts(
    run_dir: str | Path,
    save_name: str,
    results: Sequence[dict[str, Any]],
    *,
    artifact_writer: ArtifactWriterRef | None = None,
) -> Path:
    root = Path(run_dir)
    evaluations_dir = root / "evaluations"
    runtime_dir = root / "tools" / "runtime_calls"
    symbolic_dir = root / "symbolic_delivery" / "test"
    evaluations_dir.mkdir(parents=True, exist_ok=True)
    runtime_dir.mkdir(parents=True, exist_ok=True)
    symbolic_dir.mkdir(parents=True, exist_ok=True)

    evaluation_path = evaluations_dir / save_name
    if artifact_writer is not None:
        artifact_writer.submit_json(evaluation_path, list(results))
    else:
        with evaluation_path.open("w", encoding="utf-8") as handle:
            json.dump(list(results), handle, indent=4, ensure_ascii=False)

    stem = Path(save_name).stem
    runtime_path = runtime_dir / f"{stem}.jsonl"
    symbolic_path = symbolic_dir / f"{stem}.jsonl"
    runtime_lines = []
    symbolic_lines = []
    for result in results:
        delivery = result.get("symbolic_delivery") or {}
        envelope = {
            "task_id": result.get("task_id"),
            "rollout_uid": result.get("rollout_uid"),
            "score": result.get("score"),
        }
        symbolic_lines.append(json.dumps({**envelope, "symbolic_delivery": delivery}, ensure_ascii=False))
        for event in delivery.get("tool_runtime_events", []) or []:
            runtime_lines.append(json.dumps({**envelope, **event}, ensure_ascii=False))
    runtime_text = "\n".join(runtime_lines) + ("\n" if runtime_lines else "")
    symbolic_text = "\n".join(symbolic_lines) + ("\n" if symbolic_lines else "")
    if artifact_writer is not None:
        artifact_writer.submit_text(runtime_path, runtime_text)
        artifact_writer.submit_text(symbolic_path, symbolic_text)
    else:
        runtime_path.write_text(runtime_text, encoding="utf-8")
        symbolic_path.write_text(symbolic_text, encoding="utf-8")
    return evaluation_path


def write_symbolic_delivery_artifacts(
    run_dir: str | Path,
    phase: str,
    save_name: str,
    results: Sequence[dict[str, Any]],
    *,
    summary: Optional[dict[str, Any]] = None,
    artifact_writer: ArtifactWriterRef | None = None,
) -> Path:
    """Write the full delivery funnel under a phase-specific directory."""
    safe_phase = "".join(
        character if character.isalnum() or character in {"-", "_"} else "_"
        for character in str(phase)
    ).strip("_") or "unknown"
    target_dir = Path(run_dir) / "symbolic_delivery" / safe_phase
    target_dir.mkdir(parents=True, exist_ok=True)
    filename = Path(save_name).with_suffix(".jsonl").name
    path = target_dir / filename
    lines = []
    for result in results:
        envelope = {
            "task_id": result.get("task_id"),
            "rollout_uid": result.get("rollout_uid"),
            "score": result.get("score"),
            "symbolic_delivery": result.get("symbolic_delivery") or {},
        }
        lines.append(json.dumps(envelope, ensure_ascii=False))
    content = "\n".join(lines) + ("\n" if lines else "")
    if artifact_writer is not None:
        artifact_writer.submit_text(path, content)
    else:
        path.write_text(content, encoding="utf-8")
    if summary is not None:
        summary_path = target_dir / f"{Path(filename).stem}_summary.json"
        if artifact_writer is not None:
            artifact_writer.submit_json(summary_path, summary)
        else:
            with summary_path.open("w", encoding="utf-8") as handle:
                json.dump(summary, handle, indent=2, ensure_ascii=False)
    return path


def allocate_symbolic_delivery_artifact_name(
    run_dir: str | Path,
    *,
    phase: str,
    iteration: int,
    artifact_writer: ArtifactWriterRef | None = None,
) -> tuple[str, int]:
    """Allocate a monotonic rollout filename without overwriting prior dumps."""
    safe_phase = "".join(
        character if character.isalnum() or character in {"-", "_"} else "_"
        for character in str(phase)
    ).strip("_") or "unknown"
    target_dir = Path(run_dir) / "symbolic_delivery" / safe_phase
    target_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"iteration_{int(iteration)}_rollout_"
    pattern = re.compile(rf"^{re.escape(prefix)}(\d+)\.jsonl$")
    existing_indices = []
    for path in target_dir.iterdir():
        match = pattern.match(path.name)
        if match:
            existing_indices.append(int(match.group(1)))
    rollout_index = max(existing_indices, default=-1) + 1
    while (
        artifact_writer is not None
        and artifact_writer.is_reserved(target_dir / f"{prefix}{rollout_index:03d}.jsonl")
    ):
        rollout_index += 1
    return f"{prefix}{rollout_index:03d}.jsonl", rollout_index


def write_tool_evolution_artifact(
    run_dir: str | Path,
    iteration: int,
    phase: str,
    payload: dict[str, Any],
    *,
    artifact_writer: ArtifactWriterRef | None = None,
) -> Path:
    """Write Tool mining/A-B diagnostics under an isolated Tool directory."""
    target_dir = Path(run_dir) / "tools" / "evolution"
    target_dir.mkdir(parents=True, exist_ok=True)
    safe_phase = "".join(
        character if character.isalnum() or character in {"-", "_"} else "_"
        for character in str(phase)
    ).strip("_") or "phase"
    path = target_dir / f"iteration_{int(iteration)}_{safe_phase}.json"
    if artifact_writer is not None:
        artifact_writer.submit_json(path, payload)
    else:
        with path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False, default=str)
    return path


def write_principle_evolution_artifact(
    run_dir: str | Path,
    iteration: int,
    phase: str,
    payload: dict[str, Any],
    *,
    artifact_writer: ArtifactWriterRef | None = None,
) -> Path:
    """Write Principle proposal/A-B diagnostics in an isolated directory."""
    target_dir = Path(run_dir) / "principles" / "evolution"
    target_dir.mkdir(parents=True, exist_ok=True)
    safe_phase = "".join(
        character if character.isalnum() or character in {"-", "_"} else "_"
        for character in str(phase)
    ).strip("_") or "phase"
    path = target_dir / f"iteration_{int(iteration)}_{safe_phase}.json"
    if artifact_writer is not None:
        artifact_writer.submit_json(path, payload)
    else:
        with path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False, default=str)
    return path
