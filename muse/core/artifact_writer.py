from __future__ import annotations

import copy
import json
import os
import queue
import threading
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class ArtifactQueueFullError(RuntimeError):
    pass


@dataclass(frozen=True)
class _JsonJob:
    path: Path
    payload: Any


@dataclass(frozen=True)
class _TextJob:
    path: Path
    text: str


class ArtifactWriter:
    """Bounded background artifact writer with phase flush barriers."""

    _STOP = object()

    def __init__(self, max_pending: int = 128):
        if max_pending <= 0:
            raise ValueError("max_pending must be positive")
        self._queue: queue.Queue = queue.Queue(maxsize=int(max_pending))
        self._failure: BaseException | None = None
        self._failure_lock = threading.Lock()
        self._state = "accepting"
        self._state_lock = threading.Lock()
        self._closed_event = threading.Event()
        self._reserved_paths: set[Path] = set()
        self._reserved_lock = threading.Lock()
        self._thread = threading.Thread(
            target=self._worker,
            name="muse-artifact-writer",
            daemon=True,
        )
        self._thread.start()

    def submit_json(self, path: Path | str, payload: Any) -> None:
        target = Path(path)
        self._submit(_JsonJob(target, copy.deepcopy(payload)))

    def submit_text(self, path: Path | str, content: str) -> None:
        target = Path(path)
        self._submit(_TextJob(target, str(content)))

    def _submit(self, job: _JsonJob | _TextJob) -> None:
        self._raise_if_failed()
        with self._state_lock:
            if self._state != "accepting":
                raise RuntimeError("artifact writer is closing or closed")
            resolved_path = job.path.resolve()
            with self._reserved_lock:
                self._reserved_paths.add(resolved_path)
            try:
                self._queue.put_nowait(job)
            except queue.Full as exc:
                with self._reserved_lock:
                    self._reserved_paths.discard(resolved_path)
                raise ArtifactQueueFullError(
                    "artifact queue is full; flush at the next phase barrier or "
                    "increase engine.artifact_queue_size"
                ) from exc

    def is_reserved(self, path: Path | str) -> bool:
        with self._reserved_lock:
            return Path(path).resolve() in self._reserved_paths

    def flush(self) -> None:
        self._queue.join()
        self._raise_if_failed()

    def close(self) -> None:
        owns_close = False
        with self._state_lock:
            if self._state == "accepting":
                self._state = "closing"
                owns_close = True
            elif self._state == "closed":
                self._raise_if_failed()
                return
        if not owns_close:
            self._closed_event.wait()
            self._raise_if_failed()
            return
        try:
            self._queue.join()
            self._queue.put_nowait(self._STOP)
            self._thread.join()
        finally:
            with self._state_lock:
                self._state = "closed"
            self._closed_event.set()
        self._raise_if_failed()

    def _raise_if_failed(self) -> None:
        with self._failure_lock:
            failure = self._failure
        if failure is not None:
            raise RuntimeError(f"artifact writer failed: {failure}") from failure

    def _worker(self) -> None:
        while True:
            job = self._queue.get()
            try:
                if job is self._STOP:
                    return
                try:
                    if isinstance(job, _JsonJob):
                        self._write_json_atomic(job.path, job.payload)
                    else:
                        self._write_text_atomic(job.path, job.text)
                    with self._reserved_lock:
                        self._reserved_paths.discard(job.path.resolve())
                except BaseException as exc:
                    with self._failure_lock:
                        if self._failure is None:
                            self._failure = exc
            finally:
                self._queue.task_done()

    @staticmethod
    def _write_json_atomic(path: Path, payload: Any) -> None:
        ArtifactWriter._write_text_atomic(
            path,
            json.dumps(payload, indent=2, ensure_ascii=False),
        )

    @staticmethod
    def _write_text_atomic(path: Path, content: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
        try:
            with temporary.open("w", encoding="utf-8") as artifact_file:
                artifact_file.write(content)
                artifact_file.flush()
                os.fsync(artifact_file.fileno())
            os.replace(temporary, path)
        finally:
            if temporary.exists():
                temporary.unlink()
