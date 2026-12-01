"""Mirror stdout, stderr, and tqdm output with timestamps into a run log file."""

from __future__ import annotations

from datetime import datetime
import logging
from pathlib import Path
import re
import sys
import threading
from typing import TextIO

_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
_LEADING_TIMESTAMP_RE = re.compile(r"^\[\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\]")


class _TimestampedTeeStream:
    """Forward writes unchanged to the original stream while mirroring timestamped lines to a log file."""

    def __init__(
        self,
        original: TextIO,
        sink: TextIO,
        lock: threading.Lock,
        *,
        stream_name: str,
    ) -> None:
        self._original = original
        self._sink = sink
        self._lock = lock
        self._stream_name = stream_name
        self._pending = ""
        self._closed = False

    def write(self, data: str) -> int:
        written = self._original.write(data)
        if not data or self._closed:
            return written
        try:
            self._mirror(data)
        except Exception:
            # Log mirroring must never interrupt training or evaluation.
            pass
        return written

    def _mirror(self, data: str) -> None:
        cleaned = _ANSI_ESCAPE_RE.sub("", str(data))
        with self._lock:
            if self._closed:
                return
            self._pending += cleaned
            while True:
                nl = self._pending.find("\n")
                cr = self._pending.find("\r")
                if nl == -1 and cr == -1:
                    break
                if nl != -1 and (cr == -1 or nl < cr):
                    cut = nl
                    advance = 1
                else:
                    cut = cr
                    advance = 2 if self._pending[cr : cr + 2] == "\r\n" else 1
                segment = self._pending[:cut]
                self._pending = self._pending[cut + advance :]
                self._write_line_locked(segment)
            self._sink.flush()

    def _write_line_locked(self, segment: str) -> None:
        line = segment.rstrip()
        if not line:
            return
        if _LEADING_TIMESTAMP_RE.match(line):
            self._sink.write(f"{line}\n")
        else:
            stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            self._sink.write(f"[{stamp}] {line}\n")

    def flush(self) -> None:
        self._original.flush()
        with self._lock:
            if not self._closed:
                self._sink.flush()

    def flush_pending(self) -> None:
        with self._lock:
            if self._closed:
                return
            if self._pending:
                self._write_line_locked(self._pending)
                self._pending = ""
            self._sink.flush()
            self._closed = True

    def isatty(self) -> bool:
        fn = getattr(self._original, "isatty", None)
        return bool(fn()) if callable(fn) else False

    def fileno(self) -> int:
        return self._original.fileno()

    def __getattr__(self, name: str):
        return getattr(self._original, name)


class RunLogCapture:
    """Capture stdout and stderr (including logging and tqdm) to `<run_dir>/run.log`."""

    def __init__(self, log_path: str | Path) -> None:
        self.log_path = Path(log_path)
        self._lock = threading.Lock()
        self._handle: TextIO | None = None
        self._orig_stdout: TextIO | None = None
        self._orig_stderr: TextIO | None = None
        self._tee_stdout: _TimestampedTeeStream | None = None
        self._tee_stderr: _TimestampedTeeStream | None = None
        self._rebound_handlers: list[tuple[logging.StreamHandler, TextIO]] = []
        self._active = False

    def _iter_stream_handlers(self) -> list[logging.StreamHandler]:
        handlers: list[logging.StreamHandler] = []
        seen: set[int] = set()
        loggers: list[logging.Logger] = [logging.getLogger()]
        for obj in list(logging.Logger.manager.loggerDict.values()):
            if isinstance(obj, logging.Logger):
                loggers.append(obj)
        for logger in loggers:
            for handler in getattr(logger, "handlers", ()):
                if isinstance(handler, logging.StreamHandler) and id(handler) not in seen:
                    seen.add(id(handler))
                    handlers.append(handler)
        return handlers

    def start(self) -> Path:
        if self._active:
            return self.log_path
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = self.log_path.open("a", encoding="utf-8", buffering=1)
        self._orig_stdout = sys.stdout
        self._orig_stderr = sys.stderr
        self._tee_stdout = _TimestampedTeeStream(
            self._orig_stdout, self._handle, self._lock, stream_name="stdout"
        )
        self._tee_stderr = _TimestampedTeeStream(
            self._orig_stderr, self._handle, self._lock, stream_name="stderr"
        )
        sys.stdout = self._tee_stdout  # type: ignore[assignment]
        sys.stderr = self._tee_stderr  # type: ignore[assignment]
        self._rebound_handlers = []
        for handler in self._iter_stream_handlers():
            if handler.stream is self._orig_stdout:
                handler.stream = self._tee_stdout
                self._rebound_handlers.append((handler, self._orig_stdout))
            elif handler.stream is self._orig_stderr:
                handler.stream = self._tee_stderr
                self._rebound_handlers.append((handler, self._orig_stderr))
        self._active = True
        return self.log_path

    def close(self) -> None:
        if not self._active:
            return
        self._active = False
        try:
            if self._tee_stdout is not None:
                self._tee_stdout.flush_pending()
            if self._tee_stderr is not None:
                self._tee_stderr.flush_pending()
        finally:
            for handler, orig_stream in self._rebound_handlers:
                if handler.stream in (self._tee_stdout, self._tee_stderr):
                    handler.stream = orig_stream
            self._rebound_handlers = []
            if self._orig_stdout is not None and sys.stdout is self._tee_stdout:
                sys.stdout = self._orig_stdout
            if self._orig_stderr is not None and sys.stderr is self._tee_stderr:
                sys.stderr = self._orig_stderr
            if self._handle is not None:
                try:
                    self._handle.close()
                finally:
                    self._handle = None
