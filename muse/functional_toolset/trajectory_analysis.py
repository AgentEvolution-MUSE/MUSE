from __future__ import annotations

import hashlib
import json
import threading
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable, FrozenSet, Mapping, Tuple


@dataclass(frozen=True)
class TrajectoryAnalysis:
    digest: str
    code_snippets: Tuple[str, ...]
    operation_graph: Any
    api_set: FrozenSet[str]
    execution_outcomes: Tuple[bool, ...]
    source_spans: Tuple[Any, ...]


def trajectory_digest(result: Mapping[str, Any], env_schema_revision: str) -> str:
    semantic_payload = {
        "task_id": result.get("task_id"),
        "task_query": result.get("task_query", result.get("query", "")),
        "trajectory": result.get("trajectory", []),
        "score": result.get("score", 0.0),
        "success": bool(result.get("success", False)),
        "env_schema_revision": str(env_schema_revision or ""),
    }
    encoded = json.dumps(
        semantic_payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class TrajectoryAnalysisCache:
    def __init__(self, max_entries: int = 4096):
        if max_entries <= 0:
            raise ValueError("max_entries must be positive")
        self.max_entries = int(max_entries)
        self._values: OrderedDict[str, TrajectoryAnalysis] = OrderedDict()
        self._lock = threading.Lock()

    def analyze(
        self,
        result: Mapping[str, Any],
        env_schema_revision: str,
        builder: Callable[[str], TrajectoryAnalysis],
    ) -> TrajectoryAnalysis:
        digest = trajectory_digest(result, env_schema_revision)
        with self._lock:
            existing = self._values.pop(digest, None)
            if existing is not None:
                self._values[digest] = existing
                return existing

        analysis = builder(digest)
        if analysis.digest != digest:
            raise ValueError("analysis digest does not match semantic input")
        with self._lock:
            existing = self._values.pop(digest, None)
            if existing is not None:
                self._values[digest] = existing
                return existing
            self._values[digest] = analysis
            while len(self._values) > self.max_entries:
                self._values.popitem(last=False)
        return analysis
