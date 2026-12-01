"""Small dependency-free latency metrics for rollout phases."""

from __future__ import annotations

import time
from statistics import fmean
from typing import Callable


class RuntimeMetrics:
    def __init__(self, *, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._values: dict[str, list[float]] = {}

    def observe(self, phase: str, seconds: float) -> None:
        if seconds < 0:
            raise ValueError("duration cannot be negative")
        self._values.setdefault(str(phase), []).append(float(seconds))

    def snapshot(self) -> dict[str, dict[str, float | int]]:
        return {
            phase: {
                "count": len(values),
                "mean": fmean(values),
                "p50": self._percentile(values, 0.50),
                "p95": self._percentile(values, 0.95),
            }
            for phase, values in self._values.items()
            if values
        }

    @staticmethod
    def _percentile(values: list[float], quantile: float) -> float:
        ordered = sorted(values)
        if len(ordered) == 1:
            return ordered[0]
        position = (len(ordered) - 1) * quantile
        lower = int(position)
        upper = min(lower + 1, len(ordered) - 1)
        fraction = position - lower
        return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction
