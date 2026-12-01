from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Callable, Iterator

from tqdm import tqdm


class _NullProgress:
    total = 0
    n = 0

    def update(self, _amount: int) -> None:
        return None

    def reset(self, *, total: int) -> None:
        self.total = total
        self.n = 0


class SequentialPhaseProgress:
    """Own sequential tqdm scopes and reject accidental nested bars."""

    def __init__(
        self,
        *,
        enabled: bool,
        factory: Callable[..., Any] = tqdm,
        colour: str | None = None,
    ) -> None:
        self.enabled = bool(enabled)
        self._factory = factory
        self.colour = colour
        self._active = False

    @contextmanager
    def phase(
        self,
        *,
        total: int,
        desc: str,
        unit: str = "item",
    ) -> Iterator[Any]:
        if self._active:
            raise RuntimeError("nested progress phases are not allowed")
        self._active = True
        try:
            if not self.enabled:
                yield _NullProgress()
                return
            with self._factory(
                total=total,
                desc=desc,
                unit=unit,
                position=0,
                leave=True,
                colour=self.colour,
            ) as progress:
                yield progress
        finally:
            self._active = False


class SwitchableStageProgress:
    """Own one replaceable tqdm bar for dynamically-sized async stages."""

    def __init__(
        self,
        *,
        enabled: bool,
        factory: Callable[..., Any] = tqdm,
        colour: str | None = None,
    ) -> None:
        self.enabled = bool(enabled)
        self._factory = factory
        self.colour = colour
        self._progress: Any = None

    def start(
        self,
        *,
        total: int,
        desc: str,
        unit: str = "item",
    ) -> None:
        self.close()
        if not self.enabled:
            return
        self._progress = self._factory(
            total=max(0, int(total)),
            desc=desc,
            unit=unit,
            position=0,
            leave=True,
            colour=self.colour,
        )

    def update(self, amount: int) -> None:
        if self._progress is not None:
            self._progress.update(int(amount))

    def close(self) -> None:
        progress, self._progress = self._progress, None
        if progress is not None:
            progress.close()
