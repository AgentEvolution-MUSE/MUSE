from __future__ import annotations

from typing import Any


_SEMANTIC_COLOURS = {
    "sg": "#FF8C00",
    "training_set": "#1E90FF",
    "evaluation": "#2ECC71",
    "metacognitive": "#C060FF",
    "reward": "#FFD700",
    "report": "#FF0000",
}


def progress_colour(category: str) -> str:
    """Return the centralized terminal colour for a semantic category."""
    normalized = str(category or "").strip().lower()
    try:
        return _SEMANTIC_COLOURS[normalized]
    except KeyError as error:
        raise ValueError(f"unknown semantic colour category: {category!r}") from error


def log_semantic(
    logger: Any,
    category: str,
    message: str,
    *,
    report: bool = False,
    level: str = "INFO",
) -> None:
    """Log semantic color markup while keeping non-colorized sinks plain."""
    colour = progress_colour(category)
    plain = f"◆ REPORT | {message}" if report else str(message)
    markup = f"<bold><fg {colour}>{plain}</fg {colour}></bold>"
    level_name = str(level).strip().lower()
    opt = getattr(logger, "opt", None)
    if callable(opt):
        target = opt(colors=True)
        method = getattr(target, level_name, None)
        if callable(method):
            method(markup)
            return
    method = getattr(logger, level_name)
    method(plain)
