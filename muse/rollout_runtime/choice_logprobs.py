"""Aggregate token variants into label probabilities without underflow."""
from __future__ import annotations

import math


def add_choice_logprob(scores: dict[str, float], label: str, logprob: float) -> None:
    """Accumulate distinct token events for one choice with stable logsumexp."""
    value = float(logprob)
    if label not in scores or math.isnan(value) or scores[label] == -math.inf:
        scores[label] = value
        return
    previous = scores[label]
    if value == -math.inf:
        return
    high, low = max(previous, value), min(previous, value)
    scores[label] = high if high == math.inf else high + math.log1p(math.exp(low - high))
