"""SIOP validation scoring with an optional Search-R1 compatibility profile."""

from __future__ import annotations

import re
import string
from collections import Counter
from dataclasses import dataclass
from typing import Iterable


def normalize_search_r1_answer(text: str) -> str:
    text = str(text).lower()
    text = "".join(char for char in text if char not in string.punctuation)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def normalize_siop_answer(text: str) -> str:
    text = str(text).lower()
    for punctuation in string.punctuation:
        text = text.replace(punctuation, " ")
    return " ".join(text.split())


@dataclass(frozen=True)
class AnswerScore:
    exact_match: float
    f1: float


def _score_one(prediction: str, reference: str, profile: str) -> AnswerScore:
    if profile == "siop":
        pred = normalize_siop_answer(prediction)
        gold = normalize_siop_answer(reference)
    elif profile == "search_r1":
        pred = normalize_search_r1_answer(prediction)
        gold = normalize_search_r1_answer(reference)
    else:
        raise ValueError(f"Unknown Multi-Hop Reasoning evaluation profile: {profile}")
    exact = float(pred == gold)
    pred_tokens = pred.split()
    gold_tokens = gold.split()
    if not pred_tokens or not gold_tokens:
        return AnswerScore(exact, float(pred_tokens == gold_tokens))
    if profile == "siop":
        overlap = len(set(pred_tokens) & set(gold_tokens))
        pred_size = len(set(pred_tokens))
        gold_size = len(set(gold_tokens))
    else:
        overlap = sum((Counter(pred_tokens) & Counter(gold_tokens)).values())
        pred_size = len(pred_tokens)
        gold_size = len(gold_tokens)
    if overlap == 0:
        return AnswerScore(exact, 0.0)
    precision = overlap / pred_size
    recall = overlap / gold_size
    return AnswerScore(exact, 2 * precision * recall / (precision + recall))


def evaluate_answer(
    prediction: str,
    references: Iterable[str],
    *,
    profile: str = "siop",
) -> AnswerScore:
    references = list(references)
    if profile == "siop":
        # Official SIOP validation reads target[0].
        references = references[:1]
    scores = [_score_one(prediction, reference, profile) for reference in references]
    if not scores:
        return AnswerScore(0.0, 0.0)
    return AnswerScore(
        max(score.exact_match for score in scores),
        max(score.f1 for score in scores),
    )
