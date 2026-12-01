"""Choice-logits outcome scoring for synthetic SupervisionGeneration tasks."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Dict, List, Mapping


@dataclass(frozen=True)
class OutcomeChoice:
    label: str
    value: float
    description: str


OUTCOME_CHOICES = (
    OutcomeChoice("A", 0.00, "unrelated, seriously wrong, or harmful state"),
    OutcomeChoice("B", 0.15, "relevant attempt without reliable business result"),
    OutcomeChoice("C", 0.35, "a small subset completed; multiple essentials missing"),
    OutcomeChoice("D", 0.60, "mostly completed but at least one essential is missing"),
    OutcomeChoice("E", 0.85, "essential outcomes appear present but verification is insufficient"),
    OutcomeChoice("F", 1.00, "all essentials completed with sufficient environment evidence"),
)


@dataclass(frozen=True)
class OutcomeChoiceConfig:
    method: str = "direct"
    soft_score_weight: float = 0.4
    completion_probability_weight: float = 0.6
    success_mode: str = "probability_threshold"
    success_probability_min: float = 0.5
    choice_logit_temperature: float = 1.0
    missing_choice_logprob: float = -20.0
    assistant_prefill: str = "Completion class: "
    challenge_free_best_min: float = 0.10

    @classmethod
    def from_supervision_generator_config(
        cls,
        config: Mapping[str, Any] | None,
    ) -> "OutcomeChoiceConfig":
        root = dict(config or {})
        supervision_generation = root.get("supervision_generator", root)
        if not isinstance(supervision_generation, Mapping):
            supervision_generation = {}
        values = supervision_generation.get("outcome_judge", {})
        if not isinstance(values, Mapping):
            values = {}
        result = cls(
            method=str(values.get("method", "direct")).strip().lower(),
            soft_score_weight=float(values.get("soft_score_weight", 0.4)),
            completion_probability_weight=float(
                values.get("completion_probability_weight", 0.6)
            ),
            success_mode=str(
                values.get("success_mode", "probability_threshold")
            ).strip().lower(),
            success_probability_min=float(
                values.get("success_probability_min", 0.5)
            ),
            choice_logit_temperature=float(
                values.get("choice_logit_temperature", 1.0)
            ),
            missing_choice_logprob=float(
                values.get("missing_choice_logprob", -20.0)
            ),
            assistant_prefill=str(
                values.get("assistant_prefill", "Completion class: ")
            ),
            challenge_free_best_min=float(
                values.get("challenge_free_best_min", 0.10)
            ),
        )
        result.validate()
        return result

    def validate(self) -> None:
        if self.method not in {"direct", "choice_logits"}:
            raise ValueError(
                "supervision_generator.outcome_judge.method must be direct or choice_logits"
            )
        if not math.isclose(
            self.soft_score_weight + self.completion_probability_weight,
            1.0,
            abs_tol=1e-8,
        ):
            raise ValueError("outcome judge reward weights must sum to 1")
        if self.soft_score_weight < 0 or self.completion_probability_weight < 0:
            raise ValueError("outcome judge reward weights must be non-negative")
        if self.success_mode not in {"probability_threshold", "argmax"}:
            raise ValueError(
                "supervision_generator.outcome_judge.success_mode must be "
                "probability_threshold or argmax"
            )
        if not 0.0 <= self.success_probability_min <= 1.0:
            raise ValueError("success_probability_min must lie in [0, 1]")
        if self.choice_logit_temperature <= 0:
            raise ValueError("choice_logit_temperature must be positive")
        if not 0.0 <= self.challenge_free_best_min <= 1.0:
            raise ValueError("challenge_free_best_min must lie in [0, 1]")


@dataclass(frozen=True)
class OutcomeChoiceResult:
    valid: bool
    success: bool
    strict_success: bool
    predicted_class: str
    reward: float
    soft_score: float
    completion_probability: float
    entropy: float
    max_probability: float
    choice_coverage: float
    choice_logprobs: Dict[str, float]
    choice_probs: Dict[str, float]

    def diagnostics(self) -> Dict[str, Any]:
        diagnostics = asdict(self)
        diagnostics.update(
            {
                "choice_entropy": self.entropy,
                "choice_max_probability": self.max_probability,
                "synthetic_reward": self.reward,
                "synthetic_success": self.success,
                "synthetic_strict_success": self.strict_success,
            }
        )
        return diagnostics


def _softmax(values: List[float]) -> List[float]:
    maximum = max(values)
    exponentials = [math.exp(value - maximum) for value in values]
    total = sum(exponentials)
    return [value / total for value in exponentials]


def score_outcome_choice_logprobs(
    choice_logprobs: Mapping[str, float] | None,
    config: OutcomeChoiceConfig,
) -> OutcomeChoiceResult:
    config.validate()
    normalized = {
        str(label).strip().upper(): float(logprob)
        for label, logprob in (choice_logprobs or {}).items()
        if str(label).strip()
    }
    labels = [choice.label for choice in OUTCOME_CHOICES]
    coverage = sum(label in normalized for label in labels) / len(labels)
    if coverage == 0.0:
        return OutcomeChoiceResult(
            valid=False,
            success=False,
            strict_success=False,
            predicted_class="",
            reward=0.0,
            soft_score=0.0,
            completion_probability=0.0,
            entropy=0.0,
            max_probability=0.0,
            choice_coverage=0.0,
            choice_logprobs={},
            choice_probs={},
        )

    logits = [
        normalized.get(label, config.missing_choice_logprob)
        / config.choice_logit_temperature
        for label in labels
    ]
    probabilities = _softmax(logits)
    probability_by_label = dict(zip(labels, probabilities))
    soft_score = sum(
        probability_by_label[choice.label] * choice.value
        for choice in OUTCOME_CHOICES
    )
    completion_probability = probability_by_label["F"]
    predicted_class = max(
        labels,
        key=lambda label: probability_by_label[label],
    )
    strict_success = (
        completion_probability >= config.success_probability_min
    )
    success = (
        predicted_class == "F"
        if config.success_mode == "argmax"
        else strict_success
    )
    reward = (
        config.soft_score_weight * soft_score
        + config.completion_probability_weight * completion_probability
    )
    entropy = -sum(
        probability * math.log(max(probability, 1e-12))
        for probability in probabilities
    ) / math.log(len(probabilities))
    return OutcomeChoiceResult(
        valid=True,
        success=success,
        strict_success=strict_success,
        predicted_class=predicted_class,
        reward=max(0.0, min(1.0, reward)),
        soft_score=soft_score,
        completion_probability=completion_probability,
        entropy=entropy,
        max_probability=max(probabilities),
        choice_coverage=coverage,
        choice_logprobs={
            label: normalized[label] for label in labels if label in normalized
        },
        choice_probs=probability_by_label,
    )


def build_outcome_choice_messages(
    *,
    query: str,
    ground_truth: str,
    ground_truth_traj: str,
    trajectory: str,
    assistant_prefill: str,
) -> List[Dict[str, str]]:
    options = "\n".join(
        f"{choice.label}: {choice.description}"
        for choice in OUTCOME_CHOICES
    )
    user_prompt = f"""Judge the completion of a synthetic agent task.

Use only executed actions and visible environment outputs as evidence.
The reference is an oracle for required outcomes, but alternative correct
methods are allowed. Agent claims, unexecuted code, and complete_task alone are
not evidence. If any essential condition is missing, do not choose F.

Task:
{query or "(empty)"}

Grounded reference:
{ground_truth or "(empty)"}

Successful reference trajectory:
{ground_truth_traj or "(empty)"}

Execution trajectory:
{trajectory or "(empty)"}

Choose exactly one completion class:
{options}

Reply with one letter only after the assistant prefix."""
    return [
        {
            "role": "system",
            "content": "You are a strict interaction-grounded task outcome judge.",
        },
        {"role": "user", "content": user_prompt},
    ]
