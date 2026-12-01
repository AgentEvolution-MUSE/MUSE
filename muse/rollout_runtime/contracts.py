"""Dependency-free contracts for the asynchronous rollout runtime."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping


class RolloutPhase(str, Enum):
    PENDING = "pending"
    WAITING_ENV_LOCK = "waiting_env_lock"
    INITIALIZING_ENV = "initializing_env"
    READY_FOR_INFERENCE = "ready_for_inference"
    WAITING_INFERENCE = "waiting_inference"
    READY_FOR_ENV_STEP = "ready_for_env_step"
    WAITING_ENV_STEP = "waiting_env_step"
    READY_FOR_JUDGE = "ready_for_judge"
    WAITING_JUDGE = "waiting_judge"
    FINALIZING = "finalizing"
    RELEASING_ENV = "releasing_env"
    DONE = "done"
    FAILED = "failed"
    CANCELLED = "cancelled"
    TIMED_OUT = "timed_out"


class RolloutStatus(str, Enum):
    DONE = "done"
    FAILED = "failed"
    CANCELLED = "cancelled"
    TIMED_OUT = "timed_out"


class InferenceKind(str, Enum):
    ACTION = "action"
    JUDGE = "judge"
    SUPERVISION_GENERATION = "supervision_generation"
    LOGPROB = "logprob"


class RolloutInfrastructureError(RuntimeError):
    """A rollout batch crossed a systemic infrastructure-failure fuse."""

    def __init__(
        self,
        failures: int,
        total: int,
        threshold: int,
        *,
        failure_kind: str = "environment",
    ) -> None:
        self.failures = failures
        self.total = total
        self.threshold = threshold
        self.failure_kind = str(failure_kind)
        super().__init__(
            "rollout infrastructure failure fuse opened: "
            f"{failures}/{total} {self.failure_kind} failures "
            f"(threshold={threshold})"
        )


_TERMINAL_PHASES = {
    RolloutPhase.DONE,
    RolloutPhase.FAILED,
    RolloutPhase.CANCELLED,
    RolloutPhase.TIMED_OUT,
}

_LEGAL_TRANSITIONS = {
    RolloutPhase.PENDING: {RolloutPhase.WAITING_ENV_LOCK},
    RolloutPhase.WAITING_ENV_LOCK: {
        RolloutPhase.INITIALIZING_ENV,
        RolloutPhase.FINALIZING,
        RolloutPhase.CANCELLED,
        RolloutPhase.TIMED_OUT,
        RolloutPhase.FAILED,
    },
    RolloutPhase.INITIALIZING_ENV: {
        RolloutPhase.READY_FOR_INFERENCE,
        RolloutPhase.FINALIZING,
        RolloutPhase.FAILED,
        RolloutPhase.CANCELLED,
        RolloutPhase.TIMED_OUT,
    },
    RolloutPhase.READY_FOR_INFERENCE: {
        RolloutPhase.WAITING_INFERENCE,
        RolloutPhase.READY_FOR_JUDGE,
        RolloutPhase.FINALIZING,
    },
    RolloutPhase.WAITING_INFERENCE: {
        RolloutPhase.READY_FOR_ENV_STEP,
        RolloutPhase.READY_FOR_JUDGE,
        RolloutPhase.FINALIZING,
        RolloutPhase.FAILED,
        RolloutPhase.CANCELLED,
        RolloutPhase.TIMED_OUT,
    },
    RolloutPhase.READY_FOR_ENV_STEP: {
        RolloutPhase.WAITING_ENV_STEP,
        RolloutPhase.READY_FOR_INFERENCE,
        RolloutPhase.READY_FOR_JUDGE,
        RolloutPhase.FINALIZING,
    },
    RolloutPhase.WAITING_ENV_STEP: {
        RolloutPhase.READY_FOR_INFERENCE,
        RolloutPhase.READY_FOR_JUDGE,
        RolloutPhase.FINALIZING,
        RolloutPhase.FAILED,
        RolloutPhase.CANCELLED,
        RolloutPhase.TIMED_OUT,
    },
    RolloutPhase.READY_FOR_JUDGE: {
        RolloutPhase.WAITING_JUDGE,
        RolloutPhase.FINALIZING,
    },
    RolloutPhase.WAITING_JUDGE: {
        RolloutPhase.FINALIZING,
        RolloutPhase.FAILED,
        RolloutPhase.CANCELLED,
        RolloutPhase.TIMED_OUT,
    },
    RolloutPhase.FINALIZING: {
        RolloutPhase.RELEASING_ENV,
        RolloutPhase.DONE,
        RolloutPhase.FAILED,
    },
    RolloutPhase.RELEASING_ENV: _TERMINAL_PHASES,
}


@dataclass(frozen=True)
class RolloutRequest:
    rollout_uid: str
    task_id: str
    env_task_id: str
    rollout_id: str
    data_id: str
    mode: str
    adapter_payload: Any = None
    max_steps: int = 30
    deadline_seconds: float | None = None

    def __post_init__(self) -> None:
        for field_name in ("rollout_uid", "task_id", "env_task_id"):
            if not str(getattr(self, field_name) or "").strip():
                raise ValueError(f"{field_name} must be non-empty")
        if self.max_steps <= 0:
            raise ValueError("max_steps must be greater than zero")
        if self.deadline_seconds is not None and self.deadline_seconds <= 0:
            raise ValueError("deadline_seconds must be greater than zero")


@dataclass(frozen=True)
class RuntimeErrorInfo:
    code: str
    message: str
    operation: str
    retryable: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "message": self.message,
            "operation": self.operation,
            "retryable": self.retryable,
        }


@dataclass
class RolloutState:
    request: RolloutRequest
    input_index: int
    phase: RolloutPhase = RolloutPhase.PENDING
    step_index: int = 0
    instance_id: str | None = None
    adapter_state: Any = None
    pending_inference_request_id: str | None = None
    pending_env_operation: str | None = None
    started_at: float | None = None
    phase_started_at: float | None = None
    last_error: RuntimeErrorInfo | None = None
    retry_budget: int = 0
    timings: dict[str, float] = field(default_factory=dict)

    def transition(self, next_phase: RolloutPhase) -> None:
        allowed = _LEGAL_TRANSITIONS.get(self.phase, set())
        if next_phase not in allowed:
            raise ValueError(
                f"illegal rollout phase transition: "
                f"{self.phase.name} -> {next_phase.name}"
            )
        self.phase = next_phase


@dataclass(frozen=True)
class RolloutResult:
    rollout_uid: str
    task_id: str
    input_index: int
    status: RolloutStatus
    step_count: int
    adapter_result: Any = None
    started_at: float | None = None
    finished_at: float | None = None
    error: RuntimeErrorInfo | None = None
    timing_metrics: Mapping[str, float] = field(default_factory=dict)
