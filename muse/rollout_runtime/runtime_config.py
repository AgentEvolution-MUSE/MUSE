"""Validated configuration for the unified rollout runtime."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from muse.configuration import normalize_model_runtime_config


@dataclass(frozen=True)
class AsyncRolloutRuntimeConfig:
    env_task_exclusive: bool = True
    max_active_trajectories: int = 16
    vllm_max_num_seqs: int = 16
    prompt_builder_max_workers: int = 4
    prompt_builder_max_pending: int = 64
    max_inflight_requests: int = 64
    max_inflight_init: int = 16
    max_inflight_step: int = 64
    max_inflight_evaluate: int = 16
    max_inflight_release: int = 16
    max_attempts: int = 3
    init_timeout_seconds: float = 60.0
    step_timeout_seconds: float = 120.0
    inference_timeout_seconds: float = 120.0
    judge_timeout_seconds: float = 120.0
    release_timeout_seconds: float = 60.0

    @classmethod
    def from_config(
        cls,
        config: Mapping[str, Any] | None,
    ) -> "AsyncRolloutRuntimeConfig":
        root = normalize_model_runtime_config(config or {})
        values = root.get("rollout_runtime", {})
        if not isinstance(values, Mapping):
            raise ValueError("rollout_runtime must be a mapping")
        if values.get("env_task_exclusive", True) is not True:
            raise ValueError(
                "rollout_runtime.env_task_exclusive must remain true"
            )
        timeouts = values.get("timeouts", {})
        if not isinstance(timeouts, Mapping):
            raise ValueError("rollout_runtime.timeouts must be a mapping")
        env = root.get("env", {})
        agent = root.get("agent", {})
        vllm = values.get("vllm", {})
        if not isinstance(vllm, Mapping):
            raise ValueError("rollout_runtime.vllm must be a mapping")
        prompt_builder = values.get("prompt_builder", {})
        if not isinstance(prompt_builder, Mapping):
            raise ValueError("rollout_runtime.prompt_builder must be a mapping")
        env_capacity = int(env.get("max_workers", 16))
        vllm_max_num_seqs = int(
            vllm.get(
                "max_num_seqs",
                agent.get("max_num_seqs", env_capacity),
            )
        )
        if vllm_max_num_seqs <= 0:
            raise ValueError(
                "rollout_runtime.vllm_max_num_seqs must be greater than zero"
            )
        requested_capacity = values.get("max_active_trajectories", "auto")
        if requested_capacity is None or str(requested_capacity).lower() == "auto":
            max_active_trajectories = env_capacity
        else:
            max_active_trajectories = min(
                int(requested_capacity),
                env_capacity,
            )
        result = cls(
            env_task_exclusive=True,
            max_active_trajectories=max_active_trajectories,
            vllm_max_num_seqs=vllm_max_num_seqs,
            prompt_builder_max_workers=int(
                prompt_builder.get("max_workers", 4)
            ),
            prompt_builder_max_pending=int(
                prompt_builder.get("max_pending", 64)
            ),
            max_inflight_requests=int(
                values.get("max_inflight_requests", 64)
            ),
            max_inflight_init=int(values.get("max_inflight_init", 16)),
            max_inflight_step=int(values.get("max_inflight_step", 64)),
            max_inflight_evaluate=int(
                values.get("max_inflight_evaluate", 16)
            ),
            max_inflight_release=int(
                values.get("max_inflight_release", 16)
            ),
            max_attempts=int(values.get("max_attempts", 3)),
            init_timeout_seconds=float(timeouts.get("init", 60.0)),
            step_timeout_seconds=float(timeouts.get("step", 120.0)),
            inference_timeout_seconds=float(
                timeouts.get(
                    "inference",
                    agent.get("inference_timeout", 120.0),
                )
            ),
            judge_timeout_seconds=float(timeouts.get("judge", 120.0)),
            release_timeout_seconds=float(timeouts.get("release", 60.0)),
        )
        for field_name, value in result.__dict__.items():
            if field_name == "env_task_exclusive":
                continue
            if value <= 0:
                raise ValueError(
                    f"rollout_runtime.{field_name} must be greater than zero"
                )
        return result
