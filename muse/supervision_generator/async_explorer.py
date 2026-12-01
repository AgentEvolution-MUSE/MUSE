"""SupervisionGeneration exploration adapter for the unified async rollout runtime."""

from __future__ import annotations

import copy
from typing import Callable, Mapping, Sequence

from muse.supervision_generator.coverage_planner import CoverageAnchor
from muse.supervision_generator.explorer import Explorer, ExplorationTrajectory
from muse.supervision_generator.prompts import (
    build_exploration_anchor_instruction,
    build_exploration_bootstrap,
)
from muse.rollout_runtime.contracts import (
    InferenceKind,
    RolloutRequest,
    RolloutState,
)
from muse.rollout_runtime.coordinator import RolloutCoordinator, RolloutLifecycle
from muse.rollout_runtime.environment import EnvStepResult, EnvironmentGateway
from muse.rollout_runtime.inference import InferenceBroker, InferenceRequest, InferenceResult
from muse.rollout_runtime.prompt_builder import normalize_token_ids
from muse.type_contracts import (
    ActionRef,
    EnvironmentStateRef,
    InferenceOutputRef,
    JsonValue,
    PromptRef,
    SamplingParamsRef,
)


class SupervisionGenerationRolloutAdapter:
    def __init__(
        self,
        policy: Explorer,
        render_chat: Callable[[Sequence[Mapping[str, str]]], PromptRef],
        sampling_params: SamplingParamsRef,
        *,
        seed_task_id: str,
        rollout_index: int,
        coverage_anchor: CoverageAnchor | None = None,
        encode_prompt: Callable[[str], Sequence[int]] | None = None,
        max_input_tokens: int = 30720,
    ) -> None:
        self.policy = policy
        self.render_chat = render_chat
        self.sampling_params = sampling_params
        self.seed_task_id = seed_task_id
        self.rollout_index = rollout_index
        self.coverage_anchor = coverage_anchor
        self.encode_prompt = encode_prompt
        self.max_input_tokens = max_input_tokens

    async def env_params(self, state: RolloutState) -> Mapping[str, JsonValue]:
        return {"prompt": True}

    async def on_env_initialized(
        self,
        state: RolloutState,
        init_state: EnvironmentStateRef,
    ) -> None:
        trajectory = ExplorationTrajectory(task_id=self.seed_task_id)
        trajectory.metadata.update(
            {
                "coverage_anchor_observed": False,
                "observed_business_domains": [],
                "anchor_reminder_emitted": False,
            }
        )
        anchor = self.coverage_anchor
        if anchor is not None:
            trajectory.metadata.update(
                {
                    "coverage_anchor_name": anchor.name,
                    "coverage_anchor_domain": anchor.domain,
                    "coverage_anchor_schedule_index": anchor.schedule_index,
                }
            )

        system_contents = [self.policy.exploration_system_prompt]
        env_messages = init_state if isinstance(init_state, list) else [init_state]
        for message in env_messages:
            if not isinstance(message, dict) or "content" not in message:
                continue
            if (
                not self.policy.include_seed_query_in_exploration
                and message.get("role") == "user"
            ):
                continue
            content = str(message.get("content", "")).strip()
            if content:
                system_contents.append(content)
            trajectory.add_step(copy.deepcopy(message))

        conversation = [
            {"role": "system", "content": "\n\n---\n\n".join(system_contents)},
            {
                "role": "user",
                "content": build_exploration_bootstrap(self.policy.env_type),
            },
        ]
        anchor_instruction = build_exploration_anchor_instruction(
            anchor,
            prefer_cross_app_dependency=(
                self.policy.coverage_config.prefer_cross_app_dependency
            ),
            allow_single_app_fallback=(
                self.policy.coverage_config.allow_single_app_fallback
            ),
        )
        if anchor_instruction:
            conversation.append(
                {"role": "user", "content": anchor_instruction}
            )
        trajectory.metadata["exploration_start_step_index"] = len(
            trajectory.steps
        )
        state.adapter_state = {
            "trajectory": trajectory,
            "conversation": conversation,
        }

    async def build_inference_request(
        self,
        state: RolloutState,
    ) -> InferenceRequest:
        self._maybe_add_anchor_reminder(state)
        conversation = state.adapter_state["conversation"]
        prompt = self.render_chat(conversation)
        if self.encode_prompt is not None:
            token_ids = list(normalize_token_ids(self.encode_prompt(prompt)))
            if len(token_ids) > self.max_input_tokens:
                token_ids = token_ids[-self.max_input_tokens :]
            prompt = token_ids
        return InferenceRequest(
            request_id=(
                f"supervision_generation:{self.rollout_index}:{self.seed_task_id}:"
                f"step:{state.step_index}"
            ),
            rollout_uid=state.request.rollout_uid,
            kind=InferenceKind.SUPERVISION_GENERATION,
            prompt=prompt,
            sampling_params=self.sampling_params,
            deadline_seconds=state.request.deadline_seconds,
        )

    async def parse_action(
        self,
        state: RolloutState,
        model_output: InferenceOutputRef,
    ) -> ActionRef | None:
        text = str(model_output)
        action = {"role": "assistant", "content": text}
        conversation = state.adapter_state["conversation"]
        trajectory = state.adapter_state["trajectory"]
        conversation.append(action)
        trajectory.add_step(action)

        domains = self.policy._extract_business_domains(text)
        if domains:
            observed = set(
                trajectory.metadata.get("observed_business_domains", [])
            )
            observed.update(domains)
            trajectory.metadata["observed_business_domains"] = sorted(observed)
            if (
                self.coverage_anchor is not None
                and self.coverage_anchor.domain in domains
            ):
                trajectory.metadata["coverage_anchor_observed"] = True

        if (
            str(self.policy.env_type).strip().lower() == "appworld"
            and self.policy._is_forbidden_exploration_action(text)
        ):
            feedback = {
                "role": "user",
                "content": (
                    "Blocked during free exploration: do not call "
                    "apis.supervisor.show_active_task(), because it reveals "
                    "the hidden seed task. Continue by exploring business "
                    "APIs without reading the active task."
                ),
            }
            conversation.append(feedback)
            trajectory.add_step(feedback)
            trajectory.metadata["blocked_show_active_task_count"] = (
                int(
                    trajectory.metadata.get(
                        "blocked_show_active_task_count", 0
                    )
                )
                + 1
            )
            return None
        return action

    async def on_observation(
        self,
        state: RolloutState,
        step_result: EnvStepResult,
    ) -> bool:
        observation = step_result.state
        messages = observation if isinstance(observation, list) else [observation]
        conversation = state.adapter_state["conversation"]
        trajectory = state.adapter_state["trajectory"]
        for message in messages:
            if isinstance(message, dict) and "content" in message:
                conversation.append(message)
                trajectory.add_step(message)
        return bool(step_result.is_terminated)

    async def build_judge_request(self, state: RolloutState) -> None:
        return None

    async def on_judge_result(
        self,
        state: RolloutState,
        result: InferenceResult,
    ) -> None:
        return None

    async def finalize(self, state: RolloutState) -> ExplorationTrajectory:
        if state.adapter_state is None:
            trajectory = ExplorationTrajectory(task_id=self.seed_task_id)
            trajectory.metadata["error"] = "Init failed"
            return trajectory
        return state.adapter_state["trajectory"]

    async def cleanup(self, request: RolloutRequest) -> None:
        return None

    def _maybe_add_anchor_reminder(self, state: RolloutState) -> None:
        if self.coverage_anchor is None:
            return
        if (
            state.step_index + 1
            != self.policy.coverage_config.anchor_reminder_step
        ):
            return
        trajectory = state.adapter_state["trajectory"]
        if (
            trajectory.metadata.get("coverage_anchor_observed")
            or trajectory.metadata.get("anchor_reminder_emitted")
        ):
            return
        reminder = {
            "role": "user",
            "content": (
                "Return to the primary coverage anchor "
                f"{self.coverage_anchor.name}. Obtain a real successful "
                f"`apis.{self.coverage_anchor.domain}.*` business call, then "
                "seek a grounded cross-app data or control dependency. Do not "
                "count documentation or authentication, and do not force an "
                "unrelated application."
            ),
        }
        state.adapter_state["conversation"].append(reminder)
        trajectory.add_step(reminder)
        trajectory.metadata["anchor_reminder_emitted"] = True


class AsyncSupervisionGenerationExplorer:
    def __init__(
        self,
        *,
        policy: Explorer,
        environment: EnvironmentGateway,
        inference: InferenceBroker,
        render_chat: Callable[[Sequence[Mapping[str, str]]], PromptRef],
        sampling_params_factory: Callable[..., SamplingParamsRef],
        max_active_trajectories: int | None = None,
        inference_timeout: float | None = None,
        coordinator: RolloutCoordinator | None = None,
        encode_prompt: Callable[[str], Sequence[int]] | None = None,
        max_input_tokens: int = 30720,
    ) -> None:
        self.policy = policy
        self.environment = environment
        self.inference = inference
        self.render_chat = render_chat
        self.sampling_params_factory = sampling_params_factory
        self.max_active_trajectories = (
            max_active_trajectories
            if max_active_trajectories is not None
            else int(getattr(policy, "max_workers", 16))
        )
        self.inference_timeout = inference_timeout
        self.coordinator = coordinator or RolloutCoordinator(
            self.max_active_trajectories
        )
        self.encode_prompt = encode_prompt
        self.max_input_tokens = max_input_tokens

    def make_state(
        self,
        seed_task_id: str,
        rollout_index: int,
        coverage_anchor: CoverageAnchor | None,
    ) -> RolloutState:
        return RolloutState(
            request=self._make_request(seed_task_id, rollout_index, coverage_anchor),
            input_index=rollout_index,
        )

    def make_adapter(
        self,
        seed_task_id: str,
        rollout_index: int,
        coverage_anchor: CoverageAnchor | None,
    ) -> SupervisionGenerationRolloutAdapter:
        params = self.sampling_params_factory(
            temperature=self.policy.explore_temperature,
            max_tokens=self.policy.config.get("agent", {}).get(
                "max_tokens", 2048
            ),
            stop=["USER:", "\nUSER", "USER", "\nUSER:"],
        )
        return SupervisionGenerationRolloutAdapter(
            self.policy,
            self.render_chat,
            params,
            seed_task_id=seed_task_id,
            rollout_index=rollout_index,
            coverage_anchor=coverage_anchor,
            encode_prompt=self.encode_prompt,
            max_input_tokens=self.max_input_tokens,
        )

    async def explore_batch_async(
        self,
        task_ids: Sequence[str],
        coverage_anchors: Sequence[CoverageAnchor | None] | None = None,
        on_completed=None,
    ) -> list[ExplorationTrajectory]:
        if coverage_anchors is not None and len(coverage_anchors) != len(task_ids):
            raise ValueError("coverage_anchors must align with task_ids")
        anchors = (
            list(coverage_anchors)
            if coverage_anchors is not None
            else [None] * len(task_ids)
        )
        requests = [
            self._make_request(str(task_id), index, anchors[index])
            for index, task_id in enumerate(task_ids)
        ]
        async def execute(state: RolloutState):
            adapter = self.make_adapter(
                state.request.env_task_id,
                state.input_index,
                anchors[state.input_index],
            )
            return await RolloutLifecycle(
                self.environment,
                self.inference,
                adapter,
            ).execute(state)

        def report_completed(result):
            if on_completed is None:
                return
            trajectory = result.adapter_result
            if trajectory is None:
                trajectory = ExplorationTrajectory(str(task_ids[result.input_index]))
            on_completed(trajectory)

        results = await self.coordinator.run(
            requests,
            execute,
            on_completed=report_completed,
        )
        trajectories = []
        for index, result in enumerate(results):
            trajectory = result.adapter_result
            if trajectory is None:
                trajectory = ExplorationTrajectory(str(task_ids[index]))
            if result.error is not None:
                trajectory.metadata.setdefault("error", result.error.message)
            trajectories.append(trajectory)
        return trajectories

    def _make_request(
        self,
        seed_task_id: str,
        rollout_index: int,
        coverage_anchor: CoverageAnchor | None,
    ) -> RolloutRequest:
        return RolloutRequest(
            rollout_uid=f"supervision_generation:{rollout_index}:{seed_task_id}",
            task_id=seed_task_id,
            env_task_id=seed_task_id,
            rollout_id=str(rollout_index),
            data_id=seed_task_id,
            mode="supervision_generation",
            adapter_payload={"coverage_anchor": coverage_anchor},
            max_steps=self.policy.max_explore_steps,
            deadline_seconds=self.inference_timeout,
        )
