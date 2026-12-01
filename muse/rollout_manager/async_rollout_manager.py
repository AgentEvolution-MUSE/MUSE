"""Training/evaluation adapter for the unified asynchronous rollout runtime."""

from __future__ import annotations

import asyncio
import copy
import itertools
import math
import threading
import uuid
from concurrent.futures import Future
from typing import AsyncIterator, Callable, Mapping, Sequence

from loguru import logger

from muse.configuration import get_model_runtime_config
from muse.rollout_runtime.contracts import (
    InferenceKind,
    RolloutInfrastructureError,
    RolloutRequest,
    RolloutResult,
    RolloutState,
    RolloutStatus,
)
from muse.rollout_runtime.coordinator import RolloutCoordinator, RolloutLifecycle
from muse.rollout_runtime.inference_failures import requires_inference_restart
from muse.rollout_runtime.environment import (
    EnvironmentGateway,
    EnvStepResult,
    ThreadedEnvBackend,
)
from muse.rollout_runtime.inference import (
    InferenceBackend,
    InferenceBroker,
    InferenceRequest,
    InferenceResult,
)
from muse.rollout_runtime.metrics import RuntimeMetrics
from muse.rollout_runtime.prompt_builder import (
    PromptBuildExecutor,
    normalize_token_ids,
    snapshot_agent_prompt,
)
from muse.rollout_runtime.runtime_config import AsyncRolloutRuntimeConfig
from muse.rollout_runtime.vllm_backend import VLLMAsyncBackend
from muse.type_contracts import (
    ActionRef,
    AwaitableInferenceRef,
    EnvironmentStateRef,
    EnvironmentManagerRef,
    ExplorerRef,
    InferenceOutputRef,
    InferenceResultRef,
    MUSEAgentRef,
    ProgressBarRef,
    PromptRef,
    RequestMetadata,
    RolloutRecord,
    SamplingParamsRef,
    SupervisionGenerationManagerRef,
    TaskInfoRecord,
)


class _MemoryPressureDetected(RuntimeError):
    """Internal signal raised after active V2 rollouts finish cancellation cleanup."""


class TrainingRolloutAdapter:
    """Preserve MUSEAgent rollout semantics behind runtime hooks."""

    def __init__(
        self,
        agent: MUSEAgentRef,
        environment: EnvironmentGateway,
        *,
        is_eval: bool,
        temperature: float | None = None,
        supervision_generation_manager: SupervisionGenerationManagerRef | None = None,
        judge_timeout_seconds: float | None = None,
        prompt_builder: PromptBuildExecutor | None = None,
    ) -> None:
        self.agent = agent
        self.environment = environment
        self.is_eval = is_eval
        self.temperature = temperature
        self.supervision_generation_manager = supervision_generation_manager
        self.judge_timeout_seconds = judge_timeout_seconds
        self.prompt_builder = prompt_builder

    async def env_params(self, state: RolloutState) -> Mapping[str, object]:
        return {"prompt": True}

    async def on_env_initialized(
        self,
        state: RolloutState,
        init_state: EnvironmentStateRef,
    ) -> None:
        info = state.request.adapter_payload
        task_obj = info.get("task_obj")
        if self._is_synthetic(info) and task_obj is not None:
            task_obj = copy.deepcopy(task_obj)

        trajectory = copy.deepcopy(init_state or [])
        query = str(getattr(task_obj, "query", "") or "").strip()
        if self._is_synthetic(info) and query:
            replaced = False
            for message in reversed(trajectory):
                if (
                    isinstance(message, dict)
                    and str(message.get("role", "")).lower() == "user"
                ):
                    message["content"] = query
                    replaced = True
                    break
            if not replaced:
                trajectory.append({"role": "user", "content": query})
        task_query = query
        if not task_query:
            task_query = next(
                (
                    str(message.get("content", ""))
                    for message in trajectory
                    if isinstance(message, dict)
                    and str(message.get("role", "")).lower() == "user"
                ),
                "",
            )

        uid = state.request.rollout_uid
        self.agent.reset(uid)
        init_kwargs = {
            "uid": uid,
            "task_id": state.request.task_id,
            "env_init_state": copy.deepcopy(trajectory),
            "data_id": state.request.data_id,
            "rollout_id": state.request.rollout_id,
            "task_obj": task_obj,
            "is_eval": self.is_eval,
            "context_mode": info.get("context_mode", "dynamic"),
            "static_assets": info.get("static_assets"),
            "symbolic_provenance_policy": info.get(
                "symbolic_provenance_policy"
            ),
        }
        prepare_runtime_principles = getattr(
            self.agent,
            "prepare_runtime_principle_judgments",
            None,
        )
        if callable(prepare_runtime_principles):
            try:
                runtime_judgments = await prepare_runtime_principles(
                    query=task_query,
                    context_mode=init_kwargs["context_mode"],
                    symbolic_provenance_policy=init_kwargs[
                        "symbolic_provenance_policy"
                    ],
                )
            except Exception as error:
                logger.error(
                    "[RuntimePrincipleApplicabilityError] "
                    f"uid={uid} task_id={state.request.task_id}: {error}"
                )
                runtime_judgments = {}
            if runtime_judgments is not None:
                init_kwargs["runtime_principle_judgments"] = runtime_judgments
        if self.prompt_builder is not None:
            await self.prompt_builder.run_serialized(
                self.agent.init_task_context,
                **init_kwargs,
            )
        else:
            self.agent.init_task_context(**init_kwargs)
        state.adapter_state = {
            "task_info": info,
            "task_obj": task_obj,
            "trajectory": trajectory,
            "task_query": task_query,
            "last_reward": 0.0,
            "terminated": False,
            "judge": None,
        }

    async def build_inference_request(
        self,
        state: RolloutState,
    ) -> InferenceRequest:
        uid = state.request.rollout_uid
        params = (
            self.agent.eval_sampling_params
            if self.is_eval
            else self.agent.sampling_params
        )
        params = self._with_temperature(params, self.temperature)
        precomputed_output = None
        max_input_tokens = int(
            getattr(self.agent, "config", {}).get("agent", {}).get(
                "max_input_tokens", 30720
            )
        )
        if self.prompt_builder is not None:
            get_cmt = getattr(self.agent, "_get_or_create_cmt", None)
            debug_config = getattr(self.agent, "_get_debug_prompt_dump_config", None)
            debug_enabled = bool(debug_config().get("enabled")) if callable(debug_config) else False
            if callable(get_cmt) and not debug_enabled:
                snapshot = snapshot_agent_prompt(
                    self.agent,
                    uid=uid,
                    is_eval=self.is_eval,
                    revision=state.step_index,
                )
                built = await self.prompt_builder.build(
                    snapshot,
                    self.agent.tokenizer,
                )
            else:
                built = await self.prompt_builder.build_legacy(
                    self.agent,
                    uid=uid,
                    is_eval=self.is_eval,
                    revision=state.step_index,
                )
            if built.revision != state.step_index:
                raise RuntimeError(f"stale prompt result for {uid}")
            prompt = list(built.prompt_token_ids)
            if len(prompt) > max_input_tokens:
                precomputed_output = (
                    "print('[System Exception]: Context length exceeded. "
                    "Task aborted.')"
                )
        else:
            prompts = self.agent.prepare_step([uid], is_eval=self.is_eval)
            if not prompts or not prompts[0]:
                raise RuntimeError(f"agent produced no prompt for {uid}")
            prompt = prompts[0]
            tokenizer = getattr(self.agent, "tokenizer", None)
            encode = getattr(tokenizer, "encode", None)
            if callable(encode):
                token_ids = list(normalize_token_ids(encode(prompt)))
                if len(token_ids) > max_input_tokens:
                    precomputed_output = (
                        "print('[System Exception]: Context length exceeded. "
                        "Task aborted.')"
                    )
                else:
                    prompt = token_ids
        return InferenceRequest(
            request_id=f"{uid}:action:{state.step_index}",
            rollout_uid=uid,
            kind=InferenceKind.ACTION,
            prompt=prompt,
            sampling_params=params,
            deadline_seconds=state.request.deadline_seconds,
            precomputed_output=precomputed_output,
        )

    async def parse_action(
        self,
        state: RolloutState,
        model_output: InferenceOutputRef,
    ) -> ActionRef:
        uid = state.request.rollout_uid
        action = self.agent.parse_step([str(model_output)], [uid])[0]
        state.adapter_state["trajectory"].append(action)
        return action

    async def on_observation(
        self,
        state: RolloutState,
        step_result: EnvStepResult,
    ) -> bool:
        uid = state.request.rollout_uid
        observation = step_result.state or []
        state.adapter_state["trajectory"].extend(observation)
        self.agent.feed_observation([uid], [observation])
        state.adapter_state["last_reward"] = float(step_result.reward)
        state.adapter_state["terminated"] = bool(step_result.is_terminated)
        return bool(step_result.is_terminated)

    async def build_judge_request(
        self,
        state: RolloutState,
    ) -> InferenceRequest | None:
        if not self._is_synthetic(state.adapter_state["task_info"]):
            return None
        task_filter = getattr(self.supervision_generation_manager, "task_filter", None)
        if task_filter is None:
            return None
        task_obj = state.adapter_state["task_obj"]
        cmt = self.agent.get_cmt(state.request.rollout_uid)
        if cmt is None:
            raise RuntimeError("agent context lost before synthetic judgment")
        messages = cmt.to_role_content(cmt.full_context)
        metadata = getattr(task_obj, "metadata", None) or {}
        gt_traj = metadata.get("gt_traj") or metadata.get("source_gt_traj")
        choice_enabled = bool(task_filter._outcome_choice_enabled())
        if choice_enabled:
            chat, params = task_filter.build_choice_judge_chat_messages(
                query=getattr(task_obj, "query", "") or "",
                ground_truth=getattr(task_obj, "ground_truth", "") or "",
                ground_truth_traj=gt_traj,
                messages=messages,
            )
            prompt = self._render_chat(
                chat,
                assistant_prefill=task_filter.outcome_choice_config.assistant_prefill,
            )
            params, choice_token_labels = self._choice_sampling_params(params)
            kind = InferenceKind.LOGPROB
        else:
            chat, params = task_filter.build_judge_chat_messages(
                query=getattr(task_obj, "query", "") or "",
                ground_truth=getattr(task_obj, "ground_truth", "") or "",
                ground_truth_traj=gt_traj,
                messages=messages,
            )
            prompt = self._render_chat(chat)
            kind = InferenceKind.JUDGE
            choice_token_labels = None
        state.adapter_state["judge_choice"] = choice_enabled
        return InferenceRequest(
            request_id=f"{state.request.rollout_uid}:judge",
            rollout_uid=state.request.rollout_uid,
            kind=kind,
            prompt=prompt,
            sampling_params=params,
            deadline_seconds=self.judge_timeout_seconds,
            metadata=(
                {"choice_token_labels": choice_token_labels}
                if choice_token_labels is not None
                else {}
            ),
        )

    async def on_judge_result(
        self,
        state: RolloutState,
        result: InferenceResult,
    ) -> None:
        task_filter = self.supervision_generation_manager.task_filter
        if state.adapter_state.get("judge_choice"):
            scores = result.output
            choice = task_filter.score_choice_judge_logprobs(scores)
            state.adapter_state["judge"] = (
                choice.success,
                choice.reward,
                choice.diagnostics(),
            )
        else:
            success, reward = task_filter.parse_judge_raw_text(
                result.output,
                success_threshold=task_filter.rollout_success_threshold,
            )
            state.adapter_state["judge"] = (success, reward, None)

    async def finalize(self, state: RolloutState) -> RolloutRecord:
        if state.adapter_state is None:
            info = state.request.adapter_payload
            return {
                "task_id": state.request.task_id,
                "rollout_uid": state.request.rollout_uid,
                "score": 0.0,
                "success": False,
                "task_source": (
                    "synthetic" if self._is_synthetic(info) else "original"
                ),
                "trajectory": [],
                "training_sample": None,
                "error": "environment initialization failed",
                "pseudo": False,
                "task_query": "",
                "step_count": 0,
            }
        data = state.adapter_state or {}
        info = data.get("task_info", state.request.adapter_payload)
        trajectory = data.get("trajectory", [])
        score = float(data.get("last_reward", 0.0))
        success = score >= 1.0
        outcome_choice = None
        if data.get("judge") is not None:
            success, score, outcome_choice = data["judge"]
        elif (
            data.get("terminated")
            and score == 0.0
            and state.instance_id is not None
            and not self._is_synthetic(info)
        ):
            evaluated = await self.environment.evaluate(
                state.instance_id,
                params={"sparse": True},
            )
            if evaluated.error is None:
                score = evaluated.score
                success = score >= 1.0

        uid = state.request.rollout_uid
        self.agent.set_task_reward(uid, score, success)
        symbolic_trace = self.agent.get_symbolic_delivery_trace(uid, trajectory)
        training_sample = None
        if not self.is_eval:
            try:
                if self.prompt_builder is not None:
                    training_sample = await self.prompt_builder.run(
                        self.agent.pop_training_data,
                        uid,
                    )
                else:
                    training_sample = self.agent.pop_training_data(uid)
            except Exception:
                training_sample = None
        metadata = getattr(data.get("task_obj"), "metadata", None) or {}
        synthetic = self._is_synthetic(info)
        return {
            "task_id": state.request.task_id,
            "rollout_uid": uid,
            "score": score,
            "success": bool(success),
            "task_source": "synthetic" if synthetic else "original",
            "source_task_id": metadata.get("source_task_id"),
            "canonical_query_hash": metadata.get("canonical_query_hash"),
            "pool_version": metadata.get("pool_version"),
            "trajectory": trajectory,
            "training_sample": training_sample,
            "error": None,
            "pseudo": False,
            "task_query": data.get("task_query", ""),
            "is_control": info.get("is_control", False),
            "candidate_ref": info.get("candidate_ref"),
            "injected_experience_ids": (
                symbolic_trace.get("emitted", {}).get("experience", [])
                if symbolic_trace.get("context_mode") == "dynamic"
                else []
            ),
            "symbolic_delivery": symbolic_trace,
            "step_count": sum(
                1
                for message in trajectory
                if isinstance(message, dict) and message.get("role") == "assistant"
            ),
            "outcome_choice": outcome_choice,
        }

    async def cleanup(self, request: RolloutRequest) -> None:
        self.agent.cleanup_task(request.rollout_uid)

    def _render_chat(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        assistant_prefill: str | None = None,
    ) -> str:
        template_messages = list(messages)
        if assistant_prefill:
            template_messages.append(
                {"role": "assistant", "content": assistant_prefill}
            )
        return self.agent.tokenizer.apply_chat_template(
            template_messages,
            tokenize=False,
            add_generation_prompt=not bool(assistant_prefill),
            continue_final_message=bool(assistant_prefill),
        )

    def _choice_sampling_params(
        self,
        params: SamplingParamsRef,
    ) -> tuple[SamplingParamsRef, dict[int, str]]:
        labels = ("A", "B", "C", "D", "E", "F")
        token_labels: dict[int, str] = {}
        for label in labels:
            for variant in (label, f" {label}"):
                token_ids = self.agent.tokenizer.encode(
                    variant,
                    add_special_tokens=False,
                )
                if len(token_ids) == 1:
                    token_labels[int(token_ids[0])] = label
        represented = set(token_labels.values())
        if represented != set(labels):
            missing = sorted(set(labels) - represented)
            raise RuntimeError(
                f"choice labels are not single-token encodable: {missing}"
            )
        cloned = params.clone() if hasattr(params, "clone") else copy.copy(params)
        if isinstance(cloned, dict):
            cloned["max_tokens"] = 1
            cloned["temperature"] = 0.0
            cloned["allowed_token_ids"] = sorted(token_labels)
            cloned["logprobs"] = max(len(token_labels), 1)
        else:
            cloned.max_tokens = 1
            cloned.temperature = 0.0
            cloned.allowed_token_ids = sorted(token_labels)
            cloned.logprobs = max(len(token_labels), 1)
        return cloned, token_labels

    @staticmethod
    def _with_temperature(
        params: SamplingParamsRef,
        temperature: float | None,
    ) -> SamplingParamsRef:
        if temperature is None:
            return params
        cloned = params.clone() if hasattr(params, "clone") else copy.copy(params)
        if isinstance(cloned, dict):
            cloned["temperature"] = temperature
        else:
            cloned.temperature = temperature
        return cloned

    @staticmethod
    def _is_synthetic(info: TaskInfoRecord) -> bool:
        task_obj = info.get("task_obj")
        metadata = getattr(task_obj, "metadata", None) or {}
        return bool(
            str(info.get("task_id", "")).startswith("synth_")
            or metadata.get("is_synthetic")
            or metadata.get("source_task_id") is not None
        )


class _AsyncLoopThread:
    def __init__(self) -> None:
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self) -> None:
        asyncio.set_event_loop(self.loop)
        try:
            self.loop.run_forever()
        finally:
            self.loop.close()

    def submit(
        self,
        coroutine: AwaitableInferenceRef,
    ) -> Future[InferenceResultRef]:
        return asyncio.run_coroutine_threadsafe(coroutine, self.loop)

    def close(self) -> None:
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.thread.join(timeout=5)


class AsyncInferenceBridge:
    """Dual sync/async bridge for non-rollout model consumers."""

    def __init__(self, manager: "AsyncRolloutManager") -> None:
        self._manager = manager
        self._ids = itertools.count()

    @property
    def prompt_builder(self) -> PromptBuildExecutor:
        return self._manager._prompt_builder

    def generate(
        self,
        prompts: Sequence[PromptRef],
        sampling_params: SamplingParamsRef,
        *,
        kind: InferenceKind = InferenceKind.SUPERVISION_GENERATION,
        metadata: Sequence[RequestMetadata] | None = None,
    ) -> list[InferenceOutputRef]:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            pass
        else:
            raise RuntimeError(
                "synchronous Agent inference cannot run inside an async "
                "event loop; await async_generate instead"
            )
        requests = self._build_requests(
            prompts,
            sampling_params,
            InferenceKind(kind),
            metadata,
        )
        return self._manager._loop_thread.submit(
            self._manager._submit_compat_requests(requests)
        ).result()

    def run_sync(
        self,
        coroutine: AwaitableInferenceRef,
    ) -> InferenceResultRef:
        running_loop = None
        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            pass
        if running_loop is not None:
            raise RuntimeError(
                "synchronous Agent inference cannot run inside an async event loop; "
                "await the Agent async API instead"
            )
        return self._manager._loop_thread.submit(coroutine).result()

    def _build_requests(
        self,
        prompts: Sequence[PromptRef],
        sampling_params: SamplingParamsRef,
        kind: InferenceKind,
        metadata: Sequence[RequestMetadata] | None,
    ) -> list[InferenceRequest]:
        if isinstance(prompts, (str, bytes, bytearray)):
            raise TypeError("prompts must be a batch of prompts, not a string")
        request_metadata = (
            [{} for _ in prompts] if metadata is None else list(metadata)
        )
        if len(request_metadata) != len(prompts):
            raise ValueError("metadata length must match prompts length")
        return [
            InferenceRequest(
                request_id=f"compat:{next(self._ids)}",
                rollout_uid=f"compat:{index}",
                kind=kind,
                prompt=prompt,
                sampling_params=sampling_params,
                deadline_seconds=(
                    self._manager.runtime_config.inference_timeout_seconds
                ),
                metadata=request_metadata[index],
            )
            for index, prompt in enumerate(prompts)
        ]

    async def _await_manager(
        self,
        coroutine: AwaitableInferenceRef,
    ) -> InferenceResultRef:
        owner_loop = self._manager._loop_thread.loop
        if asyncio.get_running_loop() is owner_loop:
            return await coroutine
        owner_future = self._manager._loop_thread.submit(coroutine)
        try:
            return await asyncio.wrap_future(owner_future)
        except asyncio.CancelledError:
            owner_future.cancel()
            raise

    async def async_generate(
        self,
        prompts: Sequence[PromptRef],
        sampling_params: SamplingParamsRef,
        *,
        kind: InferenceKind = InferenceKind.SUPERVISION_GENERATION,
        metadata: Sequence[RequestMetadata] | None = None,
    ) -> list[InferenceOutputRef]:
        inference_kind = InferenceKind(kind)
        if inference_kind is InferenceKind.LOGPROB and metadata and all(
            item.get("choice_token_labels") for item in metadata
        ):
            requests = self._build_requests(
                prompts,
                sampling_params,
                inference_kind,
                metadata,
            )
            return await self._await_manager(
                self._manager._submit_compat_requests(requests)
            )
        ordered: list[InferenceOutputRef] = [None] * len(prompts)
        async for index, output in self.iter_completed(
            prompts,
            sampling_params,
            kind=kind,
            metadata=metadata,
        ):
            ordered[index] = output
        return ordered

    async def iter_completed(
        self,
        prompts: Sequence[PromptRef],
        sampling_params: SamplingParamsRef,
        *,
        kind: InferenceKind = InferenceKind.SUPERVISION_GENERATION,
        metadata: Sequence[RequestMetadata] | None = None,
    ) -> AsyncIterator[tuple[int, InferenceOutputRef]]:
        requests = self._build_requests(
            prompts,
            sampling_params,
            InferenceKind(kind),
            metadata,
        )

        async def submit_one(index: int, request: InferenceRequest):
            outputs = await self._await_manager(
                self._manager._submit_compat_requests([request])
            )
            return index, outputs[0]

        tasks = [
            asyncio.create_task(submit_one(index, request))
            for index, request in enumerate(requests)
        ]
        try:
            for completed in asyncio.as_completed(tasks):
                yield await completed
        finally:
            for task in tasks:
                if not task.done():
                    task.cancel()
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)

    def offload(self) -> None:
        self._manager.offload_backend()

    def reload(self, model_path: str | None = None) -> None:
        self._manager.reload_backend(model_path)


class AsyncRolloutManager:
    """Compatibility facade backed by one persistent async event loop."""

    def __init__(
        self,
        config: dict,
        agent: MUSEAgentRef,
        env_manager: EnvironmentManagerRef,
        supervision_generation_manager: SupervisionGenerationManagerRef | None = None,
        run_dir: str | None = None,
        *,
        inference_broker: InferenceBroker | None = None,
        environment_gateway: EnvironmentGateway | None = None,
    ) -> None:
        self.config = config
        self.runtime_config = AsyncRolloutRuntimeConfig.from_config(config)
        self.metrics = RuntimeMetrics()
        self.agent = agent
        self.env_manager = env_manager
        self.supervision_generation_manager = supervision_generation_manager
        self.run_dir = run_dir
        self._loop_thread = _AsyncLoopThread()
        self._inference = inference_broker
        self._environment = environment_gateway
        self._owns_inference = inference_broker is None
        self._owns_environment = environment_gateway is None
        self._environment_generation: int | None = None
        self._environment_condition: asyncio.Condition | None = None
        self._active_environment_leases = 0
        self._environment_transitioning = False
        self._generate_supervision_explorer_policy = None
        self._sampling_params_factory = None
        self._prompt_builder = PromptBuildExecutor(
            max_workers=self.runtime_config.prompt_builder_max_workers,
            max_pending=self.runtime_config.prompt_builder_max_pending,
        )
        self._coordinator = RolloutCoordinator(
            max_active_trajectories=self.runtime_config.max_active_trajectories
        )
        self.inference_bridge = AsyncInferenceBridge(self)
        attach_bridge = getattr(agent, "attach_async_inference_bridge", None)
        if callable(attach_bridge):
            attach_bridge(self.inference_bridge)

    def run_rollout(
        self,
        task_infos: list[TaskInfoRecord],
        is_eval: bool = False,
        pbar: ProgressBarRef = None,
        temperature: float | None = None,
    ) -> list[RolloutRecord]:
        return self._loop_thread.submit(
            self._run_rollout(task_infos, is_eval, pbar, temperature)
        ).result()

    async def async_run_rollout(
        self,
        task_infos: list[TaskInfoRecord],
        is_eval: bool = False,
        pbar: ProgressBarRef = None,
        temperature: float | None = None,
    ) -> list[RolloutRecord]:
        coroutine = self._run_rollout(task_infos, is_eval, pbar, temperature)
        if asyncio.get_running_loop() is self._loop_thread.loop:
            return await coroutine
        future = self._loop_thread.submit(coroutine)
        try:
            return await asyncio.wrap_future(future)
        except asyncio.CancelledError:
            future.cancel()
            raise

    def bind_inference_backend(
        self,
        backend: InferenceBackend,
        *,
        owner: str,
    ) -> None:
        """Bind a long-lived backend owned outside the rollout manager.

        The Engine-owned model runtime must attach its VERL server before the
        first rollout. This prevents ``_ensure_runtime`` from constructing a
        second local vLLM.
        """
        if owner != "runtime_coordinator":
            raise ValueError(
                "external inference backend owner must be "
                "'runtime_coordinator'"
            )
        if self._inference is not None:
            raise RuntimeError("inference backend is already initialized")
        self._inference = InferenceBroker(
            backend,
            max_inflight_requests=self.runtime_config.max_inflight_requests,
        )
        self._owns_inference = False
        self._refresh_supervision_explorer_environment()

    def unbind_inference_backend(self, *, owner: str) -> None:
        """Drain and detach an externally owned inference backend.

        The backend process itself remains owned by ModelRuntimeCoordinator;
        this method only removes the Broker that points at that process so a
        restored runtime can bind a fresh backend safely.
        """
        if owner != "runtime_coordinator":
            raise ValueError(
                "external inference backend owner must be "
                "'runtime_coordinator'"
            )
        if self._inference is None:
            return
        if self._owns_inference:
            raise RuntimeError(
                "runtime_coordinator cannot unbind a manager-owned backend"
            )
        operation = self._inference.drain(
            timeout_seconds=self.runtime_config.inference_timeout_seconds
        )
        self._loop_thread.submit(operation).result(
            timeout=self.runtime_config.inference_timeout_seconds * 3
        )
        self._inference = None

    def _current_resource_generation(self) -> int:
        return int(getattr(self.env_manager, "resource_generation", 0))

    def _get_environment_condition(self) -> asyncio.Condition:
        if self._environment_condition is None:
            self._environment_condition = asyncio.Condition()
        return self._environment_condition

    def _build_owned_environment(self) -> EnvironmentGateway:
        backend = ThreadedEnvBackend(
            self.env_manager.env_client,
            self.env_manager.env_type,
            release_observer=getattr(
                self.env_manager,
                "record_async_release",
                None,
            ),
            operation_max_workers={
                "create": self.runtime_config.max_inflight_init,
                "step": self.runtime_config.max_inflight_step,
                "evaluate": self.runtime_config.max_inflight_evaluate,
                "release": self.runtime_config.max_inflight_release,
            },
        )
        return EnvironmentGateway(
            backend,
            max_inflight_init=self.runtime_config.max_inflight_init,
            max_inflight_step=self.runtime_config.max_inflight_step,
            max_inflight_evaluate=self.runtime_config.max_inflight_evaluate,
            max_inflight_release=self.runtime_config.max_inflight_release,
            max_attempts=self.runtime_config.max_attempts,
            init_timeout_seconds=self.runtime_config.init_timeout_seconds,
            step_timeout_seconds=self.runtime_config.step_timeout_seconds,
            evaluate_timeout_seconds=self.runtime_config.judge_timeout_seconds,
            release_timeout_seconds=self.runtime_config.release_timeout_seconds,
        )

    async def _swap_owned_environment(self) -> None:
        previous = self._environment
        self._environment = None
        if previous is not None:
            await previous.shutdown()
        self._environment = self._build_owned_environment()
        self._environment_generation = self._current_resource_generation()
        self._refresh_supervision_explorer_environment()

    async def _acquire_environment_lease(
        self,
    ) -> tuple[EnvironmentGateway, int | None]:
        if not self._owns_environment:
            if self._environment is None:
                raise RuntimeError("external environment gateway is unavailable")
            return self._environment, None

        condition = self._get_environment_condition()
        while True:
            async with condition:
                while self._environment_transitioning:
                    await condition.wait()
                target_generation = self._current_resource_generation()
                if (
                    self._environment is not None
                    and self._environment_generation == target_generation
                ):
                    self._active_environment_leases += 1
                    return self._environment, target_generation
                self._environment_transitioning = True
                while self._active_environment_leases:
                    await condition.wait()

            try:
                await self._swap_owned_environment()
            finally:
                async with condition:
                    self._environment_transitioning = False
                    condition.notify_all()

    async def _release_environment_lease(self) -> None:
        if not self._owns_environment:
            return
        condition = self._get_environment_condition()
        async with condition:
            self._active_environment_leases -= 1
            if self._active_environment_leases < 0:
                raise RuntimeError("environment lease count became negative")
            if self._active_environment_leases == 0:
                condition.notify_all()

    async def _ensure_inference_runtime(self) -> None:
        if self._inference is None:
            agent_cfg = dict(self.config.get("agent", {}))
            runtime_cfg = get_model_runtime_config(self.config)
            rollout_cfg = self.config.get("training", {}).get("rollout", {})
            if not isinstance(rollout_cfg, Mapping):
                rollout_cfg = {}
            agent_cfg["max_num_seqs"] = self.runtime_config.vllm_max_num_seqs
            agent_cfg["max_model_len"] = int(
                runtime_cfg.get(
                    "max_model_len", agent_cfg.get("max_model_len", 32768)
                )
            )
            max_batched_tokens = runtime_cfg.get(
                "max_num_batched_tokens",
                agent_cfg.get(
                    "max_num_batched_tokens",
                    rollout_cfg.get("max_num_batched_tokens"),
                ),
            )
            if max_batched_tokens is not None:
                agent_cfg["max_num_batched_tokens"] = int(max_batched_tokens)
            enforce_eager = runtime_cfg.get(
                "enforce_eager",
                agent_cfg.get(
                    "enforce_eager",
                    rollout_cfg.get("enforce_eager"),
                ),
            )
            if enforce_eager is not None:
                agent_cfg["enforce_eager"] = bool(enforce_eager)
            backend = VLLMAsyncBackend.from_config(agent_cfg)
            self._inference = InferenceBroker(
                backend,
                max_inflight_requests=self.runtime_config.max_inflight_requests,
            )
            self._refresh_supervision_explorer_environment()

    async def _ensure_runtime(self) -> None:
        await self._ensure_inference_runtime()
        _environment, _generation = await self._acquire_environment_lease()
        await self._release_environment_lease()

    async def _restart_owned_environment(
        self,
        expected_generation: int | None,
        phase_name: str,
    ) -> bool:
        condition = self._get_environment_condition()
        async with condition:
            while self._environment_transitioning:
                await condition.wait()
            if self._environment_generation != expected_generation:
                return True
            self._environment_transitioning = True
            while self._active_environment_leases:
                await condition.wait()

        try:
            previous = self._environment
            self._environment = None
            if previous is not None:
                await previous.shutdown()
            restart = getattr(self.env_manager, "restart_at_phase_boundary", None)
            if not callable(restart):
                raise RuntimeError(
                    "environment manager does not support phase-boundary restart"
                )
            success = bool(await asyncio.to_thread(restart, phase_name))
            if not success:
                raise RuntimeError(
                    f"environment restart failed after phase {phase_name}"
                )
            self._environment = self._build_owned_environment()
            self._environment_generation = self._current_resource_generation()
            self._refresh_supervision_explorer_environment()
            return True
        finally:
            async with condition:
                self._environment_transitioning = False
                condition.notify_all()

    def restart_environment_at_phase_boundary(self, phase_name: str) -> bool:
        """Restart/rebind the environment without serializing normal rollouts."""
        if not self._owns_environment:
            restart = getattr(self.env_manager, "restart_at_phase_boundary", None)
            if not callable(restart):
                raise RuntimeError(
                    "environment manager does not support phase-boundary restart"
                )
            return bool(restart(phase_name))
        expected_generation = self._environment_generation
        return bool(
            self._loop_thread.submit(
                self._restart_owned_environment(expected_generation, phase_name)
            ).result()
        )

    async def _run_rollout(
        self,
        task_infos: list[TaskInfoRecord],
        is_eval: bool,
        pbar: ProgressBarRef,
        temperature: float | None,
    ) -> list[RolloutRecord]:
        attempt_infos = list(task_infos)
        pending_indices = list(range(len(task_infos)))
        retained = [None] * len(task_infos)
        memory_retry_used = False
        for attempt_index in range(2):
            while True:
                expected_generation = getattr(
                    self,
                    "_environment_generation",
                    None,
                )
                try:
                    converted, generation = await self._run_rollout_once(
                        attempt_infos,
                        is_eval,
                        pbar,
                        temperature,
                    )
                    break
                except _MemoryPressureDetected as exc:
                    if not self._owns_environment:
                        raise MemoryError(
                            "Memory pressure interrupted rollout, but the "
                            "environment is externally owned and cannot be restarted."
                        ) from exc
                    if memory_retry_used:
                        raise MemoryError(
                            "Memory pressure returned after one owned environment "
                            "restart; refusing an unbounded recovery loop."
                        ) from exc
                    try:
                        await self._restart_owned_environment(
                            expected_generation,
                            "memory_pressure_recovery",
                        )
                    except Exception as restart_exc:
                        snapshot = getattr(
                            self.env_manager,
                            "last_memory_snapshot",
                            None,
                        ) or {}
                        raise MemoryError(
                            "Memory recovery failed after V2 rollout cleanup: "
                            f"system RAM={snapshot.get('system_percent', 'unknown')}%."
                        ) from restart_exc
                    memory_retry_used = True
                    attempt_infos = self._with_fresh_rollout_uids(attempt_infos)
                    reset_progress = getattr(pbar, "reset", None)
                    if callable(reset_progress):
                        reset_progress(total=len(task_infos))
                        update_progress = getattr(pbar, "update", None)
                        if callable(update_progress):
                            update_progress(len(task_infos) - len(attempt_infos))
                except Exception as error:
                    if not requires_inference_restart(error):
                        raise
                    converted, generation = [], None
                    break
            by_uid = {result["rollout_uid"]: result for result in converted}
            retry_infos, retry_indices = [], []
            inference_failed = environment_failed = False
            for index, info in zip(pending_indices, attempt_infos):
                result = by_uid.get(info["rollout_uid"])
                missing = result is None or result.get('error_code') == 'CANCELLED'
                inference_error = bool(result and self._inference_infrastructure_failures([result]))
                environment_error = bool(result and self._infrastructure_failures([result]))
                if missing or inference_error or environment_error:
                    retry_infos.append(info)
                    retry_indices.append(index)
                    inference_failed |= missing or inference_error
                    environment_failed |= environment_error
                else:
                    # A valid zero reward / wrong answer is a completed sample.
                    retained[index] = result
            if not retry_infos:
                return retained
            recover = getattr(self, "inference_recovery", None)
            if (attempt_index == 1 or (inference_failed and not callable(recover))
                    or (environment_failed and not self._owns_environment)):
                raise RolloutInfrastructureError(
                    len(retry_infos), len(task_infos), 1,
                    failure_kind="inference" if inference_failed else "environment",
                )
            logger.warning(
                f"[RolloutRecovery] phase={'evaluation' if is_eval else 'training'} "
                f"retained={len(task_infos) - len(retry_infos)} "
                f"retry={len(retry_infos)} total={len(task_infos)} attempt=2/2"
            )
            # All trajectory tasks and environment leases have finished before rebuild.
            # Rebuilding dispatches work onto this loop, so run it off-loop.
            if inference_failed:
                await asyncio.to_thread(recover)
            if environment_failed:
                await self._restart_owned_environment(generation, "infrastructure_recovery")
            attempt_infos = self._with_fresh_rollout_uids(retry_infos)
            pending_indices = retry_indices
            reset_progress = getattr(pbar, "reset", None)
            if callable(reset_progress):
                reset_progress(total=len(task_infos))
                pbar.update(len(task_infos) - len(retry_infos))

        raise AssertionError("rollout infrastructure retry loop exhausted")

    async def _await_rollout_or_memory_pressure(self, operation):
        """Cancel and fully clean an active V2 batch once the memory guard trips."""
        task = asyncio.ensure_future(operation)
        poll_seconds = max(
            0.05,
            float(
                self.config.get("env", {}).get(
                    "memory_guard_poll_seconds",
                    0.5,
                )
            ),
        )
        try:
            while not task.done():
                if getattr(self.env_manager, "memory_danger", False):
                    snapshot = getattr(
                        self.env_manager,
                        "last_memory_snapshot",
                        None,
                    ) or {}
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)
                    raise _MemoryPressureDetected(
                        "memory guard tripped during V2 rollout: "
                        f"system RAM={snapshot.get('system_percent', 'unknown')}%"
                    )
                await asyncio.wait({task}, timeout=poll_seconds)
            return task.result()
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    async def _run_rollout_once(
        self,
        task_infos: list[TaskInfoRecord],
        is_eval: bool,
        pbar: ProgressBarRef,
        temperature: float | None,
    ) -> tuple[list[RolloutRecord], int | None]:
        await self._ensure_inference_runtime()
        environment, generation = await self._acquire_environment_lease()
        assert self._inference is not None
        try:
            max_steps = int(
                self.config.get("env", {}).get("max_interaction_steps", 30)
            )
            requests = [
                RolloutRequest(
                    rollout_uid=str(info["rollout_uid"]),
                    task_id=str(info["task_id"]),
                    env_task_id=str(info.get("env_task_id", info["task_id"])),
                    rollout_id=str(info.get("rollout_id", 0)),
                    data_id=str(info.get("data_id", 0)),
                    mode="evaluation" if is_eval else "training",
                    adapter_payload=info,
                    max_steps=max_steps,
                    deadline_seconds=self.config.get("agent", {}).get(
                        "inference_timeout",
                        self.runtime_config.inference_timeout_seconds,
                    ),
                )
                for info in task_infos
            ]

            async def execute(state: RolloutState) -> RolloutResult:
                adapter = TrainingRolloutAdapter(
                    self.agent,
                    environment,
                    is_eval=is_eval,
                    temperature=temperature,
                    supervision_generation_manager=(
                        self.supervision_generation_manager
                    ),
                    judge_timeout_seconds=self.runtime_config.judge_timeout_seconds,
                    prompt_builder=self._prompt_builder,
                )
                return await RolloutLifecycle(
                    environment,
                    self._inference,
                    adapter,
                ).execute(state)

            completed_results = []

            def report_completed(_result: RolloutResult) -> None:
                completed_results.append(_result)
                if pbar is not None:
                    pbar.update(1)

            if getattr(self.env_manager, "memory_danger", False):
                raise _MemoryPressureDetected(
                    "memory guard was already active before V2 rollout admission"
                )
            try:
                results = await self._await_rollout_or_memory_pressure(
                    self._coordinator.run(
                        requests,
                        execute,
                        on_completed=report_completed,
                    )
                )
            except Exception as error:
                if not requires_inference_restart(error):
                    raise
                # Tasks are joined before reusing completed results and rebuilding.
                results = completed_results
        finally:
            await self._release_environment_lease()
        for result in results:
            for phase, seconds in result.timing_metrics.items():
                self.metrics.observe(phase, seconds)
            if result.started_at is not None and result.finished_at is not None:
                self.metrics.observe(
                    "rollout_wall",
                    result.finished_at - result.started_at,
                )
        converted = [self._legacy_result(result) for result in results]
        return converted, generation

    @staticmethod
    def _infrastructure_failure_threshold(total: int) -> int:
        return max(8, math.ceil(total * 0.05))

    @staticmethod
    def _infrastructure_failures(
        results: Sequence[RolloutRecord],
    ) -> list[RolloutRecord]:
        direct_codes = {
            "ENV_CREATE_EXECUTION_UNKNOWN",
            "ENV_TASK_QUARANTINED",
        }
        transport_codes = {"TRANSPORT_ERROR", "MALFORMED_RESPONSE"}
        return [
            result
            for result in results
            if (
                result.get("error_code") in direct_codes
                or (
                    result.get("error_code") in transport_codes
                    and result.get("error_operation") in {"create", "step", "evaluate", "release"}
                )
            )
        ]

    @staticmethod
    def _inference_infrastructure_failures(
        results: Sequence[RolloutRecord],
    ) -> list[RolloutRecord]:
        return [
            result
            for result in results
            if (
                (result.get("error_code"), result.get("error_operation"))
                in {("INFERENCE_FAILED", "inference"), ("JUDGE_FAILED", "judge")}
            )
        ]

    def probe_inference_backend(
        self,
        *,
        timeout_seconds: float | None = None,
    ) -> None:
        """Verify that the bound model backend can execute real sampling."""
        timeout = (
            min(30.0, self.runtime_config.inference_timeout_seconds)
            if timeout_seconds is None
            else float(timeout_seconds)
        )
        if timeout <= 0:
            raise ValueError("inference health-probe timeout must be positive")
        operation = self._probe_inference_backend(timeout)
        self._loop_thread.submit(operation).result(timeout=timeout * 2 + 5.0)

    async def _probe_inference_backend(self, timeout_seconds: float) -> None:
        await self._ensure_inference_runtime()
        assert self._inference is not None
        tokenizer = getattr(self.agent, "tokenizer", None)
        prompt_ids = []
        if tokenizer is not None:
            for attribute in ("bos_token_id", "eos_token_id", "pad_token_id"):
                token_id = getattr(tokenizer, attribute, None)
                if isinstance(token_id, int) and token_id >= 0:
                    prompt_ids = [token_id]
                    break
            if not prompt_ids:
                encode = getattr(tokenizer, "encode", None)
                if callable(encode):
                    try:
                        prompt_ids = list(
                            encode("health", add_special_tokens=True)
                        )
                    except TypeError:
                        prompt_ids = list(encode("health"))
        if not prompt_ids:
            raise RuntimeError(
                "inference health probe could not construct a token prompt"
            )

        sampling_params = self.agent.sampling_params.clone()
        sampling_params.max_tokens = 1
        sampling_params.temperature = 0.0

        probe_id = f"health:{uuid.uuid4().hex}"
        request = InferenceRequest(
            request_id=probe_id,
            rollout_uid=probe_id,
            kind=InferenceKind.ACTION,
            prompt=prompt_ids,
            sampling_params=sampling_params,
            deadline_seconds=timeout_seconds,
            metadata={"priority": 0, "health_probe": True},
        )
        await self._inference.submit(request)
        # The Broker resolves the caller's Future immediately before its
        # execution task removes the request from the active set. Yield once
        # so a following lifecycle transition never observes a stale lease.
        await asyncio.sleep(0)

    @staticmethod
    def _with_fresh_rollout_uids(
        task_infos: Sequence[TaskInfoRecord],
    ) -> list[TaskInfoRecord]:
        refreshed = []
        for info in task_infos:
            cloned = dict(info)
            cloned["rollout_uid"] = (
                f"{info['rollout_uid']}_infra_retry_{uuid.uuid4().hex[:8]}"
            )
            refreshed.append(cloned)
        return refreshed

    def metrics_snapshot(self) -> dict[str, dict[str, float | int]]:
        return self.metrics.snapshot()

    async def _submit_compat_requests(
        self,
        requests: Sequence[InferenceRequest],
    ) -> list[InferenceOutputRef]:
        await self._ensure_runtime()
        assert self._inference is not None
        results = await self._inference.submit_batch(list(requests))
        return [result.output for result in results]

    @staticmethod
    def _legacy_result(result: RolloutResult) -> RolloutRecord:
        payload = dict(result.adapter_result or {})
        payload.setdefault("task_id", result.task_id)
        payload.setdefault("rollout_uid", result.rollout_uid)
        payload.setdefault("score", 0.0)
        payload.setdefault("success", False)
        payload.setdefault("trajectory", [])
        payload.setdefault("training_sample", None)
        payload.setdefault("pseudo", False)
        payload["step_count"] = result.step_count
        if result.status is not RolloutStatus.DONE:
            payload["error"] = (
                result.error.message if result.error is not None else result.status.value
            )
            if result.error is not None:
                payload["error_code"] = result.error.code
                payload["error_operation"] = result.error.operation
                payload["error_retryable"] = result.error.retryable
        return payload

    def shutdown(self) -> None:
        if self._inference is not None:
            if self._owns_inference and callable(
                getattr(self._inference, "shutdown", None)
            ):
                operation = self._inference.shutdown(
                    timeout_seconds=self.runtime_config.inference_timeout_seconds
                )
            elif callable(getattr(self._inference, "drain", None)):
                operation = self._inference.drain(
                    timeout_seconds=self.runtime_config.inference_timeout_seconds
                )
            else:
                operation = None
            if operation is not None:
                self._loop_thread.submit(operation).result(
                    timeout=self.runtime_config.inference_timeout_seconds * 3
                )
        if self._owns_environment and self._environment is not None:
            self._loop_thread.submit(self._environment.shutdown()).result()
        self._loop_thread.submit(self._prompt_builder.shutdown()).result()
        self._loop_thread.close()

    def offload_backend(self) -> None:
        if not self._owns_inference or self._inference is None:
            return
        self._loop_thread.submit(
            self._inference.shutdown(
                timeout_seconds=self.runtime_config.inference_timeout_seconds
            )
        ).result(timeout=self.runtime_config.inference_timeout_seconds * 3)
        self._inference = None

    def ensure_backend(self) -> None:
        self._loop_thread.submit(self._ensure_runtime()).result()

    async def async_ensure_backend(self) -> None:
        if asyncio.get_running_loop() is self._loop_thread.loop:
            await self._ensure_runtime()
            return
        future = self._loop_thread.submit(self._ensure_runtime())
        await asyncio.wrap_future(future)

    def reload_backend(self, model_path: str | None = None) -> None:
        if model_path is not None:
            self.config.setdefault("agent", {})["model_path"] = str(model_path)
        if self._owns_inference and self._inference is not None:
            self.offload_backend()
        self._loop_thread.submit(self._ensure_runtime()).result()
        if self._generate_supervision_explorer_policy is not None:
            self.configure_supervision_explorer(
                self._generate_supervision_explorer_policy,
                sampling_params_factory=self._sampling_params_factory,
            )

    def configure_supervision_explorer(
        self,
        explorer: ExplorerRef,
        *,
        sampling_params_factory: Callable[..., SamplingParamsRef] | None = None,
    ) -> None:
        """Attach SupervisionGeneration to this manager's shared gateway and broker."""
        self._loop_thread.submit(self._ensure_runtime()).result()
        assert self._environment is not None
        assert self._inference is not None
        if sampling_params_factory is None:
            try:
                from vllm import SamplingParams
            except (ImportError, ModuleNotFoundError) as exc:
                raise RuntimeError(
                    "vLLM is required to configure async SupervisionGeneration"
                ) from exc
            sampling_params_factory = SamplingParams

        self._generate_supervision_explorer_policy = explorer
        self._sampling_params_factory = sampling_params_factory
        self._refresh_supervision_explorer_environment()

    def _refresh_supervision_explorer_environment(self) -> None:
        explorer = self._generate_supervision_explorer_policy
        sampling_params_factory = self._sampling_params_factory
        # Environment phases can finish while inference is offloaded for
        # training. Rebind the explorer once both resources are available.
        if (
            explorer is None
            or sampling_params_factory is None
            or self._environment is None
            or self._inference is None
        ):
            return

        from muse.supervision_generator.async_explorer import AsyncSupervisionGenerationExplorer

        def render_chat(messages: Sequence[Mapping[str, str]]) -> str:
            sanitize = getattr(self.agent, "_sanitize_messages", None)
            prepared = sanitize(messages) if callable(sanitize) else list(messages)
            return self.agent.tokenizer.apply_chat_template(
                prepared,
                tokenize=False,
                add_generation_prompt=True,
            )

        async_explorer = AsyncSupervisionGenerationExplorer(
            policy=explorer,
            environment=self._environment,
            inference=self._inference,
            render_chat=render_chat,
            sampling_params_factory=sampling_params_factory,
            max_active_trajectories=int(
                self.runtime_config.max_active_trajectories
            ),
            inference_timeout=self.runtime_config.inference_timeout_seconds,
            coordinator=self._coordinator,
            encode_prompt=self.agent.tokenizer.encode,
            max_input_tokens=int(
                self.config.get("agent", {}).get("max_input_tokens", 30720)
            ),
        )
        explorer.configure_async_runtime(
            async_explorer,
            lambda coroutine: self._loop_thread.submit(coroutine).result(),
        )
