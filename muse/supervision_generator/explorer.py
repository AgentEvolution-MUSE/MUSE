"""
Environment explorer (Explorer)
=====================

Drive curiosity-based free exploration by the agent in the environment,
producing raw trajectories for task summarization.

Design highlights:
- Separate exploration system prompt, without RAG/principle injection
- Direct inference through the agent vLLM instance to avoid extra overhead
- Batched parallel exploration of multiple environment instances
"""

import ast
import copy
import re
import time
import random
from typing import List, Dict, Any, Optional, Callable, Sequence
from concurrent.futures import as_completed
from loguru import logger

from muse.supervision_generator.coverage_planner import (
    CoverageAnchor,
    ExplorationCoverageConfig,
)
from muse.supervision_generator.env_profile import EnvProfile
from muse.supervision_generator.prompts import (
    build_exploration_anchor_instruction,
    build_exploration_bootstrap,
    build_exploration_prompt,
)

class ExplorationTrajectory:
    """
    Complete trajectory record of one exploration run.

    Attributes:
        task_id: Environment seed ID that initializes this exploration.
            **Must exactly match** the ``Task.task_id`` **string** of the corresponding oracle training task
            (the same ID passed to ``batch_env_init``), so that during summarization
            ``NaiveTaskObjectiveRetrieval.retrieve_objectives(task_id)`` can find the ``_oracle`` entry.
        steps: Interaction steps [{role, content}, ...]
        metadata: Additional metadata
    """

    def __init__(self, task_id: str):
        self.task_id = task_id
        self.steps: List[Dict[str, str]] = []
        self.metadata: Dict[str, Any] = {}
        self.num_agent_steps: int = 0

    def add_step(self, message: Dict[str, str]) -> None:
        self.steps.append(message)
        if message.get("role") == "assistant":
            self.num_agent_steps += 1

    def add_steps(self, messages: List[Dict[str, str]]) -> None:
        for msg in messages:
            self.add_step(msg)

    @staticmethod
    def _fit_content_to_budget(content: str, budget: int) -> str:
        """Keep both ends of a message while fitting an exact character budget."""
        content = str(content or "")
        if budget <= 0:
            return ""
        if len(content) <= budget:
            return content

        marker = f"\n... [{len(content) - budget} chars omitted] ...\n"
        if len(marker) >= budget:
            return content[:budget]

        available = budget - len(marker)
        head_size = (available + 1) // 2
        tail_size = available - head_size
        return content[:head_size] + marker + content[-tail_size:]

    @staticmethod
    def _compact_assistant_evidence(content: str) -> str:
        """Prefer executable code when an unusually long assistant turn must shrink."""
        content = str(content or "")
        code_blocks = re.findall(
            r"```(?:python)?\s*(.*?)```",
            content,
            flags=re.IGNORECASE | re.DOTALL,
        )
        if code_blocks:
            return "\n\n".join(block.strip() for block in code_blocks if block.strip())

        api_lines = [line for line in content.splitlines() if "apis." in line]
        if api_lines:
            return "\n".join(api_lines)
        return content

    @staticmethod
    def _allocate_weighted_budgets(
        contents: List[str], weights: List[float], total_budget: int
    ) -> List[int]:
        if not contents or total_budget <= 0:
            return [0] * len(contents)

        positive_weights = [max(float(weight), 0.0) for weight in weights]
        weight_sum = sum(positive_weights)
        if weight_sum <= 0:
            positive_weights = [1.0] * len(contents)
            weight_sum = float(len(contents))

        budgets = [
            min(len(content), int(total_budget * weight / weight_sum))
            for content, weight in zip(contents, positive_weights)
        ]
        remaining = total_budget - sum(budgets)

        # Reuse budget left by short messages without exceeding total_budget.
        while remaining > 0:
            expandable = [
                index
                for index, (content, budget) in enumerate(zip(contents, budgets))
                if budget < len(content)
            ]
            if not expandable:
                break
            progressed = False
            for index in expandable:
                if remaining <= 0:
                    break
                budgets[index] += 1
                remaining -= 1
                progressed = True
            if not progressed:
                break
        return budgets

    def to_text(
        self,
        max_chars: int = 8000,
        mask_first_user_steps: int = 0,
        use_only_exploration_steps: bool = False,
    ) -> str:
        """
        Serialize the trajectory into readable text for subsequent Summarizer input.
        Match AgentEvolver: optionally mask the first few user messages to avoid exposing the seed query.

        Args:
            max_chars: Maximum text length in characters (to fit the LLM context).
            mask_first_user_steps: Replace content of the first few role=user messages with [MASKED].
            use_only_exploration_steps: If True and exploration_start_step_index exists, retain only exploration-loop steps (excluding the seed solution returned by the environment) to avoid restating the seed task during summarization.
        """
        if max_chars <= 0:
            return ""

        steps_to_use = self.steps
        if use_only_exploration_steps:
            start = self.metadata.get("exploration_start_step_index")
            if start is not None and 0 <= start < len(self.steps):
                steps_to_use = self.steps[int(start):]

        entries = []
        user_count = 0
        for step in steps_to_use:
            role = str(step.get("role", "unknown")).upper()
            content = str(step.get("content", "") or "")
            masked = False
            if role == "USER" and mask_first_user_steps > 0 and user_count < mask_first_user_steps:
                content = "[MASKED]"
                masked = True
                user_count += 1
            elif role == "USER":
                user_count += 1
            entries.append({"role": role, "content": content, "masked": masked})

        if not entries:
            return ""

        separator = "\n---\n"

        def render() -> str:
            return separator.join(
                f"[{entry['role']}]: {entry['content']}" for entry in entries
            )

        text = render()
        if len(text) <= max_chars:
            return text

        # Headers, separators, assistant actions, and masked placeholders form
        # the high-priority skeleton. Environment observations share the rest.
        overhead = sum(len(f"[{entry['role']}]: ") for entry in entries)
        overhead += len(separator) * (len(entries) - 1)
        flexible_user_indices = [
            index
            for index, entry in enumerate(entries)
            if entry["role"] == "USER" and not entry["masked"]
        ]
        fixed_indices = [
            index for index in range(len(entries)) if index not in flexible_user_indices
        ]
        fixed_size = sum(len(entries[index]["content"]) for index in fixed_indices)

        # Assistant responses are normally short code snippets. If they alone
        # exceed the budget, retain their executable code/API evidence first.
        if overhead + fixed_size > max_chars:
            for index in fixed_indices:
                if entries[index]["role"] == "ASSISTANT":
                    entries[index]["content"] = self._compact_assistant_evidence(
                        entries[index]["content"]
                    )
            fixed_size = sum(len(entries[index]["content"]) for index in fixed_indices)

        available_for_users = max(0, max_chars - overhead - fixed_size)
        user_contents = [entries[index]["content"] for index in flexible_user_indices]
        recent_count = max(1, min(4, (len(flexible_user_indices) + 3) // 4))
        user_weights = [
            2.5 if position >= len(flexible_user_indices) - recent_count else 1.0
            for position in range(len(flexible_user_indices))
        ]
        user_budgets = self._allocate_weighted_budgets(
            user_contents, user_weights, available_for_users
        )
        for index, budget in zip(flexible_user_indices, user_budgets):
            entries[index]["content"] = self._fit_content_to_budget(
                entries[index]["content"], budget
            )

        text = render()
        if len(text) <= max_chars:
            return text

        # Pathological assistant outputs can still exceed the budget. Preserve
        # code evidence from every turn and favor later turns in the final fit.
        content_budget = max(0, max_chars - overhead)
        contents = [entry["content"] for entry in entries]
        tail_start = max(0, len(entries) - 6)
        weights = [
            (3.0 if entry["role"] == "ASSISTANT" else 1.0)
            + (1.0 if index >= tail_start else 0.0)
            for index, entry in enumerate(entries)
        ]
        budgets = self._allocate_weighted_budgets(contents, weights, content_budget)
        for entry, budget in zip(entries, budgets):
            entry["content"] = self._fit_content_to_budget(entry["content"], budget)

        return render()[:max_chars]


class Explorer:
    """
    Environment explorer.

    Drive free agent exploration in the environment and generate raw interaction trajectories.
    The Summarizer then converts these trajectories into synthetic training tasks.

    Args:
        env_client: Environment interaction client
        env_type: Environment type identifier (e.g., "appworld")
        env_profile: Environment description configuration (optional)
        config: Global configuration dictionary
    """

    def __init__(
        self,
        # env_client,
        env_manager: Any,
        env_type: str,
        env_profile: Optional[EnvProfile] = None,
        config: Optional[Dict] = None,
    ):
        # self.env_client = env_client
        self.env_manager = env_manager
        self.env_type = env_type
        self.env_profile = env_profile if env_profile is not None else EnvProfile()
        self.config = config
        self.logger = logger
        self._async_explorer = None
        self._async_runner = None

        # Exploration parameters
        q_cfg: Dict = self.config.get("supervision_generator", {})
        self.max_explore_steps: int = q_cfg.get("max_explore_steps", 15)
        self.explore_temperature: float = q_cfg.get("explore_temperature", 0.9)
        # Whether to inject the original seed-task query into the exploration dialogue (disabled by default)
        self.include_seed_query_in_exploration: bool = q_cfg.get("include_seed_query_in_exploration", False)
        self.max_workers: int = self.config.get("env", {}).get("max_workers", 16)
        self.use_full_exploration_prompt: bool = q_cfg.get("use_full_exploration_prompt", True)
        self.guide_exploration_with_task_preference: bool = bool(
            q_cfg.get(
                "guide_exploration_with_task_preference",
                True,
            )
        )
        self.coverage_config = (
            ExplorationCoverageConfig.from_supervision_generator_config(q_cfg)
        )

        # Build the exploration-specific system prompt
        env_instruction = self.env_profile.get_exploration_instruction(
            include_task_preference=(
                self.guide_exploration_with_task_preference
            )
        )
        self.exploration_system_prompt = build_exploration_prompt(
            env_instruction,
            use_full_prompt=self.use_full_exploration_prompt,
        )
        self.logger.info(
            "[SG][Explorer] Environment profile injected: "
            f"chars={len(self.env_profile.get_environment_instruction())}"
        )
        self.logger.info(
            "[SG][Explorer] Task preference guidance injected: "
            f"{str(self.guide_exploration_with_task_preference).lower()}"
        )

    def configure_async_runtime(
        self,
        async_explorer: Any,
        run_async: Callable[[Any], Any],
    ) -> None:
        """Route the existing batch API through the shared async runtime."""
        self._async_explorer = async_explorer
        self._async_runner = run_async

    @staticmethod
    def _is_forbidden_exploration_action(text: str) -> bool:
        """Return whether executable exploration code can read the seed task."""
        raw = str(text or "")
        code_blocks = re.findall(
            r"```(?:python)?\s*(.*?)```",
            raw,
            flags=re.IGNORECASE | re.DOTALL,
        )
        code = "\n\n".join(code_blocks) if code_blocks else raw

        try:
            tree = ast.parse(code)
        except SyntaxError:
            # Generated replies can contain prose around otherwise valid code.
            # Keep the fallback narrow and ignore comments to avoid blocking the
            # bootstrap instruction when it is echoed by the model.
            executable_lines = [
                line
                for line in code.splitlines()
                if not line.lstrip().startswith("#")
            ]
            return bool(
                re.search(
                    r"\bapis\s*\.\s*supervisor\s*\.\s*"
                    r"show_active_task\s*\(",
                    "\n".join(executable_lines),
                    flags=re.IGNORECASE,
                )
            )

        def dotted_name(node: ast.AST) -> Optional[str]:
            if isinstance(node, ast.Name):
                return node.id
            if isinstance(node, ast.Attribute):
                prefix = dotted_name(node.value)
                return f"{prefix}.{node.attr}" if prefix else None
            return None

        def assigned_names(node: ast.AST) -> List[str]:
            if isinstance(node, ast.Name):
                return [node.id]
            if isinstance(node, (ast.Tuple, ast.List)):
                return [
                    name
                    for element in node.elts
                    for name in assigned_names(element)
                ]
            return []

        supervisor_aliases = {"apis.supervisor"}
        active_task_aliases = set()

        def is_supervisor(node: ast.AST) -> bool:
            name = dotted_name(node)
            return bool(name and name in supervisor_aliases)

        def is_active_task_reference(node: ast.AST) -> bool:
            if (
                isinstance(node, ast.Attribute)
                and node.attr == "show_active_task"
                and is_supervisor(node.value)
            ):
                return True
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "getattr"
                and len(node.args) >= 2
                and is_supervisor(node.args[0])
                and isinstance(node.args[1], ast.Constant)
                and node.args[1].value == "show_active_task"
            ):
                return True
            return isinstance(node, ast.Name) and node.id in active_task_aliases

        # Resolve simple aliases to the supervisor object or forbidden method.
        # Iterate to handle short alias chains without executing generated code.
        assignments = [
            node
            for node in ast.walk(tree)
            if isinstance(node, (ast.Assign, ast.AnnAssign))
        ]
        for _ in range(len(assignments) + 1):
            changed = False
            for assignment in assignments:
                value = assignment.value
                targets = (
                    assignment.targets
                    if isinstance(assignment, ast.Assign)
                    else [assignment.target]
                )
                names = [
                    name
                    for target in targets
                    for name in assigned_names(target)
                ]
                if is_supervisor(value):
                    for name in names:
                        if name not in supervisor_aliases:
                            supervisor_aliases.add(name)
                            changed = True
                if is_active_task_reference(value):
                    for name in names:
                        if name not in active_task_aliases:
                            active_task_aliases.add(name)
                            changed = True
            if not changed:
                break

        return any(is_active_task_reference(node) for node in ast.walk(tree))

    @staticmethod
    def _extract_business_domains(text: str) -> set[str]:
        """Extract business API domains from generated executable text."""
        raw = str(text or "")
        code_blocks = re.findall(
            r"```(?:python)?\s*(.*?)```",
            raw,
            flags=re.IGNORECASE | re.DOTALL,
        )
        code = "\n\n".join(code_blocks) if code_blocks else raw
        code = "\n".join(
            line
            for line in code.splitlines()
            if not line.lstrip().startswith("#")
        )
        support_domains = {"supervisor", "api_docs"}
        support_methods = {
            "authenticate",
            "login",
            "logout",
            "sign_in",
            "sign_out",
            "show_account_passwords",
            "show_api_descriptions",
            "show_api_doc",
            "show_app_descriptions",
        }
        return {
            domain.lower()
            for domain, method in re.findall(
                r"\bapis\.([A-Za-z_][A-Za-z0-9_]*)\."
                r"([A-Za-z_][A-Za-z0-9_]*)\b",
                code,
            )
            if domain.lower() not in support_domains
            and method.lower() not in support_methods
        }

    async def async_explore_batch(
        self,
        task_ids: Sequence[str],
        coverage_anchors: Optional[
            Sequence[Optional[CoverageAnchor]]
        ] = None,
        on_completed: Optional[Callable[[ExplorationTrajectory], object]] = None,
    ) -> List[ExplorationTrajectory]:
        """Use the configured native async rollout coordinator directly."""
        async_explorer = getattr(self, "_async_explorer", None)
        if async_explorer is None:
            raise RuntimeError(
                "native async supervision explorer is not configured"
            )
        return await async_explorer.explore_batch_async(
            task_ids,
            coverage_anchors=coverage_anchors,
            on_completed=on_completed,
        )

    def explore_batch(
        self,
        task_ids: List[str],
        batch_inference_fn:Callable[[List[List[Dict[str, str]]], Optional[Any]], List[str]],
        coverage_anchors: Optional[
            Sequence[Optional[CoverageAnchor]]
        ] = None,
    ) -> List[ExplorationTrajectory]:
        """
        Execute batched environment exploration.

        Follow a pattern similar to MUSEEngine._step_wise_batch_rollout:
        parallel environment initialization -> repeated batched inference -> parallel environment interaction.

        Args:
            task_ids: Environment task IDs to explore (starting points for exploration)
            agent: MUSEAgent instance (its vLLM performs inference)
        Returns:
            List[ExplorationTrajectory]: Exploration trajectories
        """
        if getattr(self, "_async_explorer", None) is not None:
            if getattr(self, "_async_runner", None) is None:
                raise RuntimeError("async explorer is configured without a runner")
            return self._async_runner(
                self._async_explorer.explore_batch_async(
                    task_ids,
                    coverage_anchors=coverage_anchors,
                )
            )

        batch_size = len(task_ids)
        if (
            coverage_anchors is not None
            and len(coverage_anchors) != batch_size
        ):
            raise ValueError("coverage_anchors must align with task_ids")
        aligned_anchors = (
            list(coverage_anchors)
            if coverage_anchors is not None
            else [None] * batch_size
        )

        logger.info(f"[Explorer] Starting batch exploration for {batch_size} tasks, max_steps={self.max_explore_steps}")

        # =====================================================================
        # Phase 1: Initialize environments in parallel
        # =====================================================================
        # init_futures = {
        #     pool.submit(self._safe_init_env, tid): i
        #     for i, tid in enumerate(task_ids)
        # }
        init_futures = self.env_manager.batch_env_init(task_ids)

        # init_futures = {future:i for i, future in enumerate(init_futures)}

        # init_results: List[Optional[Dict]] = [None] * batch_size
        # for future in as_completed(init_futures):
        #     idx = init_futures[future]
        #     try:
        #         init_results[idx] = future.result(timeout=60)
        #     except Exception as e:
        #         logger.error(f"[Explorer] Init failed for task {task_ids[idx]}: {e}")
        #         init_results[idx] = None
        try:
            init_results = [f.result(timeout=60) for f in init_futures]
        except Exception as e:
            logger.error(f"Critical Error during Batch Init: {e}")
            init_results = [{"instance_id": None, "error": str(e)} for _ in task_ids]

        # Initialize state tracking
        instance_ids: List[Optional[str]] = []
        trajectories: List[ExplorationTrajectory] = []
        conversations: List[List[Dict[str, str]]] = []
        active_mask: List[bool] = []

        for i, res in enumerate(init_results):
            # Align with oracle IDs: retain the caller-provided seed ID without stripping/normalizing to avoid mismatches with Task.task_id
            seed_task_id = str(task_ids[i])
            traj = ExplorationTrajectory(task_id=seed_task_id)
            anchor = aligned_anchors[i]
            if anchor is not None:
                traj.metadata.update(
                    {
                        "coverage_anchor_name": anchor.name,
                        "coverage_anchor_domain": anchor.domain,
                        "coverage_anchor_schedule_index": (
                            anchor.schedule_index
                        ),
                        "coverage_anchor_observed": False,
                        "observed_business_domains": [],
                        "anchor_reminder_emitted": False,
                    }
                )

            if res and res.get("instance_id"):
                instance_ids.append(res["instance_id"])
                active_mask.append(True)

                # Initialize dialogue context: exploration system prompt + optional initial environment state
                # conv = [{"role": "system", "content": self.exploration_system_prompt}]
                # =========================================================================
                # [Core fix] Merge system messages and sanitize unexpected roles
                # =========================================================================
                # 1. Base exploration system prompt
                system_contents = [self.exploration_system_prompt]
                seen_sys = {self.exploration_system_prompt}


                env_state = res.get("state", [])


                if isinstance(env_state, list):
                    for msg in env_state:
                        if isinstance(msg, dict) and "content" in msg:
                            # Do not inject the original seed-task query by default
                            if (not self.include_seed_query_in_exploration) and msg.get("role") == "user":
                                continue
                            content = msg.get("content", "").strip()
                            seen_sys.add(content)
                            system_contents.append(content)
                            traj.add_step(msg)

                elif isinstance(env_state, dict):
                    if self.include_seed_query_in_exploration or env_state.get("role") != "user":
                        content = env_state.get("content", "").strip()
                        seen_sys.add(content)
                        system_contents.append(content)
                        traj.add_step(env_state)

                # Append a user instruction after the environment system prompt to discourage focusing solely on the example app (e.g., Spotify)
                conv = [{"role": "system", "content": "\n\n---\n\n".join(system_contents)}]
                conv.append({
                    "role": "user",
                    "content": build_exploration_bootstrap(self.env_type),
                })
                anchor_instruction = build_exploration_anchor_instruction(
                    anchor,
                    prefer_cross_app_dependency=(
                        self.coverage_config.prefer_cross_app_dependency
                    ),
                    allow_single_app_fallback=(
                        self.coverage_config.allow_single_app_fallback
                    ),
                )
                if anchor_instruction:
                    conv.append(
                        {"role": "user", "content": anchor_instruction}
                    )

                # Provide a task-independent user kickoff prompt so the model does not inherit the seed query
                if not conv or conv[-1].get("role") != "user":
                    conv.append({"role": "user", "content": "Begin free exploration. Do NOT try to solve any specific user task."})

                conversations.append(conv)
            else:
                instance_ids.append(None)
                active_mask.append(False)
                conversations.append([])
                traj.metadata["error"] = "Init failed"

            trajectories.append(traj)

        if not any(active_mask):
            logger.warning(f"[Explorer] All environments failed to initialize.")
            return trajectories

        # Record the starting index of exploration steps so summarization excludes environment-provided seed solutions and avoids simply restating seed tasks
        for i in range(len(trajectories)):
            if active_mask[i]:
                trajectories[i].metadata["exploration_start_step_index"] = len(trajectories[i].steps)

        # =====================================================================
        # Phase 2: Interaction loop
        # =====================================================================
        from vllm import SamplingParams

        explore_sampling_params = SamplingParams(
            temperature=self.explore_temperature,
            max_tokens=self.config.get("agent", {}).get("max_tokens", 2048),
            stop=["USER:", "\nUSER", "USER", "\nUSER:"],
        )


        for step in range(self.max_explore_steps):
            active_indices = [i for i, m in enumerate(active_mask) if m]
            if not active_indices:
                break

            if step + 1 == self.coverage_config.anchor_reminder_step:
                for idx in active_indices:
                    anchor = aligned_anchors[idx]
                    if anchor is None:
                        continue
                    metadata = trajectories[idx].metadata
                    if (
                        metadata.get("coverage_anchor_observed")
                        or metadata.get("anchor_reminder_emitted")
                    ):
                        continue
                    reminder = {
                        "role": "user",
                        "content": (
                            "Return to the primary coverage anchor "
                            f"{anchor.name}. Obtain a real successful "
                            f"`apis.{anchor.domain}.*` business call, then "
                            "seek a grounded cross-app data or control "
                            "dependency. Do not count documentation or "
                            "authentication, and do not force an unrelated "
                            "application."
                        ),
                    }
                    conversations[idx].append(reminder)
                    trajectories[idx].add_step(reminder)
                    metadata["anchor_reminder_emitted"] = True

            # ------ A. Prepare data for concurrent tasks ------
            batch_messages = []
            valid_indices = []  # Record global_idx for each request in this batch

            for idx in active_indices:
                # Pass the current environment history as a messages list
                batch_messages.append(conversations[idx])
                valid_indices.append(idx)

            if not valid_indices:
                break

            # ------ B. Call safe agent batch inference ------

            try:
                generated_texts = batch_inference_fn(batch_messages, sampling_params=explore_sampling_params)
            except Exception as e:
                self.logger.error(f"[Explorer] LLM generation failed: {e}")
                break


            # for idx in active_indices:
            #     try:
            #         prompt_str = agent.tokenizer.apply_chat_template(
            #             conversations[idx],
            #             tokenize=False,
            #             add_generation_prompt=True,
            #         )
            #         token_ids = agent.tokenizer.encode(prompt_str)
            #         if len(token_ids) > max_input_len:
            #             token_ids = token_ids[-max_input_len:]
            #         batch_token_ids.append(token_ids)
            #         valid_indices.append(idx)
            #     except Exception as e:
            #         logger.error(f"[Explorer] Tokenization failed for task {task_ids[idx]}: {e}")
            #         active_mask[idx] = False

            # if not valid_indices:
            #     break

            # try:
            #     outputs = agent.llm.generate(
            #         prompt_token_ids=batch_token_ids,
            #         sampling_params=explore_sampling_params,
            #         use_tqdm=False,
            #     )
            #     generated_texts = [o.outputs[0].text for o in outputs]
            # except Exception as e:
            #     logger.error(f"[Explorer] vLLM generation failed at step {step}: {e}")
            #     break

            # ------ C. Parallel environment interaction ------
            step_futures = {}
            for local_idx, global_idx in enumerate(valid_indices):
                text = generated_texts[local_idx]
                action = {"role": "assistant", "content": text}

                # Update dialogue and trajectory
                conversations[global_idx].append(action)
                trajectories[global_idx].add_step(action)

                business_domains = self._extract_business_domains(text)
                if business_domains:
                    metadata = trajectories[global_idx].metadata
                    observed = set(
                        metadata.get("observed_business_domains", [])
                    )
                    observed.update(business_domains)
                    metadata["observed_business_domains"] = sorted(observed)
                    anchor = aligned_anchors[global_idx]
                    if (
                        anchor is not None
                        and anchor.domain in business_domains
                    ):
                        metadata["coverage_anchor_observed"] = True

                if (
                    str(self.env_type).strip().lower() == "appworld"
                    and self._is_forbidden_exploration_action(text)
                ):
                    feedback = {
                        "role": "user",
                        "content": (
                            "Blocked during free exploration: do not call "
                            "apis.supervisor.show_active_task(), because it "
                            "reveals the hidden seed task. Continue by exploring "
                            "business APIs without reading the active task."
                        ),
                    }
                    conversations[global_idx].append(feedback)
                    trajectories[global_idx].add_step(feedback)
                    blocked_count = int(
                        trajectories[global_idx].metadata.get(
                            "blocked_show_active_task_count",
                            0,
                        )
                    )
                    trajectories[global_idx].metadata[
                        "blocked_show_active_task_count"
                    ] = blocked_count + 1
                    logger.warning(
                        f'[Explorer] Blocked show_active_task during free exploration for seed {task_ids[global_idx]}',
                    )
                    continue

                # Submit the environment interaction
                iid = instance_ids[global_idx]
                # future = pool.submit(self._safe_step_env, iid, action)
                future = self.env_manager.submit_step(iid, action)
                step_futures[future] = global_idx

            # ------ D. Collect environment feedback ------
            for future in as_completed(step_futures):
                global_idx = step_futures[future]
                try:
                    res = future.result(timeout=120)
                    obs = res.get("state", [])
                    is_done = res.get("is_terminated", False)

                    # Update dialogue and trajectory
                    if isinstance(obs, list):
                        for msg in obs:
                            if isinstance(msg, dict) and "content" in msg:
                                conversations[global_idx].append(msg)
                                trajectories[global_idx].add_step(msg)
                    elif isinstance(obs, dict):
                        conversations[global_idx].append(obs)
                        trajectories[global_idx].add_step(obs)

                    if is_done:
                        active_mask[global_idx] = False

                except Exception as e:
                    logger.error(f"[Explorer] Step failed for {task_ids[global_idx]}: {e}")
                    active_mask[global_idx] = False

            logger.debug(f"[Explorer] Step {step + 1}/{self.max_explore_steps}, active: {sum(active_mask)}/{batch_size}")

        # =====================================================================
        # Phase 3: Cleanup
        # =====================================================================
        for i, iid in enumerate(instance_ids):
            if iid:
                # try:
                #     pool.submit(self.env_client.release_instance, iid)
                # except Exception:
                #     pass
                self.env_manager.submit_release(iid)

        # Statistics
        valid_count = sum(1 for t in trajectories if t.num_agent_steps > 0)
        logger.info(
            f"[Explorer] Exploration complete. "
            f"{valid_count}/{batch_size} trajectories with agent steps."
        )

        return trajectories
