"""
Task summarizer (Summarizer)
========================

Derive new training tasks from agent exploration trajectories.
An LLM analyzes trajectory content to abstract requests that real users might make.

Core workflow:
    1. Convert ExplorationTrajectory into readable text
    2. Build the summarization prompt with EnvProfile task preferences
    3. Invoke the LLM to generate a structured task list
    4. Parse and validate the output format
"""

import asyncio
import json
import re
from typing import List, Dict, Optional, Callable, Any
from loguru import logger
from vllm import SamplingParams

from muse.supervision_generator.env_profile import EnvProfile
from muse.supervision_generator.explorer import ExplorationTrajectory
from muse.supervision_generator.prompts import build_summarize_system_prompt, build_summarize_user_prompt
from muse.supervision_generator.objective_retrieval import ORACLE_REF_META_KEY, TaskObjectiveRetrieval
from muse.supervision_generator.workflow_evidence import SuccessfulWorkflowExtractor
from muse.legacy.schema.task import Task, TaskObjective


class Summarizer:
    """
    Task summarizer.

    Extract synthetic training tasks from exploration trajectories.

    Args:
        env_profile: Environment description configuration
        env_type: Environment type identifier
        config: Global configuration dictionary
    """

    def __init__(
        self,
        env_profile: Optional[EnvProfile] = None,
        env_type: str = "appworld",
        config: Optional[Dict] = None,
    ):
        self.env_profile = env_profile or EnvProfile()
        self.env_type = env_type
        self.config = config or {}

        q_cfg = self.config.get("supervision_generator", {})
        self.min_confidence: float = q_cfg.get("min_confidence", 0.6)
        self.max_tasks_per_trajectory: int = q_cfg.get("max_tasks_per_trajectory", 10)
        self.summarize_temperature: float = q_cfg.get("summarize_temperature", 0.7)
        self.trajectory_max_chars: int = q_cfg.get("trajectory_max_chars", 8000)
        # AgentEvolver-style grounding: the generated reference solution must
        # cite APIs that were actually demonstrated by the source trajectory.
        # This remains opt-in so existing configs keep their legacy behavior.
        self.require_grounded_reference: bool = bool(
            q_cfg.get("require_grounded_reference", False)
        )
        self.min_grounded_source_apis: int = max(
            1, int(q_cfg.get("min_grounded_source_apis", 1))
        )
        # Mask the first few user messages before summarization to avoid exposing the seed query
        self.mask_trajectory_user_steps: int = q_cfg.get("mask_trajectory_user_steps", 2)
        # Summarize exploration-loop steps only, excluding environment-provided seed solutions to avoid pure seed-task restatements with zero diversity
        self.use_only_exploration_steps_for_summary: bool = q_cfg.get("use_only_exploration_steps_for_summary", True)
        self.quality_profile: str = str(q_cfg.get("quality_profile", "") or "")
        self.require_successful_workflow_evidence: bool = (
            self.quality_profile == "structural_appworld"
        )
        self.workflow_extractor = (
            SuccessfulWorkflowExtractor()
            if self.env_type == "appworld"
            and self.require_successful_workflow_evidence
            else None
        )
        self.structural_difficulty_instruction = (
            self._structural_difficulty_instruction(
                q_cfg.get("structural_difficulty", {})
            )
        )
        self.last_summary_stats: Dict[str, Any] = {
            "parsed_candidate_count": 0,
            "grounding_rejected_count": 0,
            "grounded_accepted_count": 0,
            "no_successful_business_workflow_count": 0,
        }

    def build_successful_workflow_evidence(
        self,
        trajectory: ExplorationTrajectory,
    ):
        """Build the exact successful evidence used by the quality profile."""
        if self.workflow_extractor is None:
            return None
        steps_to_use = trajectory.steps
        if self.use_only_exploration_steps_for_summary:
            exploration_start = trajectory.metadata.get(
                "exploration_start_step_index"
            )
            if (
                exploration_start is not None
                and 0 <= int(exploration_start) < len(trajectory.steps)
            ):
                steps_to_use = trajectory.steps[int(exploration_start) :]
        return self.workflow_extractor.extract(steps_to_use)

    @staticmethod
    def _coverage_anchor_section(
        trajectory: ExplorationTrajectory,
        evidence,
    ) -> str:
        anchor_domain = str(
            trajectory.metadata.get("coverage_anchor_domain", "")
        ).strip()
        if not anchor_domain:
            return ""

        anchor_name = str(
            trajectory.metadata.get("coverage_anchor_name", anchor_domain)
        ).strip()
        successful_domains = (
            sorted(str(domain) for domain in evidence.business_domains)
            if evidence is not None
            else []
        )
        successful_edges = (
            [
                [str(producer), str(consumer)]
                for producer, consumer in evidence.dependency_edges
            ]
            if evidence is not None
            else []
        )
        anchor_successful = anchor_domain in successful_domains
        trajectory.metadata["successful_business_domains"] = (
            successful_domains
        )
        trajectory.metadata["successful_dependency_edges"] = (
            successful_edges
        )
        trajectory.metadata["coverage_anchor_successful"] = (
            anchor_successful
        )

        lines = [
            "## Coverage Anchor",
            f"- Primary anchor: {anchor_name} ({anchor_domain})",
            (
                "- Anchor observed during exploration: "
                + str(
                    bool(
                        trajectory.metadata.get(
                            "coverage_anchor_observed",
                            False,
                        )
                    )
                ).lower()
            ),
            (
                "- Anchor has verified successful business evidence: "
                + str(anchor_successful).lower()
            ),
        ]
        if successful_edges:
            lines.append(
                "- Verified dependency edges: "
                + ", ".join(
                    f"{producer} -> {consumer}"
                    for producer, consumer in successful_edges
                )
            )
        if anchor_successful:
            lines.append(
                "When possible, strongly prefer a grounded candidate that preserves the "
                "anchor and a verified cross-app dependency when the "
                "successful evidence supports one."
            )
        else:
            lines.append(
                "The anchor lacks verified successful evidence. This is a "
                "soft coverage preference: generate from other grounded "
                "successful business evidence rather than inventing or "
                "forcing the anchor."
            )
        return "\n".join(lines)

    def summarize_batch(
        self,
        trajectories: List[ExplorationTrajectory],
        batch_inference_fn: Callable,
        old_objectives: Optional[List[TaskObjective]] = None,
        retrieval: Optional[TaskObjectiveRetrieval] = None,
        progress: Any = None,
    ) -> List[TaskObjective]:
        """Temporary compatibility entry until SG Manager becomes async."""

        class Inference:
            async def generate(
                _self,
                messages,
                sampling_params=None,
                **options,
            ):
                outputs = batch_inference_fn(
                    [messages],
                    sampling_params=sampling_params,
                    **options,
                )
                return outputs[0] if outputs else ""

        return asyncio.run(
            self.async_summarize_batch(
                trajectories,
                inference=Inference(),
                old_objectives=old_objectives,
                retrieval=retrieval,
                progress=progress,
            )
        )

    async def async_summarize_batch(
        self,
        trajectories: List[ExplorationTrajectory],
        inference,
        old_objectives: Optional[List[TaskObjective]] = None,
        retrieval: Optional[TaskObjectiveRetrieval] = None,
        progress: Any = None,
    ) -> List[TaskObjective]:
        """
        Batch summarization: derive synthetic tasks from multiple exploration trajectories in MUSE format (query, ground_truth, confidence).
        Avoid duplicates with global old_objectives or retrieval of generated objectives by source_task_id, matching AgentEvolver.
        """
        if self.env_type != "appworld":
            raise NotImplementedError(
                "Supervision Generation summarization is not implemented for "
                f"env_type={self.env_type!r}"
            )
        self.last_summary_stats = {
            "parsed_candidate_count": 0,
            "grounding_rejected_count": 0,
            "grounded_accepted_count": 0,
            "no_successful_business_workflow_count": 0,
        }
        if not trajectories:
            logger.warning(f"[Summarizer] No trajectories to summarize.")
            return []

        # Filter trajectories without valid interactions
        valid_trajectories = [
            t for t in trajectories if t.num_agent_steps > 0
        ]
        if not valid_trajectories:
            logger.warning(f"[Summarizer] No valid trajectories (all empty).")
            return []

        logger.info(f"[Summarizer] Summarizing {len(valid_trajectories)} trajectories...")
        if self.use_only_exploration_steps_for_summary:
            logger.info(f"[Summarizer] Using only exploration-loop steps (excluding env seed-task solution) for diversity.")

        # Build task preference descriptions
        task_pref_instruction = self.env_profile.get_task_preference_instruction()

        # Prepare batched inference
        summarize_sampling_params = SamplingParams(
            temperature=self.summarize_temperature,
            max_tokens=self.config.get("agent", {}).get("max_tokens", 2048),
        )

        all_task_objectives: List[TaskObjective] = []
        task_counter = 0
        grounding_rejected_count = 0
        parsed_candidate_count = 0
        grounded_accepted_count = 0
        no_successful_business_workflow_count = 0
        # Submit every logical summary request independently; vLLM's async
        # scheduler owns continuous batching.
        batch_size = len(valid_trajectories)

        # Process in batches; when retrieval is supplied, inject previously generated objectives by seed, matching AgentEvolver
        for start in range(0, len(valid_trajectories), batch_size):
            chunk_trajs = valid_trajectories[start : start + batch_size]
            len_before_chunk = len(all_task_objectives)

            prepared: List[Dict[str, Any]] = []
            for local_i, traj in enumerate(chunk_trajs):
                if retrieval is not None:
                    old_for_seed = retrieval.retrieve_objectives(traj.task_id)
                    old_queries = []
                    for obj in old_for_seed:
                        q = (obj.task.query or obj.objective or "").strip()
                        if not q:
                            continue
                        if (obj.task.metadata or {}).get(ORACLE_REF_META_KEY):
                            q = f"[Oracle training task] {q}"
                        old_queries.append(q)
                    old_objectives_text = "\n".join(f"- {q}" for q in old_queries[:80])
                else:
                    old_queries = [
                        (obj.task.query or obj.objective or "").strip()
                        for obj in (old_objectives or []) + all_task_objectives
                        if (obj.task.query or obj.objective or "").strip()
                    ]
                    old_objectives_text = "\n".join(f"- {q}" for q in old_queries[:100])
                try:
                    evidence = None
                    if self.workflow_extractor is not None:
                        evidence = (
                            self.build_successful_workflow_evidence(traj)
                        )
                        if not evidence.has_business_workflow:
                            no_successful_business_workflow_count += 1
                            logger.debug(
                                "[Summarizer] Skip trajectory "
                                f"{start + local_i}: no verified successful "
                                "business workflow"
                            )
                            continue
                        traj_text = evidence.to_prompt_text()[
                            : self.trajectory_max_chars
                        ]
                    else:
                        traj_text = traj.to_text(
                            max_chars=self.trajectory_max_chars,
                            mask_first_user_steps=self.mask_trajectory_user_steps,
                            use_only_exploration_steps=self.use_only_exploration_steps_for_summary,
                        )
                    coverage_anchor_section = self._coverage_anchor_section(
                        traj,
                        evidence,
                    )
                    # Apply the full system prompt (rules + EnvProfile) and user prompt (trajectory + closing instructions) so summarization follows trajectory-domain preservation rules
                    system_prompt = build_summarize_system_prompt(
                        task_pref_instruction,
                        max_tasks_per_trajectory=self.max_tasks_per_trajectory,
                        structural_difficulty_instruction=(
                            self.structural_difficulty_instruction
                        ),
                    )
                    user_prompt = build_summarize_user_prompt(
                        trajectory_text=traj_text,
                        old_objectives_text=old_objectives_text,
                        coverage_anchor_section=coverage_anchor_section,
                    )
                    messages = [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ]
                    if start == 0 and local_i == 0:
                        logger.info(
                            f"[Summarizer] First trajectory prompt lengths: system={len(system_prompt)}, user={len(user_prompt)} "
                            f"(ensure system contains full rules + EnvProfile)"
                        )
                    prepared.append(
                        {
                            "traj_idx": start + local_i,
                            "messages": messages,
                        }
                    )
                    prepared[-1]["observed_apis"] = (
                        list(evidence.observed_apis)
                        if evidence is not None
                        else self._extract_api_calls(traj_text)
                    )
                except Exception as e:
                    logger.error(f"[Summarizer] Failed to prepare prompt for trajectory {start + local_i}: {e}")

            if not prepared:
                if progress is not None:
                    progress.update(len(chunk_trajs))
                continue

            if progress is not None and len(prepared) < len(chunk_trajs):
                progress.update(len(chunk_trajs) - len(prepared))

            async def summarize_one(local_i, item):
                try:
                    output = await inference.generate(
                        item["messages"],
                        sampling_params=summarize_sampling_params,
                        enable_thinking=False,
                    )
                    return local_i, str(output or "")
                except Exception as error:
                    logger.error(
                        f"[Summarizer] vLLM generation failed for "
                        f"trajectory {item['traj_idx']}: {error}"
                    )
                    return local_i, ""

            pending = [
                asyncio.create_task(summarize_one(local_i, item))
                for local_i, item in enumerate(prepared)
            ]
            chunk_outputs = [""] * len(prepared)
            try:
                for completed in asyncio.as_completed(pending):
                    local_i, out_text = await completed
                    chunk_outputs[local_i] = out_text
                    if progress is not None:
                        progress.update(1)
            finally:
                for task in pending:
                    if not task.done():
                        task.cancel()
                if pending:
                    await asyncio.gather(*pending, return_exceptions=True)

            for local_i, out_text in enumerate(chunk_outputs):
                traj_idx = prepared[local_i]["traj_idx"]
                source_trajectory = valid_trajectories[traj_idx]
                source_task_id = source_trajectory.task_id
                observed_apis = set(prepared[local_i].get("observed_apis", []))
                parsed_tasks = self._parse_tasks_from_response(out_text)
                parsed_candidate_count += len(parsed_tasks)
                logger.debug(
                    f"[Summarizer] Trajectory {traj_idx} (source: {source_task_id}): parsed {len(parsed_tasks)} tasks"
                )

                accepted_for_trajectory = 0
                for task_data in parsed_tasks:
                    query_text = (task_data.get("query") or "").strip()
                    if not query_text:
                        continue
                    confidence = task_data.get("confidence", 0.0)
                    if confidence < self.min_confidence:
                        continue
                    ground_truth = task_data.get("ground_truth")
                    source_apis = self._normalize_api_list(task_data.get("source_apis"))
                    difficulty_features = self._normalize_difficulty_features(
                        task_data.get("difficulty_features")
                    )
                    if not source_apis:
                        source_apis = self._extract_api_calls(ground_truth or "")

                    grounding_error = self._get_grounding_error(
                        source_apis=source_apis,
                        ground_truth=ground_truth or "",
                        observed_apis=observed_apis,
                    )
                    if grounding_error:
                        grounding_rejected_count += 1
                        logger.debug(
                            f"[Summarizer] Rejected ungrounded task from {source_task_id}: "
                            f"{grounding_error}; query={query_text[:160]!r}"
                        )
                        continue

                    synthetic_task_id = f"synth_{source_task_id}_{task_counter}"
                    task = Task(
                        task_id=synthetic_task_id,
                        env_type=self.env_type,
                        open_query=True,
                        query=query_text,
                        ground_truth=ground_truth,
                        evaluator="env",
                        metadata={
                            "is_synthetic": True,
                            "source_task_id": source_task_id,
                            "confidence": confidence,
                            "source_apis": source_apis,
                            "observed_apis": sorted(observed_apis),
                            "difficulty_features": difficulty_features,
                            **(
                                {
                                    "coverage_anchor_name": (
                                        source_trajectory.metadata.get(
                                            "coverage_anchor_name"
                                        )
                                    ),
                                    "coverage_anchor_domain": (
                                        source_trajectory.metadata.get(
                                            "coverage_anchor_domain"
                                        )
                                    ),
                                    "coverage_anchor_schedule_index": (
                                        source_trajectory.metadata.get(
                                            "coverage_anchor_schedule_index"
                                        )
                                    ),
                                    "coverage_anchor_observed": bool(
                                        source_trajectory.metadata.get(
                                            "coverage_anchor_observed",
                                            False,
                                        )
                                    ),
                                    "coverage_anchor_successful": bool(
                                        source_trajectory.metadata.get(
                                            "coverage_anchor_successful",
                                            False,
                                        )
                                    ),
                                    "successful_business_domains": list(
                                        source_trajectory.metadata.get(
                                            "successful_business_domains",
                                            [],
                                        )
                                    ),
                                    "successful_dependency_edges": list(
                                        source_trajectory.metadata.get(
                                            "successful_dependency_edges",
                                            [],
                                        )
                                    ),
                                }
                                if source_trajectory.metadata.get(
                                    "coverage_anchor_domain"
                                )
                                else {}
                            ),
                        },
                    )
                    task_objective = TaskObjective(task=task, confidence=confidence)
                    all_task_objectives.append(task_objective)
                    task_counter += 1
                    grounded_accepted_count += 1
                    accepted_for_trajectory += 1
                    if accepted_for_trajectory >= self.max_tasks_per_trajectory:
                        break
            # Update retrieval after this chunk for the next chunk, matching AgentEvolver's per-batch add
            if retrieval is not None:
                for obj in all_task_objectives[len_before_chunk:]:
                    retrieval.add_objective(obj)

        logger.info(
            f"[Summarizer] Generated {len(all_task_objectives)} synthetic tasks "
            f"from {len(valid_trajectories)} trajectories "
            f"(min_confidence={self.min_confidence}, "
            f"grounding_rejected={grounding_rejected_count})"
        )

        self.last_summary_stats = {
            "parsed_candidate_count": parsed_candidate_count,
            "grounding_rejected_count": grounding_rejected_count,
            "grounded_accepted_count": grounded_accepted_count,
            "no_successful_business_workflow_count": (
                no_successful_business_workflow_count
            ),
        }

        return all_task_objectives

    @staticmethod
    def _extract_api_calls(text: str) -> List[str]:
        """Return unique AppWorld API names in first-seen order."""
        seen = set()
        result = []
        for api_name in re.findall(
            r"\bapis\.[A-Za-z_][A-Za-z0-9_]*\.[A-Za-z_][A-Za-z0-9_]*\b",
            text or "",
        ):
            if api_name not in seen:
                seen.add(api_name)
                result.append(api_name)
        return result

    @staticmethod
    def _normalize_api_list(value: Any) -> List[str]:
        if isinstance(value, str):
            value = [value]
        if not isinstance(value, list):
            return []
        seen = set()
        normalized = []
        for item in value:
            match = re.fullmatch(
                r"apis\.[A-Za-z_][A-Za-z0-9_]*\.[A-Za-z_][A-Za-z0-9_]*",
                str(item).strip(),
            )
            if match and match.group(0) not in seen:
                seen.add(match.group(0))
                normalized.append(match.group(0))
        return normalized

    @staticmethod
    def _normalize_difficulty_features(value: Any) -> Dict[str, Any]:
        if not isinstance(value, dict):
            return {}

        normalized: Dict[str, Any] = {}
        structural_level = str(value.get("structural_level", "")).strip().lower()
        if structural_level in {"medium", "hard", "very_hard"}:
            normalized["structural_level"] = structural_level

        for key in (
            "meaningful_actions",
            "data_dependencies",
            "control_dependencies",
        ):
            item = value.get(key)
            if isinstance(item, int) and not isinstance(item, bool) and item >= 0:
                normalized[key] = item

        for key in ("has_state_verification", "has_set_reasoning"):
            item = value.get(key)
            if isinstance(item, bool):
                normalized[key] = item

        raw_domains = value.get("business_domains")
        if isinstance(raw_domains, list):
            seen = set()
            domains = []
            for item in raw_domains:
                domain = str(item).strip().lower()
                if domain and domain not in seen:
                    seen.add(domain)
                    domains.append(domain)
            normalized["business_domains"] = domains
        return normalized

    @staticmethod
    def _structural_difficulty_instruction(value: Any) -> str:
        if value is None:
            return ""
        if not isinstance(value, dict):
            raise ValueError(
                "supervision_generator.structural_difficulty must be a mapping"
            )
        if not value.get("enabled", False):
            return ""
        distribution = value.get("distribution", {})
        if not isinstance(distribution, dict):
            raise ValueError(
                "supervision_generator.structural_difficulty.distribution must be a mapping"
            )
        expected = ("medium", "hard", "very_hard")
        ratios = {}
        for name in expected:
            ratio = distribution.get(name)
            if (
                isinstance(ratio, bool)
                or not isinstance(ratio, (int, float))
                or ratio < 0
            ):
                raise ValueError(
                    "structural difficulty ratios must be non-negative numbers"
                )
            ratios[name] = float(ratio)
        if abs(sum(ratios.values()) - 1.0) > 1e-9:
            raise ValueError(
                "structural difficulty distribution must sum to 1.0"
            )
        preference_labels = {
            "prefer_dynamic_selection": (
                "dynamic selection: derive target objects from runtime "
                "business results instead of hardcoding IDs or positions"
            ),
            "prefer_set_reasoning": (
                "set reasoning: use grounded filtering, intersection, "
                "difference, deduplication, sorting, top-k, or aggregation"
            ),
            "prefer_conditional_actions": (
                "conditional actions: mutate only the objects whose runtime "
                "state satisfies the user condition"
            ),
            "prefer_cross_app_dataflow": (
                "cross-app dataflow: make an App A result determine an App B "
                "argument or control decision"
            ),
            "prefer_state_verification": (
                "state verification: re-read and check the user-visible "
                "result after mutation"
            ),
        }
        enabled_preferences = []
        for key, description in preference_labels.items():
            configured = value.get(key, False)
            if not isinstance(configured, bool):
                raise ValueError(
                    f"supervision_generator.structural_difficulty.{key} must be a boolean"
                )
            if configured:
                enabled_preferences.append(description)

        instruction = (
            "\nConfigured one-shot candidate mix (soft targets; trajectory "
            "evidence always wins):\n"
            f"- medium: {ratios['medium']:.0%}\n"
            f"- hard: {ratios['hard']:.0%}\n"
            f"- very_hard: {ratios['very_hard']:.0%}"
        )
        if enabled_preferences:
            instruction += (
                "\nConfigured structural soft preferences (never hard "
                "acceptance requirements):\n- "
                + "\n- ".join(enabled_preferences)
            )
        return instruction

    def _get_grounding_error(
        self,
        source_apis: List[str],
        ground_truth: str,
        observed_apis: set,
    ) -> Optional[str]:
        """Validate generated API provenance against the exploration trace."""
        if not self.require_grounded_reference:
            return None
        if len(source_apis) < self.min_grounded_source_apis:
            return (
                f"source_apis has {len(source_apis)} item(s), expected at least "
                f"{self.min_grounded_source_apis}"
            )

        referenced_apis = set(source_apis) | set(self._extract_api_calls(ground_truth))
        unobserved = sorted(referenced_apis - observed_apis)
        if unobserved:
            return f"APIs absent from source trajectory: {unobserved}"
        return None

    @staticmethod
    def _parse_tasks_from_response(response_text: str) -> List[Dict]:
        """Parse tasks from an LLM response, supporting only the MUSE JSON array format (query, ground_truth, confidence)."""
        text = response_text.strip()

        json_blocks = re.findall(r"```(?:json)?\s*\n?(.*?)\n?\s*```", text, re.DOTALL)
        for block in json_blocks:
            parsed = Summarizer._try_parse_json_array(block.strip())
            if parsed:
                return parsed
        parsed = Summarizer._try_parse_json_array(text)
        if parsed:
            return parsed
        bracket_match = re.search(r"\[.*\]", text, re.DOTALL)
        if bracket_match:
            parsed = Summarizer._try_parse_json_array(bracket_match.group())
            if parsed:
                return parsed

        logger.warning(
            f"[Summarizer] Failed to parse tasks from response (length={len(text)}). First 200 chars: {text[:200]}"
        )
        return []

    @staticmethod
    def _try_parse_json_array(text: str) -> Optional[List[Dict]]:
        """Parse a JSON array whose items require query and optionally ground_truth and confidence."""
        try:
            data = json.loads(text)
            if not isinstance(data, list):
                return None
            valid_items = []
            for item in data:
                if isinstance(item, dict) and item.get("query"):
                    valid_items.append({
                        "query": str(item.get("query", "")),
                        "ground_truth": str(item.get("ground_truth", "")),
                        "source_apis": item.get("source_apis", []),
                        "difficulty_features": item.get(
                            "difficulty_features",
                            {},
                        ),
                        "confidence": float(item.get("confidence", 0.5)),
                    })
            return valid_items if valid_items else None
        except (json.JSONDecodeError, ValueError, TypeError):
            return None
