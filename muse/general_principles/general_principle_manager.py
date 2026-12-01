import logging
import copy
import hashlib
import json
import math
import os
import threading
from collections import OrderedDict
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace
from typing import List, Dict, Any, Tuple, Optional, Callable, Mapping, Collection
import torch
from muse.experience.experience_manager import ExperienceManager
from loguru import logger
import time, uuid
import asyncio
import re
from vllm import SamplingParams
from muse.general_principles.principle_distillation import (
    build_principle_retrieval_text,
    build_principle_distillation_messages,
    build_principle_repair_messages,
    normalize_principle_payload,
    normalize_principle_text,
    parse_principle_distillation_json,
    validate_principle_distillation_payload,
)
from muse.general_principles.config import (
    with_resolved_general_principles,
)
class GeneralPrincipleManager:
    def __init__(
        self,
        config: Dict,
        agent_async_inference_fn: Optional[Callable] = None,
        agent_async_batch_inference_fn: Optional[Callable] = None,
    ):
        """
        System Prompt Manager: Manages the "Cortex" (Static Principles) of the agent.
        It handles the promotion of high-value experiences from experience into general principles.

        Args:
            config: Config dict.
            agent_async_inference_fn: Awaitable Agent inference function.
        """
        # self.logger = logging.getLogger("GeneralPrincipleManager")
        self.logger = logger
        self.config = with_resolved_general_principles(config)
        self.agent_async_inference_fn = agent_async_inference_fn
        self.agent_async_batch_inference_fn = agent_async_batch_inference_fn

        # [Data Ownership] Principles are now managed here
        # self.principles: List[str] = []
        # Current:  [{"text": "...", "source_task_id": "task_123", "score": 1.0}, ...]
        self.principles: List[Dict] = []

        self.principle_embeddings: Optional[torch.Tensor] = None
        self.selection_revision = 0
        self.dirty_revision = 0
        self.last_saved_revision = -1
        self._last_saved_path: Optional[str] = None

        # Thresholds for promotion
        principle_cfg = self.config.get('general_principles', {})
        self.score_threshold = principle_cfg.get('score_threshold', 0.75)
        self.freq_threshold = principle_cfg.get('freq_threshold', 0.1)
        self.deduplicate_threshold = principle_cfg.get('deduplicate_threshold', 0.85)
        self.distillation_mode = str(
            principle_cfg.get('distillation_mode', 'structured')
        ).strip().lower()
        if self.distillation_mode != "structured":
            raise ValueError(
                "general_principles.distillation_mode must be 'structured'"
            )
        self.distill_max_tokens = int(principle_cfg.get('distill_max_tokens', 1024))
        self.distill_repair_attempts = min(
            1,
            max(0, int(principle_cfg.get('distill_repair_attempts', 1))),
        )
        self.hard_min_words = int(principle_cfg.get('hard_min_words', 12))
        self.hard_max_words = int(principle_cfg.get('hard_max_words', 90))
        self.applicability_judge_temperature = float(
            principle_cfg.get('applicability_judge_temperature', 0.0)
        )
        self.applicability_judge_max_tokens = int(
            principle_cfg.get('applicability_judge_max_tokens', 256)
        )
        self.applicability_judge_disable_thinking = bool(
            principle_cfg.get('applicability_judge_disable_thinking', True)
        )
        self.applicability_judge_repair_attempts = min(
            1,
            max(
                0,
                int(principle_cfg.get('applicability_judge_repair_attempts', 1)),
            ),
        )
        self.runtime_applicability_enabled = bool(
            principle_cfg.get("runtime_applicability_enabled", False)
        )
        self.runtime_applicability_min_confidence = float(
            principle_cfg.get("runtime_applicability_min_confidence", 0.7)
        )
        self.runtime_applicability_cache_max_entries = max(
            1,
            int(
                principle_cfg.get(
                    "runtime_applicability_cache_max_entries",
                    2048,
                )
            ),
        )
        self._runtime_applicability_cache: OrderedDict[
            str, Dict[str, Dict[str, Any]]
        ] = OrderedDict()
        self._runtime_applicability_inflight: Dict[str, Future] = {}
        self._runtime_applicability_lock = threading.Lock()
        self._runtime_applicability_epoch = 0
        self.last_distillation_report = self._empty_distillation_report()
        self._pending_candidate_embeddings: Dict[str, torch.Tensor] = {}

        default_capacity = (
            4
            if str(principle_cfg.get("deployment_mode", "unified_retrieval")).lower()
            == "global_policy"
            else 20
        )
        self.max_capacity = int(principle_cfg.get('max_capacity', default_capacity))
        if principle_cfg.get("verification_mode") == "applicable_only":
            self.logger.info(
                "[Principle config] effective="
                f"{json.dumps(principle_cfg, ensure_ascii=False, sort_keys=True)}"
            )

    def _mark_selection_dirty(self) -> None:
        self.selection_revision += 1
        self.dirty_revision += 1

    def clear_runtime_applicability_cache(self) -> None:
        with self._runtime_applicability_lock:
            self._runtime_applicability_cache.clear()
            self._runtime_applicability_epoch += 1

    @staticmethod
    def _empty_distillation_report() -> Dict[str, Any]:
        return {
            "source_count": 0,
            "proposed_count": 0,
            "quality_rejected_count": 0,
            "not_generalizable_count": 0,
            "deduplicated_count": 0,
            "training_source_rejected_count": 0,
            "training_support_rejected_count": 0,
            "records": [],
        }

    def offload_to_cpu(self):
        if hasattr(self, "principle_embeddings") and self.principle_embeddings is not None:
            self.principle_embeddings = self.principle_embeddings.to("cpu")

    def reload_to_gpu(self):
        if hasattr(self, "principle_embeddings") and self.principle_embeddings is not None:
            self.principle_embeddings = self.principle_embeddings.to(self.device)


    def get_principles(self) -> List[Dict]:
        """Interface for Agent to retrieve current principles."""
        return self.principles

    def get_active_principles(self) -> List[Dict]:
        """Return deployable Principles; legacy rows without state stay active."""
        active = [
            principle
            for principle in self.principles
            if principle.get("deployment_state", "active") == "active"
        ]
        return sorted(
            active,
            key=lambda item: (
                -float(item.get("score", 0.0) or 0.0),
                str(item.get("principle_id", "")),
            ),
        )

    @staticmethod
    def _repair_json_string_control_chars(text: str) -> str:
        """Escape only bare JSON control characters occurring inside strings."""
        repaired = []
        in_string = False
        escaped = False
        replacements = {"\n": "\\n", "\r": "\\r", "\t": "\\t"}
        for char in text:
            if in_string and char in replacements:
                repaired.append(replacements[char])
                escaped = False
                continue
            repaired.append(char)
            if escaped:
                escaped = False
            elif char == "\\" and in_string:
                escaped = True
            elif char == '"':
                in_string = not in_string
        return "".join(repaired)

    @staticmethod
    def _parse_applicability_judgment(raw_output: Any) -> Dict[str, Any]:
        text = str(raw_output or "").strip()
        candidates = [text]
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if match and match.group(0) != text:
            candidates.append(match.group(0))
        payload = None
        parse_repaired = False
        for candidate in candidates:
            try:
                parsed = json.loads(candidate)
            except (json.JSONDecodeError, TypeError, ValueError):
                repaired_candidate = (
                    GeneralPrincipleManager._repair_json_string_control_chars(
                        candidate
                    )
                )
                if repaired_candidate == candidate:
                    continue
                try:
                    parsed = json.loads(repaired_candidate)
                except (json.JSONDecodeError, TypeError, ValueError):
                    continue
                parse_repaired = True
            if isinstance(parsed, dict):
                payload = parsed
                break
        required_keys = {"applicable", "confidence", "task_family", "reason"}
        if (
            payload is None
            or not required_keys.issubset(payload)
            or not isinstance(payload.get("applicable"), bool)
            or not isinstance(payload.get("task_family"), str)
            or not str(payload.get("task_family", "")).strip()
            or not isinstance(payload.get("reason"), str)
        ):
            return {
                "valid": False,
                "applicable": False,
                "confidence": 0.0,
                "task_family": "",
                "reason": "invalid_structured_output",
                "raw_output": text,
                "parse_repaired": parse_repaired,
            }
        try:
            confidence = float(payload["confidence"])
        except (TypeError, ValueError):
            confidence = float("nan")
        if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
            return {
                "valid": False,
                "applicable": False,
                "confidence": 0.0,
                "task_family": "",
                "reason": "invalid_structured_output",
                "raw_output": text,
                "parse_repaired": parse_repaired,
            }
        return {
            "valid": True,
            "applicable": bool(payload["applicable"]),
            "confidence": confidence,
            "task_family": str(payload.get("task_family", "")).strip(),
            "reason": str(payload.get("reason", "")).strip(),
            "raw_output": text,
            "parse_repaired": parse_repaired,
        }

    async def _run_applicability_batch(
        self,
        messages: List[List[Dict[str, str]]],
        sampling_params: SamplingParams,
    ) -> List[Any]:
        if not messages:
            return []
        if self.agent_async_batch_inference_fn is not None:
            return list(
                await self.agent_async_batch_inference_fn(
                    messages,
                    sampling_params=sampling_params,
                    remove_thinking=True,
                    enable_thinking=not self.applicability_judge_disable_thinking,
                )
            )
        if self.agent_async_inference_fn is not None:
            return list(
                await asyncio.gather(
                    *[
                        self.agent_async_inference_fn(
                            item,
                            sampling_params=sampling_params,
                            remove_thinking=True,
                            enable_thinking=not self.applicability_judge_disable_thinking,
                        )
                        for item in messages
                    ],
                    return_exceptions=True,
                )
            )
        return [RuntimeError("applicability inference is not configured")] * len(
            messages
        )

    async def judge_principle_applicability(
        self,
        principle: Dict[str, Any],
        tasks: List[Any],
    ) -> Dict[str, Dict[str, Any]]:
        """Judge Trigger applicability only; environment A/B remains decisive."""
        if not tasks:
            return {}
        trigger = str(principle.get("trigger") or principle.get("text") or "").strip()
        messages = []
        for task in tasks:
            query = str(getattr(task, "query", "") or "").strip()
            messages.append(
                [
                    {
                        "role": "system",
                        "content": (
                            "You are a strict applicability classifier. Decide only whether "
                            "the Principle trigger is satisfied by the task. Do not judge whether "
                            "the Principle is useful and do not solve the task. Output exactly one "
                            "JSON object with keys applicable (boolean), confidence (0 to 1), "
                            "task_family (a short reusable objective category), and reason "
                            "(short string)."
                        ),
                    },
                    {
                        "role": "user",
                        "content": (
                            f"Trigger: {trigger}\nTask: {query}\nReturn JSON only."
                        ),
                    },
                ]
            )
        sampling_params = SamplingParams(
            temperature=self.applicability_judge_temperature,
            top_p=1.0,
            max_tokens=self.applicability_judge_max_tokens,
            stop=["<|im_end|>"],
        )
        try:
            outputs = await self._run_applicability_batch(messages, sampling_params)
        except Exception as error:
            self.logger.error(
                f"[PrincipleApplicabilityJudgeError] {error}",
                exc_info=True,
            )
            outputs = [error] * len(tasks)

        parsed_outputs: List[Dict[str, Any]] = []
        for index, task in enumerate(tasks):
            output = outputs[index] if index < len(outputs) else ""
            parsed = self._parse_applicability_judgment(
                "" if isinstance(output, Exception) else output
            )
            if isinstance(output, Exception):
                parsed["reason"] = f"generation_error:{type(output).__name__}"
            parsed["primary_raw_output"] = parsed["raw_output"]
            parsed["repair_attempted"] = False
            parsed["repair_raw_output"] = ""
            parsed_outputs.append(parsed)

        invalid_indices = [
            index for index, parsed in enumerate(parsed_outputs) if not parsed["valid"]
        ]
        if invalid_indices and self.applicability_judge_repair_attempts:
            repair_messages = []
            for index in invalid_indices:
                query = str(getattr(tasks[index], "query", "") or "").strip()
                repair_messages.append(
                    [
                        messages[index][0],
                        {
                            "role": "user",
                            "content": (
                                f"Trigger: {trigger}\nTask: {query}\n"
                                "Your previous output was invalid:\n"
                                f"{parsed_outputs[index]['primary_raw_output'][-2000:]}\n"
                                "Return one corrected JSON object only."
                            ),
                        },
                    ]
                )
            try:
                repair_outputs = await self._run_applicability_batch(
                    repair_messages,
                    sampling_params,
                )
            except Exception as error:
                self.logger.error(
                    f"[PrincipleApplicabilityRepairError] {error}",
                    exc_info=True,
                )
                repair_outputs = [error] * len(invalid_indices)
            for retry_offset, index in enumerate(invalid_indices):
                output = (
                    repair_outputs[retry_offset]
                    if retry_offset < len(repair_outputs)
                    else RuntimeError("repair inference returned fewer outputs")
                )
                repaired = self._parse_applicability_judgment(
                    "" if isinstance(output, Exception) else output
                )
                repaired["primary_raw_output"] = parsed_outputs[index][
                    "primary_raw_output"
                ]
                repaired["repair_attempted"] = True
                repaired["repair_raw_output"] = repaired["raw_output"]
                if isinstance(output, Exception):
                    repaired["reason"] = (
                        f"generation_error:{type(output).__name__}"
                    )
                parsed_outputs[index] = repaired

        judgments: Dict[str, Dict[str, Any]] = {}
        for task, parsed in zip(tasks, parsed_outputs):
            judgments[str(getattr(task, "task_id", ""))] = parsed
        return judgments

    @staticmethod
    def _runtime_applicability_cache_key(
        query: str,
        principles: List[Dict[str, Any]],
        epoch: int,
    ) -> str:
        principle_scope = sorted(
            (
                str(item.get("principle_id", "")),
                str(item.get("trigger") or item.get("text") or "").strip(),
            )
            for item in principles
        )
        payload = json.dumps(
            {
                "query": str(query or "").strip(),
                "principles": principle_scope,
                "epoch": int(epoch),
            },
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    async def judge_runtime_principles(
        self,
        query: str,
        principles: List[Dict[str, Any]],
    ) -> Dict[str, Dict[str, Any]]:
        """Judge active Principle triggers for one runtime query with caching."""
        normalized = [
            item
            for item in principles
            if isinstance(item, dict)
            and str(item.get("principle_id", "")).strip()
        ]
        query = str(query or "").strip()
        if not self.runtime_applicability_enabled or not query or not normalized:
            return {}

        creator = False
        with self._runtime_applicability_lock:
            cache_epoch = self._runtime_applicability_epoch
            cache_key = self._runtime_applicability_cache_key(
                query,
                normalized,
                cache_epoch,
            )
            cached = self._runtime_applicability_cache.pop(cache_key, None)
            if cached is not None:
                self._runtime_applicability_cache[cache_key] = cached
                return copy.deepcopy(cached)
            pending = self._runtime_applicability_inflight.get(cache_key)
            if pending is None:
                pending = Future()
                self._runtime_applicability_inflight[cache_key] = pending
                creator = True

        if not creator:
            return copy.deepcopy(
                await asyncio.shield(asyncio.wrap_future(pending))
            )

        runtime_task = SimpleNamespace(
            task_id="runtime_query",
            query=query,
        )
        try:
            per_principle = await asyncio.gather(
                *[
                    self.judge_principle_applicability(item, [runtime_task])
                    for item in normalized
                ],
                return_exceptions=True,
            )
            judgments: Dict[str, Dict[str, Any]] = {}
            for principle, output in zip(normalized, per_principle):
                principle_id = str(principle["principle_id"])
                if isinstance(output, Exception):
                    judgments[principle_id] = {
                        "valid": False,
                        "applicable": False,
                        "confidence": 0.0,
                        "task_family": "",
                        "reason": f"generation_error:{type(output).__name__}",
                    }
                    continue
                judgments[principle_id] = copy.deepcopy(
                    output.get("runtime_query")
                    or {
                        "valid": False,
                        "applicable": False,
                        "confidence": 0.0,
                        "task_family": "",
                        "reason": "missing_runtime_judgment",
                    }
                )
        except asyncio.CancelledError:
            cancelled = {
                str(item["principle_id"]): {
                    "valid": False,
                    "applicable": False,
                    "confidence": 0.0,
                    "task_family": "",
                    "reason": "runtime_gate_cancelled",
                }
                for item in normalized
            }
            with self._runtime_applicability_lock:
                self._runtime_applicability_inflight.pop(cache_key, None)
            if not pending.done():
                pending.set_result(cancelled)
            raise
        except Exception as error:
            self.logger.error(
                f"[RuntimePrincipleApplicabilityError] {error}",
                exc_info=True,
            )
            judgments = {
                str(item["principle_id"]): {
                    "valid": False,
                    "applicable": False,
                    "confidence": 0.0,
                    "task_family": "",
                    "reason": f"runtime_gate_error:{type(error).__name__}",
                }
                for item in normalized
            }

        stored = copy.deepcopy(judgments)
        with self._runtime_applicability_lock:
            if cache_epoch == self._runtime_applicability_epoch:
                self._runtime_applicability_cache[cache_key] = stored
                self._runtime_applicability_cache.move_to_end(cache_key)
                while (
                    len(self._runtime_applicability_cache)
                    > self.runtime_applicability_cache_max_entries
                ):
                    self._runtime_applicability_cache.popitem(last=False)
            self._runtime_applicability_inflight.pop(cache_key, None)
        if not pending.done():
            pending.set_result(stored)
        return copy.deepcopy(stored)



    # =========================================================================
    # Phase 1: Propose Candidates (distill without committing).
    # =========================================================================
    async def propose_new_principles(
        self,
        experience_manager: ExperienceManager,
        training_usage_contexts_by_experience: Optional[
            Mapping[str, List[Dict[str, str]]]
        ] = None,
        training_task_ids: Optional[Collection[str]] = None,
    ) -> List[Dict]:
        """
        [Phase 1: Propose]
        Scans the Experience Bank for high-value items, distills them into Principles,
        and performs semantic deduplication. Returns a list of candidates.
        """
        self.last_distillation_report = self._empty_distillation_report()
        self._pending_candidate_embeddings = {}
        if not experience_manager or not experience_manager.experiences:
            return []

        training_support_required = (
            training_usage_contexts_by_experience is not None
        )
        training_source_required = training_task_ids is not None
        training_task_ids = {
            str(task_id) for task_id in (training_task_ids or ())
        }
        training_usage_contexts_by_experience = (
            training_usage_contexts_by_experience or {}
        )

        experiences = experience_manager.experiences
        self.device = experience_manager.main_device
        embed_model = experience_manager.embed_model

        self.logger.info(f"Scanning {len(experiences)} experiences for principle promotion...")

        # --- 1. Filter High-Value Memories ---
        candidate_indices = []
        for i, experience in enumerate(experiences):
            experience_id = str(experience.get("experience_id") or "")
            base_eligible = (
                experience.get("utility_status", "active") != "quarantined"
                and experience.get("promotion_state") != "shadowed"
                and experience.get('score', 0.0) >= self.score_threshold
                and experience.get('frequency', 0) >= self.freq_threshold
            )
            if not base_eligible:
                continue
            if (
                training_source_required
                and str(experience.get("source_task_id") or "")
                not in training_task_ids
            ):
                self.last_distillation_report[
                    "training_source_rejected_count"
                ] += 1
                continue
            if (
                training_support_required
                and not training_usage_contexts_by_experience.get(experience_id)
            ):
                self.last_distillation_report[
                    "training_support_rejected_count"
                ] += 1
                continue
            candidate_indices.append(i)

        self.last_distillation_report["source_count"] = len(candidate_indices)
        if not candidate_indices:
            return []

        # Prepare a Principle-only embedding cache.  Source Experience embeddings
        # are intentionally not compared with distilled Principle embeddings.
        if self.principles and (self.principle_embeddings is None):
            with torch.no_grad():
                self.principle_embeddings = embed_model.encode(
                    [p['text'] for p in self.principles], convert_to_tensor=True, show_progress_bar=False, normalize_embeddings=True
                ).to(self.device)
        elif self.principle_embeddings is not None:
            self.principle_embeddings = self.principle_embeddings.to(self.device)

        proposed_candidates = []
        temp_principle_embs = self.principle_embeddings

        candidate_experiences = [experiences[index] for index in candidate_indices]
        distilled_items = await self._distill_experiences(
            candidate_experiences,
            training_usage_contexts_by_experience,
        )
        valid_items = [
            (experience, distilled)
            for experience, distilled in zip(candidate_experiences, distilled_items)
            if distilled is not None
        ]
        if not valid_items:
            return []
        with torch.no_grad():
            candidate_embeddings = embed_model.encode(
                [distilled["text"] for _experience, distilled in valid_items],
                convert_to_tensor=True,
                show_progress_bar=False,
                normalize_embeddings=True,
            ).to(self.device)
        if candidate_embeddings.dim() == 1:
            candidate_embeddings = candidate_embeddings.unsqueeze(0)

        record_by_experience_id = {
            record.get("source_experience_id"): record
            for record in self.last_distillation_report["records"]
        }
        for (experience, distilled), new_p_emb in zip(
            valid_items, candidate_embeddings
        ):
            principle_text = distilled["text"]
            training_contexts = list(
                training_usage_contexts_by_experience.get(
                    str(experience.get("experience_id") or ""),
                    [],
                )
            )
            training_support_task_ids = list(
                dict.fromkeys(
                    str(item.get("task_id") or "")
                    for item in training_contexts
                    if str(item.get("task_id") or "")
                )
            )
            training_support_families = {
                str(item.get("task_family") or "")
                for item in training_contexts
                if str(item.get("task_family") or "")
            }

            distillation_record = record_by_experience_id.get(
                experience.get("experience_id")
            )
            if distillation_record is None:
                raise RuntimeError("missing Principle distillation record")

            max_sim = None
            if temp_principle_embs is not None:
                with torch.no_grad():
                    sim_scores = torch.sum(temp_principle_embs * new_p_emb, dim=1)
                    max_sim = torch.max(sim_scores).item()

            if max_sim is not None and max_sim > self.deduplicate_threshold:
                distillation_record["status"] = "deduplicated"
                distillation_record["max_similarity"] = float(max_sim)
                self.last_distillation_report["deduplicated_count"] += 1
                continue

            cand = {
                "principle_id": uuid.uuid4().hex,
                **distilled,
                "source_task_id": experience.get('source_task_id', "unknown"),
                "source_experience_id": experience.get('experience_id'),
                "source_experience_score": float(
                    experience.get("score", 0.0) or 0.0
                ),
                "source_experience_frequency": float(
                    experience.get("frequency", 0.0) or 0.0
                ),
                "training_support_task_ids": training_support_task_ids,
                "training_support_family_count": len(training_support_families),
                "score": 0.0,
                "time_created": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
            proposed_candidates.append(cand)
            self._pending_candidate_embeddings[cand["principle_id"]] = (
                new_p_emb.detach().clone()
            )
            distillation_record["status"] = "proposed"
            distillation_record["principle_id"] = cand["principle_id"]
            distillation_record["max_similarity"] = max_sim
            self.last_distillation_report["proposed_count"] += 1
            self.logger.info(f"[Propose Principle] Distilled from Experience: {principle_text}")

            if temp_principle_embs is None:
                temp_principle_embs = new_p_emb.unsqueeze(0)
            else:
                temp_principle_embs = torch.cat(
                    [temp_principle_embs, new_p_emb.unsqueeze(0)],
                    dim=0,
                )

        return proposed_candidates

    async def _distill_experiences(
        self,
        experience_items: List[Dict],
        training_usage_contexts_by_experience: Mapping[
            str, List[Dict[str, str]]
        ],
    ) -> List[Optional[Dict[str, str]]]:
        """Batch primary generation and the bounded repair round."""
        if not experience_items or not (
            self.agent_async_batch_inference_fn
            or self.agent_async_inference_fn
        ):
            return [None] * len(experience_items)

        records = []
        for experience_item in experience_items:
            training_contexts = list(
                training_usage_contexts_by_experience.get(
                    str(experience_item.get("experience_id") or ""),
                    [],
                )
            )
            record = {
                "source_experience_id": experience_item.get("experience_id"),
                "source_task_id": experience_item.get("source_task_id", "unknown"),
                "status": "pending",
                "attempts": [],
                "final_payload": None,
                "final_text": None,
                "principle_id": None,
                "max_similarity": None,
                "training_support_task_ids": list(
                    dict.fromkeys(
                        str(item.get("task_id") or "")
                        for item in training_contexts
                        if str(item.get("task_id") or "")
                    )
                ),
                "training_support_family_count": len(
                    {
                        str(item.get("task_family") or "")
                        for item in training_contexts
                        if str(item.get("task_family") or "")
                    }
                ),
            }
            records.append(record)
            self.last_distillation_report["records"].append(record)

        sampling_params = SamplingParams(
            temperature=0.0,
            top_p=1.0,
            max_tokens=self.distill_max_tokens,
            stop=["<|im_end|>"],
        )
        results: List[Optional[Dict[str, str]]] = [None] * len(experience_items)
        pending = [
            {
                "index": index,
                "prior_output": "",
                "prior_errors": [],
            }
            for index in range(len(experience_items))
        ]
        max_attempts = 1 + max(0, self.distill_repair_attempts)

        for attempt_index in range(max_attempts):
            if not pending:
                break
            batch_messages = []
            for item in pending:
                experience_item = experience_items[item["index"]]
                training_contexts = training_usage_contexts_by_experience.get(
                    str(experience_item.get("experience_id") or ""),
                    [],
                )
                batch_messages.append(
                    build_principle_distillation_messages(
                        experience_item,
                        training_usage_contexts=training_contexts,
                    )
                    if attempt_index == 0
                    else build_principle_repair_messages(
                        experience_item,
                        item["prior_output"],
                        item["prior_errors"],
                        training_usage_contexts=training_contexts,
                    )
                )
            try:
                if self.agent_async_batch_inference_fn is not None:
                    outputs = list(
                        await self.agent_async_batch_inference_fn(
                            batch_messages,
                            sampling_params=sampling_params,
                            enable_thinking=False,
                        )
                    )
                elif self.agent_async_inference_fn is not None:
                    outputs = list(await asyncio.gather(*[
                        self.agent_async_inference_fn(
                            messages,
                            sampling_params=sampling_params,
                            enable_thinking=False,
                        )
                        for messages in batch_messages
                    ], return_exceptions=True))
                else:
                    raise RuntimeError("async Agent inference is not configured")
            except Exception as exc:
                self.logger.error(
                    f"[PrincipleDistillGenerationError] {exc}",
                    exc_info=True,
                )
                outputs = [exc] * len(pending)
            if len(outputs) < len(pending):
                outputs.extend(
                    RuntimeError("batch inference returned fewer outputs")
                    for _ in range(len(pending) - len(outputs))
                )

            retry = []
            for item, output in zip(pending, outputs):
                index = item["index"]
                record = records[index]
                raw_output = "" if isinstance(output, Exception) else str(output).strip()
                if isinstance(output, Exception):
                    payload = None
                    errors = ["generation_error"]
                else:
                    payload, parse_errors = parse_principle_distillation_json(raw_output)
                    validation_errors = (
                        validate_principle_distillation_payload(
                            payload,
                            hard_min_words=self.hard_min_words,
                            hard_max_words=self.hard_max_words,
                        )
                        if payload is not None
                        else []
                    )
                    errors = parse_errors + validation_errors
                record["attempts"].append({
                    "attempt_index": attempt_index,
                    "kind": "primary" if attempt_index == 0 else "repair",
                    "raw_output": raw_output,
                    "raw_char_count": len(raw_output),
                    "parsed_payload": payload,
                    "errors": errors,
                })

                if errors == ["model_marked_not_generalizable"]:
                    record["status"] = "not_generalizable"
                    record["final_payload"] = payload
                    self.last_distillation_report["not_generalizable_count"] += 1
                    continue
                if not errors and payload is not None:
                    normalized = normalize_principle_payload(
                        payload,
                        distillation_version=self.distillation_mode,
                    )
                    record["status"] = "quality_passed"
                    record["final_payload"] = normalized
                    record["final_text"] = normalized["text"]
                    results[index] = normalized
                    continue
                if attempt_index + 1 < max_attempts:
                    retry.append({
                        "index": index,
                        "prior_output": raw_output,
                        "prior_errors": errors or ["invalid_output"],
                    })
                else:
                    record["status"] = "quality_rejected"
                    self.last_distillation_report["quality_rejected_count"] += 1
            pending = retry

        return results

    # =========================================================================
    # Phase 2: Commit (store after successful validation).
    # =========================================================================
    def _link_promoted_experience(
        self,
        experience_manager: ExperienceManager,
        source_experience_id: str | None,
        principle_id: str | None,
    ) -> None:
        """Retain a promoted Experience and record its reversible Principle link."""
        if not source_experience_id or not principle_id:
            return
        for experience in experience_manager.experiences:
            if experience.get('experience_id') != source_experience_id:
                continue
            experience['promoted_to_principle_id'] = principle_id
            experience['promotion_state'] = 'shadowed'
            self.logger.info(
                f"🔗 [Promotion] Experience {source_experience_id} retained as fallback "
                f"for Principle {principle_id}."
            )
            return

    def commit_principle(
        self,
        principle_item: Dict,
        experience_manager: ExperienceManager,
        initial_score: float = 1.0,
        validation_record: Optional[Dict[str, Any]] = None,
    ):
        """
        [Phase 2: Commit] Store after passing A/B validation, retaining source Experience as fallback.
        """
        # Keep transient distillation diagnostics out of the long-lived bank.
        stored_principle = {
            "principle_id": principle_item.get("principle_id") or uuid.uuid4().hex,
            "text": principle_item["text"],
            "trigger": principle_item.get("trigger", ""),
            "action": principle_item.get("action", ""),
            "guard": principle_item.get("guard", ""),
            "retrieval_text": principle_item.get("retrieval_text")
            or build_principle_retrieval_text(
                principle_item.get("trigger", ""),
                principle_item["text"],
            ),
            "distillation_version": principle_item.get(
                "distillation_version",
                "legacy",
            ),
            "source_task_id": principle_item.get("source_task_id", "unknown"),
            "source_experience_id": principle_item.get("source_experience_id"),
            "training_support_task_ids": list(
                principle_item.get("training_support_task_ids") or []
            ),
            "training_support_family_count": int(
                principle_item.get("training_support_family_count", 0) or 0
            ),
            "created_at_evolve_iteration": principle_item.get(
                "created_at_evolve_iteration"
            ),
            "score": initial_score,
            "deployment_state": "active",
            "validation_summary": copy.deepcopy(validation_record or {}),
            "time_created": principle_item.get("time_created")
            or principle_item.get("created_at")
            or time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        self.principles.append(stored_principle)
        self._mark_selection_dirty()

        # 2. Update the Principle vector space.
        embed_model = experience_manager.embed_model
        with torch.no_grad():
            new_p_emb = self._pending_candidate_embeddings.pop(
                stored_principle["principle_id"],
                None,
            )
            if new_p_emb is None:
                new_p_emb = embed_model.encode(
                    stored_principle['text'], convert_to_tensor=True, show_progress_bar=False, normalize_embeddings=True
                ).to(self.device)
            else:
                new_p_emb = new_p_emb.to(self.device)

            if self.principle_embeddings is None:
                self.principle_embeddings = new_p_emb.unsqueeze(0)
            else:
                self.principle_embeddings = torch.cat([self.principle_embeddings, new_p_emb.unsqueeze(0)], dim=0)

        # 3. Retain original experiences for retrieval fallback, recording only reversible promotion links.
        source_experience_id = stored_principle.get('source_experience_id')
        principle_id = stored_principle.get('principle_id')
        self._link_promoted_experience(
            experience_manager,
            source_experience_id,
            principle_id,
        )

        # 4. Apply the capacity limit.
        self._enforce_capacity_limit()
        self.logger.info(f"⚖️ [Committed] Principle Added | Init Utility: {initial_score:.2f} | {stored_principle['text'][:50]}...")



    def deprecate_principles_by_source(self, mastered_task_ids: List[str], decay_factor: float = 0.5):
        """
        [Pruning - Soft Decay]
        After Engine confirms that tasks are internalized (Mastered),
        reduce the scores of Principles derived from those tasks.

        Combined with _enforce_capacity_limit:
        Lower-scoring Principles sink in the ranking and are removed first when the count exceeds capacity.

        Args:
            mastered_task_ids: List of internalized task IDs.
            decay_factor: Decay multiplier (e.g. 0.5 halves the score).
        """
        if not self.principles: return

        target_ids = set(mastered_task_ids)
        affected_count = 0

        for p in self.principles:
            # Check provenance.
            source = p.get('source_task_id', None)

            # Decay only Principles explicitly derived from these mastered tasks.
            if source and source in target_ids:
                old_score = p.get('score', 1.0)

                # Apply decay.
                new_score = old_score * decay_factor
                p['score'] = new_score

                affected_count += 1

        if affected_count > 0:
            self._mark_selection_dirty()
            self.logger.info(f"📉 [Pruning] Soft-decayed {affected_count} principles derived from {len(mastered_task_ids)} mastered tasks.")
            # Embeddings depend on unchanged text, so no embedding update is needed here.
            # Score changes affect only the ranking in _enforce_capacity_limit.

    def _enforce_capacity_limit(self):
        """
        [Replacement Strategy]
        If the Principle count exceeds capacity, retain the top-K by utility score.
        Rebuild principle_embeddings by slicing to keep the data aligned.
        """
        # Read the configured capacity limit.
        current_len = len(self.principles)

        if current_len <= self.max_capacity:
            return

        # 1. Determine retained indices (Keep Indices).
        # Track original indices to update embeddings consistently.
        # Build (original_index, item) tuples.
        indexed_principles = list(enumerate(self.principles))

        # Sort by descending score (High Score First).
        # Sort keys: score, created_at. Tie handling can prefer newer or older items by policy; here it defaults to lexicographic order.
        indexed_principles.sort(key=lambda x: (x[1].get('score', 0.0), x[1].get('created_at', '')), reverse=True)

        # Take the first self.max_capacity items as the retained elite.
        kept_items = indexed_principles[:self.max_capacity]

        # Extract retained original indices.
        # kept_items is ordered by descending score.
        keep_indices = [x[0] for x in kept_items]

        # 2. Update self.principles.
        # Rebuild the list directly from kept_items.
        # self.principles is now ordered by descending score.
        self.principles = [x[1] for x in kept_items]
        self._mark_selection_dirty()

        removed_count = current_len - len(self.principles)
        min_score = self.principles[-1].get('score', 0.0) if self.principles else 0.0
        self.logger.info(f"🔄 [Capacity] Enforced limit {self.max_capacity}. Pruned {removed_count} principles. Lowest retained score: {min_score:.2f}")

        # 3. Rebuild self.principle_embeddings through synchronized slicing.
        if self.principle_embeddings is not None:
            device = self.principle_embeddings.device

            # Reorder with index_select.
            # keep_indices aligns one-to-one with the new self.principles order.
            # This keeps list[i] aligned with tensor[i].
            indices_tensor = torch.tensor(keep_indices, device=device)
            self.principle_embeddings = torch.index_select(self.principle_embeddings, 0, indices_tensor)

    def save(self, save_dir: str):
        """Persist principles to disk."""
        save_key = str(Path(save_dir).resolve())
        if (
            self.last_saved_revision == self.dirty_revision
            and self._last_saved_path == save_key
        ):
            return False
        os.makedirs(save_dir, exist_ok=True)
        path = os.path.join(save_dir, 'general_principles.json')
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(self.principles, f, indent=2, ensure_ascii=False)
        self.logger.info(f"Saved {len(self.principles)} principles to {path}")
        self.last_saved_revision = self.dirty_revision
        self._last_saved_path = save_key
        return True

    def load(self, load_dir: str):
        """Load principles from disk."""
        path = os.path.join(load_dir, 'general_principles.json')
        if os.path.exists(path):
            with open(path, 'r', encoding='utf-8') as f:
                loaded = json.load(f)
            self.principles = []
            for item in loaded:
                if isinstance(item, dict):
                    principle = dict(item)
                else:
                    principle = {"text": normalize_principle_text(item)}
                text = normalize_principle_text(principle.get("text", ""))
                trigger = normalize_principle_text(principle.get("trigger", ""))
                principle["text"] = text
                principle.setdefault("trigger", trigger)
                principle.setdefault("action", "")
                principle.setdefault("guard", "")
                principle.setdefault(
                    "retrieval_text",
                    build_principle_retrieval_text(trigger, text),
                )
                principle.setdefault("distillation_version", "legacy")
                self.principles.append(principle)
            self.principle_embeddings = None
            self._mark_selection_dirty()
            self.logger.info(f"Loaded {len(self.principles)} principles from {path}")
