"""
Symbolic Context Manager - Clean symbolic context asset management.

Responsibilities:
1. Dynamic mode: perform RAG retrieval, MMR deduplication, and toolset formatting, assembling LLM context.
2. Static mode: accept a single explicitly injected asset for controlled validation and assemble context regardless of thresholds.
3. Tool injection (Two-stage Expansion): dynamically inject called API source code before sending actions to the environment.
4. Dynamic correction (JIT Retrieval): retrieve relevant memories on environment errors and assemble hints.
5. Stateless design: pass dependencies through function arguments without circular references to the Agent or managers.
"""
from __future__ import annotations

import copy
from dataclasses import replace
from typing import Any, Callable, Dict, List, Optional, Tuple, TypeAlias, Union

from loguru import logger

from muse.legacy.schema.task import Task
from muse.general_principles.config import with_resolved_general_principles
from transformers import Qwen2Tokenizer
import re
import torch
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer
    from muse.experience import ExperienceManager
    from muse.general_principles import GeneralPrincipleManager
    from muse.functional_toolset import FunctionalToolsetManager
    from muse.functional_toolset.functional_toolset_manager import ToolFunction
import hashlib

from muse.symbolic_integration.models import (
    DynamicPromptResult,
    RagCandidate,
    RagDrop,
    RagTrace,
)
from muse.symbolic_integration.packing import pack_complete_blocks
from muse.symbolic_integration.selector import refill_candidates, select_candidates
from muse.symbolic_integration.retrieval import retrieve_experiences_and_tools
from muse.symbolic_integration.provenance import (
    SymbolicProvenancePolicy,
    provenance_candidate_filter,
)
from muse.type_contracts import EnvironmentStateRef, JsonValue
from muse.optional_components import component_enabled, SYMBOLIC_SECTIONS


SymbolicValue: TypeAlias = Union[
    Any,
    JsonValue,
    Task,
    "ToolFunction",
    RagCandidate,
    torch.Tensor,
]
SymbolicRecord: TypeAlias = Dict[str, SymbolicValue]
_PROVENANCE_OBSERVATION_REASONS = (
    "same_source",
    "same_root",
    "lineage_only",
    "same_round",
)


def _provenance_observation_metadata(records):
    observed = {reason: set() for reason in _PROVENANCE_OBSERVATION_REASONS}
    for asset_type, asset_id, reasons in records:
        key = f"{asset_type}:{asset_id}"
        for reason in reasons:
            if reason in observed:
                observed[reason].add(key)
    serialized = {
        reason: sorted(asset_ids)
        for reason, asset_ids in observed.items()
    }
    return {
        "provenance_observations": serialized,
        "provenance_observation_counts": {
            reason: len(asset_ids)
            for reason, asset_ids in serialized.items()
        },
    }




class SymbolicIntegrationManager:
    """
    Responsibilities:
    - Read context_manager.rag_injection configuration.
    - Unified MMR selection, RAG message formatting, and principle-experience deduplication.
    - Build retrieval blocks at task initialization, including legacy block concatenation.
    - JIT retrieval and error-observation heuristics.
    """

    def __init__(
        self,
        config: SymbolicRecord,
        tokenizer: Qwen2Tokenizer,
        **kwargs
    ):
        self.config = with_resolved_general_principles(config)
        self._tokenizer = tokenizer
        self.logger = logger

        self._TOOL_CALL_RE = re.compile(r"\b(tool_\w+)\s*\(")

        self._nli_pipeline = None
        self._nli_pipeline_load_failed = False

    @staticmethod
    def _experience_deployment_quality(experience: Dict[str, Any]) -> float:
        """Down-weight efficiency-only A/B evidence without discarding it."""
        quality = float(experience.get("score", 0.0))
        metadata = (
            experience.get("metadata")
            if isinstance(experience.get("metadata"), dict)
            else {}
        )
        static_ab = (
            metadata.get("static_ab")
            if isinstance(metadata.get("static_ab"), dict)
            else {}
        )
        if static_ab.get("acceptance_basis") == "efficiency_only":
            return 0.5 * quality
        return quality

    @staticmethod
    def _tool_rag_candidate_text(name: str, tool: ToolFunction) -> str:
        """Use the structured retrieval document; retain a legacy fallback."""
        retrieval_text = (getattr(tool, "retrieval_text", None) or "").strip()
        if retrieval_text:
            return retrieval_text
        desc = getattr(tool, "description", "") or ""
        params = getattr(tool, "parameters", None) or []
        sig = f"{name}({', '.join(params)})" if params else f"{name}(...)"
        wt = (getattr(tool, "when_to_use", None) or "").strip()
        if wt:
            return f"Scenario: {wt}\nTool: {sig}\nDescription: {desc}".strip()
        return f"{sig} - {desc}".strip()

    # ------------------------------------------------------------------
    # Config & tokens
    # ------------------------------------------------------------------

    @staticmethod
    def _config_value_with_legacy_alias(
        values: Dict[str, Any],
        canonical_key: str,
        legacy_key: str,
        default: Any,
    ) -> Any:
        """Resolve one renamed RAG key without silently hiding conflicts."""
        has_canonical = canonical_key in values
        has_legacy = legacy_key in values
        if (
            has_canonical
            and has_legacy
            and values[canonical_key] != values[legacy_key]
        ):
            raise ValueError(
                "conflicting RAG config values for "
                f"{canonical_key!r} and legacy alias {legacy_key!r}"
            )
        if has_canonical:
            return values[canonical_key]
        if has_legacy:
            return values[legacy_key]
        return default

    def get_rag_injection_config(self) -> SymbolicRecord:
        """Read principles/experiences/tools count limits and the total character budget from config."""
        ctx = self.config.get("context_manager", {})
        inj = ctx.get("rag_injection", {})
        principle_cfg = (self.config.get("general_principles") or {})
        synthetic_task_cfg = inj.get("synthetic_tasks", {}) or {}
        if not isinstance(synthetic_task_cfg, dict):
            raise ValueError("rag_injection.synthetic_tasks must be a mapping")
        result = {
            "enabled": inj.get("enabled", any(component_enabled(self.config, name) for name in SYMBOLIC_SECTIONS)),
            "place_near_query": inj.get("place_near_query", True),
            "mmr_lambda": inj.get("mmr_lambda", 0.85),
            "max_total_items": inj.get("max_total_items", 5),
            "max_rag_tokens": inj.get("max_rag_tokens", None),
            "max_principles": inj.get("max_principles", 2),
            "max_experiences": self._config_value_with_legacy_alias(
                inj, "max_experiences", "max_memories", 3
            ),
            "max_tools": inj.get("max_tools", 1),
            "max_rag_chars": inj.get("max_rag_chars", 6000),
            "principle_experience_dedup_threshold": (
                self._config_value_with_legacy_alias(
                    inj,
                    "principle_experience_dedup_threshold",
                    "principle_memory_dedup_threshold",
                    0.8,
                )
            ),
            "principle_min_relevance":inj.get("principle_min_relevance", 0.5),
            "tool_code_mode": inj.get("tool_code_mode", "top1"),
            "min_relevance": inj.get("min_relevance", 0.15),
            "log_injection": inj.get("log_injection", False),
            "log_injection_anomalies_only": inj.get(
                "log_injection_anomalies_only", True
            ),
            "log_injection_require_retrieved": inj.get(
                "log_injection_require_retrieved", True
            ),
            # Cross-type consistency filter (post-MMR conflict resolution)
            "consistency_filter_enabled": inj.get("consistency_filter_enabled", True),
            "consistency_prefilter_min_sim": inj.get("consistency_prefilter_min_sim", 0.40),
            "consistency_nli_model_name": inj.get(
                "consistency_nli_model_name", "cross-encoder/nli-deberta-v3-base"
            ),
            "consistency_nli_contradiction_threshold": inj.get(
                "consistency_nli_contradiction_threshold", 0.55
            ),
            "consistency_quality_weight": float(
                inj.get("consistency_quality_weight", 0.1)
            ),
            "consistency_conflict_log": inj.get("consistency_conflict_log", False),
            "jit_enabled": inj.get("jit_enabled", False),
            "jit_max_experiences": inj.get("jit_max_experiences", 2),
            "jit_max_tools": inj.get("jit_max_tools", 1),
            "jit_min_relevance": inj.get("jit_min_relevance", 0.2),
            "jit_max_chars": inj.get("jit_max_chars", 1500),
            # Synthetic tasks remain producers of new symbolic candidates, but
            # their model-judged rollouts must be evaluated without previously
            # learned symbolic assets unless explicitly opted back in.
            "synthetic_tasks": {
                "receive_assets": bool(
                    synthetic_task_cfg.get("receive_assets", False)
                ),
                "emit_candidates": bool(
                    synthetic_task_cfg.get("emit_candidates", True)
                ),
                "contribute_utility": bool(
                    synthetic_task_cfg.get("contribute_utility", False)
                ),
            },
            "global_principles": {
                "enabled": str(
                    principle_cfg.get("deployment_mode", "unified_retrieval")
                ).lower() == "global_policy",
                "max_active_principles": int(
                    principle_cfg.get("max_active_principles", 2)
                ),
                "min_relevance": float(
                    principle_cfg.get("global_min_relevance", 0.38)
                ),
                "max_chars": int(
                    principle_cfg.get("max_global_principle_chars", 1400)
                ),
                "max_tokens": principle_cfg.get("max_global_principle_tokens"),
                "runtime_applicability_enabled": bool(
                    principle_cfg.get("runtime_applicability_enabled", False)
                ),
                "runtime_applicability_min_confidence": float(
                    principle_cfg.get(
                        "runtime_applicability_min_confidence",
                        0.7,
                    )
                ),
                "runtime_applicability_prefilter_top_k": int(
                    principle_cfg.get(
                        "runtime_applicability_prefilter_top_k",
                        4,
                    )
                ),
            },
        }
        allocation = inj.get("dynamic_allocation", {})
        allocation_enabled = bool(allocation.get("enabled", True))
        result["dynamic_allocation"] = {
            "enabled": allocation_enabled,
            "total_budget": int(
                allocation.get("total_budget", result["max_total_items"])
            ),
            "minimums": {
                "principle": int(allocation.get("min_principles", 1)),
                "experience": int(
                    self._config_value_with_legacy_alias(
                        allocation,
                        "min_experiences",
                        "min_memories",
                        1,
                    )
                ),
                "tool": int(allocation.get("min_tools", 1)),
            },
            "maximums": {
                "principle": int(result["max_principles"]),
                "experience": int(result["max_experiences"]),
                "tool": int(result["max_tools"]),
            },
            "thresholds": {
                "principle": float(
                    allocation.get("principle_min_relevance", 0.58)
                ),
                "experience": float(
                    self._config_value_with_legacy_alias(
                        allocation,
                        "experience_min_relevance",
                        "memory_min_relevance",
                        0.0,
                    )
                ),
                "tool": float(
                    allocation.get("tool_min_relevance", 0.45)
                ),
            },
            "mmr_lambda": float(result["mmr_lambda"]),
        }
        if not allocation_enabled:
            result["dynamic_allocation"]["minimums"] = {
                "principle": 0,
                "experience": 0,
                "tool": 0,
            }
        if result["global_principles"]["enabled"]:
            # Global Principles have their own capacity/character budget and
            # therefore must not consume or invalidate the retrieval quota.
            result["dynamic_allocation"]["minimums"]["principle"] = 0
            result["dynamic_allocation"]["maximums"]["principle"] = 0
        # An omitted store cannot supply candidates or reserve a retrieval quota.
        for section, kind in (("experience", "experience"),
                              ("general_principles", "principle"),
                              ("functional_toolset", "tool")):
            if not component_enabled(self.config, section):
                result["dynamic_allocation"]["minimums"][kind] = 0
                result["dynamic_allocation"]["maximums"][kind] = 0
        alloc = result["dynamic_allocation"]
        if alloc["total_budget"] < 0:
            raise ValueError("dynamic allocation total_budget must be non-negative")
        if sum(alloc["minimums"].values()) > alloc["total_budget"]:
            raise ValueError("dynamic allocation minimum quota exceeds total_budget")
        for asset_type in ("principle", "experience", "tool"):
            if alloc["minimums"][asset_type] < 0:
                raise ValueError("dynamic allocation minimums must be non-negative")
            if alloc["minimums"][asset_type] > alloc["maximums"][asset_type]:
                raise ValueError(
                    f"dynamic allocation minimum exceeds maximum for {asset_type}"
                )
        return result

    def _global_principle_candidates(
        self,
        query: str,
        general_principle_manager: GeneralPrincipleManager,
        rag_cfg: SymbolicRecord,
        embed_model: SentenceTransformer,
        runtime_principle_judgments: Optional[Dict[str, Dict[str, Any]]] = None,
        apply_runtime_principle_gate: bool = False,
        runtime_prefilter_only: bool = False,
        provenance_policy: Optional[SymbolicProvenancePolicy] = None,
    ) -> RagTrace:
        trace = RagTrace()
        provenance_observations = []

        def finalize_provenance_metadata():
            if provenance_policy is not None:
                trace.metadata.update(
                    _provenance_observation_metadata(
                        provenance_observations
                    )
                )

        if provenance_policy is not None:
            trace.metadata["provenance_policy"] = (
                provenance_policy.to_trace_metadata()
            )
        policy = rag_cfg.get("global_principles", {}) or {}
        if not policy.get("enabled", False):
            finalize_provenance_metadata()
            return trace
        getter = getattr(general_principle_manager, "get_active_principles", None)
        if not callable(getter):
            getter = general_principle_manager.get_principles
        principles = list(getter() or [])
        principles.sort(
            key=lambda item: (
                -float(item.get("score", 0.0) or 0.0)
                if isinstance(item, dict)
                else 0.0,
                str(item.get("principle_id", ""))
                if isinstance(item, dict)
                else str(item),
            )
        )
        candidates = []
        for principle in principles:
            payload = principle if isinstance(principle, dict) else {"text": str(principle)}
            text = str(payload.get("text", "")).strip()
            if not text:
                continue
            principle_id = payload.get("principle_id")
            if not principle_id:
                digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
                principle_id = f"legacy_principle_{digest}"
                payload = dict(payload)
                payload["principle_id"] = principle_id
            quality = float(payload.get("score", 0.0) or 0.0)
            candidate = RagCandidate(
                "principle",
                str(principle_id),
                text,
                payload,
                quality=quality,
                score_source="global_policy",
                metadata={
                    "structural_trigger": str(payload.get("trigger", "")).strip(),
                    "distillation_version": payload.get("distillation_version", "legacy"),
                    "deployment_state": payload.get("deployment_state", "active"),
                },
                retrieval_text=(str(payload.get("retrieval_text", "")).strip() or text),
            )
            trace.retrieved.append(candidate)
            provenance_reasons = (
                provenance_policy.observation_reasons(
                    "principle",
                    payload,
                )
                if provenance_policy is not None
                else ()
            )
            if provenance_reasons:
                provenance_observations.append(
                    (
                        "principle",
                        str(principle_id),
                        provenance_reasons,
                    )
                )
            provenance_reason = (
                provenance_policy.drop_reason("principle", payload)
                if provenance_policy is not None
                else None
            )
            if provenance_reason:
                trace.dropped.append(
                    RagDrop(
                        "principle",
                        str(principle_id),
                        "provenance",
                        provenance_reason,
                    )
                )
                continue
            if quality < 0.0:
                trace.dropped.append(
                    RagDrop(
                        "principle",
                        str(principle_id),
                        "utility",
                        f"negative deployment utility {quality:.6f}",
                    )
                )
                continue
            candidates.append(candidate)

        if not candidates or not query.strip():
            finalize_provenance_metadata()
            return trace

        scored = select_candidates(
            query,
            {
                "principle": candidates,
                "experience": [],
                "tool": [],
            },
            embed_model,
            {
                "total_budget": len(candidates),
                "minimums": {"principle": 0, "experience": 0, "tool": 0},
                "maximums": {
                    "principle": len(candidates),
                    "experience": 0,
                    "tool": 0,
                },
                "thresholds": {
                    "principle": float(policy.get("min_relevance", 0.38)),
                    "experience": 0.0,
                    "tool": 0.0,
                },
                "mmr_lambda": 1.0,
            },
        )
        scored_by_id = {
            item.asset_id: replace(item, score_source="global_policy")
            for item in scored.retrieved
        }
        trace.retrieved = [
            scored_by_id.get(item.asset_id, item) for item in trace.retrieved
        ]
        trace.dropped.extend(scored.dropped)
        eligible = [
            replace(
                item,
                score_source="global_policy",
                ranking_score=self._candidate_value(item, rag_cfg),
            )
            for item in scored.eligible
        ]
        eligible.sort(
            key=lambda item: (
                -float(item.ranking_score),
                -float(item.relevance),
                item.asset_id,
            )
        )
        capacity = max(0, int(policy.get("max_active_principles", 2)))
        prefilter_capacity = max(
            capacity,
            int(policy.get("runtime_applicability_prefilter_top_k", 4)),
        )
        candidate_capacity = (
            prefilter_capacity
            if apply_runtime_principle_gate or runtime_prefilter_only
            else capacity
        )
        selected = eligible[:candidate_capacity]
        for item in eligible[candidate_capacity:]:
            trace.dropped.append(
                RagDrop(
                    item.asset_type,
                    item.asset_id,
                    (
                        "runtime_prefilter_capacity"
                        if apply_runtime_principle_gate or runtime_prefilter_only
                        else "global_capacity"
                    ),
                    (
                        f"outside top-{candidate_capacity} query-aware "
                        "global Principles"
                    ),
                )
            )
        if (
            policy.get("runtime_applicability_enabled", False)
            and apply_runtime_principle_gate
        ):
            runtime_principle_judgments = runtime_principle_judgments or {}
            min_confidence = float(
                policy.get("runtime_applicability_min_confidence", 0.7)
            )
            gated = []
            for item in selected:
                judgment = runtime_principle_judgments.get(item.asset_id)
                if not isinstance(judgment, dict) or not judgment.get("valid", False):
                    trace.dropped.append(
                        RagDrop(
                            item.asset_type,
                            item.asset_id,
                            "runtime_applicability",
                            "missing_or_invalid_judgment",
                        )
                    )
                    continue
                confidence = float(judgment.get("confidence", 0.0) or 0.0)
                if not judgment.get("applicable", False):
                    trace.dropped.append(
                        RagDrop(
                            item.asset_type,
                            item.asset_id,
                            "runtime_applicability",
                            "not_applicable",
                        )
                    )
                    continue
                if confidence < min_confidence:
                    trace.dropped.append(
                        RagDrop(
                            item.asset_type,
                            item.asset_id,
                            "runtime_applicability",
                            (
                                f"confidence:{confidence:.6f} < "
                                f"{min_confidence:.6f}"
                            ),
                        )
                    )
                    continue
                gated.append(
                    replace(
                        item,
                        metadata={
                            **dict(item.metadata or {}),
                            "runtime_applicability": copy.deepcopy(judgment),
                        },
                    )
                )
            selected = gated[:capacity]
            for item in gated[capacity:]:
                trace.dropped.append(
                    RagDrop(
                        item.asset_type,
                        item.asset_id,
                        "global_capacity",
                        f"outside top-{capacity} applicable global Principles",
                    )
                )
            trace.metadata["runtime_applicability"] = {
                "enabled": True,
                "min_confidence": min_confidence,
                "judged_count": len(runtime_principle_judgments),
                "accepted_ids": [item.asset_id for item in selected],
                "judgments": {
                    str(principle_id): {
                        "valid": bool(judgment.get("valid", False)),
                        "applicable": bool(
                            judgment.get("applicable", False)
                        ),
                        "confidence": float(
                            judgment.get("confidence", 0.0) or 0.0
                        ),
                        "reason": str(judgment.get("reason", "")),
                    }
                    for principle_id, judgment in runtime_principle_judgments.items()
                    if isinstance(judgment, dict)
                },
            }
        trace.eligible = eligible
        trace.reserved = list(selected)
        trace.selected = list(selected)
        finalize_provenance_metadata()
        return trace

    def prefilter_runtime_global_principles(
        self,
        query: str,
        general_principle_manager: GeneralPrincipleManager,
        embed_model: SentenceTransformer,
        provenance_policy: Optional[SymbolicProvenancePolicy] = None,
    ) -> List[Dict[str, Any]]:
        """Return embedding-recalled global Principles for runtime judging."""
        rag_cfg = self.get_rag_injection_config()
        trace = self._global_principle_candidates(
            query,
            general_principle_manager,
            rag_cfg,
            embed_model,
            runtime_prefilter_only=True,
            provenance_policy=provenance_policy,
        )
        return [
            copy.deepcopy(item.payload)
            for item in trace.selected
            if isinstance(item.payload, dict)
        ]

    def count_tokens(self, text: str) -> int:
        if not text:
            return 0
        try:
            return len(self._tokenizer.encode(text))
        except Exception:
            return len(text) // 3


    # =========================================================================
    # Core entry 1: dynamic retrieval mode for regular rollouts / exploration.
    # =========================================================================
    def build_dynamic_prompt(
        self,
        query: str,
        exp_manager: ExperienceManager,
        general_principle_manager: GeneralPrincipleManager,
        tool_manager: FunctionalToolsetManager,
        runtime_principle_judgments: Optional[
            Dict[str, Dict[str, Any]]
        ] = None,
        apply_runtime_principle_gate: bool = False,
        provenance_policy: Optional[SymbolicProvenancePolicy] = None,
    ) -> DynamicPromptResult:
        """
        [Dynamic mode] Perform full RAG retrieval, relevance fallback, conflict prevention, and assembly.
        Pass managers explicitly. Supplying llm_inference_fn enables advanced conflict resolution.
        """
        rag_cfg = self.get_rag_injection_config()
        if not rag_cfg["enabled"] or not query.strip():
            trace = RagTrace()
            if provenance_policy is not None:
                trace.metadata["provenance_policy"] = (
                    provenance_policy.to_trace_metadata()
                )
                trace.metadata["provenance_drop_counts"] = {
                    "same_source": 0,
                    "lineage_only": 0,
                }
                trace.metadata.update(
                    _provenance_observation_metadata([])
                )
            return DynamicPromptResult("", trace)

        allocation = rag_cfg["dynamic_allocation"]
        global_principle_mode = bool(
            (rag_cfg.get("global_principles", {}) or {}).get("enabled", False)
        )
        selector_allocation = copy.deepcopy(allocation)
        if global_principle_mode:
            selector_allocation["minimums"]["principle"] = 0
            selector_allocation["maximums"]["principle"] = 0
        minimums = allocation["minimums"]

        top_k_tools = min(
            max(
                (self.config.get("functional_toolset") or {}).get(
                    "retrieve_top_k", 3
                ),
                minimums["tool"],
            ),
            rag_cfg["max_tools"],
        )
        provenance_filtered_experiences = []
        provenance_filtered_tools = []
        retrieved_exps, retrieved_tools = retrieve_experiences_and_tools(
            query,
            exp_manager,
            tool_manager,
            experience_top_k=max(
                (self.config.get("experience") or {}).get("top_k", 3),
                minimums["experience"],
            ),
            experience_rough_k=(self.config.get("experience") or {}).get(
                "rough_k", 20
            ),
            tool_top_k=top_k_tools,
            experience_filter=provenance_candidate_filter(
                provenance_policy,
                "experience",
                lambda payload, reason: provenance_filtered_experiences.append(
                    (payload, reason)
                ),
            ),
            tool_filter=provenance_candidate_filter(
                provenance_policy,
                "tool",
                lambda payload, reason: provenance_filtered_tools.append(
                    (payload, reason)
                ),
            ),
        )
        retrieved_tools = tool_manager.filter_by_score(retrieved_tools)
        tool_pool_info = copy.deepcopy(
            getattr(tool_manager, "last_retrieval_pool_info", {}) or {}
        )

        candidates_by_type: Dict[str, List[RagCandidate]] = {
            "principle": [],
            "experience": [],
            "tool": [],
        }
        provenance_drops: List[RagDrop] = []
        provenance_observations = []
        for principle in (
            []
            if global_principle_mode
            else (general_principle_manager.get_principles() or [])
        ):
            if isinstance(principle, dict):
                text = str(principle.get("text", "")).strip()
                principle_id = principle.get("principle_id")
                quality = float(principle.get("score", 0.0))
                payload = principle
            else:
                text = str(principle).strip()
                principle_id = None
                quality = 0.0
                payload = {"text": text, "score": quality}
            if not text:
                continue
            if not principle_id:
                digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
                principle_id = f"legacy_principle_{digest}"
                payload = dict(payload)
                payload["principle_id"] = principle_id
            provenance_reasons = (
                provenance_policy.observation_reasons(
                    "principle",
                    payload,
                )
                if provenance_policy is not None
                else ()
            )
            if provenance_reasons:
                provenance_observations.append(
                    (
                        "principle",
                        str(principle_id),
                        provenance_reasons,
                    )
                )
            provenance_reason = (
                provenance_policy.drop_reason("principle", payload)
                if provenance_policy is not None
                else None
            )
            if provenance_reason:
                provenance_drops.append(
                    RagDrop(
                        "principle",
                        str(principle_id),
                        "provenance",
                        provenance_reason,
                    )
                )
                continue
            candidates_by_type["principle"].append(
                RagCandidate(
                    "principle",
                    str(principle_id),
                    text,
                    payload,
                    quality=quality,
                    metadata={
                        "structural_trigger": str(
                            payload.get("trigger", "")
                        ).strip(),
                        "distillation_version": payload.get(
                            "distillation_version",
                            "legacy",
                        ),
                    },
                    retrieval_text=(
                        str(payload.get("retrieval_text", "")).strip()
                        or text
                    ),
                )
            )

        for experience in retrieved_exps or []:
            if not isinstance(experience, dict) or not experience.get("experience_id"):
                continue
            provenance_reasons = (
                provenance_policy.observation_reasons(
                    "experience",
                    experience,
                )
                if provenance_policy is not None
                else ()
            )
            if provenance_reasons:
                provenance_observations.append(
                    (
                        "experience",
                        str(experience["experience_id"]),
                        provenance_reasons,
                    )
                )
            text = (
                f"Scenario: {experience.get('when_to_use', '')}\n"
                f"Guideline: {experience.get('content', '')}"
            ).strip()
            if text:
                retrieval = dict(experience.get("_retrieval") or {})
                rerank_score = retrieval.get("rerank_score")
                candidates_by_type["experience"].append(
                    RagCandidate(
                        "experience",
                        str(experience["experience_id"]),
                        text,
                        experience,
                        quality=self._experience_deployment_quality(experience),
                        eligibility_score=float(rerank_score or 0.0),
                        eligibility_passed=(
                            True if rerank_score is not None else None
                        ),
                        score_source=(
                            "reranker" if rerank_score is not None else "embedding"
                        ),
                        metadata=retrieval,
                    )
                )

        for name, tool in retrieved_tools or []:
            provenance_reasons = (
                provenance_policy.observation_reasons("tool", tool)
                if provenance_policy is not None
                else ()
            )
            if provenance_reasons:
                provenance_observations.append(
                    ("tool", str(name), provenance_reasons)
                )
            candidates_by_type["tool"].append(
                RagCandidate(
                    "tool",
                    str(name),
                    self._tool_rag_candidate_text(name, tool),
                    (name, tool),
                    quality=float(getattr(tool, "score", 0.0)),
                    metadata={
                        "tool_type": getattr(tool, "tool_type", "analytical"),
                        "retrieval_profile": copy.deepcopy(
                            getattr(tool, "retrieval_profile", {}) or {}
                        ),
                        "source_query_coverage": copy.deepcopy(
                            getattr(tool, "source_query_coverage", {}) or {}
                        ),
                    },
                )
            )

        trace = select_candidates(
            query,
            candidates_by_type,
            exp_manager.embed_model,
            selector_allocation,
        )
        for experience, reason in provenance_filtered_experiences:
            experience_id = str(experience.get("experience_id") or "")
            if experience_id and reason:
                provenance_observations.append(
                    (
                        "experience",
                        experience_id,
                        provenance_policy.observation_reasons(
                            "experience",
                            experience,
                        ),
                    )
                )
                provenance_drops.append(
                    RagDrop(
                        "experience",
                        experience_id,
                        "provenance",
                        reason,
                    )
                )
        for tool, reason in provenance_filtered_tools:
            tool_name = str(getattr(tool, "name", "") or "")
            if tool_name and reason:
                provenance_observations.append(
                    (
                        "tool",
                        tool_name,
                        provenance_policy.observation_reasons("tool", tool),
                    )
                )
                provenance_drops.append(
                    RagDrop("tool", tool_name, "provenance", reason)
                )
        trace.dropped.extend(provenance_drops)
        if provenance_policy is not None:
            trace.metadata["provenance_policy"] = (
                provenance_policy.to_trace_metadata()
            )
        trace.metadata["experience_retrieval_filter"] = copy.deepcopy(
            getattr(exp_manager, "last_retrieval_filter_stats", {}) or {}
        )
        synthetic_guard = getattr(exp_manager, "last_synthetic_guard_trace", [])
        if synthetic_guard:
            trace.metadata["synthetic_experience_guard"] = copy.deepcopy(synthetic_guard)
        trace.metadata["tool_retrieval_pool"] = tool_pool_info
        trace = self._post_select_filter(trace, rag_cfg, exp_manager.embed_model)
        for _ in range(len(trace.eligible)):
            selected_before_refill = {
                (item.asset_type, item.asset_id) for item in trace.selected
            }
            trace = refill_candidates(
                trace,
                selector_allocation,
                query=query,
                embed_model=exp_manager.embed_model,
            )
            selected_with_refill = {
                (item.asset_type, item.asset_id) for item in trace.selected
            }
            if selected_with_refill == selected_before_refill:
                break
            trace = self._post_select_filter(trace, rag_cfg, exp_manager.embed_model)

        tool_mode = str(rag_cfg.get("tool_code_mode", "top1")).lower()
        if tool_mode == "top1":
            kept_tool = False
            deployment_selected = []
            for item in trace.selected:
                if item.asset_type != "tool":
                    deployment_selected.append(item)
                    continue
                if not kept_tool:
                    deployment_selected.append(item)
                    kept_tool = True
                    continue
                trace.dropped.append(
                    RagDrop(
                        item.asset_type,
                        item.asset_id,
                        "tool_inline_budget",
                        "top1 mode permits one complete Tool definition",
                    )
                )
            trace.selected = deployment_selected

        global_trace = self._global_principle_candidates(
            query,
            general_principle_manager,
            rag_cfg,
            exp_manager.embed_model,
            runtime_principle_judgments=runtime_principle_judgments,
            apply_runtime_principle_gate=apply_runtime_principle_gate,
            provenance_policy=provenance_policy,
        )
        global_candidates = global_trace.selected
        local_provenance_metadata = _provenance_observation_metadata(
            provenance_observations
        )
        combined_provenance_observations = {
            reason: sorted(
                set(
                    local_provenance_metadata[
                        "provenance_observations"
                    ][reason]
                )
                | set(
                    global_trace.metadata.get(
                        "provenance_observations",
                        {},
                    ).get(reason, [])
                )
            )
            for reason in _PROVENANCE_OBSERVATION_REASONS
        }
        global_policy_cfg = rag_cfg.get("global_principles", {}) or {}
        trace.retrieved.extend(global_trace.retrieved)
        trace.eligible.extend(global_trace.eligible)
        trace.reserved.extend(global_trace.reserved)
        trace.dropped.extend(global_trace.dropped)
        trace.metadata.update(copy.deepcopy(global_trace.metadata))
        if provenance_policy is not None:
            trace.metadata["provenance_observations"] = (
                combined_provenance_observations
            )
            trace.metadata["provenance_observation_counts"] = {
                reason: len(asset_ids)
                for reason, asset_ids in (
                    combined_provenance_observations.items()
                )
            }
        if global_candidates:
            _preview, deliverable_globals, global_budget_drops = pack_complete_blocks(
                global_candidates,
                render_block=lambda item: self._render_candidate_block(
                    item,
                    tool_mode,
                    tool_manager,
                ),
                prefix="<global_principles>",
                suffix="</global_principles>",
                count_tokens=self.count_tokens,
                max_tokens=global_policy_cfg.get("max_tokens"),
                max_chars=global_policy_cfg.get("max_chars"),
            )
            trace.dropped.extend(global_budget_drops)
            if deliverable_globals:
                trace.selected = deliverable_globals + trace.selected
                trace = self._post_select_filter(
                    trace,
                    rag_cfg,
                    exp_manager.embed_model,
                )
        trace.metadata["principle_deployment_mode"] = (
            "global_policy" if global_principle_mode else "unified_retrieval"
        )

        selected_principles = [
            item for item in trace.selected if item.score_source == "global_policy"
        ]
        selected_retrieval = [
            item for item in trace.selected if item.score_source != "global_policy"
        ]
        global_message, global_emitted, global_drops = pack_complete_blocks(
            selected_principles,
            render_block=lambda item: self._render_candidate_block(
                item,
                tool_mode,
                tool_manager,
            ),
            prefix="<global_principles>",
            suffix="</global_principles>",
            count_tokens=self.count_tokens,
            max_tokens=global_policy_cfg.get("max_tokens"),
            max_chars=global_policy_cfg.get("max_chars"),
        )
        rag_message, rag_emitted, packing_drops = pack_complete_blocks(
            selected_retrieval,
            render_block=lambda item: self._render_candidate_block(
                item,
                tool_mode,
                tool_manager,
            ),
            prefix="<retrieved_knowledge>",
            suffix="</retrieved_knowledge>",
            count_tokens=self.count_tokens,
            max_tokens=rag_cfg.get("max_rag_tokens"),
            max_chars=rag_cfg.get("max_rag_chars"),
        )
        trace.emitted = global_emitted + rag_emitted
        trace.dropped.extend(global_drops)
        trace.dropped.extend(packing_drops)
        if provenance_policy is not None:
            trace.metadata["provenance_drop_counts"] = {
                reason: sum(
                    1
                    for item in trace.dropped
                    if item.stage == "provenance" and item.reason == reason
                )
                for reason in ("same_source", "lineage_only")
            }
        sections = [section for section in (global_message, rag_message) if section]
        if sections:
            sections.append(self._resolution_rules(query))
        return DynamicPromptResult("\n\n".join(sections), trace)

    def materialize_dynamic_assets(
        self,
        query: str,
        exp_manager: ExperienceManager,
        general_principle_manager: GeneralPrincipleManager,
        tool_manager: FunctionalToolsetManager,
    ) -> Tuple[Dict[str, List[Any]], RagTrace]:
        """Freeze deep copies of the exact assets emitted at deployment."""
        experience_diagnostics_present = hasattr(
            exp_manager, "last_retrieval_filter_stats"
        )
        tool_diagnostics_present = hasattr(
            tool_manager, "last_retrieval_pool_info"
        )
        experience_diagnostics_original = getattr(
            exp_manager, "last_retrieval_filter_stats", None
        )
        tool_diagnostics_original = getattr(
            tool_manager, "last_retrieval_pool_info", None
        )
        experience_diagnostics = copy.deepcopy(
            experience_diagnostics_original
        )
        tool_diagnostics = copy.deepcopy(
            tool_diagnostics_original
        )
        try:
            result = self.build_dynamic_prompt(
                query,
                exp_manager,
                general_principle_manager,
                tool_manager,
            )
        finally:
            if experience_diagnostics_present:
                if isinstance(experience_diagnostics_original, dict):
                    experience_diagnostics_original.clear()
                    experience_diagnostics_original.update(
                        experience_diagnostics or {}
                    )
                    exp_manager.last_retrieval_filter_stats = (
                        experience_diagnostics_original
                    )
                else:
                    exp_manager.last_retrieval_filter_stats = experience_diagnostics
            elif hasattr(exp_manager, "last_retrieval_filter_stats"):
                delattr(exp_manager, "last_retrieval_filter_stats")
            if tool_diagnostics_present:
                if isinstance(tool_diagnostics_original, dict):
                    tool_diagnostics_original.clear()
                    tool_diagnostics_original.update(tool_diagnostics or {})
                    tool_manager.last_retrieval_pool_info = (
                        tool_diagnostics_original
                    )
                else:
                    tool_manager.last_retrieval_pool_info = tool_diagnostics
            elif hasattr(tool_manager, "last_retrieval_pool_info"):
                delattr(tool_manager, "last_retrieval_pool_info")
        assets: Dict[str, List[Any]] = {
            "experiences": [],
            "principles": [],
            "tools": [],
        }
        asset_keys = {
            "experience": "experiences",
            "principle": "principles",
            "tool": "tools",
        }
        for item in result.trace.emitted:
            asset_key = asset_keys.get(item.asset_type)
            if asset_key is not None:
                assets[asset_key].append(copy.deepcopy(item.payload))
        return assets, result.trace

    def _post_select_filter(
        self,
        trace: RagTrace,
        rag_cfg: SymbolicRecord,
        embed_model: SentenceTransformer,
    ) -> RagTrace:
        """Apply conflicts and Principle/Experience dedup only after selection."""
        selected = list(trace.selected)

        if rag_cfg.get("consistency_filter_enabled", True) and len(selected) > 1:
            filtered, conflict_reasons = self._resolve_conflicts(
                selected,
                rag_cfg,
                embed_model,
            )
            kept = {
                (item.asset_type, item.asset_id)
                for item in filtered
            }
            for candidate in selected:
                if (candidate.asset_type, candidate.asset_id) not in kept:
                    trace.dropped.append(
                        RagDrop(
                            candidate.asset_type,
                            candidate.asset_id,
                            "conflict",
                            conflict_reasons.get(
                                (candidate.asset_type, candidate.asset_id),
                                "removed by cross-type consistency filter",
                            ),
                        )
                    )
            selected = filtered

        dedup_threshold = float(
            rag_cfg.get("principle_experience_dedup_threshold", 1.0)
        )
        if dedup_threshold < 1.0:
            removed: set[tuple[str, str]] = set()
            principles = [x for x in selected if x.asset_type == "principle"]
            experiences = [x for x in selected if x.asset_type == "experience"]
            for principle in principles:
                # A global Principle is a conditional policy, while an Experience
                # carries task-specific evidence. Similar wording is therefore not
                # duplication: keep both and leave only direct conflicts to NLI.
                if principle.score_source == "global_policy":
                    continue
                for experience in experiences:
                    if (principle.asset_type, principle.asset_id) in removed:
                        break
                    if (experience.asset_type, experience.asset_id) in removed:
                        continue
                    similarity = self._pair_cosine_similarity(
                        principle.text,
                        experience.text,
                        embed_model,
                    )
                    if similarity < dedup_threshold:
                        continue
                    principle_value = self._candidate_value(principle, rag_cfg)
                    experience_value = self._candidate_value(experience, rag_cfg)
                    loser = experience if principle_value >= experience_value else principle
                    removed.add((loser.asset_type, loser.asset_id))
                    trace.dropped.append(
                        RagDrop(
                            loser.asset_type,
                            loser.asset_id,
                            "semantic_dedup",
                            f"similar selected counterpart ({similarity:.6f})",
                        )
                    )
            selected = [
                item
                for item in selected
                if (item.asset_type, item.asset_id) not in removed
            ]

        trace.selected = selected
        return trace

    @staticmethod
    def _resolution_rules(current_query: str) -> str:
        return f"""[CRITICAL CONFLICT RESOLUTION RULES]
You must review the <retrieved_knowledge> above.
Before generating your answer, internally adapt it to the current task: {current_query}
1. Apply a Principle only when its trigger fits the current task; only when it directly conflicts with another asset does its strategic constraint take priority.
2. For a direct strategic conflict in the same scope, follow the guidance that is more relevant to this task and better supported by deployment evidence; when both are equally strong, prefer the Principle.
3. Treat Tool definitions as the factual source for concrete API names, parameters, return structures, and explicit side effects.
4. Use a Experience's task-specific edge cases to refine a Tool or Principle unless they directly violate an applicable Principle.""".strip()

    def _render_candidate_block(
        self,
        candidate: RagCandidate,
        tool_mode: str,
        tool_manager: FunctionalToolsetManager,
    ) -> str:
        if candidate.asset_type == "principle":
            payload = candidate.payload if isinstance(candidate.payload, dict) else {}
            trigger = str(payload.get("trigger", "")).strip()
            action = str(payload.get("action", "")).strip()
            guard = str(payload.get("guard", "")).strip()
            lines = [
                f"## Global Principle [{candidate.asset_id}] "
                "(Apply Only When the Trigger Fits)",
            ]
            if trigger:
                lines.append(f"Trigger: {trigger}")
            if action:
                lines.append(f"Action: {action}")
            if guard:
                lines.append(f"Guard: {guard}")
            lines.append(f"Rule: {candidate.text}")
            return "\n".join(lines)
        if candidate.asset_type == "experience":
            return f"## Experience [{candidate.asset_id}]\n- {candidate.text}"

        name, tool = candidate.payload
        lines = [
            f"## Tool [{candidate.asset_id}]",
            f"- {candidate.text}",
        ]
        if tool_mode in {"top1", "all"}:
            code = tool_manager.get_toolset_code([(name, tool)]).strip()
            if not code:
                return ""
            lines.extend(
                [
                    "Inspect this complete implementation, then call the function by name when useful; the runtime expands it before execution:",
                    f"```python\n{code}\n```",
                ]
            )
        elif tool_mode == "two_stage":
            lines.append("The complete definition will be expanded when selected for use.")
        return "\n".join(lines)

    def build_static_prompt(
        self,
        static_assets: Dict[str, List[SymbolicValue]],
        tool_manager: FunctionalToolsetManager,
        query: str = None,
    ) -> str:
        """[Static mode] Inject directly for validation, bypassing all checks."""
        rag_cfg = self.get_rag_injection_config()
        global_principle_mode = bool(
            (rag_cfg.get("global_principles", {}) or {}).get("enabled", False)
        )
        selected = []
        static_principles = list(static_assets.get("principles", []))
        for p in ([] if global_principle_mode else static_principles):
            if isinstance(p, dict):
                fields = [
                    f"Trigger: {p.get('trigger', '')}" if p.get('trigger') else "",
                    f"Action: {p.get('action', '')}" if p.get('action') else "",
                    f"Guard: {p.get('guard', '')}" if p.get('guard') else "",
                    f"Rule: {p.get('text', '')}",
                ]
                text = "\n".join(field for field in fields if field)
            else:
                text = str(p)
            selected.append({"type": "principle", "text": text, "payload": p})
        for e in static_assets.get("experiences", []):
            text = f"Scenario: {e.get('when_to_use', '')}\nGuideline: {e.get('content', '')}"
            selected.append({"type": "experience", "text": text, "payload": e})
        for name, tool in static_assets.get("tools", []):
            selected.append({"type": "tool", "text": str(name), "payload": (name, tool)})

        if not global_principle_mode:
            return self._format_rag_message(
                selected,
                include_tool_code=True,
                tool_manager=tool_manager,
                current_query=query,
            )

        global_blocks = []
        for principle in static_principles:
            payload = principle if isinstance(principle, dict) else {"text": str(principle)}
            text = str(payload.get("text", "")).strip()
            if not text:
                continue
            principle_id = str(payload.get("principle_id") or "static_candidate")
            global_blocks.append(
                self._render_candidate_block(
                    RagCandidate(
                        "principle",
                        principle_id,
                        text,
                        payload,
                        score_source="global_policy",
                    ),
                    str(rag_cfg.get("tool_code_mode", "top1")),
                    tool_manager,
                )
            )

        retrieval_message = self._format_rag_message(
            selected,
            include_tool_code=True,
            tool_manager=tool_manager,
            current_query=query,
        )
        sections = []
        if global_blocks:
            sections.append(
                "<global_principles>\n"
                + "\n".join(global_blocks)
                + "\n</global_principles>"
            )
        if retrieval_message:
            sections.append(retrieval_message)
        elif global_blocks:
            sections.append(self._resolution_rules(query))
        return "\n\n".join(sections)



    # =========================================================================
    #                            Internal Helpers
    # =========================================================================



    def _pair_cosine_similarity(
        self, text_a: str, text_b: str, embed_model: SentenceTransformer
    ) -> float:
        """Normalized cosine similarity of two texts, a low-cost stage-1 prefilter for consistency filtering."""
        if not text_a or not text_b or embed_model is None:
            return 0.0
        try:
            with torch.no_grad():
                vecs = embed_model.encode(
                    [text_a, text_b],
                    convert_to_tensor=True,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                )
            return float((vecs[0] @ vecs[1].T).item())
        except Exception as e:
            self.logger.debug(f"pair cosine failed: {e}")
            return 0.0

    def _get_nli_pipeline(self, model_name: str):
        """Load the NLI pipeline lazily, without retrying after failure. Callers must handle None."""
        if self._nli_pipeline_load_failed:
            return None
        if self._nli_pipeline is not None:
            return self._nli_pipeline
        try:
            from transformers import pipeline

            self._nli_pipeline = pipeline(
                task="text-classification",
                model=model_name,
                top_k=None,
            )
            # self.logger.info(f"[RAG consistency] strict NLI loaded: {model_name}")
            return self._nli_pipeline
        except Exception as e:
            self._nli_pipeline_load_failed = True
            self.logger.warning(f"[RAG consistency] strict NLI unavailable, consistency check skipped: {e}")
            return None

    @staticmethod
    def _extract_contradiction_score(nli_output: SymbolicValue) -> float:
        """Extract contradiction probability from transformers text-classification output."""
        if not nli_output:
            return 0.0

        entries = nli_output
        if isinstance(nli_output, list) and len(nli_output) == 1 and isinstance(nli_output[0], list):
            entries = nli_output[0]
        elif isinstance(nli_output, dict):
            entries = [nli_output]

        best = 0.0
        for x in entries:
            label = str(x.get("label", "")).lower()
            score = float(x.get("score", 0.0))
            if "contradiction" in label:
                best = max(best, score)
            elif label in {"label_0", "0"}:
                best = max(best, score)

        return best

    def _strict_nli_contradiction(
    self, text_a: str, text_b: str, rag_cfg: SymbolicRecord
    ) -> Optional[Tuple[bool, float]]:
        model_name = str(rag_cfg.get("consistency_nli_model_name", "cross-encoder/nli-deberta-v3-base"))
        nli = self._get_nli_pipeline(model_name)
        if nli is None:
            return None

        try:
            out_ab = nli({"text": text_a, "text_pair": text_b}, truncation=True)
            out_ba = nli({"text": text_b, "text_pair": text_a}, truncation=True)

            contradiction_score = max(
                self._extract_contradiction_score(out_ab),
                self._extract_contradiction_score(out_ba),
            )

            threshold = float(rag_cfg.get("consistency_nli_contradiction_threshold", 0.55))

            if rag_cfg.get("consistency_conflict_log", False):
                self.logger.info(
                    f"[RAG consistency] contradiction_score={contradiction_score:.3f}, "
                    f"threshold={threshold:.3f}"
                )

            return contradiction_score >= threshold, contradiction_score

        except Exception as e:
            self.logger.debug(f"strict NLI inference failed, consistency check skipped: {e}")
            return None

    @staticmethod
    def _join_symbolic_fields(*values: SymbolicValue) -> str:
        """Normalize structured symbolic fields into compact NLI-facing text."""
        parts: List[str] = []
        for value in values:
            if isinstance(value, (list, tuple, set)):
                parts.extend(
                    str(item).strip()
                    for item in value
                    if str(item).strip()
                )
            elif isinstance(value, dict):
                parts.extend(
                    f"{key}: {item}"
                    for key, item in value.items()
                    if str(item).strip()
                )
            else:
                normalized = str(value or "").strip()
                if normalized:
                    parts.append(normalized)
        return "\n".join(parts)

    @staticmethod
    def _tool_from_candidate(item: RagCandidate) -> Optional[ToolFunction]:
        if isinstance(item.payload, tuple) and len(item.payload) == 2:
            return item.payload[1]
        return None

    @staticmethod
    def _is_promoted_source_pair(
        item_a: RagCandidate,
        item_b: RagCandidate,
    ) -> bool:
        for principle, experience in ((item_a, item_b), (item_b, item_a)):
            if principle.asset_type != "principle" or experience.asset_type != "experience":
                continue
            payload = principle.payload if isinstance(principle.payload, dict) else {}
            if str(payload.get("source_experience_id") or "") == experience.asset_id:
                return True
        return False

    def _candidate_scope_text(self, item: RagCandidate) -> str:
        """Return only the task/app/entity scope used by the cheap conflict gate."""
        if item.asset_type == "principle":
            payload = item.payload if isinstance(item.payload, dict) else {}
            return self._join_symbolic_fields(
                payload.get("trigger"),
                payload.get("retrieval_text") or item.retrieval_text,
            ) or item.text

        if item.asset_type == "experience":
            payload = item.payload if isinstance(item.payload, dict) else {}
            return self._join_symbolic_fields(payload.get("when_to_use")) or item.text

        tool = self._tool_from_candidate(item)
        profile = (
            item.metadata.get("retrieval_profile")
            or getattr(tool, "retrieval_profile", {})
            or {}
        )
        return self._join_symbolic_fields(
            profile.get("intent"),
            profile.get("apps"),
            profile.get("entities"),
            profile.get("preconditions"),
        ) or self._join_symbolic_fields(
            getattr(tool, "when_to_use", ""),
            getattr(tool, "retrieval_text", ""),
            getattr(tool, "description", ""),
        ) or item.text

    def _candidate_claim_text(self, item: RagCandidate) -> str:
        """Return strategic claims without passing full Tool code to NLI."""
        if item.asset_type == "principle":
            payload = item.payload if isinstance(item.payload, dict) else {}
            return self._join_symbolic_fields(
                payload.get("action"),
                payload.get("guard"),
            ) or item.text

        if item.asset_type == "experience":
            payload = item.payload if isinstance(item.payload, dict) else {}
            return self._join_symbolic_fields(payload.get("content")) or item.text

        tool = self._tool_from_candidate(item)
        profile = (
            item.metadata.get("retrieval_profile")
            or getattr(tool, "retrieval_profile", {})
            or {}
        )
        return self._join_symbolic_fields(
            profile.get("intent"),
            profile.get("preconditions"),
            profile.get("side_effect"),
            profile.get("output"),
        ) or self._join_symbolic_fields(
            getattr(tool, "when_to_use", ""),
            getattr(tool, "retrieval_text", ""),
            getattr(tool, "description", ""),
        ) or item.text

    def _is_item_pair_conflict(
        self,
        item_a: RagCandidate,
        item_b: RagCandidate,
        rag_cfg: SymbolicRecord,
        embed_model: SentenceTransformer,
    ) -> Tuple[bool, float, Optional[float]]:
        """Resolve executable and declarative assets with their own semantics."""
        if self._is_promoted_source_pair(item_a, item_b):
            return False, 1.0, None

        # Tools expose executable capabilities, while principles and experiences
        # constrain their use.  They are complementary even when their prose
        # appears contradictory, so textual NLI must not compare them.
        if (item_a.asset_type == "tool") != (item_b.asset_type == "tool"):
            return False, 0.0, None

        # Tool duplicates are decided from persisted executable metadata rather
        # than their rendered descriptions.
        if item_a.asset_type == "tool" and item_b.asset_type == "tool":
            family_a = self._tool_operation_family(item_a)
            family_b = self._tool_operation_family(item_b)
            same_family = bool(family_a and family_a == family_b)
            return same_family, (1.0 if same_family else 0.0), None

        scope_a = self._candidate_scope_text(item_a).strip()
        scope_b = self._candidate_scope_text(item_b).strip()
        if not scope_a or not scope_b:
            return False, 0.0, None

        min_sim = float(rag_cfg.get("consistency_prefilter_min_sim", 0.40))
        scope_similarity = self._pair_cosine_similarity(
            scope_a,
            scope_b,
            embed_model,
        )
        if rag_cfg.get("consistency_conflict_log", False):
            self.logger.info(
                "[RAG consistency] scope "
                f"candidate={item_a.asset_type}:{item_a.asset_id}"
                f"(relevance={item_a.relevance:.3f}) "
                f"keeper={item_b.asset_type}:{item_b.asset_id}"
                f"(relevance={item_b.relevance:.3f}) "
                f"similarity={scope_similarity:.3f} threshold={min_sim:.3f}"
            )
        if scope_similarity < min_sim:
            return False, scope_similarity, None

        claim_a = self._candidate_claim_text(item_a).strip()
        claim_b = self._candidate_claim_text(item_b).strip()
        if not claim_a or not claim_b:
            return False, scope_similarity, None

        strict = self._strict_nli_contradiction(claim_a, claim_b, rag_cfg)
        if strict is None:
            return False, scope_similarity, None
        if isinstance(strict, tuple):
            is_conflict, contradiction_score = strict
        else:
            # Preserve compatibility with lightweight test doubles and legacy overrides.
            is_conflict = bool(strict)
            contradiction_score = 1.0 if is_conflict else 0.0
        return is_conflict, scope_similarity, float(contradiction_score)

    def _tool_operation_family(self, item: RagCandidate) -> Tuple[Any, ...]:
        """Build a stable family from synchronized Tool role/API metadata."""
        tool = self._tool_from_candidate(item)
        if tool is None:
            return ()
        tool_type = str(getattr(tool, "tool_type", "analytical") or "analytical")
        if tool_type == "action":
            apis = tuple(sorted(getattr(tool, "action_apis", []) or []))
        elif tool_type == "reference":
            apis = tuple(sorted(getattr(tool, "reference_apis", []) or []))
        else:
            apis = tuple(sorted(getattr(tool, "read_apis", []) or []))
        from muse.functional_toolset.functional_toolset_manager import FunctionalToolsetManager
        signature = FunctionalToolsetManager._freeze_operation_value(
            getattr(tool, "mined_operation_signature", []) or []
        )
        if apis:
            return tool_type, apis, signature
        if signature:
            return tool_type, (), signature
        # Retrieval prose may contain the same broad action word in unrelated
        # apps. Without a synchronized API or mined IR, fail open rather than
        # collapsing independently executable capabilities.
        return ()

    @staticmethod
    def _normalized_candidate_quality(item: RagCandidate) -> float:
        """Map the shared deployment utility scale from [-1, 1] into [0, 1]."""
        quality = max(-1.0, min(1.0, float(item.quality)))
        return 0.5 * (quality + 1.0)

    def _candidate_value(
        self,
        item: RagCandidate,
        rag_cfg: SymbolicRecord,
    ) -> float:
        """Combine task relevance with type-comparable deployment quality."""
        quality_weight = max(
            0.0,
            float(rag_cfg.get("consistency_quality_weight", 0.1)),
        )
        return float(item.relevance) + quality_weight * (
            self._normalized_candidate_quality(item)
        )

    def _resolve_conflicts(
        self,
        candidates: List[RagCandidate],
        rag_cfg: SymbolicRecord,
        embed_model: SentenceTransformer,
    ) -> Tuple[
        List[RagCandidate],
        Dict[Tuple[str, str], str],
    ]:
        """
        Cross-type consistency filtering after MMR.

        Role rules:
        - Apply NLI only to declarative assets. Retain Tools alongside declarative assets.
        - Deduplicate Tools only by operation family.
        - Resolve Principle/Experience conflicts by query-aware value, while deduplicating Tools stably by quality and relevance.
        """
        if not candidates or len(candidates) <= 1:
            return candidates, {}

        priority = {"principle": 3, "experience": 2, "tool": 1}

        # Principle first is only a stable cross-type tie-break. Declarative
        # candidates otherwise compete by one query-aware value function.
        def _sort_key(item: Tuple[int, RagCandidate]) -> Tuple[int, float, float, int]:
            idx, cand = item
            primary_score = (
                self._candidate_value(cand, rag_cfg)
                if cand.asset_type in {"principle", "experience"}
                else cand.quality
            )
            return (
                -priority.get(cand.asset_type, 0),
                -primary_score,
                -cand.relevance,
                idx,
            )

        ranked = sorted(enumerate(candidates), key=_sort_key)

        kept: List[Tuple[int, RagCandidate]] = []
        dropped_items: List[str] = []
        drop_reasons: Dict[Tuple[str, str], str] = {}
        for idx, cand in ranked:
            conflicting_keeper = None
            conflict_scope_similarity = 0.0
            conflict_nli_score: Optional[float] = None
            for kept_idx, kept_item in kept:
                is_conflict, scope_similarity, nli_score = self._is_item_pair_conflict(
                    cand,
                    kept_item,
                    rag_cfg,
                    embed_model,
                )
                if is_conflict:
                    conflicting_keeper = (kept_idx, kept_item)
                    conflict_scope_similarity = scope_similarity
                    conflict_nli_score = nli_score
                    break

            if conflicting_keeper is None:
                kept.append((idx, cand))
                continue

            keeper_idx, keeper = conflicting_keeper
            cand_type = cand.asset_type
            keeper_type = keeper.asset_type

            if cand_type == keeper_type:
                use_query_value = cand_type in {"principle", "experience"}
                cand_score = (
                    self._candidate_value(cand, rag_cfg)
                    if use_query_value
                    else cand.quality
                )
                keeper_score = (
                    self._candidate_value(keeper, rag_cfg)
                    if use_query_value
                    else keeper.quality
                )
                if cand_score > keeper_score:
                    kept = [(ki, kv) for ki, kv in kept if ki != keeper_idx]
                    kept.append((idx, cand))
                    score_name = "value" if use_query_value else "quality"
                    detail = (
                        f"{keeper_type}:{keeper.asset_id}"
                        f"(relevance={keeper.relevance:.3f},quality={keeper.quality:.3f},"
                        f"{score_name}={keeper_score:.3f})"
                        f" replaced by {cand_type}:{cand.asset_id}"
                        f"(relevance={cand.relevance:.3f},quality={cand.quality:.3f},"
                        f"{score_name}={cand_score:.3f})"
                        f" scope_similarity={conflict_scope_similarity:.3f}"
                        f" nli_score={float(conflict_nli_score or 0.0):.3f}"
                    )
                    dropped_items.append(detail)
                    drop_reasons[(keeper_type, keeper.asset_id)] = detail
                    continue

            elif {cand_type, keeper_type} == {"principle", "experience"}:
                cand_value = self._candidate_value(cand, rag_cfg)
                keeper_value = self._candidate_value(keeper, rag_cfg)
                cand_wins_tie = (
                    abs(cand_value - keeper_value) <= 1e-12
                    and cand_type == "principle"
                )
                if cand_value > keeper_value + 1e-12 or cand_wins_tie:
                    kept = [(ki, kv) for ki, kv in kept if ki != keeper_idx]
                    kept.append((idx, cand))
                    detail = (
                        f"{keeper_type}:{keeper.asset_id}"
                        f"(relevance={keeper.relevance:.3f},quality={keeper.quality:.3f},value={keeper_value:.3f})"
                        f" replaced by {cand_type}:{cand.asset_id}"
                        f"(relevance={cand.relevance:.3f},quality={cand.quality:.3f},value={cand_value:.3f})"
                        f" scope_similarity={conflict_scope_similarity:.3f}"
                        f" nli_score={float(conflict_nli_score or 0.0):.3f}"
                    )
                    dropped_items.append(detail)
                    drop_reasons[(keeper_type, keeper.asset_id)] = detail
                    continue

            cand_value = self._candidate_value(cand, rag_cfg)
            keeper_value = self._candidate_value(keeper, rag_cfg)
            detail = (
                f"{cand_type}:{cand.asset_id}"
                f"(relevance={cand.relevance:.3f},quality={cand.quality:.3f},value={cand_value:.3f}) removed by "
                f"{keeper_type}:{keeper.asset_id}"
                f"(relevance={keeper.relevance:.3f},quality={keeper.quality:.3f},value={keeper_value:.3f})"
                f" scope_similarity={conflict_scope_similarity:.3f}"
                f" nli_score={float(conflict_nli_score or 0.0):.3f}"
            )
            dropped_items.append(detail)
            drop_reasons[(cand_type, cand.asset_id)] = detail

        keep_idx = {idx for idx, _ in kept}
        filtered = [it for i, it in enumerate(candidates) if i in keep_idx]
        if rag_cfg.get("consistency_conflict_log", False) and dropped_items:
            self.logger.info(
                f"[RAG consistency] dropped={len(dropped_items)} kept={len(filtered)} "
                f"from_selected={len(candidates)} detail={dropped_items[:10]}"
            )
        return filtered, drop_reasons


    def _format_rag_message(
        self,
        selected: List[SymbolicRecord],
        include_tool_code: bool,
        tool_manager: FunctionalToolsetManager,
        current_query: Optional[str],
    ) -> str:
        """
        Assemble the final XML prompt asking the LLM to emit and call functions itself, together with in-context arbitration rules.
        """
        if not selected: return ""
        pri = [it["text"] for it in selected if it.get("type") == "principle" and it.get("text")]
        experience = [it["text"] for it in selected if it.get("type") == "experience" and it.get("text")]
        tools = [it for it in selected if it.get("type") == "tool"]

        parts = ["<retrieved_knowledge>"]
        if pri:
            parts.append("## Principles (Apply Only When the Trigger Fits)")
            parts.extend([f"- {p}" for p in pri])
        if experience:
            parts.append("## Memories (Task-Specific Lessons)")
            parts.extend([f"- {m}" for m in experience])

        if tools:
            parts.append("## Tools (Available Functions)")
            parts.append("INSTRUCTION: Inspect the emitted implementations below. If one fits the task, call it directly by name; the runtime expands that exact definition before execution.")
            for it in tools: parts.append(f"- {it.get('text','')}")

            if include_tool_code and tool_manager:
                tool_items = [it.get("payload") for it in tools if it.get("payload")]
                code_part = tool_manager.get_toolset_code(tool_items)
                if code_part.strip():
                    parts.extend(["\n### Tool Source Code (inspect before calling):", "```python\n" + code_part.strip() + "\n```"])

        parts.append("</retrieved_knowledge>")

        parts.append(self._resolution_rules(current_query))
        return "\n".join(parts).strip()



    # ------------------------------------------------------------------
    # Query extraction
    # ------------------------------------------------------------------

    @staticmethod
    def extract_task_query(
        task_obj: Optional[Task],
        env_init_state: Optional[EnvironmentStateRef],
    ) -> str:
        current_query = ""
        if task_obj and task_obj.query:
            current_query = task_obj.query
        elif env_init_state:
            if isinstance(env_init_state, list):
                for msg in env_init_state:
                    if msg.get("role") == "user":
                        current_query = msg.get("content", "")
                        break
            elif isinstance(env_init_state, dict):
                current_query = env_init_state.get("content", "")
        return current_query

    # ------------------------------------------------------------------
