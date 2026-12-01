from __future__ import annotations

import json
from time import perf_counter
from copy import deepcopy
from collections.abc import Mapping, Sequence
from typing import List, Dict, Set, Tuple, TYPE_CHECKING
from loguru import logger

from muse.metacognitive_gating.symbolic_evidence import build_symbolic_evidence, summarize_window_exposure
from muse.metacognitive_gating.diagnosis_evidence import (
    ROUTES, failed_before_interaction, family_id,
    sample_cases, succeeded, format_diagnostic_trajectory,
)
from muse.metacognitive_gating.trajectory_abstraction import (
    extract_trace_facts, render_trace_facts, render_diagnostic_trace,
)
from muse.metacognitive_gating.principle_support import sample_with_principle_support
from muse.metacognitive_gating.principle_review import build_principle_review_sources
from muse.metacognitive_gating.symbolic_inspection import experience_review_candidates
from muse.metacognitive_gating.diagnostic_overview import build_task_overview
from muse.metacognitive_gating.review_contract import (
    REVIEW_INSTRUCTIONS, UncertainReviewError, InconsistentReviewError, review_schema,
    validate_review_assessment, model_closure_conflicts, tool_operation_candidates, model_failed_task_checklist,
)
from muse.metacognitive_gating.deployment_window import DeploymentWindowSelector
from muse.metacognitive_gating.structured_routing import (
    build_evidence_registry, render_registry, routing_schema, decode_route_objects, validate_route,
    EvidenceReferenceError, evidence_patch_schema, apply_evidence_patch, evidence_repair_context,
)

if TYPE_CHECKING:
    from muse.agents import MUSEAgent


MODULE_ADMISSION_POLICY = """Module admission policy (four independent decisions):
For symbolic routing, follow: interaction evidence -> capability deficiency OR consolidation need -> suitable module(s). First identify the capability demand across successful and failed cases, then select its evolutionary response. Deficiencies include unreliable situational guidance, repeated construction effort, missing operational abstractions and inadequate cross-scenario guidance. Consolidation may be warranted by recurring effective strategies even without task failure or declining aggregate performance; do not invent a deficiency to justify it. Reusable material alone is not sufficient: explain its concrete value for the observed capability demand. The same evidence may support complementary symbolic and Model improvements.

For each symbolic module, use its existing reason to summarize four linked points: observed behavior -> capability deficiency or consolidation need -> coverage by actually exposed assets -> specific contribution of this module (or why none is supported). These are concise evidence-based conclusions, not private deliberation. A closure must establish absent need, adequate existing coverage, or insufficient evidence; error type or success alone is not a closure criterion. Missing exposure does not establish absence from the entire bank. Only Principle additionally returns source_experience_ids identifying visible Experiences considered for promotion; use [] when closing without such sources. Follow the supplied JSON schema, including assessment during review; do not add unspecified fields or scores.

Gating opens an opportunity to generate and verify candidates; it does not certify a candidate for deployment. Source eligibility, construction and cross-task/static A/B admission remain the responsibility of the corresponding evolution module. Principle specifically needs observable Experience promotion support: repeated exposure of the same experience content in independent sampled tasks is only a prerequisite, never proof of use, quality or causality. Inspect positive behavior and feedback before diagnosing promotion value. The generator subsequently checks eligible training Experiences and promotes those Experiences. Window trajectories are diagnostic evidence, not a direct Principle construction or admission source.

For Experience and Tool, decide whether the observed capability need has a concrete symbolic improvement worth generating and testing. Do not require the module to be indispensable, the agent to be unable to recover, or a trained candidate's benefit to be proven already. Later generation and validation use training material; deployment-window trajectories are diagnostic evidence only.

For Experience and Tool reasons, name the best-supported concrete guidance or operation unit considered, its evidence and expected contribution, then decide. When closing, explain why that particular candidate adds no useful guidance/abstraction or lacks support. Do not substitute 'recovered', 'standard API usage', 'different task goals' or 'not complex' for this assessment. Both enabled and disabled decisions remain valid; do not invent candidates or activate modules merely because the bank is empty.

1. evolve_experience (Experience): identify a situation/trigger and a reusable action, interpretation rule or recovery guard that would reduce avoidable mistakes, exploration or omissions, or retain a useful observed strategy beyond actually exposed guidance. One supported case can suffice. Recovering after discovering the correct return structure, token scope or operation order can reveal exactly what should be retained; recovery does not erase that opportunity. Inspect the remaining requested effects and evaluator outcome separately. Close when no concrete useful guidance can be supported, the incident has no reusable lesson, or actually exposed Experiences already provide adequate guidance without a useful refinement. Do not require persistent failure or exclude guidance merely because Model can learn the same behavior.

2. evolve_principle: diagnose a shared behavioral-guidance need across cases or an opportunity to consolidate recurring effective strategies into broader guidance. Enable only for promotion of actually exposed, recurring Experiences listed in principle_support. Shared errors or a desirable general rule alone do not establish Experience promotion demand. Return nonempty source_experience_ids when enabled; cite action/feedback evidence from at least two distinct sampled tasks that exposed each source. Inspect whether the related behavior and feedback provide repeated positive support, including useful successful substeps or recovery in otherwise failed tasks. Exposure frequency, a task success beside exposure, or absence of an existing Principle alone is insufficient. Explain the shared trigger, action and guard, the positive support, and why abstraction adds cross-scenario value over retaining the Experiences. When inspected behavior establishes absent or insufficient positive support, close the route. If support cannot be assessed, report uncertainty rather than a verified closure. For a closure despite repeated positive support, explain why abstraction adds no useful cross-scenario trigger/action/guard beyond those Experiences; their existing effectiveness alone is not a reason to close. Do not infer actual use of optional guidance or causal benefit. Training eligibility/utility scores and A/B results remain hidden and must not be requested. The separate generator still promotes eligible training Experiences, never evaluation trajectories.

3. evolve_toolset (Tool): identify a supported operation unit with reusable inputs/results, dependencies and a concrete saving in construction effort, repeated steps or error risk. Compare shared suboperations rather than complete task workflows. Repeated pagination/filtering, identifier matching or ordered dependent operations may qualify even when all atomic APIs exist and handwritten execution succeeds. A single task may establish the value when it repeats a parameterizable operation or demonstrates a concrete reusable sequence with that benefit. Neither multiple failed tasks nor a complex end-to-end workflow is required. Close when no useful unit is supported, exposed callable Tools already cover it, or encapsulation offers no concrete benefit. Merely wrapping an ordinary API call is insufficient.

4. evolve_model: decide whether the sampled evidence identifies a worthwhile behavior improvement to learn. Enable for omitted requested actions, misunderstanding the goal, failing to use available information, or faulty code/ineffective strategies that materially harmed task completion, when you can specify the better behavior and why learning it would help. One task can provide sufficient evidence; cross-task recurrence, repeated mistakes despite feedback, and persistence across evaluations strengthen the case but are NOT prerequisites. Normally keep Model disabled for an isolated mistake that the agent promptly corrected, followed by successful task completion with no material remaining weakness. Also keep it disabled when no concrete behavior improvement can be identified or the only evidence is a verified external outage or unavailable information. Symbolic guidance being useful does NOT exclude Model training: enable Experience/Principle/Toolset and Model together when both have evidence; do not require Symbolic repairs to fail first. Low SR, elapsed rounds, and training frequency alone are not admission criteria.

For an enabled Model route, explain the observed behavior, the desired behavior, and the expected benefit of learning that behavior, grounded in the cited tasks. A generic label such as 'reasoning weakness' is insufficient. For a disabled Model route, explicitly compare each failed task's requested effects with observed actions and evaluator outcome, and explain why there is no worthwhile remaining behavior improvement. Include successful recovery where relevant; partial action completion or execution success does not establish fulfillment of the original request. Do not substitute absence of broad, fundamental or persistent deficits for this assessment. Summarize in reason; during review, also complete the required assessment.failed_task_reviews using the supplied schema. Do not add budget tiers or unspecified fields.
"""



class MetacognitiveGatingManager:
    """
    MUSE Metacognitive Manager.

    Responsibilities:
    1. Maintain a sliding window of recent rollout states.
    2. Monitor the moving-average system success rate (SR).
    3. Gate whether evolution should be triggered.
    4. Attribution routing: analyze bad cases with an LLM to select underlying modules to evolve (Experience/Principle/Toolset/Model).
    """
    def __init__(self, config: Dict, agent: MUSEAgent):
        self.config = config
        self.agent = agent
        self.logger = logger

        # Read configuration.
        from muse.configuration import get_metacognitive_gating_config
        meta_cfg: Dict = get_metacognitive_gating_config(self.config)
        self.enabled = bool(meta_cfg.get("enabled", True))
        self.window_size = meta_cfg.get("window_size", 32)
        self.pseudo_init_size = meta_cfg.get("pseudo_init_size", self.window_size)
        self.threshold = meta_cfg.get("threshold", 0.1)
        self.accumulate_step = meta_cfg.get("accumulate_step", 200)
        self.max_cases = meta_cfg.get("max_cases", 10)
        self.routing_policy = meta_cfg.get("routing_policy", "metacognitive")
        if self.routing_policy not in ("metacognitive", "random_budget"):
            raise ValueError(f"Unknown metacognitive routing_policy: {self.routing_policy!r}")
        self.random_schedule = None
        self.random_routing_index = 0
        self.last_random_routing = {}
        if self.routing_policy == "random_budget":
            from muse.metacognitive_gating.random_budget import RandomBudgetSchedule
            bank = getattr(getattr(agent, "experience_manager", None), "experiences", [])
            self.random_schedule = RandomBudgetSchedule(
                config, self._configured_routing(), initial_experience_count=len(bank or []),
            )

        # --- Internal state maintenance ---
        self.current_iter = 0         # Total real tasks processed so far.
        self.last_evolve_iter = 0     # Task count at the previous evolution trigger.
        self.window_history: List[Dict] = []
        self.last_diagnosed_routing: Dict[str, bool] = {}
        self.last_effective_routing: Dict[str, bool] = {}
        self.last_diagnosis_text: str = ""
        self.last_diagnosed_details: Dict[str, object] = {}
        self.last_diagnosis_source = "not_run"
        self.last_diagnosis_error = ""
        self.last_structured_response = ""
        self.last_sampled_task_ids: List[str] = []
        self.diagnosis_cases: List[Dict] | None = None
        self.evaluation_history: List[Dict] = []
        self.last_diagnosis_attempts: List[Dict] = []
        self.last_diagnosis_prompt = ""
        self.last_case_inputs = []
        self.last_evidence_registry = {}
        self.last_diagnosis_status = "not_run"
        self.last_route_errors = {}
        self.last_unresolved_routes = []
        self.last_fallback_routes = []
        self.last_all_disabled_review = {}
        self.last_symbolic_closure_review = {}
        self.learning_evidence = {}
        self.training_task_ids = set()
        self.training_usage_contexts = {}
        self.decision_context = {}
        self.component_feedback = []
        self._last_evaluation_outcomes: Dict[str, bool] = {}
        self._last_evaluation_task_ids: Set[str] = set()

        # Initialize the sliding window optimistically.
        self.reset_window()

    def reset_window(self):
        """
        Reset the sliding window to its optimistic initial state and update the last evolution position.
        Typically called at system startup or after a global evolution round.
        """
        self.logger.info(f"🧠 [MetacognitiveGating] Resetting sliding window to Optimistic Initial State.")
        self.window_history = [{'success': True, 'pseudo': True}] * self.pseudo_init_size
        self.diagnosis_cases = None
        # Record progress at trigger/reset as the starting point for accumulating the next round's steps.
        self.last_evolve_iter = self.current_iter

    def update_window(self, new_results: Sequence[Mapping[str, object]]) -> None:
        """Add evaluation results to the sliding window and automatically count real interactions."""
        if isinstance(new_results, Mapping) or not isinstance(new_results, Sequence):
            raise TypeError(
                "update_window expects a sequence of rollout result records, "
                f"got {type(new_results).__name__}"
            )
        self.diagnosis_cases = None
        for r in new_results:
            if not isinstance(r, Mapping):
                raise TypeError(
                    "update_window expects rollout result records, "
                    f"got item {type(r).__name__}"
                )
            if failed_before_interaction(r):
                continue
            # Only real interactions, excluding synthetic initialization records, count toward total system steps.
            if not r.get('pseudo', False):
                self.current_iter += 1
                self.window_history.append(dict(r))

        # self.window_history.extend(new_results)

        # Truncate the window to maintain its size.
        if len(self.window_history) > self.window_size:
            self.window_history = self.window_history[-self.window_size:]

    def set_deployed_window(self, results):
        """Replace the diagnostic window with bounded observations of deployed state."""
        if not hasattr(self, "_deployment_window_selector"):
            self._deployment_window_selector = DeploymentWindowSelector()
        self.window_history = self._deployment_window_selector.select(results, self.window_size)
        self.diagnosis_cases = list(self.window_history)

    def update_evaluation(self, results: Sequence[Mapping[str, object]], *, select_window=True) -> None:
        """Keep full metrics for records, but diagnose only the bounded deployed window."""
        self.update_window(results)
        evaluation_cases = [r for r in results if not r.get("pseudo", False)]
        full_valid_cases = [dict(r) for r in evaluation_cases if not failed_before_interaction(r)]
        if select_window:
            self.set_deployed_window(results)
        if not evaluation_cases:
            return
        outcomes = {str(r.get("task_id", "Unknown")): succeeded(r) for r in full_valid_cases}
        previous = self._last_evaluation_outcomes
        failures = {key for key, success in outcomes.items() if not success}
        persistent = sorted(key for key in failures if key in previous and not previous[key])
        task_ids = {str(r.get("task_id", "Unknown")) for r in evaluation_cases}
        sr = sum(succeeded(r) for r in evaluation_cases) / len(evaluation_cases)
        comparable = bool(self.evaluation_history) and task_ids == self._last_evaluation_task_ids
        self.evaluation_history.append({
            "evaluation_index": self.current_iter,
            "task_count": len(evaluation_cases),
            "family_count": len({family_id(r) for r in evaluation_cases}),
            "diagnostic_task_count": len(self.window_history),
            "infrastructure_failure_count": len(evaluation_cases) - len(full_valid_cases),
            "success_rate": sr,
            "mean_score": sum(float(r.get("score", 0) or 0) for r in evaluation_cases) / len(evaluation_cases),
            "same_task_set_as_previous": comparable,
            "success_rate_delta": sr - self.evaluation_history[-1]["success_rate"] if comparable else None,
            "preceding_effective_routes": dict(self.last_effective_routing),
            "persistent_failure_count": len(persistent),
            "persistent_failure_task_ids": persistent[:20],
            "interpretation": "Outcome of evaluated candidate, not proof of causal module benefit or currently deployed state after rollback.",
        })
        self.evaluation_history = self.evaluation_history[-5:]
        self._last_evaluation_outcomes = outcomes
        self._last_evaluation_task_ids = task_ids

    def _sample_diagnosis_cases(self, cases):
        return sample_cases(cases, self.max_cases)

    def _skip_routing(self):
        """Invalid/absent evidence must not force any training, even in debug mode."""
        self.last_diagnosed_routing = {}
        self.last_effective_routing = {key: False for key in self._configured_routing()}
        return dict(self.last_effective_routing)

    def get_moving_average_sr(self) -> float:
        """Compute the moving-average success rate in the current window."""
        if not self.window_history:
            return 0.0
        success_count = sum(1 for item in self.window_history if item.get('success', False))
        return success_count / len(self.window_history)

    def should_evolve(self, force:bool=False) -> bool:
        """
        [Binary decision] Should evolution be triggered?
        Trigger conditions:
        1. Success rate falls below the threshold (Performance Gap).
        2. Accumulated steps reach the mandatory evolution interval (Accumulative).
        """
        if force:
            return True
        current_sr = self.get_moving_average_sr()
        steps_since_last = self.current_iter - self.last_evolve_iter

        force_evolve = steps_since_last >= self.accumulate_step
        sr_triggered = current_sr < self.threshold

        is_triggered = force_evolve or sr_triggered

        if is_triggered:
            trigger_type = "Accumulative" if force_evolve else "Performance Gap"
            self.logger.warning(
                f"🧠 [MetacognitiveGating] Triggered [{trigger_type}]: "
                f"Current SR = {current_sr:.2%} (Th={self.threshold}) | "
                f"Steps = {steps_since_last}/{self.accumulate_step} | Total = {self.current_iter}"
            )
        else:
            self.logger.info(
                f"🧠 [MetacognitiveGating] Monitoring: SR = {current_sr:.2%} (Th={self.threshold}) | "
                f"Steps = {steps_since_last}/{self.accumulate_step} | Total = {self.current_iter}"
            )

        return is_triggered

    @staticmethod
    def _truncate_with_context(text: str, max_chars: int) -> str:
        """Bound diagnostic text while retaining initial and final evidence."""
        text = str(text)
        max_chars = max(1, int(max_chars))
        if len(text) <= max_chars:
            return text
        marker = f"\n... [Content Truncated, Total Length: {len(text)}] ...\n"
        if len(marker) >= max_chars:
            return text[:max_chars]
        remaining = max_chars - len(marker)
        head_chars = int(remaining * 0.6)
        tail_chars = remaining - head_chars
        return text[:head_chars] + marker + text[-tail_chars:]

    def _format_trajectory_for_diagnosis(
        self,
        trajectory: List[Dict],
        max_steps: int = 30,
        max_chars: int = 12000,
    ) -> Tuple[str, str]:
        return format_diagnostic_trajectory(trajectory, max_steps, max_chars)

    def _configured_routing(self) -> Dict[str, bool]:
        engine_config = self.config.get("engine", {})
        return {
            "evolve_experience": bool(
                engine_config.get("evolve_experience", False)
            ),
            "evolve_principle": bool(
                engine_config.get("evolve_general_principles", False)
            ),
            "evolve_toolset": bool(
                engine_config.get("evolve_functional_toolset", False)
            ),
            "evolve_model": bool(engine_config.get("evolve_model", False)),
        }

    @staticmethod
    def _validate_routing_evidence(
        details: Dict[str, object],
        sampled_task_ids: Set[str],
        principle_source_ids: Set[str] | None = None,
    ) -> None:
        """Reject hallucinated or insufficient evidence before routing."""
        allowed_task_ids = {str(task_id) for task_id in sampled_task_ids}
        routes = details.get("routes")
        if not isinstance(routes, Mapping):
            raise ValueError("Structured routing details require route evidence")

        for route_key, route_detail in routes.items():
            if not isinstance(route_detail, Mapping):
                raise ValueError(f"Structured routing entry {route_key} is invalid")
            evidence_task_ids = [
                str(task_id)
                for task_id in route_detail.get("evidence_task_ids", []) or []
            ]
            route_allowed_ids = allowed_task_ids
            unknown_ids = sorted(set(evidence_task_ids) - route_allowed_ids)
            if unknown_ids:
                raise ValueError(
                    "Routing evidence_task_ids must come from sampled task IDs; "
                    f"{route_key} referenced {unknown_ids}"
                )

            enabled = bool(route_detail.get("enabled", False))
            distinct_ids = set(evidence_task_ids)
            if enabled and not distinct_ids:
                raise ValueError(
                    f"Structured routing enabled route {route_key} without "
                    "valid evidence task IDs"
                )

    def resolve_routing(
        self,
        diagnosed_routing: Dict[str, bool],
    ) -> Dict[str, bool]:
        """Apply hard component switches and the debug full-flow policy."""
        configured = self._configured_routing()
        self.last_diagnosed_routing = dict(diagnosed_routing)
        from muse.configuration import get_metacognitive_gating_config
        force_enabled = bool(
            get_metacognitive_gating_config(self.config).get(
                "force_enabled_routes", True
            )
        )
        if force_enabled:
            effective = configured
        else:
            effective = {
                key: bool(configured[key] and diagnosed_routing.get(key, False))
                for key in configured
            }
        self.last_effective_routing = dict(effective)
        return effective


    async def diagnose_and_route(self) -> Dict[str, bool]:
        """Return configured routing or diagnose the current window with Agent."""
        self.last_diagnosis_text = ""
        self.last_diagnosed_details = {}
        self.last_diagnosed_routing = {}
        self.last_effective_routing = {}
        self.last_diagnosis_source = "not_run"
        self.last_diagnosis_error = ""
        self.last_structured_response = ""
        self.last_sampled_task_ids = []
        self.last_diagnosis_attempts = []
        self.last_diagnosis_prompt = ""
        self.last_case_inputs = []
        self.last_evidence_registry = {}
        self.last_diagnosis_status = "not_run"
        self.last_route_errors = {}
        self.last_unresolved_routes = []
        self.last_fallback_routes = []
        self.last_all_disabled_review = {}
        self.last_symbolic_closure_review = {}
        self.last_random_routing = {}
        if self.random_schedule is not None:
            index = self.random_routing_index
            exhausted = index >= self.random_schedule.horizon
            routing = self.random_schedule.route(index)
            self.last_diagnosis_source = "random_budget_exhausted" if exhausted else "random_budget"
            self.last_diagnosis_status = "not_applicable"
            self.last_effective_routing = dict(routing)
            self.last_diagnosed_details = {"routes": {
                key: {"enabled": enabled, "decision_source": self.last_diagnosis_source,
                      "reason": ("Random activation budget exhausted; no further evolution scheduled."
                                 if exhausted else
                                 f"Fixed random plan round {index + 1}: scheduled={enabled}; no LLM diagnosis or outcome-based selection.")}
                for key, enabled in routing.items()
            }}
            self.last_random_routing = {
                "plan_id": self.random_schedule.plan_id, "round": index + 1,
                "horizon": self.random_schedule.horizon, "exhausted": exhausted,
                "planned_routing": dict(routing),
            }
            if not exhausted:
                self.random_routing_index += 1
            self.logger.info(f"[RandomRouting] round={index + 1} routing={routing} exhausted={exhausted}")
            return routing
        if not self.enabled:
            self.last_diagnosis_source = "disabled"
            self.last_diagnosis_status = "disabled"
            configured = self._configured_routing()
            return self.resolve_routing(configured)
        """
        [Metacognitive Regulation]
        Sample mixed cases, both successes and failures, from the window for agent self-reflection:
        1. Causes of failure, triggering correction.
        2. Shared success patterns, triggering abstraction/consolidation.
        Produce a diagnosis determining which modules may evolve.
        """
        # 1. Extract real cases, excluding synthetic initialization records.
        real_cases = [r for r in self.window_history if not r.get("pseudo", False) and not failed_before_interaction(r)][-max(1, int(self.window_size)):]
        self.last_window_summary = summarize_window_exposure(real_cases)
        self.last_window_summary["task_outcomes"] = [
            {"task_id": row.get("task_id"), "family_id": family_id(row),
             "success": row.get("success"), "score": row.get("score"),
             "step_count": row.get("step_count"),
             "termination_reason": row.get("termination_reason") or row.get("finish_reason") or "unknown"}
            for row in real_cases
        ]

        if not real_cases:
            self.last_diagnosis_source = "no_real_cases"
            self.last_diagnosis_status = "no_evidence"
            self.logger.warning("[MetacognitiveGating] No concrete cases; skipping evolution.")
            return self._skip_routing()

        # 2. Balanced sampling of good and bad cases.
        sampled_cases, principle_support = sample_with_principle_support(real_cases, self.max_cases)
        review = self.last_all_disabled_review = {
            "scope": "bounded current deployment window; not an exhaustive evaluation",
            "max_additional_samples": 1,
            "max_cases_per_sample": min(10, max(0, int(self.max_cases))),
            "max_attempts_per_stage": 2,
            "max_model_closure_reviews": 1,
            "stages": [], "reviewed_task_ids": [], "remaining_task_ids": [],
            "confirmed_all_disabled": False, "stop_basis": "not_run",
        }
        reviewed = set()
        all_inputs, all_evidence = {}, {}
        previous = {}
        sibling_errors = {}
        stage = "initial"
        while True:
            task_ids = [str(case.get("task_id", "Unknown")) for case in sampled_cases]
            new_task_ids = [tid for tid in task_ids if tid not in reviewed]
            note = ""
            if stage != "initial":
                failed_ids = [str(case.get("task_id", "Unknown")) for case in sampled_cases
                              if not succeeded(case)]
                note = (
                    "\nCLOSURE REVIEW: " + stage + ". This is a fresh assessment of closure, not JSON repair. "
                    "Do not defer to previous negative judgments. No route is forced open. "
                    "For EVERY failed sampled task, compare the original requirement, actual actions and paired feedback, "
                    "evaluator outcome, and remaining unmet need. Address that requirement -> action -> outcome -> remaining need "
                    "chain explicitly in the relevant route reasons, with context and action/feedback Evidence IDs. "
                    "A score below success cannot be dismissed merely because execution succeeded or an answer was returned. "
                    "Separate recovered local errors from unfulfilled requested effects. Where source text is incomplete, state uncertainty. "
                    "For each closure explain why its potential contribution is absent, already covered, or unsupported by the inspected facts. "
                    "For Model a local material omission can suffice; broad, fundamental or persistent deficits are not prerequisites. "
                    "For Principle examine abstraction value of recurring exposed Experiences even when their behaviors already work; "
                    "success does not remove promotion value. Preserve the program's valid prerequisite closure when support is absent. "
                    "For Tool examine reusable operational structure and benefit even when standard APIs exist. "
                    "Return the existing route schema only. Failed task IDs requiring reassessment: "
                    + json.dumps(failed_ids)
                )
                if stage in ("focused_reassessment", "model_closure_review"):
                    note += ("\nPrevious stage decisions (hypotheses to reassess, not evidence): "
                             + json.dumps({key: {"enabled": value["enabled"], "reason": value["reason"]}
                                           for key, value in previous.items()}, ensure_ascii=False))
                if stage == "model_closure_review":
                    note += ("\nReassess ONLY Model. Other modules retain their accepted judgments. "
                             "Address EVERY failed sampled task, including repeated errors despite feedback, "
                             "unsupported relative-date assumptions and unfulfilled requested side effects. "
                             "If you change the previous Model decision, explain which evidence warrants the change. "
                             "A verified external failure or absence of a supported learning benefit may still justify closure.")
                if stage == "additional_sample":
                    note += ("\nThese are additional, previously unreviewed tasks from the SAME deployment window. "
                             "Judge them from their supplied evidence; previous-stage task details are not present and must not be cited. "
                             "This bounded check does not establish absence of needs in unreviewed window tasks.")
            first_attempt = len(self.last_diagnosis_attempts)
            preserved = ({key: value for key, value in previous.items() if key != "evolve_model"}
                         if stage == "model_closure_review" else None)
            routing = await self._diagnose_sample(
                sampled_cases, principle_support, stage=stage, review_note=note,
                preserved_routes=preserved, preserved_errors=sibling_errors)
            reviewed.update(task_ids)
            all_inputs.update({row["task_id"]: row for row in self.last_case_inputs})
            all_evidence.update(self.last_evidence_registry)
            remaining = [case for case in real_cases
                         if str(case.get("task_id", "Unknown")) not in reviewed]
            review["reviewed_task_ids"] = sorted(reviewed)
            review["remaining_task_ids"] = sorted({str(case.get("task_id", "Unknown")) for case in remaining})
            review["stages"].append({
                "stage": stage, "sampled_task_ids": task_ids, "new_task_ids": new_task_ids,
                "failed_task_ids": [str(case.get("task_id", "Unknown")) for case in sampled_cases if not succeeded(case)],
                "attempt_count": len(self.last_diagnosis_attempts) - first_attempt,
                "diagnosis_status": self.last_diagnosis_status,
                "routing": dict(routing), "routes": deepcopy(self.last_diagnosed_details.get("routes", {})),
                "principle_support": deepcopy(principle_support),
                "unresolved_routes": list(self.last_unresolved_routes),
                "decision_changes": {
                    key: {"before": previous[key]["enabled"], "after": detail["enabled"],
                          "reason": detail["reason"], "source": stage}
                    for key, detail in self.last_diagnosed_details.get("routes", {}).items()
                    if key in previous and previous[key]["enabled"] != detail["enabled"]
                },
            })
            # A sibling's fallback is retained, but must not suppress review of
            # an otherwise valid Model closure.
            if ((any(routing.values()) or self.last_unresolved_routes)
                        and stage == "initial" and not routing["evolve_model"]
                        and self.last_diagnosed_details.get("routes", {}).get("evolve_model", {}).get("enabled") is False
                        and self._configured_routing()["evolve_model"]
                        and any(not succeeded(case) for case in sampled_cases)):
                previous = deepcopy(self.last_diagnosed_details["routes"])
                sibling_errors = dict(self.last_route_errors)
                stage = "model_closure_review"
                continue
            if self.last_unresolved_routes:
                review["stop_basis"] = "unresolved_yaml_fallback"
                break
            if stage == "model_closure_review":
                review["stop_basis"] = "model_closure_review_complete"
                break
            if any(routing.values()):
                review["stop_basis"] = "active_route"
                break
            if any(self.last_diagnosed_routing.values()):
                review["stop_basis"] = "diagnosed_routes_disabled_by_configuration"
                break
            if not sampled_cases:
                review["stop_basis"] = "no_sampled_evidence"
                break
            previous = self.last_diagnosed_details.get("routes", {})
            if stage == "initial":
                stage = "focused_reassessment"
                continue
            if stage == "focused_reassessment" and remaining:
                sampled_cases, principle_support = sample_with_principle_support(remaining, self.max_cases)
                if sampled_cases:
                    stage = "additional_sample"
                    continue
            review["confirmed_all_disabled"] = True
            review["stop_basis"] = ("review_budget_exhausted_all_disabled" if remaining
                                    else "window_exhausted_all_disabled")
            break
        # Review each still-unreviewed symbolic closure independently of active
        # or fallback siblings. Full all-closed reviews already assess these
        # modules; do not repeat them or change their bounded sampling policy.
        configured = self._configured_routing()
        reviewed_symbolic = {key for attempt in self.last_diagnosis_attempts
                            if attempt["stage"] != "initial"
                            for key in attempt["target_modules"] if key != "evolve_model"}
        closures = {
            key: deepcopy(detail)
            for key, detail in self.last_diagnosed_details.get("routes", {}).items()
            if key != "evolve_model" and configured[key] and detail["enabled"] is False
            and detail.get("decision_source") != "window_prerequisite"
            and key not in reviewed_symbolic
        }
        if closures:
            routing = await self._review_symbolic_closures(sampled_cases, principle_support, closures)
            all_inputs.update({row["task_id"]: row for row in self.last_case_inputs})
            all_evidence.update(self.last_evidence_registry)
            audit = self.last_symbolic_closure_review
            review["stages"].append({
                "stage": "symbolic_closure_review", "sampled_task_ids": list(self.last_sampled_task_ids),
                "new_task_ids": [], "attempt_count": audit["attempt_count"],
                "routing": dict(routing), "status": audit["status"],
                "decision_changes": {
                    key: {"before": False, "after": audit["after"][key]["enabled"],
                          "reason": audit["after"][key]["reason"], "source": "symbolic_closure_review"}
                    for key in audit["changed_modules"]
                },
            })
            review["stop_basis"] = ("unresolved_yaml_fallback" if self.last_unresolved_routes
                                    else "symbolic_closure_review_complete")
        self.last_case_inputs = list(all_inputs.values())
        self.last_evidence_registry = all_evidence
        self.last_sampled_task_ids = list(all_inputs)
        return routing

    async def _review_symbolic_closures(self, sampled_cases, principle_support, closures):
        """Verify closures on the same sample, with one bounded local repair."""
        audit = self.last_symbolic_closure_review = {
            "trigger": "configured_unreviewed_symbolic_closures_independent_of_siblings",
            "target_modules": list(closures), "sampled_task_ids": list(self.last_sampled_task_ids),
            "before": deepcopy(closures), "status": "running",
            "assessment_mode": "independent_without_prior_judgments",
        }
        note = (
            "\nINDEPENDENT SYMBOLIC ASSESSMENT: Assess ONLY the requested modules from deployment "
            "evidence. No previous judgments are supplied. Both True and False are valid outcomes. "
            "Use the supplied JSON schema and listed Evidence IDs. Unrequested decisions are preserved."
        )
        first_attempt = len(self.last_diagnosis_attempts)
        started = perf_counter()
        routing = await self._diagnose_sample(
            sampled_cases, principle_support, stage="symbolic_closure_review", review_note=note,
            preserved_routes={key: deepcopy(detail) for key, detail in self.last_diagnosed_details["routes"].items()
                              if key not in closures},
            preserved_errors=dict(self.last_route_errors),
        )
        audit["elapsed_seconds"] = perf_counter() - started
        audit["attempt_count"] = len(self.last_diagnosis_attempts) - first_attempt
        audit["errors"] = {key: error for key, error in self.last_diagnosis_attempts[-1]["errors"].items()
                           if key in closures}
        audit["failed_modules"] = [key for key in closures if key in audit["errors"]]
        audit["after"] = {key: deepcopy(self.last_diagnosed_details["routes"].get(key, {
            "enabled": None, "effective_enabled": routing[key],
            "reason": self.last_route_errors.get(key, ""), "decision_source": "yaml_fallback",
        })) for key in closures}
        audit["changed_modules"] = [key for key in closures if audit["after"][key]["enabled"] is True]
        audit["fallback_modules"] = [key for key in closures if key in self.last_fallback_routes]
        audit["status"] = ("complete" if not audit["failed_modules"] else
                           "failed" if len(audit["failed_modules"]) == len(closures) else "partial")
        self.logger.info(
            f"[MetacognitiveGating] Symbolic closure review status={audit['status']} "
            f"changed={audit['changed_modules']} fallback_modules={audit['fallback_modules']} "
            f"elapsed_seconds={audit['elapsed_seconds']:.3f}"
        )
        return routing

    async def _diagnose_sample(self, sampled_cases, principle_support, *, stage, review_note="",
                               preserved_routes=None, preserved_errors=None):
        """Assess one bounded sample; repair only unresolved routes within this stage."""
        self.last_case_inputs = []
        # Principle must establish actual positive application even when the
        # initial diagnosis enables it; exposure alone never establishes value.
        review_keys = set(ROUTES) if stage != "initial" else {"evolve_principle"}
        self.last_window_summary["principle_support"] = principle_support
        sample_good_num = sum(succeeded(case) for case in sampled_cases)
        sample_bad_num = len(sampled_cases) - sample_good_num
        if not sampled_cases:
            self.last_diagnosis_source = "no_real_cases"
            self.last_diagnosis_status = "no_evidence"
            return self._skip_routing()
        self.last_sampled_task_ids = [str(case.get("task_id", "Unknown")) for case in sampled_cases]

        self.learning_evidence = {}  # Training internals are never diagnostic evidence.

        # 3. Build a holistic reflection prompt containing Score and Status.
        from muse.configuration import get_metacognitive_gating_config
        env_config = self.config.get("env", {})
        diagnosis_config = get_metacognitive_gating_config(self.config)
        diagnosis_case_max_chars = int(
            diagnosis_config.get("diagnosis_case_max_chars", 48000)
        )
        diagnosis_total_max_chars = int(
            diagnosis_config.get("diagnosis_total_max_chars", 480000)
        )
        diagnosis_symbolic_max_chars = int(
            diagnosis_config.get(
                "diagnosis_symbolic_max_chars_per_case", 6000
            )
        )
        diagnosis_symbolic_asset_max_chars = int(
            diagnosis_config.get("diagnosis_symbolic_asset_max_chars", 2400)
        )
        sampled_case_count = max(1, len(sampled_cases))
        separator_chars = max(0, sampled_case_count - 1)
        case_char_budget = min(
            diagnosis_case_max_chars,
            max(
                1,
                (diagnosis_total_max_chars - separator_chars)
                // sampled_case_count,
            ),
        )
        max_interaction_steps = env_config.get(
            "max_interaction_steps",
            env_config.get("max_interation_steps", 30),
        )

        for i, case in enumerate(sampled_cases):
            tid = case.get('task_id', 'Unknown')
            score = case.get('score', 0.0)
            status = "SUCCESS" if succeeded(case) else f"FAILURE (Score: {score:.2f})"
            err = case.get('error', 'None')
            traj = case.get('trajectory', [])
            trajectory_facts = extract_trace_facts(case, step_limit=max_interaction_steps)
            facts = render_trace_facts(trajectory_facts, max(2000, case_char_budget // 4))

            symbolic_budget = min(
                diagnosis_symbolic_max_chars,
                max(1, case_char_budget // 4),
            )
            symbolic_evidence = build_symbolic_evidence(
                case,
                max_chars=symbolic_budget,
                asset_max_chars=diagnosis_symbolic_asset_max_chars,
            )
            trajectory_budget = max(
                1,
                case_char_budget - len(symbolic_evidence) - len(facts) - 2500,
            )

            # Format by extracting the task description and final interaction steps.
            task_desc, last_steps, compression = render_diagnostic_trace(
                traj, max_chars=trajectory_budget,
            )
            task_desc = self._truncate_with_context(
                case.get("task_query") or task_desc,
                min(1800, max(1, case_char_budget // 8)),
            )

            desc = (
                f"### Case {i+1} - Task: {tid} | Status: {status}\n"
                f"Task Description:\n{task_desc}\n\n"
                f"Error Log: {self._truncate_with_context(str(err), 500)}\n\n"
                f"Evaluator verdict and observed code facts (not inferred success):\n{facts}\n\n"
                f"Symbolic Exposure and Runtime Evidence:\n"
                f"{symbolic_evidence}\n\n"
                f"Presentation completeness (original positions, omitted text is unknown):\n"
                f"{json.dumps(compression, ensure_ascii=False)}\n\n"
                f"Last Interactions:\n{last_steps}\n"
                f"{'-'*40}"
            )
            rendered = self._truncate_with_context(desc, case_char_budget)
            self.last_case_inputs.append({"task_id": tid, "rendered": rendered,
                "trajectory_budget_chars": trajectory_budget, "symbolic_chars": len(symbolic_evidence),
                "facts_chars": len(facts), "case_truncated": len(desc) > case_char_budget,
                "trajectory_facts": trajectory_facts, "compression": compression,
                "source_trajectory": traj})

        self.last_evidence_registry = build_evidence_registry(self.last_case_inputs)
        self.last_window_summary['experience_review_candidates'] = experience_review_candidates(
            self.last_case_inputs, self.last_evidence_registry)
        self.last_window_summary['principle_review_sources'] = build_principle_review_sources(
            principle_support, self.last_evidence_registry)
        self.last_window_summary['tool_operation_candidates'] = tool_operation_candidates(
            self.last_case_inputs, self.last_evidence_registry)
        self.last_window_summary['model_failed_tasks'] = model_failed_task_checklist(
            self.last_case_inputs, self.last_evidence_registry)
        review_facts = {
            'experience_review_candidates': self.last_window_summary['experience_review_candidates'],
            'principle_review_sources': self.last_window_summary['principle_review_sources'],
            'tool_operation_candidates': self.last_window_summary['tool_operation_candidates'],
            'model_failed_tasks': self.last_window_summary['model_failed_tasks'],
            'asset_types': {kind: sorted(assets) for kind, assets in self.last_window_summary.get('exposure', {}).items()},
            'principle_sources_are_experiences': sorted(principle_support),
        }
        for case_input in self.last_case_inputs:
            case_input["fact_overview"] = build_task_overview(case_input, self.last_evidence_registry)
        overview_text = json.dumps([case["fact_overview"] for case in self.last_case_inputs],
                                   ensure_ascii=False, separators=(',', ':'))
        cases_text = render_registry(self.last_evidence_registry)

        # 4. Inject the holistic routing prompt.
        prompt = f"""You are the Metacognitive Brain of an autonomous AI agent.
Analyze the recent SUCCESSES and FAILURES below. Return only the requested module decisions directly in the supplied JSON schema. Program-resolved prerequisite decisions are final and are not requested again. Use concise reasons; do not write private deliberation, a prose assessment, quotes, or a completion marker. Evidence IDs already identify the original source text; select IDs instead of copying text.

{MODULE_ADMISSION_POLICY}

{REVIEW_INSTRUCTIONS if stage != "initial" or principle_support else ""}

PROGRAM OBSERVATIONS (structural leads are not activation requirements; asset types are authoritative):
{json.dumps(review_facts, ensure_ascii=False)}

{review_note}

TASK FACT OVERVIEW (all sampled tasks, computed before long-trace presentation):
Evaluator outcome is authoritative for task success. A later execution_success_reported is local feedback, never a replacement for that outcome. Error resolution is not inferred. Submitted call sites, loops and pagination parameters describe code structure, not proof of execution or complete coverage. Repeated call counts count separate submitted messages, not loop iterations. Context IDs support verdicts; behavioral claims must inspect the action/feedback IDs below. Missing IDs, unparseable code and omitted/compressed content are unknown. The full evidence follows; this index does not replace it.
{overview_text}

Program-computed exposure facts for the current deployment window (not the full evaluation):
{json.dumps(self.last_window_summary, ensure_ascii=False)}

Here are the sampled cases:
{cases_text}

Input boundary: Only the current deployment-window interactions and symbolic content actually exposed in them are available. Training tasks, training usage contexts, asset-bank qualification scores, static A/B results and past candidate verification are deliberately excluded. Do not infer their values or use their absence to reject a capability need.

Fact discipline: evaluator success/score is the task verdict, not inferred from an execution message. Do not claim a successful task failed because an action was omitted. A successful task can still show inefficiency or a recovered error. API call sites, loops and pagination advancement are recorded code structure, not proof that every branch executed or all pages were covered. Inspect each cited task's actions and paired feedback before claiming an operation was missing or an error persisted. A later same-API success is recovery evidence to examine, not automatic proof of repair. Missing/truncated text and unparseable code are unknown, never evidence of absence. System examples are not executed actions. Distinguish a step count reaching the limit from a confirmed step-limit termination.
Distinguish evaluator/environment anomalies from genuine agent failures. Compare recurring failures with successful recovery patterns.

Evidence policy:
- Refer to tasks by their literal task IDs, never by Case numbers. Keep each task's request, actions, feedback and outcome together; never transfer a date error or authentication error to another task. Before finalizing, verify each claim against the cited task. An error message listing possible causes does not prove which cause occurred: inspect argument values and return types before claiming token expiry, lost state, or an external fault.
- Evaluator success and score are the task outcome. 'Execution successful' or complete_task() only confirms code execution/termination, NOT that requested side effects or constraints were satisfied. Compare the original request with actual actions. For example, answering a recipe name without sending the requested Phone message is an instruction-following omission, not an evaluator anomaly.
- Agent-generated TypeError, SyntaxError, wrong indexing, ignored feedback, premature termination, and omitted actions are candidate evidence of a behavior improvement. Assess their impact on task completion and whether the agent recovered before deciding to train. Do not relabel them as environment faults simply because an API or credential is involved.
- Reaching the step limit is an outcome, not a root cause. Inspect wasted steps, repeated errors, API discovery loops, and planning before assigning blame. Assert external/evaluator failure only with concrete evidence independent of the agent's own claim of completion; otherwise mark it uncertain.
- Symbolic delivery labels such as retrieved_not_selected describe delivery only; they do not establish evaluator failure or prove a missing asset caused the task failure.
- Error summaries record occurrences, not unresolved failures. Read errors, later_related_actions and paired action/feedback before attributing the final failure to an earlier error. Compare actual arguments before claiming identical retries. Check constraint_evidence and the original request before claiming an operation was omitted; observed transforms (e.g. replace) are concrete counterevidence to "never performed", but not proof of correct scope or final task completion. Missing or truncated supporting evidence requires uncertainty, not a strong absence claim. Cite the action/feedback Evidence IDs supporting behavioral claims, not only the task outcome. Prefer concrete unfulfilled task constraints over a recovered TypeError.
- Trajectory patterns are the primary source of capability demand. For symbolic modules, compare supplied asset contents, applicability and actual exposure (including integrated symbolic assets). Distinguish absent support, inadequate support, and a behavior weakness despite suitable exposed support. For Experience and Tool discovery, an empty bank neither proves a need nor prevents discovery; Principle requires the promotion support specified below; a similar existing asset is not sufficient to close a route. A delivery-only gap does not by itself justify generating a duplicate asset.
- Experience and Principle are exposed optional guidance. Their emitted text is observable, but whether the LLM actually used either one is not. Never infer failure from an empty or absent used field.
- Tool runtime stages are directly observable, but an emitted Tool that was not called is neutral unless the trajectory proves that the Tool was necessary and applicable.
- Retrieved-only or selected-only assets were not exposed. Use their IDs only to diagnose delivery coverage; do not treat their hidden text as model context.

For every module, return a boolean decision and a concise reason grounded in this deployment window. Every enabled route needs at least one listed Evidence ID. Disabled symbolic routes also need Evidence IDs of inspected cases, even when explaining insufficient evidence; the absence of a reusable pattern must be assessed against observed cases. An enabled Principle must identify recurring visible Experiences and positive behavioral support for abstraction; this does not certify hidden training sources or deployment admission. Task IDs and original excerpts are resolved from your evidence_ids. A failure does not justify enabling every module. Use the program's exposure facts accurately and do not invent missing assets, hidden scores or out-of-window history. All four modules may be disabled when supported by the observations.
For each module return enabled, reason and evidence_ids, plus assessment when required by the review schema. Cite only listed Evidence IDs; task IDs are derived by the program and must not be output as evidence IDs. An enabled module needs supporting evidence. Only a disabled Model route may cite []; symbolic closures must cite the cases inspected for absence of a need. Reasons may summarize source code, including abbreviated calls such as create_note(...); no verbatim quotation is required. Evidence provenance does not prove causality: verify the task, actions, feedback and outcome before deciding. Each module is independent; valid Experience and Model learning may proceed together.
"""
        self.logger.info(f"🧠 [MetacognitiveGating] Consulting LLM for evolutionary routing (Sampled {sample_good_num} Good, {sample_bad_num} Bad cases)...")

        conflicts = model_closure_conflicts(self.last_case_inputs)
        if conflicts:
            prompt += (
                "\nProgram-checked counterevidence to Model closure: " + json.dumps(conflicts)
                + "\nThese observations identify failed limit-reaching traces with repeated invalid documentation calls "
                  "or a terminal sequence of identical documentation requests/results or non-executable text with empty feedback. "
                  "Inspect the listed positions: earlier login/setup and local error recovery do not resolve the later stall. "
                  "The observations do not assert which requested effects are absent. Assess the concrete behavior needed "
                  "to make progress; a blanket 'already recovered/no behavior improvement' closure contradicts these facts. "
                  "If you cannot substantiate a decision, report uncertainty instead of inventing successful recovery."
            )
        self.last_diagnosis_prompt = prompt

        accepted = deepcopy(preserved_routes or {})
        if not principle_support:
            context_ids = [eid for eid, row in self.last_evidence_registry.items()
                           if row["kind"] == "evaluation_context"][:2]
            accepted["evolve_principle"] = validate_route("evolve_principle", {
                "enabled": False,
                "reason": "Current sampled deployment evidence lacks identifiable Experience content repeated across two distinct tasks. No observable promotion basis; shared errors alone cannot activate Principle. This is not a claim about hidden training-bank eligibility.",
                "evidence_ids": context_ids, "source_experience_ids": [],
            }, self.last_evidence_registry, self.last_window_summary)
            accepted["evolve_principle"]["decision_source"] = "window_prerequisite"
        preserved_errors = dict(preserved_errors or {})
        pending = [key for key in ROUTES if key not in accepted and key not in preserved_errors]
        errors = dict(preserved_errors)
        error_types = {}
        rejected = {}
        reference_originals = {}
        for attempt in range(2):
            targets = list(pending)
            patches = {key: reference_originals[key] for key in targets if key in reference_originals}
            retry_note = "" if attempt == 0 else (
                "\nRepair ONLY these unresolved modules: " + json.dumps(targets)
                + "\nValidation errors: " + json.dumps(errors)
                + "\nRejected original judgments: " + json.dumps(rejected, ensure_ascii=False)
                + "\nEvidence-only repair modules: " + json.dumps(list(patches))
                + "\nFor evidence-only modules return ONLY evidence_ids. The program freezes enabled, reason "
                  "and source_experience_ids. Select actual supporting evidence from the supplied registry; "
                  "merely sharing a task ID is insufficient. If the evidence cannot support the original reason, "
                  "return evidence_ids=null rather than inventing support or changing the judgment. "
                  "Other unresolved modules need a full reassessment, including an explanation in reason "
                  "if the original decision changes."
                + "\nThe program retains original registered deployment citations and appends your new IDs. "
                  "Return missing supporting IDs; do not rewrite the original decision, reason or assessment. "
                  "If any retained citation or original claim is unsupported, return evidence_ids=null. "
                  "The merged citations must cover EVERY literal task ID and Evidence ID in the frozen reason, "
                  "and candidate citations when present. For behavior claims inspect action/feedback sources; a "
                  "context pointer alone does not prove recovery or an omitted action. If any claim cannot "
                  "be supported, return evidence_ids=null. The index does not authorize rewriting the reason."
                + "\nReference repair index (IDs are pointers, not proof of the claim):\n"
                + json.dumps(evidence_repair_context(patches, self.last_evidence_registry,
                                                    self.last_window_summary), ensure_ascii=False)
                + "\nOther modules are already accepted and cannot be changed. Return only the requested routes."
            )
            self.last_diagnosis_prompt = prompt + retry_note
            record = {"stage": stage, "sampled_task_ids": list(self.last_sampled_task_ids),
                      "attempt": attempt + 1, "target_modules": targets,
                      "prompt": self.last_diagnosis_prompt, "response": "", "errors": {},
                      "original_judgments": deepcopy(rejected),
                      "preserved_sibling_errors": dict(preserved_errors),
                      "input_error_types": dict(error_types),
                      "repair_modes": {key: "evidence_only" if key in patches else
                                       "reassessment" if attempt else "diagnosis" for key in targets},
                      "closure_counterevidence": deepcopy(conflicts),
                      "allowed_fields": {key: ["evidence_ids"] if key in patches else
                                         ["enabled", "reason", "evidence_ids"] +
                                         (["assessment"] if key in review_keys else []) +
                                         (["source_experience_ids"] if key == "evolve_principle" else [])
                                         for key in targets},
                      "context_budget": {"max_input_tokens": int(diagnosis_config.get("diagnosis_max_input_tokens", 196608)),
                          "max_output_tokens": int(diagnosis_config.get("diagnosis_max_tokens", 8192)),
                          "prompt_characters": len(self.last_diagnosis_prompt), "allow_prompt_truncation": False}}
            self.last_diagnosis_attempts.append(record)
            try:
                from vllm import SamplingParams
                from vllm.sampling_params import StructuredOutputsParams
                schema = routing_schema(targets, self.last_evidence_registry, principle_support)
                schema = review_schema(schema, review_keys)
                params = SamplingParams(
                    temperature=0,
                    max_tokens=int(diagnosis_config.get("diagnosis_max_tokens", 8192)),
                    structured_outputs=StructuredOutputsParams(
                        json=evidence_patch_schema(schema, patches)),
                )
                raw = str(await self.agent.async_inference(
                    [{"role": "user", "content": self.last_diagnosis_prompt}],
                    sampling_params=params, remove_thinking=True, enable_thinking=False,
                    max_input_tokens=int(diagnosis_config.get("diagnosis_max_input_tokens", 196608)),
                    allow_prompt_truncation=False,
                ) or "")
                record["response"] = raw
                self.last_diagnosis_text = raw
                self.last_structured_response = raw
                candidates = decode_route_objects(raw)
                if not isinstance(candidates, dict):
                    candidates = {}
                record["candidate_judgments"] = deepcopy(candidates)
                record["decision_changes"] = {}
                for key in targets:
                    candidate = candidates.get(key)
                    try:
                        if key in patches:
                            candidate = apply_evidence_patch(patches[key], candidate, self.last_evidence_registry)
                        if key in review_keys:
                            validate_review_assessment(key, candidate, self.last_evidence_registry,
                                                       self.last_window_summary, check_binding=False)
                        base_candidate = ({k: v for k, v in candidate.items() if k != "assessment"}
                                          if key in review_keys and isinstance(candidate, dict) else candidate)
                        if (key == "evolve_model" and isinstance(base_candidate, dict)
                                and base_candidate.get("enabled") is False and conflicts):
                            raise ValueError("model_closure_contradicts_observed_stalled_trace: "
                                             + json.dumps(conflicts))
                        validated = validate_route(key, base_candidate, self.last_evidence_registry, self.last_window_summary)
                        if key in review_keys:
                            validate_review_assessment(key, candidate, self.last_evidence_registry, self.last_window_summary)
                        if key in review_keys:
                            validated["assessment"] = deepcopy(candidate["assessment"])
                        accepted[key] = validated
                        before = rejected.get(key)
                        if isinstance(before, dict) and type(before.get("enabled")) is bool and before["enabled"] != accepted[key]["enabled"]:
                            record["decision_changes"][key] = {
                                "before": before["enabled"], "after": accepted[key]["enabled"],
                                "reason": accepted[key]["reason"], "source": "reassessment",
                            }
                        errors.pop(key, None)
                        error_types.pop(key, None)
                    except (ValueError, TypeError) as exc:
                        errors[key] = str(exc)
                        error_types[key] = ("inconsistent_review" if isinstance(exc, InconsistentReviewError)
                                            else "uncertain_review" if isinstance(exc, UncertainReviewError)
                                            else getattr(exc, "code", "invalid_structure_or_judgment"))
                        rejected[key] = deepcopy(candidate)
                        if isinstance(exc, EvidenceReferenceError):
                            reference_originals[key] = deepcopy(candidate)
            except Exception as exc:
                for key in targets:
                    errors[key] = f"{type(exc).__name__}: {exc}"
                    error_types[key] = "inference_or_decode_error"
            pending = [key for key in ROUTES if key not in accepted and key not in preserved_errors]
            record["errors"] = {key: errors[key] for key in pending}
            record["error_types"] = {key: error_types[key] for key in pending}
            record["validated_judgments"] = {
                key: {field: deepcopy(accepted[key][field]) for field in
                      ("enabled", "reason", "evidence_ids", "source_experience_ids", "assessment") if field in accepted[key]}
                for key in targets if key in accepted
            }
            record["accepted_modules"] = [key for key in targets if key in accepted]
            self.logger.info(f"[MetacognitiveGating] Structured attempt {attempt + 1}: accepted={record['accepted_modules']} unresolved={pending}")
            if not pending:
                break
            self.logger.warning(f"[MetacognitiveGating] Module diagnosis errors: {record['errors']}")
        # An unverified original False is not a substitute for a failed review.
        # Preserve valid siblings; unresolved modules use the configured policy.
        pending = [key for key in ROUTES if key not in accepted]
        self.last_unresolved_routes = pending
        self.last_route_errors = {key: errors[key] for key in pending}
        self.last_diagnosis_status = "complete" if not pending else "partial" if accepted else "failed"
        llm_accepted = any(detail.get("decision_source") != "window_prerequisite" for detail in accepted.values())
        self.last_diagnosis_source = ("llm" if not pending else "llm_partial_yaml_fallback" if llm_accepted
                                     else "prerequisite_yaml_fallback" if accepted else "yaml_fallback")
        self.last_diagnosis_error = json.dumps(self.last_route_errors) if pending else ""
        self.last_diagnosed_details = {"routes": accepted}
        routing = self.resolve_routing({key: detail["enabled"] for key, detail in accepted.items()})
        # Failed diagnosis is not an all-disabled decision. Only unresolved
        # modules fall back; accepted decisions retain the existing config policy.
        self.last_fallback_routes = list(pending)
        configured = self._configured_routing()
        for key in pending:
            routing[key] = configured[key]
        if pending:
            self.logger.warning(
                f"[MetacognitiveGating] Diagnosis retries exhausted; YAML fallback "
                f"for unresolved modules: { {key: routing[key] for key in pending} }"
            )
        if accepted.get("evolve_principle", {}).get("decision_source") == "window_prerequisite":
            routing["evolve_principle"] = False  # A valid prerequisite closure survives force/YAML policy.
        self.last_effective_routing = dict(routing)
        self.logger.info(f"[MetacognitiveGating] status={self.last_diagnosis_status} routing={routing} unresolved={pending}")
        return routing
