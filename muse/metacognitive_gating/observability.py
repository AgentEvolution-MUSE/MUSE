"""Serializable metacognitive decisions, separate from routing policy."""

from copy import deepcopy
from muse.configuration import get_metacognitive_gating_config


ROUTE_ORDER = ("evolve_experience", "evolve_principle", "evolve_toolset", "evolve_model")


def build_decision_record(manager, routing, *, monitoring=False):
    """Capture the current decision without treating config fallbacks as LLM advice."""
    configured = manager._configured_routing()
    force_enabled = bool(get_metacognitive_gating_config(manager.config).get(
        "force_enabled_routes", getattr(manager, "routing_policy", "metacognitive") != "random_budget",
    ))
    source = "not_triggered" if monitoring else manager.last_diagnosis_source
    details = {} if monitoring else manager.last_diagnosed_details
    fallback_reasons = {
        "disabled": "Metacognitive diagnosis disabled; using global configuration.",
        "no_real_cases": "No real cases available; evolution skipped without forcing training.",
        "diagnosis_error": "Diagnosis retries exhausted; evolution skipped without forcing training.",
    }
    status = "not_triggered" if monitoring else getattr(manager, "last_diagnosis_status", "not_run")
    unresolved = [] if monitoring else list(getattr(manager, "last_unresolved_routes", []))
    fallback = [] if monitoring else list(getattr(manager, "last_fallback_routes", []))
    routes = {}
    for key in ROUTE_ORDER:
        detail = details.get("routes", {}).get(key, {})
        prerequisite = detail.get("decision_source") == "window_prerequisite"
        valid = (prerequisite or source in ("llm", "llm_partial", "llm_partial_yaml_fallback")) and key not in unresolved
        diagnosed = bool(manager.last_diagnosed_routing.get(key, False)) if valid else None
        enabled = False if monitoring else bool(routing.get(key, False))
        if monitoring:
            reason = "Evolution not triggered: success rate and accumulated tasks remain within limits."
        elif prerequisite:
            reason = detail.get("reason", "Window promotion prerequisite not met.")
        elif key in fallback:
            reason = (f"Diagnosis unresolved after retries; using YAML configuration enabled={configured[key]}. "
                      + getattr(manager, "last_route_errors", {}).get(key, ""))
        elif key in unresolved:
            reason = "Diagnosis unresolved; module not activated: " + getattr(manager, "last_route_errors", {}).get(key, "")
        elif source in fallback_reasons:
            reason = fallback_reasons[source] + f" Configured enabled={configured[key]}."
        elif source in ("random_budget", "random_budget_exhausted"):
            reason = detail["reason"]
        elif not configured[key]:
            reason = "Disabled by global configuration."
        elif force_enabled:
            if diagnosed:
                reason = "Enabled by force_enabled_routes, agreeing with diagnosis: " + detail.get("reason", "")
            else:
                reason = "Enabled by force_enabled_routes; global configuration overrides diagnosis."
        else:
            reason = detail.get("reason", "No diagnostic reason available.")
        routes[key] = {
            "configured_enabled": configured[key],
            "diagnosed_enabled": diagnosed,
            "diagnosis_valid": valid,
            "fallback_used": key in fallback,
            "diagnosis_error": "" if monitoring else getattr(manager, "last_route_errors", {}).get(key, ""),
            "effective_enabled": enabled,
            "diagnosis_reason": detail.get("reason", ""),
            "effective_reason": reason,
            "evidence_task_ids": list(detail.get("evidence_task_ids", [])),
            "evidence_ids": list(detail.get("evidence_ids", [])),
            "decision_source": detail.get("decision_source", "llm" if valid else source),
            "source_experience_ids": list(detail.get("source_experience_ids", [])),
            "evidence": deepcopy(detail.get("evidence", [])),
            "assessment": deepcopy(detail.get("assessment")),
        }
    sr = manager.get_moving_average_sr()
    steps = manager.current_iter - manager.last_evolve_iter
    return {
        "schema_version": 9,
        "routing_policy": getattr(manager, "routing_policy", "metacognitive"),
        "random_routing": {} if monitoring else deepcopy(getattr(manager, "last_random_routing", {})),
        "all_disabled_review": {} if monitoring else deepcopy(getattr(manager, "last_all_disabled_review", {})),
        "symbolic_closure_review": {} if monitoring else deepcopy(getattr(manager, "last_symbolic_closure_review", {})),
        "diagnosis_status": status,
        "unresolved_modules": unresolved,
        "fallback_modules": fallback,
        "evidence_registry": {} if monitoring else deepcopy(getattr(manager, "last_evidence_registry", {})),
        "event": "monitoring" if monitoring else "routing",
        "module_order": list(ROUTE_ORDER),
        "activation_vector": [int(routes[key]["effective_enabled"]) for key in ROUTE_ORDER],
        "routes": routes,
        "force_enabled_routes": force_enabled,
        "diagnosis_source": source,
        "diagnosis_error": "" if monitoring else manager.last_diagnosis_error,
        "diagnosis_text": "" if monitoring else manager.last_diagnosis_text,
        "structured_response": "" if monitoring else manager.last_structured_response,
        "diagnosed_details": deepcopy(details),
        "sampled_task_ids": [] if monitoring else list(manager.last_sampled_task_ids),
        "diagnosis_prompt": "" if monitoring else getattr(manager, "last_diagnosis_prompt", ""),
        "diagnosis_case_inputs": [] if monitoring else deepcopy(getattr(manager, "last_case_inputs", [])),
        "learning_evidence": deepcopy(getattr(manager, "learning_evidence", {})),
        "decision_context": deepcopy(getattr(manager, "decision_context", {})),
        "component_feedback": deepcopy(getattr(manager, "component_feedback", [])),
        "diagnosis_attempts": [] if monitoring else deepcopy(getattr(manager, "last_diagnosis_attempts", [])),
        "evaluation_history": deepcopy(getattr(manager, "evaluation_history", [])),
        "diagnosis_pool_source": ("not_used_random_schedule"
                                  if source in ("random_budget", "random_budget_exhausted")
                                  else "deployment_window"),
        "window_exposure_summary": {} if monitoring else deepcopy(getattr(manager, "last_window_summary", {})),
        "diagnosis_pool_size": min(max(1, int(manager.window_size)), sum(not r.get("pseudo", False) for r in manager.window_history)),
        "window": {
            "moving_average_sr": sr,
            "threshold": manager.threshold,
            "size": len(manager.window_history),
            "real_case_count": sum(not item.get("pseudo", False) for item in manager.window_history),
            "current_iter": manager.current_iter,
            "steps_since_last_evolution": steps,
            "accumulate_step": manager.accumulate_step,
            "performance_gap": sr < manager.threshold,
            "accumulative": steps >= manager.accumulate_step,
        },
    }


def decision_metrics(record):
    """Four scalar curves encode the ordered activation vector portably."""
    review = record.get("symbolic_closure_review", {})
    metrics = {
        "Metacognitive/Symbolic_Closure_Review_Count": int(bool(review)),
        "Metacognitive/Symbolic_Closure_Review_Changed_Count": len(review.get("changed_modules", [])),
        "Metacognitive/Symbolic_Closure_Review_Failed_Count": len(review.get("failed_modules", [])),
        "Metacognitive/Symbolic_Closure_Review_Seconds": review.get("elapsed_seconds", 0.0),
        "Metacognitive/Decision_Round": record["decision_round"],
        "Metacognitive/Deployment_Iteration": record["deployment_iteration"],
        "Metacognitive/Evolution_Iteration": record["evolution_iteration"],
        "Metacognitive/Routing_Evaluated": int(record["event"] == "routing"),
        "Metacognitive/Random_Routing": int(record.get("routing_policy") == "random_budget"),
        "Metacognitive/Diagnosis_Available": int(record["diagnosis_source"] in ("llm", "llm_partial", "llm_partial_yaml_fallback")),
        "Metacognitive/Fallback_Used": int(bool(record.get("fallback_modules"))),
        "Metacognitive/Fallback_Count": len(record.get("fallback_modules", [])),
        "Metacognitive/Diagnosis_Partial": int(record.get("diagnosis_status") == "partial"),
        "Metacognitive/Diagnosis_Failed": int(record.get("diagnosis_status") == "failed"),
        "Metacognitive/Unresolved_Count": len(record.get("unresolved_modules", [])),
        "Metacognitive/Diagnosis_Error": int(bool(record["diagnosis_error"])),
        "Metacognitive/Active_Count": sum(record["activation_vector"]),
        "Metacognitive/Window_SR": record["window"]["moving_average_sr"],
    }
    for key, detail in record["routes"].items():
        name = key.removeprefix("evolve_")
        metrics[f"Metacognitive/Active/{name}"] = int(detail["effective_enabled"])
        metrics[f"Metacognitive/Diagnosis_Valid/{name}"] = int(detail.get("diagnosis_valid", False))
        metrics[f"Metacognitive/Fallback/{name}"] = int(detail.get("fallback_used", False))
        # Diagnosis_Available disambiguates absent diagnosis from a negative one.
        metrics[f"Metacognitive/Diagnosed/{name}"] = int(bool(detail["diagnosed_enabled"]))
    return metrics
