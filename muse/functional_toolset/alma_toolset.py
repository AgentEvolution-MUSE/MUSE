# ALMA-style toolset design reflection: propose and apply config from verification metrics.
# Aligned with the original ALMA paper: Ideate -> Verify (correctness/evaluation) -> accept only if verification passes or improves performance, otherwise roll back.
import copy
import json
import logging
from pathlib import Path
from typing import Dict, List, Any, Callable, Optional
from muse.agents.base_agent import output_parsing

logger = logging.getLogger("ALMA-Toolset")


def _parse_proposed_design_from_llm_output(raw: str) -> Optional[Dict[str, Any]]:
    """
    Parse ALMA design JSON from LLM output.
    First strip thinking through base_agent.output_parsing / extract_final_answer, then call json.loads.
    On failure, extract between the first and last braces, matching FunctionalToolsetManager._parse_when_to_use_json.
    """

    if not raw or not raw.strip():
        return None
    text = output_parsing(raw, remove_thinking=True).strip()
    if not text:
        return None
    # Strip another fence layer if one remains after output_parsing.
    if "```json" in text:
        text = text.split("```json", 1)[1].split("```", 1)[0].strip()
    elif "```" in text and "{" in text:
        text = text.split("```", 1)[1].split("```", 1)[0].strip()

    def _loads(s: str) -> Optional[Dict[str, Any]]:
        try:
            obj = json.loads(s)
            return obj if isinstance(obj, dict) else None
        except json.JSONDecodeError:
            return None

    parsed = _loads(text)
    if parsed is not None:
        return parsed
    if "{" in text:
        try:
            start = text.index("{")
            end = text.rindex("}") + 1
            return _loads(text[start:end])
        except ValueError:
            pass
    return None


async def reflect_and_update_toolset_design(
    agent: Any,
    verify_results: List[Dict],
    run_dir: Path,
    config: Dict,
    iteration: int = 0,
    evaluate_fn: Optional[Callable[[List[str]], List[Dict]]] = None,
) -> None:
    """
    [ALMA-style] Reflect on the toolset design from this round's validation and propose a config. If verification is enabled, evaluate before acceptance/rollback.
    Following the ALMA paper: Ideate -> Verify on the agent -> accept only when the new design is no worse than the current one.
    evaluate_fn: If provided, compare current and proposed designs on the same tasks, accepting equal or better metrics and rolling back otherwise.
    """
    if not verify_results:
        logger.warning(f"[ALMA Toolset] No verify results, skip reflect.")
        return
    tm = agent.functional_toolset_manager
    # Aggregate validation metrics.
    scores = [float(r.get("score", 0.0)) for r in verify_results]
    avg_score = sum(scores) / len(scores) if scores else 0.0
    success_count = sum(1 for s in scores if s >= 1.0)
    success_rate = success_count / len(scores) if scores else 0.0
    # Toolset summary.
    tool_scores = [t.score for t in tm.tools.values()] if tm.tools else []
    tool_score_min = min(tool_scores) if tool_scores else 0.0
    tool_score_max = max(tool_scores) if tool_scores else 0.0
    tool_score_avg = sum(tool_scores) / len(tool_scores) if tool_scores else 0.0
    neg_count = sum(1 for s in tool_scores if s < 0)
    current_design = {
        "prune_threshold": tm.prune_threshold,
        "max_tools": tm.max_tools,
        "min_usage_for_prune": tm.min_usage_for_prune,
        "min_inject_score": tm.min_inject_score,
        "dedup_similarity_threshold": tm.config.get("dedup_similarity_threshold", 0.85),
    }
    summary = (
        f"Verification: {len(verify_results)} tasks, avg_score={avg_score:.4f}, "
        f"success_rate={success_count}/{len(scores)}={success_rate:.2%}. "
        f"Toolset: {len(tm.tools)} tools, tool score range [{tool_score_min:.3f}, {tool_score_max:.3f}], "
        f"avg={tool_score_avg:.3f}, count(score<0)={neg_count}. "
        f"Current design: {json.dumps(current_design)}."
    )
    sys_prompt = (
        "You are a toolset design optimizer (ALMA-style). Given verification metrics and current config, "
        "output a single JSON object with suggested parameters to improve agent success rate. "
        "Output ONLY valid JSON with these exact keys (no markdown, no explanation): "
        "prune_threshold, max_tools, min_usage_for_prune, min_inject_score, dedup_similarity_threshold. "
        "Valid ranges: prune_threshold in [-0.5, 0.2], max_tools in [5, 50], min_usage_for_prune in [1, 10], "
        "min_inject_score in [-0.1, 0.5], dedup_similarity_threshold in [0.70, 0.95]. "
        "If success_rate is low, consider stricter prune_threshold (e.g. -0.05) or lower max_tools; "
        "if many negative-score tools remain, lower prune_threshold; if too few tools, raise max_tools or relax dedup_similarity_threshold."
    )
    user_content = f"State:\n{summary}\n\nOutput new design as JSON only:"
    try:
        out = await agent.async_inference([
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_content},
        ])
    except Exception as e:
        logger.warning(f"[ALMA Toolset] Inference failed: {e}")
        return
    if not (out and out.strip()):
        logger.warning(f"[ALMA Toolset] Empty model output, skip.")
        return
    proposed = _parse_proposed_design_from_llm_output(out)
    if proposed is None:
        preview = output_parsing(out, remove_thinking=True)[:200] if out else ""
        logger.warning(
            f'[ALMA Toolset] JSON parse failed after thinking strip, raw head: {preview or out.strip()[:200]}',
        )
        return

    def clamp(key: str, lo: float, hi: float, default: float):
        v = proposed.get(key)
        if v is None:
            return default
        try:
            x = float(v) if key != "max_tools" else int(v)
            return max(lo, min(hi, x))
        except (TypeError, ValueError):
            return default

    applied = {
        "prune_threshold": clamp("prune_threshold", -0.5, 0.2, tm.prune_threshold),
        "max_tools": clamp("max_tools", 5, 50, tm.max_tools),
        "min_usage_for_prune": clamp("min_usage_for_prune", 1, 10, tm.min_usage_for_prune),
        "min_inject_score": clamp("min_inject_score", -0.1, 0.5, tm.min_inject_score),
        "dedup_similarity_threshold": clamp("dedup_similarity_threshold", 0.70, 0.95, tm.config.get("dedup_similarity_threshold", 0.85)),
    }

    n_validate = config.get("engine", {}).get("alma_toolset_n_validate", 10)
    adopted = True
    metric_old_val, metric_new_val = None, None

    if evaluate_fn and n_validate > 0 and len(verify_results) >= n_validate:
        # [ALMA Verify] Evaluate again with new parameters and the repruned toolset to check that performance is no worse.
        task_ids_val = [r["task_id"] for r in verify_results[:n_validate]]
        scores_old = [float(r.get("score", 0.0)) for r in verify_results[:n_validate]]
        metric_old_val = sum(scores_old) / len(scores_old) if scores_old else 0.0
        # Back up the current toolset for rollback.
        tools_backup = copy.deepcopy(tm.tools)
        # Apply proposed parameters.
        tm.prune_threshold = applied["prune_threshold"]
        tm.max_tools = int(applied["max_tools"])
        tm.min_usage_for_prune = int(applied["min_usage_for_prune"])
        tm.min_inject_score = applied["min_inject_score"]
        if tm.config is not None:
            tm.config["dedup_similarity_threshold"] = applied["dedup_similarity_threshold"]
        # Reprune with the new parameters so the second evaluation measures the changed toolset under the new design.
        tm.prune_tools()
        try:
            new_results = await evaluate_fn(task_ids_val)
            scores_new = [float(r.get("score", 0.0)) for r in new_results]
            metric_new_val = sum(scores_new) / len(scores_new) if scores_new else 0.0
        except Exception as e:
            logger.warning(f"[ALMA Toolset] Verify eval failed: {e}, rollback.")
            metric_new_val = -1.0
        # Acceptance criterion: new mean score >= current mean score.
        if metric_new_val is None or metric_new_val < metric_old_val:
            adopted = False
            # Roll back parameters.
            tm.prune_threshold = current_design["prune_threshold"]
            tm.max_tools = current_design["max_tools"]
            tm.min_usage_for_prune = current_design["min_usage_for_prune"]
            tm.min_inject_score = current_design["min_inject_score"]
            if tm.config is not None:
                tm.config["dedup_similarity_threshold"] = current_design["dedup_similarity_threshold"]
            # Restore the toolset from before pruning.
            tm.tools = tools_backup
            tm.tool_embeddings = None
            tm._tool_order = []
            logger.info(
                f'[ALMA Toolset] Verify: metric_old={metric_old_val or 0:.4f}, metric_new={metric_new_val or 0:.4f} -> rollback (design + toolset unchanged).',
            )
        else:
            logger.info(
                f'[ALMA Toolset] Verify: metric_old={metric_old_val:.4f}, metric_new={metric_new_val:.4f} -> adopted (params + pruned toolset kept).',
            )
            # On acceptance, persist the repruned toolset to match memory.
            try:
                tm.save_toolset(run_dir / "tools" / "toolset.json")
            except Exception as e:
                logger.warning(f"[ALMA Toolset] Failed to save toolset after adopt: {e}")
    else:
        # Without evaluate_fn or with n_validate=0, accept directly, preserving original behavior.
        tm.prune_threshold = applied["prune_threshold"]
        tm.max_tools = int(applied["max_tools"])
        tm.min_usage_for_prune = int(applied["min_usage_for_prune"])
        tm.min_inject_score = applied["min_inject_score"]
        if tm.config is not None:
            tm.config["dedup_similarity_threshold"] = applied["dedup_similarity_threshold"]

    design_path = run_dir / "toolset_design.json"
    design_record = {
        "round": iteration,
        "metrics": {"avg_score": avg_score, "success_rate": success_rate, "n_tasks": len(verify_results)},
        "previous_design": current_design,
        "proposed_design": applied,
        "adopted": adopted,
    }
    if metric_old_val is not None and metric_new_val is not None:
        design_record["verify_metric_old"] = metric_old_val
        design_record["verify_metric_new"] = metric_new_val
    try:
        with open(design_path, "w", encoding="utf-8") as f:
            json.dump(design_record, f, indent=2, ensure_ascii=False)
    except Exception as e:
        logger.warning(f"[ALMA Toolset] Failed to write design file: {e}")
    if adopted:
        logger.info(f'[ALMA Toolset] Design updated: {current_design} -> {applied}')
    else:
        logger.info(f'[ALMA Toolset] Design unchanged (rollback): {current_design}')
