"""Bounded, factual evidence and quality checks for metacognitive diagnosis."""

from collections import Counter, defaultdict
import json
import random
import re


ROUTES = ("evolve_experience", "evolve_principle", "evolve_toolset", "evolve_model")


def succeeded(case):
    # An explicit evaluator verdict takes precedence over score heuristics.
    return bool(case["success"]) if "success" in case else float(case.get("score", 0) or 0) >= 1


def failed_before_interaction(case):
    return bool(case.get("error")) and not case.get("trajectory") and int(case.get("step_count", 0) or 0) == 0


def family_id(case):
    explicit = case.get("task_family_id") or case.get("task_family")
    if explicit:
        return str(explicit)
    task_id = str(case.get("source_task_id") or case.get("task_id", "Unknown"))
    # AppWorld variants share the prefix preceding the numeric suffix.
    return re.sub(r"_\d+$", "", task_id)


def sample_cases(cases, limit):
    """Balance outcomes, prefer new families, and never depend on list position."""
    limit = min(max(0, int(limit)), len(cases))
    groups = {False: defaultdict(list), True: defaultdict(list)}
    for case in cases:
        groups[succeeded(case)][family_id(case)].append(case)
    counts = {success: sum(map(len, pool.values())) for success, pool in groups.items()}
    bad = min(counts[False], (limit + 1) // 2)
    good = min(counts[True], limit - bad)
    bad = min(counts[False], limit - good)
    selected, family_counts = [], Counter()
    # Interleave the strata so neither gets to monopolize family diversity.
    remaining = {False: bad, True: good}
    while any(remaining.values()):
        for success in (False, True):
            if not remaining[success]:
                continue
            pool = groups[success]
            minimum = min(family_counts[name] for name in pool)
            name = random.choice([name for name in pool if family_counts[name] == minimum])
            case = pool[name].pop(random.randrange(len(pool[name])))
            if not pool[name]:
                del pool[name]
            selected.append(case)
            family_counts[name] += 1
            remaining[success] -= 1
    random.shuffle(selected)
    return selected


def case_facts(case):
    """Summarize observed call sites and errors without inventing task outcomes."""
    calls, errors, error_events = set(), [], []
    trajectory = case.get("trajectory", []) or []
    for index, message in enumerate(trajectory):
        text = str(message.get("content", ""))
        if message.get("role") == "assistant":
            text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
            for code in re.findall(r"```(?:python)?\s*\n(.*?)```", text, flags=re.S):
                calls.update(re.findall(r"\b(apis\.\w+\.\w+)\s*\(", code))
        elif message.get("role") in ("user", "tool"):
            found = re.findall(r"(?:\w*Error|Exception):[^\n`]*", text)
            errors.extend(found)
            if found and len(error_events) < 6:
                following = trajectory[index + 1:index + 3]
                error_events.append({
                    "message_index": index,
                    "errors": found[:3],
                    "preceding_action": bounded_text(strip_thinking(trajectory[index - 1].get("content", "")), 800) if index else "",
                    "next_action": bounded_text(strip_thinking(following[0].get("content", "")), 800) if following else "",
                    "next_feedback": bounded_text(following[1].get("content", ""), 800) if len(following) > 1 else "unavailable",
                })
    return {
        "evaluator_success": succeeded(case),
        "score": float(case.get("score", 0) or 0),
        "step_count": case.get("step_count"),
        "observed_api_calls": sorted(calls),
        "call_observation_scope": "literal call sites in recorded code; not proof of successful effects; dynamic/helper calls may be absent",
        "execution_errors": list(dict.fromkeys(errors))[:5],
        "error_events": error_events,
        "error_interpretation": "An error occurrence is not proof of an unresolved failure. Inspect the next action and feedback; successful execution is not proof of task completion.",
    }


def strip_thinking(text):
    text = re.sub(r"<think>.*?</think>", "", str(text), flags=re.S)
    return re.sub(r"<think>.*$", "", text, flags=re.S).strip()


def bounded_text(text, budget):
    text, budget = str(text), max(0, int(budget))
    if len(text) <= budget:
        return text
    marker = f"\n[Content Truncated, Total Length: {len(text)}]\n"
    if budget <= len(marker):
        return text[:budget]
    remaining = budget - len(marker)
    head = (remaining + 1) // 2
    return text[:head] + marker + (text[-(remaining - head):] if remaining > head else "")


def render_case_facts(case, max_chars=4800):
    """Bound individual observations, never cut the middle of serialized JSON."""
    if max_chars < 1024:
        raise ValueError("case fact budget must be at least 1024 characters")
    facts = case_facts(case)
    facts["execution_errors"] = [bounded_text(error, 240) for error in facts["execution_errors"]]
    events = facts["error_events"]
    if events:
        allowance = max(40, (max_chars - 2000) // (3 * len(events)))
        for event in events:
            event["errors"] = [bounded_text(error, 160) for error in event["errors"]]
            for key in ("preceding_action", "next_action", "next_feedback"):
                event[key] = bounded_text(event[key], allowance)
    rendered = json.dumps(facts, ensure_ascii=False)
    while len(rendered) > max_chars and len(events) > 1:
        del events[len(events) // 2]
        rendered = json.dumps(facts, ensure_ascii=False)
    # Call names are only supplementary; retain outcome and error/feedback first.
    while len(rendered) > max_chars and facts["observed_api_calls"]:
        facts["observed_api_calls"].pop()
        facts["call_observation_scope"] = "partial literal call-site list; not proof of successful effects"
        rendered = json.dumps(facts, ensure_ascii=False)
    while len(rendered) > max_chars and len(facts["execution_errors"]) > 1:
        facts["execution_errors"].pop()
        rendered = json.dumps(facts, ensure_ascii=False)
    if len(rendered) > max_chars:
        # Very small configured budgets still carry outcome and bounded error
        # occurrence; the chronological trajectory is the detailed evidence.
        facts["error_events"] = []
        facts["error_event_note"] = "Detailed events omitted for budget; inspect chronological action/feedback."
        rendered = json.dumps(facts, ensure_ascii=False)
    return rendered


def format_diagnostic_trajectory(trajectory, max_steps=30, max_chars=20000):
    """Compatibility wrapper: retain all action positions within a display budget.

    max_steps is intentionally no longer a slicing limit: earlier errors and
    delayed recovery must remain visible. Source omissions are tracked by the
    manager via render_diagnostic_trace's audit metadata.
    """
    from muse.metacognitive_gating.trajectory_abstraction import render_diagnostic_trace
    query, rendered, _ = render_diagnostic_trace(trajectory, max_chars=max_chars)
    return query, rendered
