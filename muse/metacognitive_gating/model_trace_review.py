"""Conservative, source-checkable observations for Model closure review.

These terminal repetitions invite review; they neither prove omitted task
actions nor establish that training would be useful.
"""
import ast
import re

from .trajectory_abstraction import (
    call_name, clean, documentation_output, extract_trace_facts,
)


_DOC_PREFIXES = ('apis.api_docs.', 'apis.docs.')
_PYTHON_BLOCK = re.compile(r'```(?:python|py)?[ \t]*\r?\n(.*?)```', re.S)
_OUTAGE = re.compile(
    r'\b(?:ConnectionError|TimeoutError|ReadTimeout|ConnectTimeout|ReadTimeoutError|ConnectTimeoutError'
    r'|ConnectionRefusedError|ServiceUnavailable)\b'
    r'|\b(?:HTTP(?: status)?|Response status code is)\s*[:=]?\s*5\d\d\b'
    r'|\bHTTPError:\s*5\d\d\s+Server Error\b'
    r'|\bHTTPStatusError:\s*Server error\s+[\"\']5\d\d\b',
    re.I,
)


def _complete_trace(case):
    """Require every recorded step, original messages, and matching extraction."""
    facts = case.get('trajectory_facts', {})
    outcome = facts.get('outcome', {})
    complete = facts.get('completeness', {})
    source = case.get('source_trajectory')
    actions = facts.get('actions', [])
    steps = outcome.get('step_count')
    if (outcome.get('success') is not False or outcome.get('at_step_limit') is not True
            or isinstance(steps, bool) or not isinstance(steps, (int, float))
            or steps <= 0 or len(actions) != steps
            or not isinstance(source, list) or not source
            or complete.get('source_marked_truncated') is not False
            or complete.get('source_message_count') != len(source)
            or any(value for key, value in complete.items()
                   if key.startswith('fact_details_omitted'))):
        return None
    for message in source:
        if (not isinstance(message, dict)
                or message.get('role') not in ('system', 'user', 'assistant', 'tool')
                or not isinstance(message.get('content'), str)
                or '[Content Truncated' in message['content']
                or message.get('tool_calls') or message.get('function_call')):
            return None
    # Full facts are retained separately from compacted presentation. Rebuild
    # them so missing messages, stale calls, and clipped fact-only inputs cannot
    # be mistaken for a faithful source trace.
    rebuilt = extract_trace_facts({'trajectory': source})
    if (rebuilt['actions'] != actions or rebuilt['errors'] != facts.get('errors', [])
            or rebuilt['completeness']['unparseable_action_indices']
            != complete.get('unparseable_action_indices')
            or any(a['parse_status'] == 'invalid_python' for a in actions)
            or any(_OUTAGE.search(source[index]['content'])
                   for action in actions if action['feedback_status'] != 'documentation_feedback'
                   for index in action['feedback_message_indices'])):
        return None
    return source, actions


def _documentation_signature(text, feedback, action):
    if (action['parse_status'] != 'parsed' or not action['api_calls']
            or not all(name.startswith(_DOC_PREFIXES) for name in action['api_calls'])
            or not feedback or not all(documentation_output(item) for item in feedback)):
        return None
    blocks = _PYTHON_BLOCK.findall(text)
    signatures = []
    for block in blocks:
        try:
            tree = ast.parse(block)
            for statement in tree.body:
                if not isinstance(statement, ast.Expr):
                    return None
                request = statement.value
                if isinstance(request, ast.Call) and call_name(request.func) == 'print':
                    if len(request.args) != 1 or request.keywords:
                        return None
                    request = request.args[0]
                if (not isinstance(request, ast.Call)
                        or not call_name(request.func).startswith(_DOC_PREFIXES)):
                    return None
                # Dynamic arguments or state changes may make repeated source
                # code perform different work. Only literal requests qualify.
                for argument in [*request.args, *(kw.value for kw in request.keywords)]:
                    ast.literal_eval(argument)
            signatures.append(ast.dump(tree))
        except (SyntaxError, ValueError, TypeError, RecursionError):
            return None
    return (tuple(signatures), tuple(feedback)) if signatures else None


def _signature(source, action):
    text = clean(source[action['message_index']]['content'])
    feedback = [source[index]['content'] for index in action['feedback_message_indices']]
    docs = _documentation_signature(text, feedback, action)
    if docs is not None:
        return 'failed_repeated_documentation_suffix', docs
    if (action['parse_status'] != 'no_fenced_python' or not text
            or '```' in text or '~~~' in text or not feedback
            or any(item.strip() for item in feedback)):
        return None
    # No fenced Python alone is not proof of prose: bare Python and other
    # executable formats remain unknown, as do missing feedback records.
    try:
        ast.parse(text)
    except SyntaxError:
        return 'failed_repeated_non_executable_suffix', text
    except (ValueError, RecursionError):
        pass
    return None


def model_trace_conflicts(case_inputs):
    """Return factual terminal repetition leads, with original action indices.

    Require three identical terminal requests/results or prose/empty-feedback
    pairs in a failed, step-limited task. Earlier setup is allowed, later
    execution breaks the suffix, and uncertain raw source produces no lead.
    Presentation compaction is harmless when original messages and full facts
    still agree. This function does not change routing or require activation.
    """
    conflicts = []
    for case in case_inputs:
        trace = _complete_trace(case)
        if trace is None:
            continue
        source, actions = trace
        last = _signature(source, actions[-1])
        if last is None:
            continue
        repeated = []
        for action in reversed(actions):
            if _signature(source, action) != last:
                break
            repeated.append(action['message_index'])
        if len(repeated) >= 3:
            conflicts.append({'task_id': case['task_id'], 'kind': last[0],
                              'action_message_indices': list(reversed(repeated))})
    return conflicts
