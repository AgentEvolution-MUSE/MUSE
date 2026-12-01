"""Deterministic deployment evidence, extracted before presentation compaction.

Code structure is not an execution trace. Successful execution is not a task
verdict. Unknowns remain explicit rather than being inferred by a summarizer.
"""
import ast
import json
import re


ERROR = re.compile(r"(?:\w*Error|Exception):[^\n`]*")
PAGE = re.compile(r"page|offset|cursor|continuation|next_token", re.I)
TEXT_TRANSFORMS = frozenset(('replace', 'split', 'rsplit', 'strip', 'lstrip', 'rstrip',
                             'lower', 'upper', 'casefold', 'join'))


def clean(text):
    text = re.sub(r"<think>.*?</think>", "", str(text), flags=re.S)
    return re.sub(r"<think>.*$", "", text, flags=re.S).strip()


def clip(text, budget):
    text, budget = str(text), max(0, int(budget))
    if len(text) <= budget:
        return text
    marker = f"\n[Content Truncated: {len(text)} chars; omitted middle is unknown]\n"
    if budget <= len(marker):
        return marker[:budget]
    remaining = budget - len(marker)
    head = (remaining + 1) // 2
    tail = remaining - head
    return text[:head] + marker + (text[-tail:] if tail else "")


def call_name(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        prefix = call_name(node.value)
        return prefix + '.' + node.attr if prefix else ''
    return ''


def feedback_status(text):
    if not text:
        return 'unavailable'
    if ERROR.search(text):
        return 'error_reported'
    if re.search(r'\bExecution successful\b', text, re.I):
        return 'execution_success_reported'
    return 'feedback_present_effect_unknown'


def documentation_output(text):
    if text.lstrip().startswith('Execution successful'):
        return True
    if not text.lstrip().startswith('Output:'):
        return False
    blocks = re.findall(r'```(?:json)?\s*\n(.*?)```', text, re.S)
    outside = re.sub(r'```.*?```', '', text, flags=re.S)
    if not blocks or ERROR.search(outside):
        return False
    try:
        return all(isinstance(json.loads(block), (dict, list)) for block in blocks)
    except (ValueError, RecursionError):
        return False


def extract_trace_facts(case, step_limit=None):
    trajectory = case.get('trajectory') or []
    task_query = case.get('task_query')
    task_query_source = 'case.task_query' if task_query else 'unavailable'
    if not task_query:
        for index, message in enumerate(trajectory):
            if message.get('role') == 'assistant':
                break
            if message.get('role') == 'user':
                task_query = str(message.get('content', ''))
                task_query_source = f'message:{index}'
                break
    actions, errors = [], []
    for index, message in enumerate(trajectory):
        if message.get('role') != 'assistant':
            continue
        # Mask reasoning without shifting source line numbers. Examples in
        # observations, string literals and thinking are not submitted calls.
        text = re.sub(r'<think>.*?(?:</think>|$)',
                      lambda match: re.sub(r'[^\n]', ' ', match.group(0)),
                      str(message.get('content', '')), flags=re.S)
        blocks = list(re.finditer(r'```(?:python|py)?[ \t]*\r?\n(.*?)```', text, re.S))
        # Plain assistant prose is not submitted Python code.
        action = {'message_index': index, 'api_calls': [], 'call_sites': [],
                  'loops': [], 'pagination_parameters': [], 'pagination_advances': [],
                  'parse_status': 'parsed' if blocks else 'no_fenced_python',
                  'feedback_message_indices': [], 'feedback': [], 'text_transformations': []}
        for block_index, block_match in enumerate(blocks):
            block = block_match.group(1)
            try:
                tree = ast.parse(block)
            except (SyntaxError, ValueError, RecursionError):
                action['parse_status'] = 'invalid_python'
                continue
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    name = call_name(node.func)
                    if name.startswith('apis.'):
                        action['api_calls'].append(name)
                        action['call_sites'].append({'api': name, 'line': node.lineno,
                            'code': ast.get_source_segment(block, node) or name})
                        action['pagination_parameters'].extend(k.arg for k in node.keywords if k.arg and PAGE.search(k.arg))
                    elif isinstance(node.func, ast.Attribute) and node.func.attr in TEXT_TRANSFORMS:
                        action['text_transformations'].append({
                            'method': node.func.attr, 'message_index': index,
                            'block_index': block_index, 'block_line': node.lineno,
                            'message_line': text[:block_match.start(1)].count('\n') + node.lineno,
                            'source_expression': ast.get_source_segment(block, node),
                        })
                if isinstance(node, (ast.For, ast.While, ast.AsyncFor)):
                    header = (ast.get_source_segment(block, node) or '').splitlines()[0]
                    action['loops'].append({'kind': type(node).__name__.lower(), 'line': node.lineno, 'header': clip(header, 240)})
                if isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
                    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                    names = [n.id for target in targets for n in ast.walk(target) if isinstance(n, ast.Name)]
                    # Initial assignment alone is not evidence of advancement.
                    reads = {n.id for n in ast.walk(node.value) if isinstance(n, ast.Name)} if node.value else set()
                    advances = isinstance(node, ast.AugAssign) or any(PAGE.search(n) for n in reads)
                    if advances and any(PAGE.search(n) for n in names):
                        action['pagination_advances'].append(clip(ast.get_source_segment(block, node), 240))
        action['api_calls'] = sorted(set(action['api_calls']))
        action['pagination_parameters'] = sorted(set(action['pagination_parameters']))
        feedback = []
        documentation_feedback = False
        for fi in range(index + 1, len(trajectory)):
            following = trajectory[fi]
            if following.get('role') == 'assistant':
                break
            if following.get('role') in ('user', 'tool'):
                content = str(following.get('content', ''))
                feedback.append(content)
                action['feedback_message_indices'].append(fi)
                feedback_row = {'message_index': fi, 'text': clip(content, 600)}
                action['feedback'].append(feedback_row)
                docs_only = bool(action['api_calls']) and all(
                    name.startswith(('apis.api_docs.', 'apis.docs.')) for name in action['api_calls'])
                is_documentation = docs_only and documentation_output(content)
                documentation_feedback = documentation_feedback or is_documentation
                found = [] if is_documentation else ERROR.findall(content)
                if found:
                    errors.append({'message_index': fi, 'action_message_index': index,
                        'errors': [clip(error, 320) for error in found[:3]],
                        'action_call_sites': action['call_sites'], 'feedback': feedback_row,
                        'related_apis': action['api_calls'], 'resolution': 'not_inferred'})
        action['feedback_status'] = ('documentation_feedback' if documentation_feedback and not any(
            error['action_message_index'] == index for error in errors) else feedback_status('\n'.join(feedback)))
        actions.append(action)
    for error in errors:
        error['later_related_actions'] = [
            {'message_index': action['message_index'], 'feedback_message_indices': action['feedback_message_indices'],
             'feedback_status': action['feedback_status'],
             'call_sites': [site for site in action['call_sites'] if site['api'] in error['related_apis']],
             'feedback': action['feedback']}
            for action in actions if action['message_index'] > error['message_index']
            and set(error['related_apis']).intersection(action['api_calls'])]
    step_count = case.get('step_count')
    return {
        'task_query': str(task_query or ''), 'task_query_source': task_query_source,
        'outcome': {'success': case.get('success'), 'score': case.get('score'),
            'step_count': step_count,
            'at_step_limit': step_count >= step_limit if isinstance(step_count, (int, float)) and step_limit is not None else None,
            'termination_reason': case.get('termination_reason') or case.get('finish_reason') or 'unknown'},
        'constraint_evidence': [
            {'action_message_index': action['message_index'],
             'text_transformations': action['text_transformations'],
             'feedback': action['feedback'], 'task_satisfaction': 'not_inferred'}
            for action in actions if action['text_transformations']],
        'actions': actions, 'errors': errors,
        'scope': 'Recorded code structure and feedback, not proof that every branch/call executed or effects completed. Matching API retries do not prove the same operation or error was repaired.',
        'completeness': {'source_message_count': len(trajectory),
            'source_marked_truncated': bool(case.get('trajectory_truncated')) or any(
                '[Content Truncated' in str(m.get('content', '')) for m in trajectory),
            'source_completeness': 'not_guaranteed',
            'unparseable_action_indices': [a['message_index'] for a in actions if a['parse_status'] != 'parsed']},
    }


def render_diagnostic_trace(trajectory, max_chars=20000):
    """Keep all recorded action positions, compact observations first, audit loss.

    There is no last-N slicing: earlier actions and delayed recovery matter.
    Original messages are retained separately in the decision record.
    """
    query, rows, seen_query, seen_action = 'Unknown Task', [], False, False
    audit = {'omitted_system_message_indices': [], 'compressed_message_indices': [],
             'omitted_action_indices': [], 'source_message_count': len(trajectory),
             'interpretation': 'Message indices refer to original trajectory. Omitted text is unknown, not absent behavior.'}
    previous_action = ''
    for index, message in enumerate(trajectory):
        role = str(message.get('role', 'unknown')).lower()
        if role == 'system':
            audit['omitted_system_message_indices'].append(index)
            continue
        text = str(message.get('content', ''))
        if role == 'user' and not seen_query and not seen_action:
            query, seen_query = text.strip(), True
            continue
        if role == 'assistant':
            text = clean(text)
            previous_action, seen_action = text, True
            cap = len(text)  # Actual actions have first claim on available space.
        else:
            is_doc = bool(re.search(r'apis\.(?:api_docs|docs)\.|\bshow_api_doc\s*\(', previous_action))
            cap = 2200 if is_doc else 4000
        rows.append((index, role, text, min(len(text), cap)))
    if not rows:
        return query, clip('No relevant interaction steps.', max_chars), audit
    headers = [f'[{index} {role.upper()}]: ' for index, role, _, _ in rows]
    available = max(0, max_chars - sum(map(len, headers)) - len(rows))
    budgets = [0] * len(rows)
    # First preserve small action/feedback skeletons, then prioritize code over bulk outputs.
    for role_group, floor in ((None, 160), ('assistant', None), ('feedback', None)):
        active = {i for i, (_, role, _, cap) in enumerate(rows)
                  if (role_group is None or (role == 'assistant') == (role_group == 'assistant'))
                  and budgets[i] < min(cap, floor if floor is not None else cap)}
        while active and available:
            share = max(1, available // len(active))
            for i in sorted(active):
                cap = min(rows[i][3], floor if floor is not None else rows[i][3])
                amount = min(share, cap - budgets[i], available)
                budgets[i] += amount
                available -= amount
                if budgets[i] >= cap:
                    active.remove(i)
    parts, used = [], 0
    for header, (index, role, text, _), budget in zip(headers, rows, budgets):
        part = header + clip(text, budget)
        if len(text) > budget:
            audit['compressed_message_indices'].append(index)
        if used + len(part) + (1 if parts else 0) > max_chars or not budget:
            if role == 'assistant':
                audit['omitted_action_indices'].append(index)
            continue
        parts.append(part)
        used += len(part) + (1 if len(parts) > 1 else 0)
    return query, '\n'.join(parts), audit


def render_trace_facts(facts, max_chars=12000):
    """Serialize bounded facts with explicit omission indices, always valid JSON."""
    import copy
    import json
    view = copy.deepcopy(facts)
    view['completeness']['fact_text_fields_truncated'] = []

    def bound_text(container, field, budget, path):
        if field in container and len(container[field]) > budget:
            container[field] = clip(container[field], budget)
            view['completeness']['fact_text_fields_truncated'].append(path)

    bound_text(view, 'task_query', max(200, min(2000, max_chars // 4)), 'task_query')
    for card in view.get('constraint_evidence', []):
        for index, transform in enumerate(card['text_transformations']):
            bound_text(transform, 'source_expression', 600,
                       f"transformation:{card['action_message_index']}:{index}")
    for error in view['errors']:
        for site in error.get('action_call_sites', []):
            bound_text(site, 'code', 600, f"error_action:{error['action_message_index']}:{site['line']}")
        for retry in error['later_related_actions']:
            for site in retry.get('call_sites', []):
                bound_text(site, 'code', 600, f"retry_action:{retry['message_index']}:{site['line']}")
    for action in view['actions']:
        # Prioritized conversion/retry cards above retain their source code.
        # Ordinary action records need not duplicate those details.
        action.pop('text_transformations', None)
        action.pop('feedback', None)
        action['call_sites'] = [
            {key: value for key, value in site.items() if key != 'code'}
            for site in action['call_sites']]
    view['completeness']['fact_details_omitted_action_indices'] = []
    dump = lambda: json.dumps(view, ensure_ascii=False, separators=(',', ':'))
    rendered = dump()
    if len(rendered) > max_chars:
        for action in view['actions']:
            action.pop('call_sites', None)
        rendered = dump()
    # Task, conversion evidence, first error and adjacent related retries take
    # precedence over ordinary action metadata. Full extraction stays in record.
    while len(rendered) > max_chars and view['actions']:
        action = view['actions'].pop(len(view['actions']) // 2)
        view['completeness']['fact_details_omitted_action_indices'].append(action['message_index'])
        rendered = dump()
    for error in reversed(view['errors']):
        while len(rendered) > max_chars and len(error['later_related_actions']) > 1:
            retry = error['later_related_actions'].pop()
            error.setdefault('omitted_related_action_indices', []).append(retry['message_index'])
            rendered = dump()
    omitted_errors = []
    while len(rendered) > max_chars and view['errors']:
        error = view['errors'].pop()
        omitted_errors.append(error['message_index'])
        view['completeness']['fact_details_omitted_error_indices'] = omitted_errors
        rendered = dump()
    while len(rendered) > max_chars and view.get('constraint_evidence'):
        card = view['constraint_evidence'].pop()
        view['completeness'].setdefault('fact_details_omitted_constraint_action_indices', []).append(card['action_message_index'])
        rendered = dump()
    if len(rendered) > max_chars:
        # Used only for explicitly tiny custom budgets, never split JSON.
        view = {'task_query': clip(facts.get('task_query', ''), 200),
                'outcome': facts['outcome'], 'completeness': {
            'fact_details_omitted': True, 'note': 'Full extracted facts are in the record; missing evidence is unknown.'}}
        rendered = dump()
    if len(rendered) > max_chars:
        raise ValueError('diagnostic fact budget too small to retain evaluator outcome')
    return rendered
