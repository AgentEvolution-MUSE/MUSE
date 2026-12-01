"""Small factual index before long diagnostic evidence; no inferred task recovery."""

from collections import defaultdict
from copy import deepcopy
import re

from .trajectory_abstraction import clip


def build_task_overview(case_input, registry):
    """Retain every action position and verdict, bounding bulky per-action details.

    The registry remains the citable source. Counts describe submitted call sites,
    not actual executions or loop iterations. Missing evidence remains unknown.
    """
    tid = case_input['task_id']
    facts = case_input['trajectory_facts']
    references = defaultdict(list)
    context_ids = []
    for eid, row in registry.items():
        if tid not in row['task_ids']:
            continue
        if row['kind'] == 'evaluation_context':
            context_ids.append(eid)
        elif row['kind'] == 'evaluation_trajectory':
            for match in re.finditer(r'^\[(\d+) ASSISTANT\]:', row['text'], re.M):
                references[int(match[1])].append(eid)

    def position(action):
        index = action['message_index']
        return {'message_index': index,
                'feedback_message_indices': action.get('feedback_message_indices', []),
                'feedback_status': action.get('feedback_status', 'unavailable'),
                'evidence_ids': references[index]}

    actions, repeated = [], defaultdict(list)
    for action in facts.get('actions', []):
        row = position(action)
        row['parse_status'] = action.get('parse_status', 'unknown')
        for field in ('api_calls', 'loops', 'pagination_parameters', 'pagination_advances'):
            values = action.get(field, [])
            if values:
                row[field] = deepcopy(values[:8])
                if len(values) > 8:
                    row.setdefault('omitted_detail_counts', {})[field] = len(values) - 8
        transforms = sorted({t['method'] for t in action.get('text_transformations', [])})
        if transforms:
            row['text_transformation_methods'] = transforms
        actions.append(row)
        # Same text and API in separate messages, not repeated API names with
        # different parameters. Compare substantive arguments in cited evidence.
        for site in action.get('call_sites', []):
            key = (site['api'], site['code'])
            if action['message_index'] not in repeated[key]:
                repeated[key].append(action['message_index'])
    repetitions = [
        {'api': api, 'call': clip(code, 300), 'call_text_truncated': len(code) > 300,
         'message_indices': indices, 'submitted_message_count': len(indices)}
        for (api, code), indices in repeated.items() if len(indices) > 1]
    repetitions.sort(key=lambda row: (-row['submitted_message_count'], row['message_indices'][0]))
    errors = []
    for error in facts.get('errors', [])[:4]:
        later = error.get('later_related_actions', [])
        kept = later if len(later) <= 4 else later[:2] + later[-2:]
        errors.append({
            'action_message_index': error['action_message_index'],
            'feedback_message_index': error['message_index'],
            'errors': error.get('errors', []),
            'resolution': 'not_inferred',
            'later_related_actions': [position(action) for action in kept],
            'omitted_related_action_indices': [a['message_index'] for a in later if a not in kept],
        })
    return {
        'task_id': tid, 'task_query': clip(facts.get('task_query', ''), 1000),
        'task_query_truncated': len(facts.get('task_query', '')) > 1000,
        'outcome': deepcopy(facts['outcome']), 'context_evidence_ids': context_ids,
        'actions': actions, 'errors': errors,
        'omitted_error_feedback_indices': [e['message_index'] for e in facts.get('errors', [])[4:]],
        'repeated_call_sites': repetitions[:6], 'omitted_repeated_call_groups': max(0, len(repetitions) - 6),
        'completeness': {**deepcopy(facts.get('completeness', {})),
                         'case_truncated': case_input.get('case_truncated', False),
                         'presentation': deepcopy(case_input.get('compression', {}))},
    }
