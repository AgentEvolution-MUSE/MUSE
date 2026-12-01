"""Bounded symbolic candidate inspection grounded only in deployment evidence.

The checklist identifies observations to inspect, never their reuse value or
whether an error was repaired. Validation checks structured judgments and
source bindings, not the meaning of arbitrary natural-language explanations.
"""

from copy import deepcopy
import re

from .trajectory_abstraction import clip


class SymbolicInspectionError(ValueError):
    """An unsupported symbolic judgment requires reassessment or fallback."""

    def __init__(self, message, code='invalid_symbolic_inspection'):
        super().__init__(message)
        self.code = code


_EXPERIENCE_TEXT = ('task_id', 'trigger', 'guidance', 'expected_benefit', 'reason')
_TOOL_TEXT = ('task_id', 'operation', 'inputs_outputs', 'expected_saving', 'benefit_or_rejection')
_EXPERIENCE_BASES = ('worth_testing', 'already_covered', 'no_transferable_guidance', 'insufficient_evidence')
_TOOL_BASES = ('worth_testing', 'already_covered', 'not_worth_encapsulating', 'insufficient_evidence')
_HEADERS = re.compile(r'^\[(\d+) (ASSISTANT|USER|TOOL)\]:', re.M)


def paired_action_indices(row):
    """An action must have its own following feedback, not a later action's."""
    if row.get('kind') != 'evaluation_trajectory':
        return []
    text = row.get('text', '')
    headers = list(_HEADERS.finditer(text))
    paired = []
    for index, (header, following) in enumerate(zip(headers, headers[1:])):
        end = headers[index + 2].start() if index + 2 < len(headers) else len(text)
        if (header[2] == 'ASSISTANT' and following[2] in ('USER', 'TOOL')
                and int(following[1]) > int(header[1])
                and text[header.end():following.start()].strip()
                and text[following.end():end].strip()):
            paired.append(int(header[1]))
    return paired


def experience_review_candidates(case_inputs, registry):
    """One factual inspection row per sampled task, at most four evidence pairs.

    Retain first and last distinct errors, final operational actions and related
    feedback before other structural leads. Documentation and login setup do not
    displace task operations. Unselected evidence remains available for citation;
    this is a small inspection checklist, not a complete trace.
    """
    result, seen = [], set()
    for case in case_inputs:
        tid = case['task_id']
        if tid in seen:
            continue
        seen.add(tid)
        if len(result) >= 10:
            break
        facts = case.get('trajectory_facts', {})
        actions = facts.get('actions', [])
        errors = facts.get('errors', [])
        references, contexts = {}, []
        for eid, row in registry.items():
            if tid not in row.get('task_ids', []):
                continue
            if row.get('kind') == 'evaluation_context':
                contexts.append(eid)
            for index in paired_action_indices(row):
                references.setdefault(index, []).append(eid)

        paired_errors = [error for error in errors if error['action_message_index'] in references]
        selected_errors = paired_errors[:1]
        if paired_errors:
            def signature(error):
                return (tuple(error.get('errors', [])), tuple(error.get('related_apis', [])))
            distinct = [error for error in paired_errors if signature(error) != signature(paired_errors[0])]
            if distinct:
                selected_errors.append(distinct[-1])
        operational = [action for action in actions if any(
            not name.startswith(('apis.api_docs.', 'apis.docs.', 'apis.supervisor.'))
            and name.rsplit('.', 1)[-1] not in ('login', 'logout') for name in action.get('api_calls', []))
            or action.get('text_transformations')]
        substantive = [action for action in (operational or actions) if action['message_index'] in references]
        priorities = [error['action_message_index'] for error in selected_errors]
        priorities.extend(action['message_index'] for action in substantive[-1:])
        for error in reversed(selected_errors):
            later = [action for action in error.get('later_related_actions', [])
                     if action['message_index'] in references]
            priorities.extend(action['message_index'] for action in later[:1] + later[-1:])
        priorities.extend(action['message_index'] for action in substantive
                          if action.get('loops') or action.get('pagination_parameters')
                          or action.get('text_transformations') or len(action.get('api_calls', [])) > 1)
        priorities.extend(action['message_index'] for action in reversed(substantive))
        selected = list(dict.fromkeys(index for index in priorities if index in references))[:4]
        selected.sort()
        evidence_ids = list(dict.fromkeys(references[index][0] for index in selected))

        def position(action):
            index = action['message_index']
            return {'message_index': index,
                    'feedback_status': action.get('feedback_status', 'unavailable'),
                    'evidence_ids': references.get(index, [])[:1]}

        observations = []
        for error in selected_errors:
            if error['action_message_index'] not in selected:
                continue
            observations.append({
                'action_message_index': error['action_message_index'],
                'errors': [clip(text, 240) for text in error.get('errors', [])[:2]],
                'resolution': 'not_inferred',
                'later_related_actions': [position(action) for action in error.get('later_related_actions', [])
                                          if action['message_index'] in selected][:2],
            })
        compact_actions = []
        for action in actions:
            if action['message_index'] not in selected:
                continue
            compact = position(action)
            compact['api_calls'] = action.get('api_calls', [])[:8]
            compact['loop_count'] = len(action.get('loops', []))
            compact['pagination_parameters'] = action.get('pagination_parameters', [])[:8]
            compact['text_transformation_methods'] = sorted({
                item['method'] for item in action.get('text_transformations', [])})[:8]
            compact_actions.append(compact)
        unknowns = []
        if not evidence_ids:
            unknowns.append('no_citable_action_feedback')
        if facts.get('completeness', {}).get('source_marked_truncated') or case.get('case_truncated'):
            unknowns.append('source_text_incomplete')
        if facts.get('completeness', {}).get('unparseable_action_indices'):
            unknowns.append('some_action_structure_unparsed')
        if any(action['message_index'] not in references for action in actions):
            unknowns.append('some_actions_lack_citable_feedback')
        outcome = facts.get('outcome', {})
        result.append({'task_id': tid, 'outcome': {'success': outcome.get('success'), 'score': outcome.get('score')},
                       'context_evidence_ids': contexts[:1], 'error_observations': observations[:2],
                       'actions': compact_actions, 'evidence_ids': evidence_ids,
                       'additional_action_count': max(0, len(actions) - len(compact_actions)),
                       'evidence_unknowns': unknowns})
    return result


def _inspection_schema(ids, text_fields, bases):
    properties = {field: {'type': 'string', 'minLength': 1} for field in text_fields}
    properties.update(basis={'type': 'string', 'enum': list(bases)},
                      covered_by_asset_ids={'type': 'array', 'items': {'type': 'string'}},
                      evidence_ids=deepcopy(ids))
    return {'type': 'array', 'maxItems': 10, 'items': {'type': 'object',
            'additionalProperties': False, 'required': list(properties), 'properties': properties}}


def experience_inspection_schema(ids):
    return _inspection_schema(ids, _EXPERIENCE_TEXT, _EXPERIENCE_BASES)


def tool_inspection_schema(ids):
    return _inspection_schema(ids, _TOOL_TEXT, _TOOL_BASES)


def validate_symbolic_inspections(key, detail, registry, window_summary):
    """Validate candidate inspections, returning citations for route binding.

    A positive route can inspect one supported lead or use the independently
    validated route candidate for discovery beyond this checklist. Closure must
    inspect every listed task. Reference repair cannot cure a missing inspection
    or a contradiction between its structured basis and the route decision.
    """
    if key not in ('evolve_experience', 'evolve_toolset'):
        return []
    experience = key == 'evolve_experience'
    field = 'guidance_reviews' if experience else 'operation_reviews'
    checklist = 'experience_review_candidates' if experience else 'tool_operation_candidates'
    text_fields = _EXPERIENCE_TEXT if experience else _TOOL_TEXT
    bases = _EXPERIENCE_BASES if experience else _TOOL_BASES
    expected = {row['task_id']: row for row in (window_summary or {}).get(checklist, [])}
    assessment = detail.get('assessment', {}) if isinstance(detail, dict) else {}
    reviews = assessment.get(field) if isinstance(assessment, dict) else None
    if not isinstance(reviews, list) or len(reviews) > 10:
        raise SymbolicInspectionError(f'{key}: {field} requires a bounded list of concrete inspections')
    fields = set(text_fields) | {'basis', 'covered_by_asset_ids', 'evidence_ids'}
    seen, cited = set(), []
    for row in reviews:
        if not isinstance(row, dict) or set(row) != fields:
            raise SymbolicInspectionError(f'{key}: {field} requires concrete candidate, benefit, basis and evidence fields')
        if any(not isinstance(row[name], str) or not row[name].strip() for name in text_fields):
            raise SymbolicInspectionError(f'{key}: inspection candidate and benefit must be nonempty')
        tid, basis = row['task_id'], row['basis']
        if tid not in expected or tid in seen:
            raise SymbolicInspectionError(f'{key}: inspect each checklist task at most once: {tid}')
        seen.add(tid)
        if basis == 'insufficient_evidence':
            raise SymbolicInspectionError(f'{key}: insufficient evidence for {tid}', 'uncertain_review')
        if basis not in bases:
            raise SymbolicInspectionError(f'{key}: invalid inspection basis for {tid}')
        if basis == 'worth_testing' and detail.get('enabled') is not True:
            raise SymbolicInspectionError(f'{key}: disabled route contradicts worth_testing inspection for {tid}')
        available = {eid for eid, evidence in registry.items()
                     if tid in evidence.get('task_ids', []) and paired_action_indices(evidence)}
        if not available:
            raise SymbolicInspectionError(f'{key}: no action/feedback evidence for {tid}; inspection is uncertain',
                                          'uncertain_review')
        ids = row['evidence_ids']
        if (not isinstance(ids, list) or not ids
                or any(not isinstance(eid, str) or eid not in available for eid in ids)):
            raise SymbolicInspectionError(f'{key}: inspection requires registered same-task action/feedback evidence for {tid}')
        assets = row['covered_by_asset_ids']
        if not isinstance(assets, list) or any(not isinstance(asset, str) or not asset.strip() for asset in assets):
            raise SymbolicInspectionError(f'{key}: covered_by_asset_ids must be a string list')
        if basis == 'already_covered':
            kind = 'experience' if experience else 'tool'
            visible = (window_summary or {}).get('exposure', {}).get(kind, {})
            if not assets or any(asset not in visible or tid not in visible[asset].get('task_ids', []) for asset in assets):
                raise SymbolicInspectionError(f'{key}: coverage requires matching {kind} assets exposed on {tid}')
        elif assets:
            raise SymbolicInspectionError(f'{key}: coverage IDs apply only to already_covered inspections')
        cited.extend(ids)
    if detail.get('enabled') is False and seen != set(expected):
        raise SymbolicInspectionError(f'{key}: {field} omitted checklist tasks: {sorted(set(expected) - seen)}')
    return list(dict.fromkeys(cited))
