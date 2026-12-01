"""Checkable review outputs and narrow counterevidence, not a semantic oracle."""
from copy import deepcopy
import re

from .structured_routing import EvidenceReferenceError
from .model_trace_review import model_trace_conflicts
from .symbolic_inspection import (
    experience_inspection_schema, tool_inspection_schema, validate_symbolic_inspections,
)
from .principle_review import principle_review_schema, validate_principle_reviews


class UncertainReviewError(ValueError):
    """The reviewer explicitly cannot establish a decision; use module fallback."""


class InconsistentReviewError(ValueError):
    """The review contradicts its candidate or program-known asset exposure."""


REVIEW_INSTRUCTIONS = """Review output contract:
For modules whose schema requests assessment, produce assessment BEFORE enabled/reason/evidence_ids. For symbolic modules put inspection arrays BEFORE candidate/conclusion. Do not add assessment to other routes. Keep inspection entries concise; use short factual phrases, not essays. First consider a concrete improvement grounded in observed actions and feedback, then decide. assessment.candidate is either null or {need, proposal, expected_benefit, evidence_ids}. For Model the proposal is the better behavior to learn; for symbolic modules it is the guidance or operation to generate, not an artifact built from test data.
assessment.conclusion is propose, no_supported_candidate, already_covered, insufficient_benefit, or uncertain. propose requires a concrete candidate with action/feedback evidence and enabled=true. already_covered or insufficient_benefit requires the concrete candidate considered, enabled=false, and a reason explaining its rejection. already_covered additionally identifies actually exposed matching symbolic asset IDs in covered_by_asset_ids; atomic APIs or hidden assets are not existing symbolic coverage, and this conclusion is not available for Model. no_supported_candidate requires candidate=null and enabled=false with inspected evidence. Use uncertain when the evidence does not let you substantiate a judgment, instead of disguising uncertainty as no need; the program records diagnosis failure separately. covered_by_asset_ids is [] except for already_covered.
Candidate Evidence IDs must also appear in the route's evidence_ids. Cite action AND paired feedback, not just a task verdict. Preserve Principle source and positive support prerequisites. Partial recovery does not establish task completion. A concrete candidate can be rejected on evidence; no activation is forced by this contract.
For Model, return assessment.failed_task_reviews. When enabled=false, review EVERY task in model_failed_tasks exactly once, even for no_supported_candidate: task_id, outcome_success and outcome_score copied from program facts, requested_effects, observed_result, remaining_gap, closure_basis, and evidence_ids. Compare the original requested effects with observed actions/feedback and the evaluator outcome; a repaired local error never changes the evaluator verdict. Cite that task's context AND action/feedback IDs from the checklist. closure_basis is no_supported_improvement or verified_external_failure only when supported; use uncertain if remaining failure cannot be explained from available evidence, or behavior_improvement if it reveals worthwhile behavior to learn (then Model cannot remain disabled). Explain why the remaining gap offers no supported learning benefit; do not just repeat 'recovered' or 'not persistent'. Missing action evidence requires uncertain, not a fabricated closure. When Model is enabled, failed_task_reviews may be [] because one concrete supported improvement suffices. These are concise audit conclusions, not private deliberation.
For Experience, return assessment.guidance_reviews. Before closing, inspect EVERY task in experience_review_candidates: name a specific trigger, reusable guidance, expected_benefit, basis, reason and evidence_ids. Error observations and later actions are leads, not a program verdict of recovery. Compare their arguments and feedback, and cite both when claiming recovery. basis is worth_testing, already_covered, no_transferable_guidance or insufficient_evidence. One case and a useful recovery lesson can suffice; neither cross-task recurrence nor unresolved failure is required. already_covered needs actual exposed Experience IDs for that task. A worth_testing finding requires enabled=true; insufficient_evidence is uncertainty, not no need. When enabled, guidance_reviews may be [] if the route candidate supplies another concrete supported opportunity.
For Tool, return assessment.operation_reviews. Before closing, inspect EVERY task in tool_operation_candidates: name a parameterizable operation, inputs_outputs, expected_saving, basis, benefit_or_rejection and action/feedback evidence_ids. basis is worth_testing, already_covered, not_worth_encapsulating or insufficient_evidence. State an actual possible wrapper before assessing its saving in repeated construction, steps or error risk. Atomic API availability, standard pagination and successful inline execution are not themselves rejection criteria. already_covered needs an actually exposed callable Tool, not an API. A worth_testing finding requires enabled=true. When enabled, operation_reviews may be [] if the route candidate supports another operation. Checklists are inspection leads, not proof of value, and do not limit discovery to listed operations.
For Principle, return assessment.source_reviews. Before closing, inspect EVERY Experience in principle_review_sources and EVERY listed task, even when candidate=null. When enabled, inspect every selected source and at least two supporting tasks per selected source; other sources/tasks may be omitted. For each inspected source compare its text with each inspected task's observed_behavior and paired feedback; mark application=applied/not_applied/unknown and support=positive/negative/unknown, citing same-task action/feedback. Here applied means observed behavior matches the guidance, NOT that optional guidance caused it. Task success and exposure alone do not establish application. Propose a shared abstraction {trigger, action, guard}; evaluate its cross-scenario value using worth_testing, no_additional_value, insufficient_positive_support, already_covered or uncertain and explain value_reason. When cited actions establish nonapplication, insufficient_positive_support may use abstraction=null and support=unknown; this is known absence of positive use, not unresolved application. Other value judgments require a concrete abstraction. Reserve unknown application for unavailable/ambiguous evidence. At least two distinct tasks with observed application and positive feedback are required for every selected source. Successful substeps or recovery within a failed task can count. Existing effectiveness is a reason to examine consolidation, not proof that abstraction has no value. already_covered requires covered_by_principle_ids of actually exposed PRINCIPLES, never the Experience source itself. Missing evidence means uncertainty, not a valid closure. Initial Principle decisions follow this same contract. Source inspection diagnoses demand only: generation still promotes eligible training Experiences, not test trajectories.

"""


def model_failed_task_checklist(case_inputs, registry):
    """Bind review to this sample's evaluator verdicts and observable evidence."""
    result = []
    for case in case_inputs:
        outcome = case.get('trajectory_facts', {}).get('outcome', {})
        if outcome.get('success') is not False:
            continue
        rows = {eid: row for eid, row in registry.items() if case['task_id'] in row['task_ids']}
        result.append({'task_id': case['task_id'], 'outcome_success': False,
            'outcome_score': outcome.get('score'),
            'context_evidence_ids': [eid for eid, row in rows.items() if row['kind'] == 'evaluation_context'],
            'action_evidence_ids': [eid for eid, row in rows.items()
                if row['kind'] == 'evaluation_trajectory'
                and re.search(r'^\[\d+ ASSISTANT\]:', row['text'], re.M)
                and re.search(r'^\[\d+ (?:USER|TOOL)\]:', row['text'], re.M)]})
    return result


def _validate_model_task_reviews(detail, expected_rows):
    reviews = detail['assessment']['failed_task_reviews']
    if not isinstance(reviews, list):
        raise ValueError('Model failed_task_reviews must be a list')
    if detail.get('enabled') is True and not reviews:
        return []
    expected = {row['task_id']: row for row in expected_rows}
    fields = {'task_id', 'outcome_success', 'outcome_score', 'requested_effects',
              'observed_result', 'remaining_gap', 'closure_basis', 'evidence_ids'}
    seen, cited = set(), []
    for row in reviews:
        if not isinstance(row, dict) or set(row) != fields:
            raise ValueError('Model failed_task_reviews require outcome, requested effects, result, remaining gap and evidence')
        tid = row['task_id']
        if not isinstance(tid, str) or tid not in expected or tid in seen:
            raise ValueError('Model failed_task_reviews must inspect each sampled failed task exactly once')
        seen.add(tid)
        fact = expected[tid]
        score = row['outcome_score']
        if (row['outcome_success'] is not False or isinstance(score, bool)
                or score != fact['outcome_score']):
            raise InconsistentReviewError(f'Model review contradicts evaluator outcome for {tid}')
        if any(not isinstance(row[k], str) or not row[k].strip()
               for k in ('requested_effects', 'observed_result', 'remaining_gap')):
            raise ValueError(f'Model review must explain requested effects, result and remaining gap for {tid}')
        basis = row['closure_basis']
        if basis == 'uncertain':
            raise UncertainReviewError(f'Model remaining failure is uncertain for {tid}; not a valid closure')
        if basis == 'behavior_improvement' and detail.get('enabled') is False:
            raise InconsistentReviewError(f'Model closure contradicts supported behavior improvement for {tid}')
        if basis not in ('no_supported_improvement', 'verified_external_failure', 'behavior_improvement'):
            raise ValueError(f'Invalid Model closure_basis for {tid}')
        ids = row['evidence_ids']
        contexts, actions = set(fact['context_evidence_ids']), set(fact['action_evidence_ids'])
        if (not isinstance(ids, list) or any(not isinstance(eid, str) or eid not in contexts | actions for eid in ids)
                or not contexts.intersection(ids) or not actions.intersection(ids)):
            # A missing/wrong task inspection cannot be repaired by freezing its
            # unsupported conclusion and appending arbitrary citations.
            raise ValueError(f'Model review needs same-task context and action/feedback evidence for {tid}')
        cited.extend(ids)
    if detail.get('enabled') is False and seen != set(expected):
        raise ValueError(f'Model failed_task_reviews omitted failed tasks: {sorted(set(expected) - seen)}')
    return cited


def tool_operation_candidates(case_inputs, registry):
    """Bounded, citable structural leads, without inferring wrapper value."""
    result = []
    for case in case_inputs:
        actions = []
        for action in case.get('trajectory_facts', {}).get('actions', []):
            calls = [name for name in action.get('api_calls', [])
                     if not name.startswith(('apis.api_docs.', 'apis.docs.', 'apis.supervisor.'))]
            if not calls or not (action.get('loops') or action.get('pagination_parameters') or len(calls) > 1):
                continue
            index = action['message_index']
            ids = [eid for eid, row in registry.items()
                   if row['kind'] == 'evaluation_trajectory' and case['task_id'] in row['task_ids']
                   and re.search(rf'^\[{index} ASSISTANT\]:', row['text'], re.M)
                   and re.search(r'^\[\d+ (?:USER|TOOL)\]:', row['text'], re.M)]
            if ids:
                actions.append({'message_index': index, 'api_calls': calls,
                                'evidence_ids': ids})
        if actions:
            selected = actions[:3]  # At most three citable leads per sampled task.
            result.append({'task_id': case['task_id'], 'actions': selected,
                           'additional_action_count': len(actions) - len(selected),
                           'evidence_ids': list(dict.fromkeys(eid for a in selected for eid in a['evidence_ids']))})
    return result


def review_schema(schema, review_keys=None):
    schema = deepcopy(schema)
    for key, route in schema['properties']['routes']['properties'].items():
        if review_keys is not None and key not in review_keys:
            continue
        ids = deepcopy(route['properties']['evidence_ids'])
        candidate = {'type': 'object', 'additionalProperties': False,
            'required': ['need', 'proposal', 'expected_benefit', 'evidence_ids'],
            'properties': {**{k: {'type': 'string', 'minLength': 1}
                for k in ('need', 'proposal', 'expected_benefit')}, 'evidence_ids': ids}}
        assessment = {'type': 'object', 'additionalProperties': False,
            'required': ['candidate', 'conclusion', 'covered_by_asset_ids'],
            'properties': {'candidate': {'anyOf': [candidate, {'type': 'null'}]},
                'conclusion': {'type': 'string', 'enum': ['propose', 'no_supported_candidate',
                    'already_covered', 'insufficient_benefit', 'uncertain']},
                'covered_by_asset_ids': {'type': 'array', 'items': {'type': 'string'}}}}
        for module, field, builder in (
            ('evolve_experience', 'guidance_reviews', experience_inspection_schema),
            ('evolve_toolset', 'operation_reviews', tool_inspection_schema),
            ('evolve_principle', 'source_reviews', principle_review_schema),
        ):
            if key == module:
                assessment['required'].append(field)
                assessment['properties'][field] = builder(ids)
        if key == 'evolve_model':
            assessment['required'].append('failed_task_reviews')
            assessment['properties']['failed_task_reviews'] = {'type': 'array', 'items': {
                'type': 'object', 'additionalProperties': False,
                'required': ['task_id', 'outcome_success', 'outcome_score', 'requested_effects',
                             'observed_result', 'remaining_gap', 'closure_basis', 'evidence_ids'],
                'properties': {**{field: {'type': 'string', 'minLength': 1} for field in
                    ('task_id', 'requested_effects', 'observed_result', 'remaining_gap')},
                    'outcome_success': {'type': 'boolean'},
                    'outcome_score': {'anyOf': [{'type': 'number'}, {'type': 'null'}]},
                    'closure_basis': {'type': 'string', 'enum': ['no_supported_improvement',
                        'verified_external_failure', 'behavior_improvement', 'uncertain']},
                    'evidence_ids': deepcopy(ids)}}}
        # Guided decoding should inspect the evidence before committing to a
        # candidate/conclusion, rather than rationalizing an earlier closure.
        inspections = [field for field in assessment['properties']
                       if key != 'evolve_model' and field.endswith('_reviews')]
        assessment['properties'] = {**{field: assessment['properties'][field] for field in inspections},
                                    **assessment['properties']}
        assessment['required'] = list(assessment['properties'])
        route['required'] = ['assessment', *route['required']]
        route['properties'] = {'assessment': assessment, **route['properties']}
    return schema


def validate_review_assessment(key, detail, registry, window_summary, *, check_binding=True):
    assessment = detail.get('assessment') if isinstance(detail, dict) else None
    fields = {'candidate', 'conclusion', 'covered_by_asset_ids'}
    if key == 'evolve_experience':
        fields.add('guidance_reviews')
    if key == 'evolve_principle':
        fields.add('source_reviews')
    if key == 'evolve_toolset':
        fields.add('operation_reviews')
    if key == 'evolve_model':
        fields.add('failed_task_reviews')
    if not isinstance(assessment, dict) or set(assessment) != fields:
        raise ValueError(f'{key}: structured assessment required with all fields: {sorted(fields)}')
    conclusion, candidate, assets = (assessment[k] for k in ('conclusion', 'candidate', 'covered_by_asset_ids'))
    if conclusion == 'uncertain':
        raise UncertainReviewError(f'{key}: reviewer explicitly uncertain; not a valid closure')
    if conclusion not in ('propose', 'no_supported_candidate', 'already_covered', 'insufficient_benefit'):
        raise ValueError(f'{key}: invalid review conclusion')
    operation_ids = []
    if key == 'evolve_model':
        operation_ids = _validate_model_task_reviews(detail, (window_summary or {}).get('model_failed_tasks', []))
    if key in ('evolve_experience', 'evolve_toolset'):
        operation_ids = validate_symbolic_inspections(key, detail, registry, window_summary)
    if key == 'evolve_principle':
        operation_ids = validate_principle_reviews(detail, registry, window_summary)
    if detail.get('enabled') is not (conclusion == 'propose'):
        raise InconsistentReviewError(f'{key}: decision contradicts candidate assessment')
    if not isinstance(assets, list) or not all(isinstance(a, str) for a in assets):
        raise ValueError(f'{key}: covered_by_asset_ids must be a string list')
    if conclusion == 'no_supported_candidate':
        if candidate is not None:
            raise InconsistentReviewError(f'{key}: no_supported_candidate requires null candidate')
    else:
        if not isinstance(candidate, dict) or set(candidate) != {'need', 'proposal', 'expected_benefit', 'evidence_ids'}:
            raise ValueError(f'{key}: concrete candidate required before deciding')
        if any(not isinstance(candidate[k], str) or not candidate[k].strip()
               for k in ('need', 'proposal', 'expected_benefit')):
            raise ValueError(f'{key}: candidate need/proposal/benefit must be nonempty')
        ids = candidate['evidence_ids']
        if not isinstance(ids, list) or not ids or any(not isinstance(eid, str) or eid not in registry for eid in ids):
            raise ValueError(f'{key}: candidate must cite registered evidence')
        if not any(registry[eid]['kind'] == 'evaluation_trajectory'
                   and re.search(r'^\[\d+ ASSISTANT\]:', registry[eid]['text'], re.M)
                   and re.search(r'^\[\d+ (?:USER|TOOL)\]:', registry[eid]['text'], re.M) for eid in ids):
            raise ValueError(f'{key}: candidate needs action/feedback evidence')
    if conclusion == 'already_covered':
        kind = {'evolve_experience': 'experience', 'evolve_principle': 'principle', 'evolve_toolset': 'tool'}.get(key)
        visible = (window_summary or {}).get('exposure', {}).get(kind, {})
        tasks = {tid for eid in candidate['evidence_ids'] for tid in registry[eid]['task_ids']}
        if not kind or not assets or any(a not in visible or not tasks.intersection(visible[a]['task_ids']) for a in assets):
            raise InconsistentReviewError(f'{key}: coverage requires matching assets exposed in cited tasks')
    elif assets:
        raise ValueError(f'{key}: coverage IDs only apply to already_covered')
    # Run independent review and base-judgment checks before allowing a repair
    # that freezes every field except evidence_ids.
    if check_binding and (candidate is not None or operation_ids):
        route_ids = detail.get('evidence_ids')
        required_ids = operation_ids + (candidate['evidence_ids'] if candidate is not None else [])
        if not isinstance(route_ids, list) or not set(required_ids).issubset(route_ids):
            raise EvidenceReferenceError(f'{key}: candidate citations must be bound by route evidence_ids',
                                         'unbound_candidate_evidence')


def model_closure_conflicts(case_inputs):
    """Flag narrow, source-checked contradictions to unconditional closure.

    This is counterevidence to 'no behavior worth learning', not automatic
    positive diagnosis. Uncertain/incomplete sources never establish this flag.
    """
    conflicts = model_trace_conflicts(case_inputs)
    for case in case_inputs:
        facts = case.get('trajectory_facts', {})
        outcome, complete = facts.get('outcome', {}), facts.get('completeness', {})
        actions = facts.get('actions', [])
        # Generic errors, HTTP failures and service outages do not establish a
        # behavioral deficit. Require explicit API-name-not-found feedback.
        errors = {e['action_message_index'] for e in facts.get('errors', [])
                  if re.search(r'No APIs with name .+ found for the .+ app\.',
                               e.get('feedback', {}).get('text', ''))}
        steps = outcome.get('step_count')
        if (outcome.get('success') is not False or outcome.get('at_step_limit') is not True
                or not isinstance(steps, (int, float)) or steps <= 0 or len(actions) < steps
                or complete.get('source_marked_truncated', True)
                or complete.get('unparseable_action_indices') or len(errors) < 3 or not actions):
            continue
        if all(a.get('api_calls') and all(name.startswith(('apis.api_docs.', 'apis.docs.'))
                                         for name in a['api_calls']) for a in actions):
            conflicts.append({'task_id': case['task_id'],
                'kind': 'failed_documentation_only_error_loop',
                'error_action_indices': sorted(errors),
                'action_message_indices': [a['message_index'] for a in actions]})
    return conflicts
