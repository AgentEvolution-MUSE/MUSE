"""Source-bound Principle inspection; exposure and task success are not utility."""
from copy import deepcopy
from .symbolic_inspection import paired_action_indices


class PrincipleReviewError(ValueError):
    """An incomplete inspection needs reassessment, never citation-only repair."""

    def __init__(self, message, code='invalid_symbolic_inspection'):
        super().__init__(message)
        self.code = code


def build_principle_review_sources(principle_support, registry):
    """List each repeated Experience body and the available evidence of its use."""
    result = []
    for aid, source in principle_support.items():
        tasks = []
        for tid in source['task_ids']:
            rows = {eid: row for eid, row in registry.items() if tid in row['task_ids']}
            tasks.append({'task_id': tid,
                'context_evidence_ids': [eid for eid, row in rows.items()
                                         if row['kind'] == 'evaluation_context'],
                'action_evidence_ids': [eid for eid, row in rows.items() if paired_action_indices(row)]})
        result.append({'experience_id': aid, 'text': source['text'], 'tasks': tasks})
    return result


def principle_review_schema(evidence_schema):
    """Schema for assessment.source_reviews, using the existing evidence enum."""
    text = {'type': 'string', 'minLength': 1}
    def record(properties):
        return {'type': 'object', 'additionalProperties': False,
                'required': list(properties), 'properties': properties}
    task = record({'task_id': text, 'observed_behavior': text, 'feedback': text,
        'application': {'type': 'string', 'enum': ['applied', 'not_applied', 'unknown']},
        'support': {'type': 'string', 'enum': ['positive', 'negative', 'unknown']},
        'evidence_ids': deepcopy(evidence_schema)})
    source = record({'experience_id': text,
        'task_reviews': {'type': 'array', 'items': task},
        'abstraction': {'anyOf': [record({k: text for k in ('trigger', 'action', 'guard')}),
                                  {'type': 'null'}]},
        'value': {'type': 'string', 'enum': ['worth_testing', 'no_additional_value',
                                           'insufficient_positive_support', 'already_covered', 'uncertain']},
        'value_reason': text,
        'covered_by_principle_ids': {'type': 'array', 'items': {'type': 'string'}}})
    return {'type': 'array', 'items': source}


def _nonempty(value):
    return isinstance(value, str) and bool(value.strip())


def _task_reviews(reviews, expected, *, require_all):
    fields = {'task_id', 'observed_behavior', 'feedback', 'application', 'support', 'evidence_ids'}
    if not isinstance(reviews, list):
        raise PrincipleReviewError('Principle task_reviews must be a list')
    seen, positive, cited, uncertain = set(), set(), [], False
    for row in reviews:
        if not isinstance(row, dict) or set(row) != fields:
            raise PrincipleReviewError('Principle needs task behavior, application and paired feedback inspection')
        tid = row['task_id']
        if not isinstance(tid, str) or tid not in expected or tid in seen:
            raise PrincipleReviewError('Principle reviews must inspect each source task exactly once')
        seen.add(tid)
        if not all(_nonempty(row[k]) for k in ('observed_behavior', 'feedback')):
            raise PrincipleReviewError('Principle task inspection must explain behavior and feedback')
        application, support = row['application'], row['support']
        if application not in ('applied', 'not_applied', 'unknown') or support not in ('positive', 'negative', 'unknown'):
            raise PrincipleReviewError('Principle requires an explicit application and feedback judgment')
        if support == 'positive' and application != 'applied':
            raise PrincipleReviewError('Principle positive support requires observed application, not task success')
        # Known nonapplication establishes absent positive use; its unobserved
        # utility is not uncertainty about whether the strategy was applied.
        unknown = application == 'unknown' or application == 'applied' and support == 'unknown'
        uncertain |= unknown
        fact, ids = expected[tid], row['evidence_ids']
        actions = set(fact['action_evidence_ids'])
        allowed = actions | set(fact['context_evidence_ids'])
        if not isinstance(ids, list) or any(not isinstance(eid, str) or eid not in allowed for eid in ids):
            raise PrincipleReviewError('Principle inspection must cite evidence from the same exposed task')
        if not actions.intersection(ids) and not unknown:
            raise PrincipleReviewError('Principle application needs same-task action and paired feedback evidence')
        if support == 'positive':
            positive.add(tid)
        cited.extend(ids)
    if require_all and seen != set(expected):
        raise PrincipleReviewError('Principle inspection omitted source tasks')
    return positive, cited, uncertain


def validate_principle_reviews(detail, registry, window_summary):
    """Return inspection citations; the caller checks their route-level binding.

    These checks establish provenance and explicit judgments, not semantic
    entailment. The reviewer still evaluates guidance against actions/feedback.
    """
    window = window_summary or {}
    expected = {row['experience_id']: row for row in
                build_principle_review_sources(window.get('principle_support', {}), registry)}
    reviews = detail.get('assessment', {}).get('source_reviews')
    if not isinstance(reviews, list):
        raise PrincipleReviewError('Principle source_reviews must inspect every repeated Experience source')
    sources = detail.get('source_experience_ids', [])
    if (not isinstance(sources, list) or any(not isinstance(aid, str) or aid not in expected for aid in sources)
            or len(sources) != len(set(sources)) or detail.get('enabled') and not sources):
        raise PrincipleReviewError('Principle selected sources must identify supported Experiences')
    fields = {'experience_id', 'abstraction', 'task_reviews', 'value', 'value_reason', 'covered_by_principle_ids'}
    seen, cited, uncertain_sources = set(), [], set()
    for review in reviews:
        if not isinstance(review, dict) or set(review) != fields:
            raise PrincipleReviewError('Principle source review needs abstraction, task support and value assessment')
        aid = review['experience_id']
        if not isinstance(aid, str) or aid not in expected or aid in seen:
            raise PrincipleReviewError('Principle must inspect each supported Experience source exactly once')
        seen.add(aid)
        abstraction = review['abstraction']
        if abstraction is not None and (not isinstance(abstraction, dict)
                or set(abstraction) != {'trigger', 'action', 'guard'}
                or not all(_nonempty(v) for v in abstraction.values())):
            raise PrincipleReviewError('Principle abstraction needs shared trigger/action/guard or null for unknown')
        value, coverage = review['value'], review['covered_by_principle_ids']
        if value not in ('worth_testing', 'no_additional_value', 'insufficient_positive_support',
                         'already_covered', 'uncertain') or not _nonempty(review['value_reason']):
            raise PrincipleReviewError('Principle source must assess abstraction value or explain rejection')
        tasks = {row['task_id']: row for row in expected[aid]['tasks']}
        positive, ids, unknown = _task_reviews(review['task_reviews'], tasks,
                                             require_all=not detail.get('enabled'))
        cited.extend(ids)
        if (abstraction is None and value != 'insufficient_positive_support') or value == 'uncertain' or unknown and (
                not detail.get('enabled') or len(positive) < 2):
            uncertain_sources.add(aid)
        if not isinstance(coverage, list) or any(not isinstance(pid, str) for pid in coverage):
            raise PrincipleReviewError('Principle coverage must be a list of exposed Principle IDs')
        if value == 'already_covered':
            visible = window.get('exposure', {}).get('principle', {})
            if not coverage or any(pid not in visible or not set(tasks).intersection(visible[pid]['task_ids'])
                                   for pid in coverage):
                raise PrincipleReviewError('Principle coverage requires an actually exposed Principle in source tasks')
        elif coverage:
            raise PrincipleReviewError('Principle coverage IDs apply only to already_covered')
        if value == 'insufficient_positive_support' and len(positive) >= 2:
            raise PrincipleReviewError('Principle insufficient support contradicts repeated positive application')
        if value == 'worth_testing' and (abstraction is None or len(positive) < 2):
            raise PrincipleReviewError('Principle needs an abstraction and positive application in two distinct tasks')
        if detail.get('enabled') and aid in sources and value != 'worth_testing':
            raise PrincipleReviewError('Principle chosen source must have worthwhile supported abstraction')
        if not detail.get('enabled') and value == 'worth_testing':
            raise PrincipleReviewError('Principle closure contradicts a worthwhile supported abstraction')
    required_sources = set(sources) if detail.get('enabled') else set(expected)
    if not required_sources.issubset(seen):
        raise PrincipleReviewError('Principle source inspection omitted required Experience sources')
    if uncertain_sources and (not detail.get('enabled') or uncertain_sources.intersection(sources)):
        raise PrincipleReviewError('Principle application or abstraction remains uncertain', 'uncertain_review')
    return list(dict.fromkeys(cited))
