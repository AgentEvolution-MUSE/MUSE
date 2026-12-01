"""Conservative, run-local Principle retry policy without model dependencies.

History is scheduling evidence, never validation of the current model. Only
complete, valid outcome failures count; older artifacts lacking those facts
remain retryable. Identity uses exact text after case/whitespace normalization.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from numbers import Real


_OUTCOME_FAILURES = {
    'insufficient_positive_task_breadth', 'below_cna_threshold',
    'applicable_success_rate_degraded', 'safety_score_degraded',
    'safety_success_rate_degraded', 'overall_score_degraded',
}


def _normalized(value):
    return ' '.join(str(value or '').split()).casefold()


def _fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _identity(candidate):
    source_id = str(candidate.get('source_experience_id') or '').strip()
    rule = {key: _normalized(candidate.get(key)) for key in ('trigger', 'action', 'guard')}
    if not source_id or not rule['trigger'] or not rule['action']:
        return None
    return _fingerprint({'source_experience_id': source_id, **rule})


def _source_revision(source):
    # Utility, frequency, IDs, timestamps, embeddings and promotion links are
    # metadata. Only the experience's actual trigger and instruction matter.
    content = _normalized(source.get('content'))
    if not content:
        return None
    return _fingerprint({'content': content, 'when_to_use': _normalized(source.get('when_to_use'))})


def _history_snapshot(previous):
    snapshot = previous.get('verification_history_snapshot')
    if not isinstance(snapshot, Mapping):
        return {}
    for field in ('support_task_ids', 'support_families'):
        values = snapshot.get(field)
        if not isinstance(values, list) or any(not isinstance(value, str) for value in values):
            return {}
    count = snapshot.get('support_family_count')
    if not isinstance(count, int) or isinstance(count, bool) or count < 0:
        return {}
    return snapshot


def is_valid_verification_result(result):
    """A genuine score of zero is valid; execution errors are not outcomes."""
    if not isinstance(result, Mapping):
        return False
    score = result.get('score')
    return (
        isinstance(score, Real) and not isinstance(score, bool) and math.isfinite(score)
        and not any(result.get(key) for key in ('error', 'environment_error', 'env_error', 'exception'))
        and all(result.get(key) is not False for key in ('valid', 'is_valid', 'completed'))
    )


def reconstruct_verification_history(artifacts):
    """Merge prior A/B and proposal payloads; never infer missing validity."""
    history = []
    for artifact in artifacts:
        ab_rows = artifact.get('records')
        proposal_rows = artifact.get('proposal_records')
        ab_by_id = {str(row.get('principle_id') or ''): row
                    for row in (ab_rows if isinstance(ab_rows, list) else []) if isinstance(row, Mapping)}
        proposal_by_id = {str(row.get('principle_id') or ''): row
                          for row in (proposal_rows if isinstance(proposal_rows, list) else []) if isinstance(row, Mapping)}
        for pid in sorted(ab_by_id.keys() | proposal_by_id.keys()):
            row = {**proposal_by_id.get(pid, {}), **ab_by_id.get(pid, {})}
            row['iteration'] = artifact.get('iteration')
            row.setdefault('parameter_context', artifact.get('parameter_context', {}))
            if not isinstance(row.get('verification_history_snapshot'), Mapping):
                row['verification_history_snapshot'] = {
                    'identity': _identity(row),
                    'source_experience_id': row.get('source_experience_id'),
                    'source_revision': None,
                    'support_task_ids': list(row.get('training_support_task_ids') or []),
                    'support_families': [],
                    'support_family_count': row.get('training_support_family_count', 0),
                    'complete_support_snapshot': False,
                }
            history.append(row)
    return history


def schedule_principle_verification(candidates, history, *, experiences,
                                    training_contexts_by_experience, parameter_context):
    """Defer after two comparable failures; new evidence earns a fresh trial.

    Support is cumulative within this run and uses the full observed training
    context, never randomly selected verification cohort IDs. Source revisions
    must be known on both sides. Model revision is recorded, but is not a reset.
    """
    sources = {str(item.get('experience_id') or ''): item
               for item in experiences if isinstance(item, Mapping)}
    eligible, records = [], []
    for candidate in candidates:
        source_id = str(candidate.get('source_experience_id') or '').strip()
        identity = _identity(candidate)
        revision = _source_revision(sources.get(source_id, {}))
        contexts = training_contexts_by_experience.get(source_id, [])
        support_tasks = {str(value) for value in candidate.get('training_support_task_ids', []) if value}
        support_tasks.update(str(row['task_id']) for row in contexts if row.get('task_id'))
        support_families = {str(row['task_family']) for row in contexts if row.get('task_family')}
        family_count = max(len(support_families), int(candidate.get('training_support_family_count') or 0))
        prior = []
        for previous in history:
            snapshot = _history_snapshot(previous)
            if snapshot.get('source_experience_id') == source_id:
                support_tasks.update(snapshot.get('support_task_ids') or [])
                support_families.update(snapshot.get('support_families') or [])
                family_count = max(family_count, int(snapshot.get('support_family_count') or 0))
            if identity and snapshot.get('identity') == identity:
                prior.append(previous)
        family_count = max(family_count, len(support_families))
        snapshot = {
            'schema_version': 1, 'identity': identity,
            'source_experience_id': source_id, 'source_revision': revision,
            'support_task_ids': sorted(support_tasks), 'support_families': sorted(support_families),
            'support_family_count': family_count, 'complete_support_snapshot': True,
        }
        failures, successes = set(), set()
        for previous in prior:
            old = _history_snapshot(previous)
            if (revision is None or old.get('source_revision') != revision
                    or old.get('complete_support_snapshot') is not True
                    or not support_tasks.issubset(set(old.get('support_task_ids') or []))
                    or not support_families.issubset(set(old.get('support_families') or []))
                    or family_count > int(old.get('support_family_count') or 0)):
                continue
            selection = previous.get('verification_task_selection')
            attempt = previous.get('verification_attempt')
            if not (isinstance(selection, Mapping) and selection.get('sufficient_coverage') is True
                    and isinstance(attempt, Mapping) and attempt.get('complete_valid') is True
                    and isinstance(previous.get('iteration'), int)):
                continue
            if previous.get('accepted') is True and previous.get('decision') == 'accepted':
                successes.add(previous['iteration'])
            elif previous.get('accepted') is False and previous.get('decision') in _OUTCOME_FAILURES:
                failures.add(previous['iteration'])
        # Only a valid success breaks the failure sequence. Missing coverage or
        # execution errors neither add a failure nor erase known failed trials.
        if successes:
            failures = {iteration for iteration in failures if iteration > max(successes)}
        deferred = len(failures) >= 2
        if deferred:
            reason = 'repeated_valid_outcome_failures_without_new_support'
        elif not identity or revision is None:
            reason = 'identity_or_source_revision_unknown_retry'
        elif not prior:
            reason = 'no_prior_identity_attempt_retry'
        elif not failures:
            reason = 'new_support_revision_or_inconclusive_history_retry'
        else:
            reason = 'valid_outcome_failure_budget_remaining'
        if not deferred:
            eligible.append(candidate)
        records.append({
            'principle_id': candidate.get('principle_id'),
            'source_experience_id': source_id, 'identity': identity,
            'scheduled': not deferred, 'reason': reason,
            'prior_identity_attempt_count': len(prior),
            'valid_outcome_failure_count': len(failures),
            'failure_iterations': sorted(failures),
            'parameter_context': dict(parameter_context),
            'parameter_context_changed': any(previous.get('parameter_context') != parameter_context for previous in prior),
            'historical_scores_reused': False,
            'verification_history_snapshot': snapshot,
        })
    return eligible, {
        'policy': 'two_valid_outcome_failures',
        'status': 'no_candidates' if not candidates else 'all_deferred' if not eligible else 'candidates_scheduled',
        'proposed_candidate_count': len(candidates), 'scheduled_candidate_count': len(eligible),
        'deferred_candidate_count': len(candidates) - len(eligible),
        'source_count': len({row['source_experience_id'] for row in records}),
        'identity_count': len({row['identity'] for row in records if row['identity']}),
        'records': records,
    }
