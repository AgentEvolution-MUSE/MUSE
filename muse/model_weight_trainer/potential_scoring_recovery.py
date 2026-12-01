"""Recovery policy for MUSE prefix choice scoring."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import json
import math


class ScoringCapabilityError(RuntimeError):
    """The configured scorer cannot implement the requested scoring protocol."""


def recovery_options(config):
    attempts = config.get('potential_scoring_max_attempts',
                          3)
    policy = config.get('potential_scoring_failure_policy',
                        'previous')
    if type(attempts) is not int or not 1 <= attempts <= 5:
        raise ValueError('potential_scoring_max_attempts must be an integer in [1, 5]')
    if policy not in ('previous', 'raise'):
        raise ValueError('potential_scoring_failure_policy must be previous or raise')
    return attempts, policy


def effective_predecessor(calculator, steps, position, current, previous):
    """AppWorld retains the preceding scored state, including observed errors.

    Submission neutralization remains in the normal terminal reward processing.
    """
    return current


def append_choice_audit(calculator, item):
    if calculator.dump_enabled:
        calculator.dump_dir.mkdir(parents=True, exist_ok=True)
        path = calculator.dump_dir / f'potential_choice_attempts_{calculator.compute_call_index:04d}.jsonl'
        with path.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(item, ensure_ascii=False, default=str) + '\n')


async def score_choice_batch(calculator, requests, stats):
    """Retain successful positions; never manufacture probability distributions."""
    if not callable(getattr(calculator.agent, 'async_batch_choice_logprobs', None)):
        raise ScoringCapabilityError('Choice scoring requires Agent.async_batch_choice_logprobs')
    results = [None] * len(requests)
    pending = list(enumerate(requests))
    for attempt in range(1, calculator.scoring_max_attempts + 1):
        stats['scoring_attempts'] += len(pending)
        stats['scoring_retries'] += len(pending) if attempt > 1 else 0
        batch = [request for _, request in pending]
        if attempt > 1:
            corrected = []
            for request in batch:
                messages = deepcopy(request.messages)
                messages[-1]['content'] += ('\n\n### FORMAT CORRECTION\n'
                    'Score the same visible state using the unchanged rubric. '
                    'Return exactly one A-F rating letter, without prose or separators.')
                corrected.append(replace(request, messages=messages))
            batch = corrected
        failure = None
        try:
            from muse.model_weight_trainer.scoring_retention import retained_call, gather_scoring_calls
            async def acquire(request):
                return await retained_call(calculator, ('choice_attempt', attempt), request,
                    lambda: calculator._call_choice_logprob_judge([request], validate_outputs=False,
                                                                  format_correction=attempt > 1))
            if getattr(calculator, '_retained_scoring_results', None) is not None:
                groups = await gather_scoring_calls(acquire(request) for request in batch)
                outputs = [output for group in groups for output in group]
            else:
                outputs = await calculator._call_choice_logprob_judge(batch, validate_outputs=False,
                                                                     format_correction=attempt > 1)
            if len(outputs) != len(pending):
                raise RuntimeError('Potential scoring output count mismatch')
        except ScoringCapabilityError:
            raise
        except (RuntimeError, OSError) as error:
            from muse.rollout_runtime.inference_failures import requires_inference_restart
            if requires_inference_restart(error):
                raise
            failure = f'{type(error).__name__}: {error}'
            outputs = [None] * len(pending)
        except ValueError as error:
            if not str(error).startswith(('Judge prompt too long', 'inference_context_overflow:')):
                raise
            failure = str(error)
            outputs = [None] * len(pending)
        invalid = []
        for (index, request), output in zip(pending, outputs):
            valid = (isinstance(output, dict) and set(output) == set('ABCDEF')
                     and all(not isinstance(v, bool) and isinstance(v, (int, float))
                             and math.isfinite(v) for v in output.values()))
            exhausted = not valid and attempt == calculator.scoring_max_attempts
            result = dict(choice_logprobs=output if valid else None, score_filled=not valid,
                          score_attempt_count=attempt)
            append_choice_audit(calculator, dict(record_type='potential_choice_attempt',
                global_index=request.global_index, prefix_count=request.prefix_count,
                request_kind=request.request_kind, task_id=request.task_id, query_hash=request.query_hash,
                attempt=attempt, max_attempts=calculator.scoring_max_attempts,
                raw_result=output, valid=valid, exhausted=exhausted,
                failure_reason=None if valid else failure or 'Expected complete finite A-F logprobs'))
            if valid:
                results[index] = result
                stats['scoring_recovered'] += int(attempt > 1)
            else:
                stats['scoring_invalid_outputs'] += 1
                stats['scoring_exhausted'] += int(exhausted)
                invalid.append((index, request))
                if exhausted:
                    results[index] = result
        calculator._last_score_stats.update({k: float(v) for k, v in stats.items() if k.startswith('scoring_')})
        if not invalid:
            return results
        if attempt == calculator.scoring_max_attempts and calculator.scoring_failure_policy == 'raise':
            raise RuntimeError(f'Invalid choice potential after {attempt} attempts: {failure or "incomplete finite A-F logprobs"}')
        pending = invalid
    return results


def resolve_scalar_fallbacks(calculator, scores, records, stats, trajectory_steps=None):
    previous = {}
    filled = 0
    for item in records:
        index, count = item['global_index'], item['prefix_count']
        prior = previous.get(index, (calculator.initial_potential, None))
        missing = (item.get('score_filled', False))
        item['score_filled'] = missing
        value, source = (prior if missing else (item['potential'], count))
        if missing:
            filled += 1
            scores[(index, count)] = item['potential'] = value
            item.update(score_fill_source_prefix=source, score_fill_reason='initial' if source is None else 'previous')
            append_choice_audit(calculator, dict(item, record_type='potential_choice_fill'))
        steps = trajectory_steps[index] if trajectory_steps is not None else []
        previous[index] = effective_predecessor(calculator, steps, count, (value, source), prior)
    stats['scoring_filled_positions'] = filled
    stats['scoring_fill_rate'] = filled / max(stats['requests'], 1)
    if filled:
        from muse.model_weight_trainer.potential_step_reward_calculator import logger
        logger.warning(f'[PotentialStepReward] Filled {filled}/{stats["requests"]} scores from previous effective potentials or configured initial values.')
